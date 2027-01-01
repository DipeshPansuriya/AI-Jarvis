"""Saved routines: a finished, confirmed task replayed without the LLM (P3-14, C-FF-10).

A routine is an ordered list of tool calls captured from ONE finished turn
whose trace cards were all OK. Replay goes straight to the tool registry
(``ToolRegistry.execute``), never to a model: the scheduler's ``routine``
runner hands the stored routine id to :func:`run_job`, which executes the
steps in order and stops at the first failure.

Safety rules (fail closed):

* OFF by default (``learning_loop.routines.enabled``). Saving refuses while the
  flag is off; replaying refuses too.
* Only a small allowlist of local, non-outward tools can be replayed:
  sandbox file reads/writes/lists, memory read/write, reminders, clocks and
  calculator. Desktop control, browser, mail, MCP tools, skills scripts,
  ``add_schedule``, image generation and anything that can spend or send are
  refused at save time AND again at replay time.
* A step that looks like it holds a secret (a secret-shaped value, a secret
  key name, or a configured env secret) refuses the whole routine. The error
  names the step, never the value.
* Arguments are re-validated on every replay, so a hand-edited routine file
  cannot smuggle in a new tool or a secret.
* Nothing is ever installed: a routine is data (tool + arguments), not code.

Only tool names and JSON arguments are stored; results are not kept beyond the
last run's short summary. stdlib only.
"""

from __future__ import annotations

import json
import logging
import re
import secrets
import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger(__name__)

DEFAULT_DB = "~/.jarvis/routines.db"
SECTION = "learning_loop"
DEFAULT_MAX_STEPS = 12
HARD_MAX_STEPS = 20
MAX_ARG_CHARS = 2000
MAX_TOTAL_ARG_CHARS = 8000
MAX_NAME_CHARS = 64
MAX_RESULT_CHARS = 400
MAX_STORED_RESULTS = 20

#: The only tools a routine may replay. Local, bounded, no network, no spend,
#: and none of them can weaken a confirmation (the gate lives in the UI and is
#: simply not present here, which is exactly why the risky tools are absent).
REPLAYABLE_TOOLS = frozenset({
    "file_read", "file_write", "file_list",
    "remember_fact", "recall_memory",
    "current_datetime", "add_reminder", "list_reminders",
    "calculate", "convert_units",
})

#: A tool handler's answer when the UI confirmation was refused. Such a step
#: never counts as a finished confirmed action.
REFUSAL_TEXT = "needs explicit user confirmation"

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_ARG_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")


class RoutineError(RuntimeError):
    """A routine action was refused; the message is plain English and safe to show."""


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat(timespec="seconds")


def routines_cfg(raw: dict | None) -> dict:
    """The ``learning_loop.routines`` section with safe defaults."""
    section = (raw or {}).get(SECTION) or {}
    cfg = section.get("routines") if isinstance(section, dict) else None
    cfg = cfg if isinstance(cfg, dict) else {}
    from .basics import strict_bool

    max_steps = cfg.get("max_steps", DEFAULT_MAX_STEPS)
    try:
        max_steps = int(max_steps)
    except (TypeError, ValueError):
        max_steps = DEFAULT_MAX_STEPS
    max_steps = max(1, min(max_steps, HARD_MAX_STEPS))
    db = str(cfg.get("db") or "").strip() or DEFAULT_DB
    return {"enabled": strict_bool(cfg.get("enabled", False)), "max_steps": max_steps, "db": db}


def enabled(raw: dict | None) -> bool:
    return bool(routines_cfg(raw)["enabled"])


# -- steps and validation ------------------------------------------------------------------------------


@dataclass
class Step:
    tool: str
    arguments: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"tool": self.tool, "arguments": dict(self.arguments)}


def _secret_check(payload: str, env_values: list[str] | None) -> None:
    """Refuse a payload that looks like it carries a secret (message never repeats it)."""
    from .fact_extractor import _looks_secret

    if _looks_secret(payload, env_values):
        raise RoutineError("that step looks like it holds a secret; a routine never stores secrets")


def _clean_arguments(tool: str, arguments, env_values: list[str] | None) -> dict:
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        raise RoutineError(f"step tool {tool!r} needs an arguments object")
    clean: dict = {}
    for raw_key, value in arguments.items():
        key = str(raw_key)
        if not _ARG_KEY_RE.match(key):
            raise RoutineError(f"step tool {tool!r} has an invalid argument name")
        if not (value is None or isinstance(value, (str, int, float, bool))):
            raise RoutineError(f"step tool {tool!r}: argument {key!r} must be a simple value")
        if isinstance(value, str) and len(value) > MAX_ARG_CHARS:
            raise RoutineError(f"step tool {tool!r}: argument {key!r} is too long for a routine")
        clean[key] = value
    payload = json.dumps(clean, ensure_ascii=False, sort_keys=True)
    if len(payload) > MAX_TOTAL_ARG_CHARS:
        raise RoutineError(f"step tool {tool!r} carries too much text for a routine")
    _secret_check(payload, env_values)
    return clean


def _clean_name(name: str) -> str:
    text = " ".join(str(name or "").split())
    if not text:
        raise RoutineError("a routine needs a name")
    if any(ord(ch) < 32 for ch in text):
        raise RoutineError("the routine name has control characters")
    return text[:MAX_NAME_CHARS]


def _check_tool(tool: str) -> str:
    name = str(tool or "").strip()
    if not _ID_RE.match(name):
        raise RoutineError(f"invalid tool name {name!r} in a routine")
    if name not in REPLAYABLE_TOOLS:
        raise RoutineError(
            f"tool {name!r} cannot be replayed without you: routines run unattended, so only local, "
            f"non-outward tools are allowed ({', '.join(sorted(REPLAYABLE_TOOLS))})"
        )
    return name


@dataclass
class Routine:
    id: str
    name: str
    steps: list[Step]
    created_at: str
    updated_at: str = ""
    source_turn: str = ""
    run_count: int = 0
    last_run_at: str = ""
    last_status: str = ""

    def to_dict(self, *, with_steps: bool = True) -> dict:
        data = {
            "id": self.id,
            "name": self.name,
            "step_count": len(self.steps),
            "tools": [step.tool for step in self.steps],
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "run_count": self.run_count,
            "last_run_at": self.last_run_at,
            "last_status": self.last_status,
        }
        if with_steps:
            data["steps"] = [step.to_dict() for step in self.steps]
            data["source_turn"] = self.source_turn
        return data


def build_routine(cards: list[dict] | None, calls: list[dict] | None, *, name: str,
                  env_values: list[str] | None = None, source_turn: str = "",
                  max_steps: int = DEFAULT_MAX_STEPS, clock=None, routine_id: str = "") -> Routine:
    """Turn one finished turn's trace cards + raw calls into a Routine, or refuse.

    ``cards`` must all be OK and none may carry the confirmation-refusal text;
    ``calls`` are the raw ``{"name", "arguments"}`` entries the trace recorder
    kept in memory (never the persisted card summaries).
    """
    cards = list(cards or [])
    calls = list(calls or [])
    if not calls:
        raise RoutineError("nothing to save: that turn did not run any tools")
    if len(cards) != len(calls):
        raise RoutineError("this turn's trace is incomplete; run the task once more, then save it")
    if len(calls) > int(max_steps):
        raise RoutineError(f"a routine can hold at most {int(max_steps)} steps")
    steps: list[Step] = []
    for index, (card, call) in enumerate(zip(cards, calls, strict=True), start=1):
        if not isinstance(card, dict) or card.get("ok") is False:
            raise RoutineError(f"step {index} did not finish; a routine is saved only from a task that worked")
        if REFUSAL_TEXT in str(card.get("result_summary") or ""):
            raise RoutineError(f"step {index} was never confirmed; confirm it before saving the task")
        tool = _check_tool((call or {}).get("name", ""))
        arguments = _clean_arguments(tool, (call or {}).get("arguments"), env_values)
        steps.append(Step(tool, arguments))
    if not steps:
        raise RoutineError("nothing to save: that turn did not run any tools")
    cleaned_name = _clean_name(name)
    stamp = _iso((clock or _now)())
    return Routine(
        id=routine_id or ("rt-" + secrets.token_hex(5)),
        name=cleaned_name,
        steps=steps,
        created_at=stamp,
        updated_at=stamp,
        source_turn=" ".join(str(source_turn or "").split())[:200],
    )


# -- store ---------------------------------------------------------------------------------------------


class RoutineStore:
    """SQLite store for saved routines (one file, mode 0600)."""

    def __init__(self, path: str | Path = DEFAULT_DB):
        self.path = Path(path).expanduser()
        self._lock = threading.RLock()

    def _connect(self) -> sqlite3.Connection:
        from .basics import ensure_private_file

        self.path.parent.mkdir(parents=True, exist_ok=True)
        ensure_private_file(self.path)
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS routines (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                steps TEXT NOT NULL,
                source_turn TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                run_count INTEGER NOT NULL DEFAULT 0,
                last_run_at TEXT NOT NULL DEFAULT '',
                last_status TEXT NOT NULL DEFAULT ''
            )
            """
        )
        return conn

    def _row(self, row: sqlite3.Row) -> Routine:
        steps = [Step(str(item.get("tool")), dict(item.get("arguments") or {}))
                 for item in json.loads(row["steps"] or "[]")]
        return Routine(
            id=row["id"], name=row["name"], steps=steps, created_at=row["created_at"],
            updated_at=row["updated_at"] or "", source_turn=row["source_turn"] or "",
            run_count=int(row["run_count"] or 0), last_run_at=row["last_run_at"] or "",
            last_status=row["last_status"] or "",
        )

    def save(self, routine: Routine) -> Routine:
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO routines (id, name, steps, source_turn, created_at, updated_at, run_count, "
                "last_run_at, last_status) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET name = excluded.name, steps = excluded.steps, "
                "source_turn = excluded.source_turn, updated_at = excluded.updated_at",
                (routine.id, routine.name, json.dumps([step.to_dict() for step in routine.steps]),
                 routine.source_turn, routine.created_at, routine.updated_at, routine.run_count,
                 routine.last_run_at, routine.last_status),
            )
            row = conn.execute("SELECT * FROM routines WHERE id = ?", (routine.id,)).fetchone()
            return self._row(row)

    def get(self, routine_id: str) -> Routine | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM routines WHERE id = ?", (routine_id,)).fetchone()
            return self._row(row) if row else None

    def routines(self) -> list[Routine]:
        with self._lock, self._connect() as conn:
            return [self._row(row) for row in
                    conn.execute("SELECT * FROM routines ORDER BY created_at DESC").fetchall()]

    def delete(self, routine_id: str) -> bool:
        with self._lock, self._connect() as conn:
            found = conn.execute("SELECT 1 FROM routines WHERE id = ?", (routine_id,)).fetchone()
            if not found:
                return False
            conn.execute("DELETE FROM routines WHERE id = ?", (routine_id,))
            return True

    def record_run(self, routine_id: str, *, status: str, now: datetime) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE routines SET run_count = run_count + 1, last_run_at = ?, last_status = ? WHERE id = ?",
                (_iso(now), status, routine_id),
            )


# -- replay --------------------------------------------------------------------------------------------


@dataclass
class ReplayResult:
    status: str  # ok | failed | refused
    ran: int
    total: int
    outputs: list[str] = field(default_factory=list)
    error: str = ""
    routine: Routine | None = None

    @property
    def summary(self) -> str:
        label = self.routine.name if self.routine is not None else "routine"
        if self.status == "ok":
            return f"Routine '{label}' ran {self.ran} of {self.total} steps: " + " | ".join(self.outputs[-3:])
        return f"Routine '{label}' stopped at step {self.ran + 1} of {self.total}: {self.error}"

    def to_dict(self) -> dict:
        return {"status": self.status, "ran": self.ran, "total": self.total, "outputs": list(self.outputs),
                "error": self.error, "routine": self.routine.to_dict() if self.routine else None}


def _short_result(text: str, env_values: list[str] | None) -> str:
    from .text_redact import scrub

    clean = " ".join(scrub(str(text), env_values).split())
    return clean if len(clean) <= MAX_RESULT_CHARS else clean[:MAX_RESULT_CHARS - 1] + "…"


def replay(routine: Routine, registry, *, env_values: list[str] | None = None) -> ReplayResult:
    """Run every step through ``registry`` in order, with no LLM and no confirmation prompt.

    A tool that is missing, not allowlisted, or a step that carries a secret
    refuses the whole remaining run.
    """
    steps = list(routine.steps)
    if not steps:
        return ReplayResult("refused", 0, 0, error="the routine has no steps", routine=routine)
    available = set(registry.names())
    outputs: list[str] = []
    for index, step in enumerate(steps, start=1):
        try:
            tool = _check_tool(step.tool)
            arguments = _clean_arguments(tool, step.arguments, env_values)
        except RoutineError as exc:
            return ReplayResult("refused", index - 1, len(steps), outputs, str(exc), routine)
        if tool not in available:
            return ReplayResult("refused", index - 1, len(steps), outputs,
                                f"tool {tool!r} is not available here", routine)
        try:
            answer = registry.execute(tool, arguments)
        except Exception as exc:  # noqa: BLE001 - one bad step must stop the run, not crash the scheduler
            return ReplayResult("failed", index - 1, len(steps), outputs,
                                f"{type(exc).__name__}: {exc}", routine)
        text = str(answer)
        if text.startswith("error:") or REFUSAL_TEXT in text:
            return ReplayResult("failed", index - 1, len(steps), outputs,
                                _short_result(text, env_values), routine)
        outputs.append(_short_result(text, env_values))
    return ReplayResult("ok", len(steps), len(steps), outputs, "", routine)


def build_replay_registry(raw: dict | None):
    """The narrow registry a routine replays against: sandbox files, memory, reminders, clock, calculator.

    No desktop controller, no browser, no mail, no MCP, no skills scripts, no
    scheduler tool. Returns a plain ``ToolRegistry`` whose ``confirm`` is None:
    anything that would need a yes is absent rather than silently approved.
    """
    from .tools import ToolRegistry, build_file_tools, build_memory_tools, build_reminder_tools

    raw = raw or {}
    tools_cfg = raw.get("tools") or {}
    registry = ToolRegistry()
    for spec in build_file_tools(tools_cfg.get("sandbox_dir") or "~/.jarvis/sandbox"):
        if spec.name in REPLAYABLE_TOOLS:
            registry.register(spec)
    from .memory import build_memory_service

    memory = build_memory_service(raw.get("memory") or {})
    if memory is not None:
        for spec in build_memory_tools(memory):
            if spec.name in REPLAYABLE_TOOLS:
                registry.register(spec)
    from .reminders import ReminderStore

    reminders = ReminderStore(tools_cfg.get("reminders_db") or "~/.jarvis/reminders.db")
    for spec in build_reminder_tools(reminders):
        if spec.name in REPLAYABLE_TOOLS:
            registry.register(spec)
    from . import tools_calc

    tools_calc.register_tools(registry)
    setattr(registry, "confirm", None)  # nothing here may ask for (or skip) a confirmation
    return registry


def run_routine(routine_id: str, raw: dict | None, *, registry=None, store: RoutineStore | None = None,
                env_values: list[str] | None = None) -> ReplayResult:
    """Load and replay one routine; refuses while the section is off or tools are disabled."""
    cfg = routines_cfg(raw)
    if not cfg["enabled"]:
        raise RoutineError("routines are off (learning_loop.routines.enabled is false)")
    tool_cfg = (raw or {}).get("tools") or {}
    if not bool(tool_cfg.get("enabled", True)):
        raise RoutineError("tools are off in the config, so a routine cannot run")
    store = store or RoutineStore(_store_path(cfg))
    routine = store.get(str(routine_id).strip())
    if routine is None:
        raise RoutineError(f"unknown routine {routine_id!r}")
    registry = registry if registry is not None else build_replay_registry(raw)
    result = replay(routine, registry, env_values=env_values)
    try:
        store.record_run(routine.id, status=result.status, now=_now())
    except Exception:  # noqa: BLE001 - history is a note, not the run itself
        log.debug("routine %s: could not record the run", routine.id, exc_info=True)
    return result


def run_job(routine_id: str, raw: dict | None = None) -> str:
    """Scheduler entry point (runner ``routine``): replay and return one line, raise on any refusal."""
    if raw is None:
        from .cli_update import load_raw

        raw = load_raw(None)
    result = run_routine(routine_id, raw if isinstance(raw, dict) else {})
    if result.status != "ok":
        raise RoutineError(result.summary)
    return result.summary


def _store_path(cfg: dict | None = None) -> str:
    import os

    cfg = cfg or routines_cfg(None)
    return os.environ.get("JARVIS_ROUTINES_DB") or cfg["db"]


def store_from_config(raw: dict | None) -> RoutineStore | None:
    cfg = routines_cfg(raw)
    if not cfg["enabled"]:
        return None
    return RoutineStore(_store_path(cfg))


def save_from_turn(cards: list[dict] | None, calls: list[dict] | None, *, name: str, raw: dict | None,
                   env_values: list[str] | None = None, source_turn: str = "",
                   store: RoutineStore | None = None, clock=None) -> Routine:
    """The ``Save this as a routine`` action: capture one finished turn and store it."""
    cfg = routines_cfg(raw)
    if not cfg["enabled"]:
        raise RoutineError("routines are off (learning_loop.routines.enabled is false)")
    store = store or RoutineStore(_store_path(cfg))
    routine = build_routine(cards, calls, name=name, env_values=env_values, source_turn=source_turn,
                            max_steps=cfg["max_steps"], clock=clock)
    return store.save(routine)


def make_job(routine: Routine, schedule: str, raw: dict | None, *, name: str = "",
             channels: tuple[str, ...] = ("console",), enabled: bool = True):
    """A scheduler ``Job`` (runner ``routine``) that replays this routine, or refuse.

    Only a person's own action reaches this function; the assistant's
    ``add_schedule`` tool is limited to ``runner: llm`` by the scheduler itself.
    """
    from .scheduler import Job, parse_schedule

    cfg = routines_cfg(raw)
    if not cfg["enabled"]:
        raise RoutineError("routines are off (learning_loop.routines.enabled is false)")
    if routine is None or not routine.steps:
        raise RoutineError("that routine has no steps")
    parse_schedule(schedule)  # fail early with a clear message
    if len(f"routine-{routine.id}") > 128:
        raise RoutineError("the routine id is too long for a job id")
    return Job(
        id=f"routine-{routine.id}",
        name=(" ".join(str(name or "").split()) or f"Routine: {routine.name}")[:80],
        prompt=routine.id,
        schedule=str(schedule),
        enabled=bool(enabled),
        channels=tuple(channels),
        runner="routine",
        tz="local",
        missed="skip",
        max_attempts=1,
        backoff_s=60,
    )


def schedule_job(routine: Routine, schedule: str, raw: dict | None, *, store=None, name: str = "",
                 enabled: bool = True):
    """Save a routine's job into the scheduler store; returns the stored Job."""
    from .scheduler import ScheduleStore

    job = make_job(routine, schedule, raw, name=name, enabled=enabled)
    store = store or ScheduleStore()
    return store.save(job)
