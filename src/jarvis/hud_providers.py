"""Real data providers for the HUD pages (row 2600).

Every function here reads something that exists on this machine.  A source that
is absent returns ``None`` (or an empty list) instead of a invented value, so
the page can hide the tile or show an explicit empty state - never a dash or a
fake percentage.

Nothing in this module writes to the real ``~/.jarvis`` unless the caller points
it at a config; the HUD reads only, and the quick actions go through the same
tool layer the agent uses.

Public entry points used by the HUD pages:

* :func:`system_snapshot` - CPU / memory / network counters from ``system_info``
  (no psutil dependency, no invented averages).
* :func:`memory_snapshot` - the memory index (chunks/facts) from
  ``dashboard_data.DashboardData.memory``.
* :func:`inbox_snapshot` - the inbox count from the same collector the chat
  lane uses, so the Command Center and the chat can never disagree.
* :func:`request_count` - tool-call lines in the audit log, when it exists.
* :func:`pipeline_timings` - the last pipeline stage timings, when the pipeline
  exposes them (it does not yet, so this is None and the tile hides).
* :func:`health_checks` - every check the health popover lists, each with a
  plain fix hint.
* :func:`command_overview` - the whole Command Center payload in one read.
* :func:`calendar_snapshot` / :func:`jobs_snapshot` - the Calendar and Jobs
  pages' default sources.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

log = logging.getLogger(__name__)

DASH = "\u2014"  # only used inside helper fallbacks, never rendered as a value
PROBE_TIMEOUT_S = 1.5  # per listing path, same budget as the LLM router


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def _mapping(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _text(value: Any, limit: int = 120) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return text[:limit] if len(text) > limit else text


def _safe(fn: Callable[[], Any], default: Any = None) -> Any:
    """Run a read; a broken collector yields ``default`` instead of raising."""
    try:
        return fn()
    except Exception as exc:  # noqa: BLE001 - a provider never takes the page down
        log.debug("hud provider failed: %s: %s", type(exc).__name__, exc)
        return default


def _config_path(config_path: Any = None) -> Path:
    """The window's config, else the app's own config, from any working folder."""
    if config_path:
        return Path(config_path).expanduser()
    own = Path(__file__).resolve().parents[2] / "config" / "jarvis.yaml"
    if own.exists():
        return own
    from .dashboard_data import DEFAULT_CONFIG

    return Path(DEFAULT_CONFIG)


def _dashboard(config_path: Any = None):
    from .dashboard_data import DashboardData

    return DashboardData(_config_path(config_path))


# ---------------------------------------------------------------------------
# system / memory / inbox / requests / pipeline
# ---------------------------------------------------------------------------


def system_snapshot() -> dict:
    """CPU, memory and network counters from real probes.

    ``temperature_c`` and ``net_requests`` are None on macOS: there is no
    supported ambient-temperature or request-counter source in this app, so the
    page hides those tiles instead of showing a dash.
    """

    def read() -> dict:
        from . import system_info

        result = system_info.system_info()
        data = getattr(result, "data", None) or {}
        cpu = _mapping(data.get("cpu"))
        memory = _mapping(data.get("memory"))
        network = _mapping(data.get("network"))
        return {
            "cpu": _number(cpu.get("busy_percent")),
            "memory": _number(memory.get("used_percent")),
            "temperature_c": None,
            "net_requests": None,
            "network_up": bool(network.get("up")) if network else None,
        }

    return _safe(read, {})


def memory_snapshot(config_path: Any = None) -> dict:
    """Remembered facts (the Memory page's own list) and index rows, or an error string."""

    def read() -> dict:
        data_source = _dashboard(config_path)
        data = data_source.memory()
        return {
            "facts": _safe(lambda: _fact_total(data_source.cfg().memory_cfg())),
            "chunks": _number(data.get("chunks")),
            "vector_gb": None,  # not exposed by the collector; hidden, not guessed
            "db": _text(data.get("db"), 240),
            "error": _text(data.get("error"), 240) or None,
        }

    return _safe(read, {"facts": None, "chunks": None, "vector_gb": None, "db": "", "error": "memory collector unavailable"})


def _fact_total(memory_cfg: dict) -> int | None:
    if not memory_cfg.get("enabled"):
        return None
    from .ui.memory_store import list_memories

    return len(list_memories(memory_cfg))


def inbox_snapshot(config_path: Any = None) -> dict:
    """Unread/total inbox counts from the shared dashboard collector."""

    def read() -> dict:
        overview = _dashboard(config_path).overview()
        emails = _mapping(overview.get("emails"))
        unread = _number(emails.get("unread"))
        if unread is None:
            # The overview may carry a flat count under other keys.
            for key in ("count", "total"):
                unread = _number(overview.get(key))
                if unread is not None:
                    break
        return {"unread": unread, "total": None, "error": None}

    return _safe(read, {"unread": None, "total": None, "error": "inbox collector unavailable"})


def _audit_log_path() -> Path | None:
    explicit = os.environ.get("JARVIS_AUDIT_LOG")
    candidates = [Path(explicit).expanduser()] if explicit else []
    candidates.append(Path.home() / ".jarvis" / "audit.jsonl")
    for path in candidates:
        try:
            if path.is_file():
                return path
        except OSError:
            continue
    return None


def request_count() -> int | None:
    """Tool-call lines in the audit log, or None when no log exists here."""

    def read() -> int | None:
        path = _audit_log_path()
        if path is None:
            return None
        total = 0
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(record, dict) and (
                    record.get("event") in {"tool_call", "tool_use", "action"}
                    or "tool" in record
                ):
                    total += 1
        return total

    return _safe(read, None)


def pipeline_timings() -> dict | None:
    """Last pipeline stage timings.

    ``pipeline.py`` (another lane) times each stage inside a run and prints the
    summary, but exposes no accessor, so there is no honest source here.  The
    tile therefore hides rather than invent a number.  When that lane adds an
    accessor (``pipeline.last_timings()``) this returns it unchanged.
    """
    getter = globals().get("_pipeline_timings_getter")
    if getter is not None:
        try:
            value = getter()
        except Exception:  # noqa: BLE001
            return None
        if isinstance(value, dict) and value:
            return value
    return None


#: Set by a host that has wired the pipeline (or by a test) to expose timings.
_pipeline_timings_getter: Callable[[], dict] | None = None


def set_pipeline_timings_getter(getter: Callable[[], dict] | None) -> None:
    """Hook for a host/test that can read the pipeline's last timings."""
    global _pipeline_timings_getter
    _pipeline_timings_getter = getter


# ---------------------------------------------------------------------------
# health checks
# ---------------------------------------------------------------------------


def _profiles(config_path: Any = None) -> tuple[dict, dict | None]:
    """The active LLM profile and the fallback one (None when it is the same)."""
    cfg = _dashboard(config_path).cfg()
    active = cfg.llm_profile()
    name = cfg.llm_fallback_profile()
    return active, None if name == active["_name"] else cfg.llm_profile(name)


def _is_cloud(profile: dict) -> bool:
    """True when this profile sends text off this Mac (Ollama serves cloud tags on localhost)."""
    from .egress import is_local_host

    model = str(profile.get("model") or "").strip().lower()
    return model.endswith((":cloud", "-cloud")) or not is_local_host(profile.get("base_url"))


def _probe(profile: dict) -> bool:
    """One bounded GET of the server's model list; no text is sent. Call off the GUI thread."""
    from .stages.llm_router import _probe_models

    return _probe_models(profile, PROBE_TIMEOUT_S)[0]


def _core_check(config_path: Any = None) -> dict:
    """The "Local model" row. A remote server is not probed, and a cloud model is never green."""

    def row(ok: bool | None, detail: str, hint: str = "") -> dict:
        return {"id": "core", "label": "Local model", "ok": ok, "detail": detail, "hint": hint}

    def read() -> dict:
        from .egress import is_local_host

        profile = _profiles(config_path)[0]
        model = _text(profile.get("model")) or _text(profile.get("_name"))
        near = is_local_host(profile.get("base_url"))
        if near and not _probe(profile):
            return row(False, f"No answer from the model server for {model}",
                       "Start the local model (Ollama/MLX) or pick a model profile in Settings, then refresh.")
        if _is_cloud(profile):
            return row(None, f"The active model is a cloud model: {model}",
                       "Pick a local model profile in Settings to keep your text on this Mac.")
        return row(True, f"Server answered; using {model}")

    return _safe(read, row(None, "Not checked", "Check the config file, then refresh."))


def _egress(config_path: Any = None) -> str:
    def read() -> str:
        active, fallback = _profiles(config_path)
        if _is_cloud(active):
            return "cloud"
        return "cloud fallback" if fallback and _is_cloud(fallback) else "local only"

    return _safe(read, "Not checked")


def _calendar_read(config_path: Any = None) -> dict:
    return _mapping(_dashboard(config_path).calendar(days=7))


def _mic_probe() -> tuple[bool | None, str]:
    """Input devices from the real mic module; listing them does not open the microphone.

    An empty list also means "audio not available", so it is unknown, not a failure.
    """

    def read() -> tuple[bool | None, str]:
        from . import mic

        devices = mic.list_input_devices()
        return (True, f"{len(devices)} input device(s)") if devices else (None, "Not checked")

    return _safe(read, (None, "Not checked"))


def health_checks(*, cfg: Any = None, config_path: Any = None) -> list[dict]:
    """Every check the health popover can list, each with a plain fix hint.

    Shape: ``{"id", "label", "ok": bool|None, "detail", "hint"}``.  ``ok`` is
    False for a known failure, True for a verified one and None for "unknown".
    """

    checks: list[dict] = [_core_check(config_path)]

    mem = memory_snapshot(config_path)
    if mem.get("error"):
        checks.append(
            {
                "id": "memory",
                "label": "Memory index",
                "ok": False,
                "detail": mem["error"],
                "hint": "Check the memory database path in config and rebuild the index, then refresh.",
            }
        )
    elif mem.get("facts") is not None:
        checks.append(
            {
                "id": "memory",
                "label": "Memory index",
                "ok": True,
                "detail": f"{int(mem['facts'])} facts indexed",
                "hint": "",
            }
        )
    else:
        checks.append(
            {
                "id": "memory",
                "label": "Memory index",
                "ok": None,
                "detail": "Memory count not available",
                "hint": "Check the memory database path, then refresh.",
            }
        )

    cal = _safe(lambda: _calendar_read(config_path), {"error": "calendar collector unavailable"})
    if cal.get("error"):
        checks.append(
            {
                "id": "calendar",
                "label": "Calendar access",
                "ok": False,
                "detail": cal["error"],
                "hint": "Grant calendar access in System Settings > Privacy & Security > Calendar, then restart.",
            }
        )
    elif cal.get("enabled") is False and cal.get("note"):
        checks.append(
            {
                "id": "calendar",
                "label": "Calendar access",
                "ok": None,
                "detail": "Calendar is disabled in config (read-only preview)",
                "hint": "Enable calendar in config if you want live events; the HUD then reads them read-only.",
            }
        )
    else:
        checks.append(
            {
                "id": "calendar",
                "label": "Calendar access",
                "ok": True,
                "detail": f"{int(cal.get('count') or 0)} events in the next 7 days",
                "hint": "",
            }
        )

    ok, detail = _mic_probe()
    checks.append(
        {
            "id": "mic",
            "label": "Microphone",
            "ok": ok,
            "detail": detail,
            "hint": "Grant microphone permission in System Settings > Privacy & Security > Microphone, then restart.",
        }
    )

    if cfg is not None:
        try:
            voice = cfg.voice_cfg() if hasattr(cfg, "voice_cfg") else {}
        except Exception:  # noqa: BLE001
            voice = {}
        if isinstance(voice, dict) and voice.get("enabled") is False:
            checks.append(
                {
                    "id": "voice",
                    "label": "Voice",
                    "ok": False,
                    "detail": "Voice is disabled in config",
                    "hint": "Enable voice in config (or say 'voice off' to keep it off) and refresh.",
                }
            )

    return checks


# ---------------------------------------------------------------------------
# the Command Center payload
# ---------------------------------------------------------------------------


def _briefing_counts(config_path: Any = None) -> dict:
    """Meetings/emails/tasks/reminders from the collectors, each possibly None."""
    overview = _safe(lambda: _dashboard(config_path).overview(), {})
    calendar = _mapping(overview.get("calendar"))
    reminders = _mapping(overview.get("reminders"))
    emails = _mapping(overview.get("emails"))
    tasks = _mapping(overview.get("tasks"))

    def count(keys: Sequence[str], flat_keys: Sequence[str] = ()) -> int | None:
        for source in (emails, tasks, reminders, calendar):
            for key in keys:
                value = _number(_mapping(source).get(key))
                if value is not None:
                    return int(value)
        for key in flat_keys:
            value = _number(overview.get(key))
            if value is not None:
                return int(value)
        return None

    return {
        "meetings": _number(calendar.get("today_count")),
        "emails": count(("unread", "count", "total")),
        "tasks": count(("pending", "open", "count", "total")),
        "reminders": _number(reminders.get("pending")),
    }


def command_overview(
    window: Any = None,
    *,
    checks: Sequence[dict] | None = None,
    system: dict | None = None,
    memory: dict | None = None,
    inbox: dict | None = None,
) -> dict:
    """One Command Center read, assembled from real sources.

    Fields that no source provides are ``None``; the page hides those tiles
    rather than printing a dash.  ``checks`` may be injected by a test.
    """
    config_path = getattr(window, "config_path", None)
    system = _mapping(system if system is not None else system_snapshot())
    memory = _mapping(memory if memory is not None else memory_snapshot(config_path))
    inbox = _mapping(inbox if inbox is not None else inbox_snapshot(config_path))

    if checks is None:
        checks = health_checks(config_path=config_path)

    failing = [check for check in checks if check.get("ok") is False]
    unknown = [check for check in checks if check.get("ok") is None]
    total = len(checks) or 1
    health = 100 if not failing else max(0, round(100 * (total - len(failing) - len(unknown)) / total))
    if not failing and not unknown:
        state = "OPTIMAL"
    elif failing:
        state = "ATTENTION"
    else:
        state = "DEGRADED"

    briefing = _briefing_counts(config_path)
    emails = inbox.get("unread")
    next_event = None
    cal = _safe(lambda: _calendar_read(config_path), {})
    events = cal.get("events") or []
    if events and isinstance(events[0], dict):
        first = events[0]
        start = str(first.get("start") or first.get("start_iso") or "")
        next_event = {
            "time": start[11:16] if len(start) >= 16 else None,
            "title": _text(first.get("title")),
            "inbox": emails,
        }

    model = _safe(lambda: llm_model(config_path), "")
    core = next((check for check in checks if check.get("id") == "core"), {})
    return {
        "health": health,
        "health_state": state,
        "health_checks": list(checks),
        "memory": {
            "used_pct": memory.get("memory"),
            "vector_gb": memory.get("vector_gb"),
            "facts": memory.get("facts"),
        },
        "cpu": {"now_pct": system.get("cpu"), "history": []},
        "core": {"online": core.get("ok"), "model": model, "latency_s": None},
        "network": {
            "egress": _egress(config_path),
            "requests": _number(system.get("net_requests")) or request_count(),
            "temperature_c": system.get("temperature_c"),
        },
        "next_up": next_event or {"time": None, "title": None, "inbox": emails},
        "briefing": {
            "meetings": briefing["meetings"],
            "emails": briefing["emails"] if briefing["emails"] is not None else emails,
            "tasks": briefing["tasks"],
            "reminders": briefing["reminders"],
            "meetings_note": "No upcoming" if briefing["meetings"] in (0, None) else None,
            "emails_note": "Inbox clear" if emails == 0 else ("Unread" if emails else None),
            "tasks_note": "Nothing open" if briefing["tasks"] == 0 else ("Open" if briefing["tasks"] else None),
            "reminders_note": "Upcoming" if briefing["reminders"] else None,
        },
        "telemetry": {
            "cpu": system.get("cpu"),
            "memory": system.get("memory"),
            "network": _number(system.get("net_requests")) or request_count(),
            "temperature": system.get("temperature_c"),
            "cpu_history": [],
            "memory_history": [],
            "network_history": [],
            "temperature_history": [],
        },
        "pipeline": pipeline_timings(),
        "user_text": "",
    }


def llm_model(config_path: Any = None) -> str:
    profile = _profiles(config_path)[0]
    return " · ".join(part for part in (_text(profile.get("_name")), _text(profile.get("model"))) if part)


# ---------------------------------------------------------------------------
# Calendar / Jobs defaults
# ---------------------------------------------------------------------------


def calendar_snapshot(days: int = 7, *, now: Callable[[], Any] | None = None, config_path: Any = None) -> dict:
    """The Calendar page's default source: events plus any read error."""

    def read() -> dict:
        data = _dashboard(config_path).calendar(days=max(1, min(int(days), 90)))
        return {
            "events": list(data.get("events") or []),
            "error": _text(data.get("error"), 300) or None,
            "note": _text(data.get("note"), 300) or None,
        }

    return _safe(read, {"events": [], "error": "calendar collector unavailable", "note": None})


def jobs_snapshot(db_path: Any = None) -> dict:
    """The Jobs page's default source: the scheduler ledger."""
    from .job_dashboard import snapshot

    kwargs = {} if db_path is None else {"db_path": db_path}
    return _safe(lambda: snapshot(**kwargs), {"error": "job ledger unavailable", "jobs": [], "recent": [], "failing": []})


# ---------------------------------------------------------------------------
# Workspace task rows (read-only shape for the page's default provider)
# ---------------------------------------------------------------------------


def workspace_tasks(window: Any = None) -> list[dict]:
    """Tasks for the Workspace page from the window's task provider, if any."""
    getter = None
    for name in ("hud_tasks_provider", "tasks_provider"):
        candidate = getattr(window, name, None) if window is not None else None
        if callable(candidate):
            getter = candidate
            break
    if getter is None:
        return []
    try:
        rows = getter() or []
    except Exception:  # noqa: BLE001 - the page shows its own error line
        return []
    if isinstance(rows, dict):
        rows = rows.get("tasks") or rows.get("items") or []
    return [dict(row) for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []