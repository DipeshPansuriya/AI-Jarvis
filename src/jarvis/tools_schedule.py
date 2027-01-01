"""The ``add_schedule`` tool (row 2399 lane K3, hardened in row 2417 lane S2): put a recurring job on the schedule.

The model cannot confirm its own job. There is no ``confirm`` argument: the tool shows the person a dialog
(``registry.confirm``, the same yes/no window the delete-task tool uses) with the plain-English schedule, the model
profile it will run on, the channels and the estimated runs per day. No dialog handler = nothing is saved.

A job the assistant makes is marked ``source=model`` and is boxed in: it runs at most once every 15 minutes, at most
``schedules.model_job_daily_cap`` times a day (default 24), stops after ``schedules.model_job_max_runs`` runs (default
100), runs only on a local model (a remote, paid or cloud-tagged profile is refused), writes to the outbox file, and
speaks only when the dialog said so. ``scheduler.py`` enforces the same floor and cap again at run time.

Registered through ``tools.register_plugin_tools`` (see ``DEFAULT_PLUGIN_PROVIDERS``). Not read-only: it changes the
schedule, so remote channels never get it.
"""

from __future__ import annotations

import re

from . import schedule_parse
from .scheduler import (
    DEFAULT_DB, DEFAULT_MODEL_DAILY_CAP, DEFAULT_MODEL_MAX_RUNS, MODEL_MIN_INTERVAL_S, MODEL_SOURCE, Job,
    ScheduleError, ScheduleStore, _is_cloud_model, default_missed, min_gap_seconds, runs_per_day,
)

MAX_NAME = 60
MAX_PROMPT = 500
MODEL_CHANNELS = ("file", "memory", "tts")  # console output of an unattended job goes nowhere a person looks


def _slug(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug[:40] or "job"


def _positive(value, default: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return number if number > 0 else default


def _local_profile(app_cfg: dict | None, wanted: str) -> tuple[str, str]:
    """``(profile name, "")`` for a profile that only talks to this Mac, else ``("", why not)``."""
    from .agent_eval import EvalError, assert_profile_is_local

    llm = (app_cfg or {}).get("llm") or {}
    profiles = llm.get("profiles") or {}
    name = str(wanted or llm.get("active_profile") or "").strip()
    if not name or name not in profiles:
        return "", "I could not find a local model profile to run it on, so nothing was saved."
    profile = profiles[name]
    try:
        assert_profile_is_local(profile)
    except EvalError:
        return "", (f"The model profile '{name}' is not on this Mac (remote or paid), so nothing was saved. "
                    "A job the assistant makes only runs on a local model.")
    if _is_cloud_model(profile):
        return "", f"The model profile '{name}' is a cloud-hosted model (it costs money), so nothing was saved."
    return name, ""


def make_add_schedule(app_cfg: dict | None, *, store: ScheduleStore | None = None, registry=None):
    """The handler, bound to the configured scheduler database (or an injected store in tests)."""
    cfg = (app_cfg or {}).get("schedules") or {}
    daily_cap = _positive(cfg.get("model_job_daily_cap"), DEFAULT_MODEL_DAILY_CAP)
    max_runs = _positive(cfg.get("model_job_max_runs"), DEFAULT_MODEL_MAX_RUNS)

    def add_schedule(when: str = "", prompt: str = "", name: str = "", channels=None, profile: str = "") -> str:
        parsed = schedule_parse.parse_when(str(when or ""), tz="local")
        if not parsed.ok:
            return f"I could not set that up: {parsed.error}"
        task = " ".join(str(prompt or "").split())
        if not task:
            return "What should Jarvis do each time? Give a short prompt, for example 'Summarise my unread email'."
        if len(task) > MAX_PROMPT:
            return f"That task is too long (limit {MAX_PROMPT} characters). Make it shorter."
        title = " ".join(str(name or "").split())[:MAX_NAME] or task[:MAX_NAME]
        wanted = [str(c).strip().lower() for c in channels] if isinstance(channels, (list, tuple)) else ["file"]
        wanted = list(dict.fromkeys(c for c in wanted if c)) or ["file"]
        bad = [c for c in wanted if c not in MODEL_CHANNELS]
        if bad:
            return f"I cannot send output to {', '.join(bad)} from a job I make. Allowed: {', '.join(MODEL_CHANNELS)}."

        gap = min_gap_seconds(parsed.schedule)
        if gap is None:
            return "A job I make needs a clock schedule (not 'on startup' or 'when idle')."
        if gap < MODEL_MIN_INTERVAL_S:
            return (f"That runs too often. A job I make runs at most once every {MODEL_MIN_INTERVAL_S // 60} minutes. "
                    "Pick a slower schedule (for example 'every 30 minutes' or 'every hour'). Nothing was saved.")
        profile_name, why = _local_profile(app_cfg, profile)
        if why:
            return why

        confirm = getattr(registry, "confirm", None)
        if not callable(confirm):
            return ("I cannot save a schedule without a confirmation window from the app, so nothing was saved. "
                    "Create it in Settings > Schedules instead.")
        per_day = runs_per_day(parsed.schedule) or 1
        notes = "".join(f" ({note})" for note in parsed.assumptions)
        lines = [
            f'Add a schedule "{title}"?',
            f"When: {parsed.echo}{notes}",
            f"Task: {task}",
            f"Runs on: local model profile '{profile_name}' (on this Mac, no cost)",
            f"Output to: {', '.join(wanted)}",
            f"About {per_day} run(s) a day (never more than {daily_cap} a day); it stops after {max_runs} runs.",
        ]
        if "tts" in wanted:
            lines.append("It will SPEAK ALOUD every time it runs.")
        try:
            approved = confirm("add_schedule", "\n".join(lines)) is True
        except Exception:  # a broken dialog must save nothing
            approved = False
        if not approved:
            return "The person did not approve it, so nothing was saved."

        db = store or ScheduleStore(cfg.get("db_path") or DEFAULT_DB)
        job_id = _slug(title)
        if db.get(job_id) is not None:
            return f'A schedule named "{job_id}" already exists. Pick another name, or pause or delete the old one first.'
        try:
            saved = db.save(Job(
                id=job_id, name=title, prompt=task, schedule=parsed.schedule, channels=tuple(wanted), runner="llm",
                model_profile=profile_name, tz="local", missed=default_missed("llm"), max_attempts=3,
                source=MODEL_SOURCE, max_runs=max_runs, daily_cap=daily_cap,
            ))
        except ScheduleError as exc:
            return f"I could not save it: {exc}"
        return (
            f'Saved. "{title}": {parsed.echo}{notes}. Task: {task}. Next run: {saved.next_run_at or "not set"} (UTC). '
            "It runs while the Jarvis scheduler is running; the person can pause or delete it in Settings > Schedules."
        )

    return add_schedule


def register_tools(registry, app_cfg: dict | None = None) -> None:
    """Plugin entry point. Core tools of the same name win."""
    from .tool_spec import ToolSpec

    registry.register(ToolSpec(
        name="add_schedule",
        description=(
            "Ask the person to add a recurring job from plain words, e.g. when='every weekday at 9', "
            "'daily 07:30', 'every 2 hours', 'on the 1st of every month', 'roz subah 8 baje'. "
            "The app shows the person a confirmation window; nothing is saved unless they approve it there. "
            "Jobs run at most every 15 minutes, on a local model, and write to a file. "
            "For a one-time reminder use the reminder tool instead."
        ),
        parameters={
            "type": "object",
            "properties": {
                "when": {"type": "string", "description": "when it repeats, in plain words"},
                "prompt": {"type": "string", "description": "what Jarvis should do each time (short)"},
                "name": {"type": "string", "description": "a short name (optional)"},
                "channels": {
                    "type": "array", "items": {"type": "string", "enum": list(MODEL_CHANNELS)},
                    "description": "where the output goes (default: file). tts speaks aloud and is named in the confirmation window",
                },
            },
            "required": ["when", "prompt"],
        },
        handler=make_add_schedule(app_cfg, registry=registry),
        read_only=False,
    ))
