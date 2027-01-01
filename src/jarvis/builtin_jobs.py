"""Ready-made local background jobs (C-OJ-16), added with `jarvis schedule add-builtin`.

Plain reads of this Mac and Jarvis's own files: no model, no key, no network. Nothing runs
until the person adds a preset. The full text goes to the job's channels (the outbox file);
a notification carries only a short line.
"""

from __future__ import annotations

import logging
import os
import shutil
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

from .desktop_control import run_command
from .reminders import Reminder, notify, to_local_naive

log = logging.getLogger(__name__)

QUIET_HOURS = "22:00-07:00"
LOW_DISK_SHARE = 0.10
MAX_LINES = 10


def _preset(job_id: str, name: str, schedule: str, func: str) -> dict:
    return {"id": job_id, "name": name, "schedule": schedule, "runner": "callable",
            "target": f"jarvis.builtin_jobs:{func}", "channels": ["console", "file"],
            "quiet_hours": QUIET_HOURS, "missed": "run_once"}


PRESETS = (
    _preset("daily-summary", "Daily summary of tasks and reminders", "0 9 * * *", "daily_summary"),
    _preset("week-ahead", "The week ahead (Sundays)", "0 18 * * 0", "week_ahead"),
    _preset("weekly-health", "Weekly disk and battery check", "0 10 * * 1", "weekly_health"),
)


def _announce(title: str, body: str) -> None:
    try:
        notify(title, body)
    except Exception as exc:  # noqa: BLE001 - the text is already saved; a banner is extra
        log.warning("notification failed (%s)", type(exc).__name__)


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}{'' if n == 1 else 's'}"


def _tools_cfg(raw: dict | None) -> dict:
    return (raw or {}).get("tools") or {}


def _tasks(raw: dict | None, now: datetime) -> tuple[list, list]:
    """(open tasks, overdue ones). A missing tasks file stays missing."""
    from .tasks import TaskStore, default_db_path

    configured = None if os.environ.get("JARVIS_TASKS_DB") else _tools_cfg(raw).get("tasks_db")
    path = Path(configured).expanduser() if configured else default_db_path()
    if not path.is_file():
        return [], []
    store = TaskStore(path)
    try:
        return store.list(), store.overdue(now)
    finally:
        store.close()


def _reminders(raw: dict | None, until: datetime) -> list[Reminder]:
    """Pending reminders up to `until`: no timers, and not the ones that only mirror a task."""
    from .reminders import ReminderStore

    path = Path(str(_tools_cfg(raw).get("reminders_db") or "~/.jarvis/reminders.db")).expanduser()
    if not path.is_file():
        return []
    try:
        store = ReminderStore(path)
    except sqlite3.Error:
        return []
    try:
        limit = to_local_naive(until).isoformat()
        return [r for r in store.list_pending() if r.kind == "reminder" and r.task_id is None and r.fire_at <= limit]
    finally:
        store.close()


def _lines(items: list[str]) -> list[str]:
    shown = [f"- {item}" for item in items[:MAX_LINES]]
    if len(items) > MAX_LINES:
        shown.append(f"- and {len(items) - MAX_LINES} more")
    return shown


def _reminder_line(reminder: Reminder) -> str:
    return f"{reminder.fire_at[:16].replace('T', ' ')} {reminder.text}"


def daily_summary(raw: dict | None = None, *, now: datetime | None = None) -> str:
    now = now or datetime.now().astimezone()
    open_tasks, overdue = _tasks(raw, now)
    today = _reminders(raw, now.replace(hour=23, minute=59, second=59))
    late = {t.id for t in overdue}
    tasks = sorted(open_tasks, key=lambda t: t.id not in late)  # overdue first
    out = [f"Open tasks: {len(tasks)} ({len(late)} overdue)"]
    out += _lines([f"{t.title}{' (overdue)' if t.id in late else ''}" for t in tasks])
    out.append(f"Reminders today: {len(today)}")
    out += _lines([_reminder_line(r) for r in today])
    _announce("Jarvis daily summary",
              f"{_count(len(tasks), 'open task')} ({len(late)} overdue), {_count(len(today), 'reminder')} today")
    return "\n".join(out)


def week_ahead(raw: dict | None = None, *, now: datetime | None = None) -> str:
    from .tasks import format_due

    now = now or datetime.now().astimezone()
    end = now + timedelta(days=7)
    open_tasks, _ = _tasks(raw, now)
    due = [t for t in open_tasks if t.due and now <= t.due <= end]
    reminders = _reminders(raw, end)
    out = [f"Tasks due in the next 7 days: {len(due)}"]
    out += _lines([f"{t.title} ({format_due(t.due, now, all_day=t.due_all_day)})" for t in due])
    out.append(f"Reminders in the next 7 days: {len(reminders)}")
    out += _lines([_reminder_line(r) for r in reminders])
    _announce("Jarvis week ahead", f"{_count(len(due), 'task')} due, {_count(len(reminders), 'reminder')}")
    return "\n".join(out)


def weekly_health(raw: dict | None = None, *, runner=None, disk_usage=None) -> str:
    from .system_info import _out, _read_battery, _run

    runner = runner or run_command
    out, headline = [], []
    try:
        total, _, free = (disk_usage or shutil.disk_usage)("/")
        low = " (low: free up some space)" if total and free / total < LOW_DISK_SHARE else ""
        out.append(f"Disk: {free / 1e9:.0f} GB free of {total / 1e9:.0f} GB{low}")
        headline.append(f"{free / 1e9:.0f} GB free{', disk is low' if low else ''}")
    except (OSError, TypeError, ValueError):
        out.append("Disk: could not read")
    battery = _read_battery(runner)
    if battery is None:
        out.append("Battery: could not read")
    elif battery["percent"] is None:
        out.append("Battery: this Mac has none")
    else:
        details = _out(_run(runner, ["system_profiler", "SPPowerDataType"], 20.0))
        health = [line.strip() for line in details.splitlines()
                  if line.strip().startswith(("Cycle Count:", "Condition:", "Maximum Capacity:"))]
        out.append(f"Battery: {battery['percent']}% charged" + "".join(f"; {h}" for h in health))
        headline += [h for h in health if h.startswith("Condition:")]
    _announce("Jarvis health check", ", ".join(headline) or "See the outbox for the report")
    return "\n".join(out)
