"""Daily brief and done-in-past summary for the HUD (row 2491).

The morning brief is assembled from plain rows the dashboard already
collected: calendar events, tasks, scheduler jobs, projects and memory hits.
Nothing here reads the clock, the filesystem or the network - ``now`` is
injected - and malformed rows are skipped instead of raising, because one bad
row must never take the brief down.

Sections, at most five rows each unless noted::

    calendar        next 5 upcoming events
    tasks_due       next 5 tasks with a due time still ahead
    tasks_overdue   next 5 open tasks past due (oldest first)
    jobs_failed     last 5 failed scheduler runs (newest first)
    jobs_recent     last 3 runs of any status (newest first)
    projects_open   top 5 projects by open task count
    memory_hits     top 3 recalled memories
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from typing import Any

MAX_LINE = 140
MAX_LINES = 14

SECTION_KEYS = (
    "calendar",
    "tasks_due",
    "tasks_overdue",
    "jobs_failed",
    "jobs_recent",
    "projects_open",
    "memory_hits",
)

_CLOSED_TASK_STATES = frozenset(
    {"done", "completed", "complete", "cancelled", "canceled", "deleted", "archived"}
)
_FAILED_JOB_STATES = frozenset({"failed", "failure", "error", "errored"})
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


# --------------------------------------------------------------------- helpers


def _as_list(value) -> list:
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, (set, frozenset)):
        return list(value)
    return []


def _field(obj: Any, *names: str, default: Any = "") -> Any:
    """Read the first present attribute/key; never raises on odd objects."""
    try:
        if isinstance(obj, dict):
            for name in names:
                if name in obj:
                    return obj[name]
        else:
            for name in names:
                if hasattr(obj, name):
                    return getattr(obj, name)
    except Exception:
        return default
    return default


def _text(obj: Any, *names: str) -> str:
    """A trimmed display string for a field, or '' for missing/structured values."""
    raw = _field(obj, *names) if names else obj
    if raw is None:
        return ""
    if isinstance(raw, str):
        return raw.strip()
    if isinstance(raw, bool):
        return ""
    if isinstance(raw, (int, float)):
        return str(raw)
    return ""


def _parse_dt(value: Any) -> datetime | None:
    """Parse a timestamp into an aware datetime; None when malformed/absent."""
    try:
        if isinstance(value, datetime):
            dt = value
        elif isinstance(value, date):
            dt = datetime.combine(value, time.min)
        elif isinstance(value, bool):
            return None
        elif isinstance(value, (int, float)):
            dt = datetime.fromtimestamp(float(value), tz=timezone.utc)
        elif isinstance(value, str):
            text = value.strip()
            if not text:
                return None
            if text.endswith(("Z", "z")):
                text = text[:-1] + "+00:00"
            dt = datetime.fromisoformat(text)
        else:
            return None
    except (TypeError, ValueError, OverflowError, OSError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _aware(value: Any) -> datetime:
    """Inject-able clock: datetime, ISO string or epoch; bad input means now."""
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    parsed = _parse_dt(value) if value is not None else None
    return parsed if parsed is not None else datetime.now(timezone.utc)


def _stamp(dt: datetime | None) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M") if dt else ""


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat()


def _clip(line: str, limit: int = MAX_LINE) -> str:
    text = str(line).replace("\r", " ").replace("\n", " ").rstrip()
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "\u2026"


def _count(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return None


# ---------------------------------------------------------------- collectors


def _calendar_section(rows, now: datetime) -> list[dict]:
    upcoming: list[tuple[datetime | None, bool, str]] = []
    today = now.date()
    for row in _as_list(rows):
        title = _text(row, "title", "summary", "name")
        raw_start = _field(row, "start", "start_at", "starts_at", "when", "due", "begin", "date")
        start = _parse_dt(raw_start)
        all_day = bool(_field(row, "all_day", "is_all_day", default=False)) or (
            isinstance(raw_start, str) and len(raw_start.strip()) == 10
        )
        if start is None and not title:
            continue
        if start is not None:
            if all_day:
                if start.date() < today:
                    continue
            elif start < now:
                continue
        upcoming.append((start, all_day, title))
    upcoming.sort(key=lambda pair: (pair[0] is None, pair[0] or _EPOCH))
    return [
        {"title": title or "(untitled)", "when": "All day" if all_day else _stamp(start)}
        for start, all_day, title in upcoming[:5]
    ]


def _task_sections(rows, now: datetime) -> tuple[list[dict], list[dict]]:
    due: list[tuple[datetime, dict]] = []
    overdue: list[tuple[datetime, dict]] = []
    for row in _as_list(rows):
        if _text(row, "status", "state").lower() in _CLOSED_TASK_STATES:
            continue
        if _field(row, "deleted_at", default=None):
            continue
        title = _text(row, "title", "name", "summary")
        when = _parse_dt(_field(row, "due_utc", "due", "due_at", "due_date", "deadline", "when"))
        if when is None:
            continue
        entry = {"title": title or "(untitled)", "due": _stamp(when)}
        (overdue if when < now else due).append((when, entry))
    due.sort(key=lambda pair: pair[0])
    overdue.sort(key=lambda pair: pair[0])
    return [e for _, e in due[:5]], [e for _, e in overdue[:5]]


def _job_sections(rows) -> tuple[list[dict], list[dict]]:
    failed: list[tuple[datetime | None, dict]] = []
    recent: list[tuple[datetime, dict]] = []
    for row in _as_list(rows):
        name = _text(row, "name", "title", "id") or "(unnamed job)"
        status = _text(row, "last_status", "status").lower()
        error = _text(row, "last_error", "error")
        last_run = _parse_dt(_field(row, "last_run_at", "last_run", "ran_at"))
        is_failed = status in _FAILED_JOB_STATES or (not status and bool(error))
        if is_failed:
            failed.append((
                last_run,
                {"name": name, "last_error": error or status or "failed", "last_run_at": _stamp(last_run)},
            ))
        if last_run is not None:
            recent.append((
                last_run,
                {"name": name, "last_run_at": _stamp(last_run), "last_status": status or "unknown"},
            ))
    failed.sort(key=lambda pair: (pair[0] is not None, pair[0] or _EPOCH), reverse=True)
    recent.sort(key=lambda pair: pair[0], reverse=True)
    return [e for _, e in failed[:5]], [e for _, e in recent[:3]]


def _projects_section(rows) -> list[dict]:
    open_projects: list[dict] = []
    for row in _as_list(rows):
        name = _text(row, "name", "title", "project")
        if not name:
            continue
        count = _count(_field(
            row, "open_count", "open", "tasks_open", "open_tasks", "count", default=None,
        ))
        if count is None:
            tasks = _field(row, "tasks", default=None)
            if isinstance(tasks, (list, tuple)):
                count = sum(
                    1
                    for task in tasks
                    if _text(task, "status", "state").lower() not in _CLOSED_TASK_STATES
                )
        if count is None or count <= 0:
            continue
        open_projects.append({"name": name, "open": count})
    open_projects.sort(key=lambda project: (-project["open"], project["name"].lower()))
    return open_projects[:5]


def _memory_section(rows) -> list[dict]:
    hits: list[dict] = []
    for row in _as_list(rows):
        text = _text(row, "text", "memory", "content", "snippet", "name")
        if not text:
            continue
        source = _text(row, "source", "owner")
        if not source:
            metadata = _field(row, "metadata", default=None)
            if isinstance(metadata, dict):
                source = _text(metadata, "source")
        hits.append({"text": text, "source": source})
    return hits[:3]


# --------------------------------------------------------------------- public


class DailyDigest:
    """Build the morning brief; ``now`` is injected so tests are deterministic."""

    def __init__(self, now: datetime | str | None = None):
        self.now = _aware(now)

    def build(self, calendar=None, tasks=None, jobs=None, projects=None, memory=None) -> dict[str, list[dict]]:
        try:
            calendar_rows = _calendar_section(calendar, self.now)
        except Exception:
            calendar_rows = []
        try:
            tasks_due, tasks_overdue = _task_sections(tasks, self.now)
        except Exception:
            tasks_due, tasks_overdue = [], []
        try:
            jobs_failed, jobs_recent = _job_sections(jobs)
        except Exception:
            jobs_failed, jobs_recent = [], []
        try:
            projects_open = _projects_section(projects)
        except Exception:
            projects_open = []
        try:
            memory_hits = _memory_section(memory)
        except Exception:
            memory_hits = []
        return {
            "calendar": calendar_rows,
            "tasks_due": tasks_due,
            "tasks_overdue": tasks_overdue,
            "jobs_failed": jobs_failed,
            "jobs_recent": jobs_recent,
            "projects_open": projects_open,
            "memory_hits": memory_hits,
        }


def _render_calendar(item) -> str:
    title = _text(item, "title", "summary", "name") or "(untitled)"
    when = _text(item, "when")
    if not when:
        when = _stamp(_parse_dt(_field(item, "start", "start_at", "when")))
    return f"{when} {title}".strip() if when else title


def _render_task(item) -> str:
    title = _text(item, "title", "name", "summary") or "(untitled)"
    due = _text(item, "due")
    if not due:
        due = _stamp(_parse_dt(_field(item, "due_utc", "due", "due_at")))
    return f"{title} (due {due})" if due else title


def _render_failed_job(item) -> str:
    name = _text(item, "name", "title", "id") or "(unnamed job)"
    error = _text(item, "last_error", "error")
    return f"{name} - {error}" if error else name


def _render_recent_job(item) -> str:
    name = _text(item, "name", "title", "id") or "(unnamed job)"
    status = _text(item, "last_status", "status") or "unknown"
    when = _text(item, "last_run_at")
    return f"{name} - {status} at {when}" if when else f"{name} - {status}"


def _render_project(item) -> str:
    name = _text(item, "name", "title", "project") or "(unnamed project)"
    count = _count(_field(item, "open", "open_count", "count", default=0))
    return f"{name} - {count if count is not None else 0} open"


def _render_memory(item) -> str:
    text = _text(item, "text", "memory", "content") or "(empty memory)"
    source = _text(item, "source", "owner")
    return f"{text} ({source})" if source else text


_SECTIONS = (
    ("calendar", "Calendar", _render_calendar),
    ("tasks_due", "Tasks due", _render_task),
    ("tasks_overdue", "Tasks overdue", _render_task),
    ("jobs_failed", "Jobs failed", _render_failed_job),
    ("jobs_recent", "Recent jobs", _render_recent_job),
    ("projects_open", "Open projects", _render_project),
    ("memory_hits", "Memory", _render_memory),
)


def format_text(digest, max_lines: int = MAX_LINES) -> str:
    """A plain-text 'Good morning' brief; bad input degrades, never raises.

    Empty sections collapse to ``Header: nothing`` so every section still gets
    a line inside the default 14-line budget; non-empty sections use a header
    followed by ``  - bullet`` rows.
    """
    try:
        limit = int(max_lines)
    except (TypeError, ValueError, OverflowError):
        limit = MAX_LINES
    limit = max(1, limit)
    try:
        data = digest if isinstance(digest, dict) else {}
        lines = ["Good morning"]
        for key, header, render in _SECTIONS:
            rendered: list[str] = []
            for item in _as_list(data.get(key)):
                try:
                    text = render(item)
                except Exception:
                    continue
                if text:
                    rendered.append(_clip(f"  - {text}", MAX_LINE))
            if rendered:
                lines.append(header)
                lines.extend(rendered)
            else:
                lines.append(f"{header}: nothing")
        return "\n".join(lines[:limit])
    except Exception:
        return "Good morning"


def done_in_past(completed_items, days: int = 7, now: datetime | str | None = None) -> dict:
    """Group completed items by done date inside the last ``days`` days.

    Returns ``{'days': [(date, count, items[<=5]), ...], 'total': n}`` with the
    newest day first. Future, malformed and outside-window timestamps are
    ignored; ``count`` always counts the whole day even when only five show.
    """
    empty: dict = {"days": [], "total": 0}
    try:
        window = int(days)
    except (TypeError, ValueError, OverflowError):
        return empty
    if window <= 0:
        return empty
    moment = _aware(now)
    zone = moment.tzinfo or timezone.utc
    end_day = moment.astimezone(zone).date()
    start_day = end_day - timedelta(days=window - 1)

    grouped: dict[date, list[tuple[datetime, dict]]] = {}
    for item in _as_list(completed_items):
        done = _parse_dt(_field(item, "done_at", "completed_at", "done", "finished_at"))
        if done is None or done > moment:
            continue
        day = done.astimezone(zone).date()
        if day < start_day or day > end_day:
            continue
        owner = _text(item, "owner", "assignee", "by")
        title = _text(item, "title", "name", "summary") or "(untitled)"
        grouped.setdefault(day, []).append((done, {"title": title, "done_at": _iso(done), "owner": owner}))

    days_out: list[tuple[date, int, list[dict]]] = []
    total = 0
    for day in sorted(grouped, reverse=True):
        entries = sorted(grouped[day], key=lambda pair: pair[0], reverse=True)
        days_out.append((day, len(entries), [entry for _, entry in entries[:5]]))
        total += len(entries)
    return {"days": days_out, "total": total}
