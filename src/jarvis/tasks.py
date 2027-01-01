"""Tasks: the user's own to-do list (row 2398, Lane K2).

A task is something to do, with an optional due time. It is NOT a reminder
(reminders.py is the alarm clock), a scheduler job, a team task or a background
agent. A task with a due time can also own a reminder so the existing poller
speaks it; completing, snoozing, editing or deleting the task keeps that reminder in step.

Safety rules this file keeps:

* One SQLite file (``~/.jarvis/tasks.db``, 0600, WAL). ``PRAGMA user_version`` is the schema
  version; every upgrade is a numbered migration run in one transaction, after a private
  backup copy of the old file. A file from a NEWER Jarvis is refused untouched.
* Nothing is ever lost silently: delete is soft (undo window), the event log is append-only
  (triggers refuse UPDATE/DELETE), purge only removes rows the user deleted long ago and only
  when asked, and import from reminders never touches the reminders.
* Dates: due is stored as UTC plus the ORIGINAL zone name. Recurrence is computed on that
  zone's wall clock, so "every day 09:00" stays 09:00 across daylight saving.
* Titles, notes and tags pass ``text_redact.redact_free_text`` on the way in.
"""

from __future__ import annotations

import calendar
import csv
import io
import json
import os
import re
import sqlite3
import threading
from collections.abc import Callable, Iterable
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, time as dtime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .text_redact import redact_free_text

STATUSES = ("todo", "doing", "done", "cancelled")
ACTIVE = ("todo", "doing")
PRIORITIES = ("low", "normal", "high")
RECURRENCES = ("daily", "weekly", "monthly", "weekdays")
SOURCES = ("voice", "chat", "ui", "agent", "schedule", "cli", "import")
UNDO_WINDOW_DAYS = 7
MAX_TITLE = 200
MAX_NOTES = 4000
MAX_TAGS = 10
MAX_TAG = 30
_ALL_DAY = dtime(23, 59, 59)


class TaskError(ValueError):
    """A request the user can fix (bad input, unknown task). The message is safe to speak."""


class TaskNotFoundError(TaskError):
    """No (open) task matches the words or the number: a phrase like "mark the email done" is not about a task."""


# ---------------------------------------------------------------- time helpers


def local_zone():
    """The user's zone: $TZ, then /etc/localtime, then the current fixed offset."""
    name = (os.environ.get("TZ") or "").lstrip(":")
    if name:
        try:
            return ZoneInfo(name)
        except (ZoneInfoNotFoundError, ValueError, OSError):
            pass
    try:
        real = os.path.realpath("/etc/localtime")
        if "zoneinfo/" in real:
            return ZoneInfo(real.split("zoneinfo/", 1)[1])
    except (ZoneInfoNotFoundError, ValueError, OSError):
        pass  # fall back to the current UTC offset below
    return datetime.now().astimezone().tzinfo or timezone.utc


_OFFSET = re.compile(r"^([+-])(\d{2}):(\d{2})$")


def zone_for(name: str | None):
    if not name:
        return local_zone()
    if name == "UTC":
        return timezone.utc
    m = _OFFSET.match(name)
    if m:
        delta = timedelta(hours=int(m.group(2)), minutes=int(m.group(3)))
        return timezone(delta if m.group(1) == "+" else -delta)
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError, OSError):
        return local_zone()


def zone_name(dt: datetime) -> str:
    key = getattr(dt.tzinfo, "key", None)
    if key:
        return str(key)
    offset = dt.utcoffset() or timedelta(0)
    if offset == timedelta(0) and dt.tzinfo is timezone.utc:
        return "UTC"
    total = int(offset.total_seconds() // 60)
    sign = "+" if total >= 0 else "-"
    return f"{sign}{abs(total) // 60:02d}:{abs(total) % 60:02d}"


def _utc(dt: datetime) -> datetime:
    return dt.astimezone(timezone.utc)


def _iso(dt: datetime) -> str:
    return _utc(dt).isoformat(timespec="seconds")


def _now(now: datetime | None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    if now.tzinfo is None:
        return now.replace(tzinfo=local_zone()).astimezone(timezone.utc)
    return now.astimezone(timezone.utc)


def parse_due(value) -> tuple[datetime, str, bool]:
    """``value`` (ISO text, datetime or date) -> (utc datetime, zone name, all_day).

    A date with no time means "that day": due at 23:59:59 local, flagged all-day.
    A time with no zone is local time.
    """
    return _parse_due_full(value)[:3]


def _parse_due_full(value) -> tuple[datetime, str, bool, str]:
    """Like parse_due plus the wall-clock anchor ``"HH:MM"`` the person asked for (kept even when that time does
    not exist on the day, so a repeating task can return to it after a DST gap)."""
    all_day = False
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, date):
        dt = datetime.combine(value, _ALL_DAY)
        all_day = True
    elif isinstance(value, str):
        text = value.strip()
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
            try:
                dt = datetime.combine(date.fromisoformat(text), _ALL_DAY)
            except ValueError as exc:
                raise TaskError(f"I could not read the date {text!r}") from exc
            all_day = True
        else:
            try:
                dt = datetime.fromisoformat(text)
            except ValueError as exc:
                raise TaskError(
                    f"I could not read the due time {text[:40]!r}; use a form like 2026-12-20T09:00"
                ) from exc
    else:
        raise TaskError("due must be a date or a date and time")
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=local_zone())
    return _utc(dt), zone_name(dt), all_day, f"{dt.hour:02d}:{dt.minute:02d}"


def _localize(wall: datetime, zone) -> datetime:
    """A naive wall-clock time in ``zone``; a time inside a DST gap becomes the real instant after it."""
    dt = wall.replace(tzinfo=zone)
    return dt.astimezone(timezone.utc).astimezone(zone)


def _step(wall: datetime, rule: str, anchor_day: int) -> datetime:
    if rule == "daily":
        return wall + timedelta(days=1)
    if rule == "weekly":
        return wall + timedelta(days=7)
    if rule == "weekdays":
        nxt = wall + timedelta(days=1)
        while nxt.weekday() >= 5:
            nxt += timedelta(days=1)
        return nxt
    if rule == "monthly":
        month = wall.month % 12 + 1
        year = wall.year + (1 if wall.month == 12 else 0)
        day = min(anchor_day, calendar.monthrange(year, month)[1])
        return wall.replace(year=year, month=month, day=day)
    raise TaskError(f"unknown recurrence {rule!r}")


def _anchor_parts(anchor: str | None) -> tuple[int, int] | None:
    if isinstance(anchor, str) and re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", anchor):
        return int(anchor[:2]), int(anchor[3:])
    return None


def next_due(due_utc: datetime, zone_label: str | None, rule: str, after: datetime, anchor: str | None = None) -> datetime:
    """First occurrence of ``rule`` strictly after both ``due_utc`` and ``after`` (UTC result).

    Stepping happens on the original zone's wall clock; missed occurrences are skipped. ``anchor`` ("HH:MM") is the
    wall-clock time the person asked for: after a DST gap moved one occurrence (02:30 -> 03:30) the next one goes
    back to 02:30 instead of drifting for good.
    """
    zone = zone_for(zone_label)
    wall = due_utc.astimezone(zone).replace(tzinfo=None)
    anchor_day = wall.day
    clock = _anchor_parts(anchor)
    for _ in range(5000):
        wall = _step(wall, rule, anchor_day)
        if clock is not None:
            wall = wall.replace(hour=clock[0], minute=clock[1])
        cand = _localize(wall, zone)
        if cand > after and cand > due_utc:
            return _utc(cand)
    raise TaskError("could not work out the next date")


def _parse_utc(text: str | None) -> datetime | None:
    """A stored ISO time as aware UTC; None when empty or damaged (one bad row must not break the list)."""
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text)
    except (TypeError, ValueError):
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _clock(dt: datetime) -> str:
    hour = dt.hour % 12 or 12
    return f"{hour}:{dt.minute:02d} {'AM' if dt.hour < 12 else 'PM'}"


DEFAULT_WORDS = {"today": "today", "tomorrow": "tomorrow", "overdue": "overdue"}


def format_due(due: datetime | None, now: datetime | None = None, *, all_day: bool = False,
               words: dict[str, str] | None = None) -> str:
    """Plain-English due text: "today 5:00 PM", "tomorrow", "Fri 25 Dec 9:00 AM", "overdue (...)"."""
    if due is None:
        return ""
    w = {**DEFAULT_WORDS, **(words or {})}
    zone = local_zone()
    now_l = _now(now).astimezone(zone)
    due_l = due.astimezone(zone)
    day_diff = (due_l.date() - now_l.date()).days
    if day_diff == 0:
        day = w["today"]
    elif day_diff == 1:
        day = w["tomorrow"]
    else:
        weekday = due_l.strftime("%a")
        day = f"{w.get(weekday.lower(), weekday)} {due_l.day} {due_l.strftime('%b')}"
    text = day if all_day else f"{day} {_clock(due_l)}"
    if due_l < now_l and not (all_day and day_diff >= 0):
        return f"{w['overdue']} ({text})"
    return text


# ------------------------------------------------------------------- the model


@dataclass
class Task:
    id: int
    title: str
    notes: str = ""
    status: str = "todo"
    priority: str = "normal"
    due_utc: str | None = None
    due_tz: str | None = None
    due_all_day: bool = False
    recurrence: str | None = None
    snooze_until: str | None = None
    tags: list[str] = field(default_factory=list)
    source: str = "ui"
    created_at: str = ""
    updated_at: str = ""
    done_at: str | None = None
    deleted_at: str | None = None
    linked_reminder_id: int | None = None
    due_anchor: str | None = None  # "HH:MM" wall clock the person asked for (row 2416, R13); not exported

    @property
    def due(self) -> datetime | None:
        """Due time on the wall clock of the zone it was set in."""
        due = _parse_utc(self.due_utc)
        return due.astimezone(zone_for(self.due_tz)) if due else None

    @property
    def snoozed_until(self) -> datetime | None:
        return _parse_utc(self.snooze_until)

    def is_snoozed(self, now: datetime | None = None) -> bool:
        until = self.snoozed_until
        return until is not None and until > _now(now)

    def to_dict(self) -> dict:
        return {
            "id": self.id, "title": self.title, "notes": self.notes, "status": self.status,
            "priority": self.priority, "due_utc": self.due_utc, "due_tz": self.due_tz,
            "due_all_day": self.due_all_day, "recurrence": self.recurrence,
            "snooze_until": self.snooze_until, "tags": list(self.tags), "source": self.source,
            "created_at": self.created_at, "updated_at": self.updated_at, "done_at": self.done_at,
            "deleted_at": self.deleted_at, "linked_reminder_id": self.linked_reminder_id,
        }


_COLUMNS = (
    "id, title, notes, status, priority, due_utc, due_tz, due_all_day, recurrence, snooze_until, tags, "
    "source, created_at, updated_at, done_at, deleted_at, linked_reminder_id, due_anchor"
)


def _row_to_task(row) -> Task:
    try:
        tags = json.loads(row[10] or "[]")
    except ValueError:
        tags = []
    return Task(
        id=row[0], title=row[1], notes=row[2], status=row[3], priority=row[4], due_utc=row[5], due_tz=row[6],
        due_all_day=bool(row[7]), recurrence=row[8], snooze_until=row[9],
        tags=[str(t) for t in tags] if isinstance(tags, list) else [],
        source=row[11], created_at=row[12], updated_at=row[13], done_at=row[14], deleted_at=row[15],
        linked_reminder_id=row[16], due_anchor=row[17] if len(row) > 17 else None,
    )


# ------------------------------------------------------------------ migrations


def _m1(conn: sqlite3.Connection) -> None:
    conn.execute(
        """CREATE TABLE tasks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            notes TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL DEFAULT 'todo',
            priority TEXT NOT NULL DEFAULT 'normal',
            due_utc TEXT, due_tz TEXT, recurrence TEXT, snooze_until TEXT,
            tags TEXT NOT NULL DEFAULT '[]',
            source TEXT NOT NULL DEFAULT 'ui',
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL, done_at TEXT)"""
    )
    conn.execute(
        """CREATE TABLE task_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            task_id INTEGER NOT NULL, at TEXT NOT NULL, kind TEXT NOT NULL, detail TEXT NOT NULL DEFAULT '')"""
    )


def _m2(conn: sqlite3.Connection) -> None:
    """Soft delete, reminder link, all-day flag, indexes, append-only history."""
    conn.execute("ALTER TABLE tasks ADD COLUMN deleted_at TEXT")
    conn.execute("ALTER TABLE tasks ADD COLUMN linked_reminder_id INTEGER")
    conn.execute("ALTER TABLE tasks ADD COLUMN due_all_day INTEGER NOT NULL DEFAULT 0")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_tasks_status_due ON tasks(status, due_utc)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_task_events_task ON task_events(task_id)")
    conn.execute(
        "CREATE TRIGGER task_events_no_update BEFORE UPDATE ON task_events "
        "BEGIN SELECT RAISE(ABORT, 'task_events is append-only'); END"
    )
    conn.execute(
        "CREATE TRIGGER task_events_no_delete BEFORE DELETE ON task_events "
        "BEGIN SELECT RAISE(ABORT, 'task_events is append-only'); END"
    )


def _m3(conn: sqlite3.Connection) -> None:
    """The wall-clock time a repeating task was asked for, so it can return to it after a DST gap."""
    conn.execute("ALTER TABLE tasks ADD COLUMN due_anchor TEXT")


#: Migration N upgrades user_version N-1 -> N. Never edit a shipped one; add the next.
MIGRATIONS: list[Callable[[sqlite3.Connection], None]] = [_m1, _m2, _m3]
SCHEMA_VERSION = len(MIGRATIONS)


def default_db_path() -> Path:
    env = os.environ.get("JARVIS_TASKS_DB")
    return Path(env).expanduser() if env else Path.home() / ".jarvis" / "tasks.db"


# ----------------------------------------------------------------------- store


def _clean_text(value, limit: int, what: str, *, required: bool = False) -> str:
    text = redact_free_text(str(value or "")).strip()
    if required and not text:
        raise TaskError(f"the task {what} is required")
    if len(text) > limit:
        raise TaskError(f"the task {what} is too long (max {limit} characters)")
    return text


def _clean_tags(tags) -> list[str]:
    if tags is None:
        return []
    if isinstance(tags, str):
        tags = re.split(r"[;,]", tags)
    out: list[str] = []
    for tag in tags:
        t = redact_free_text(str(tag)).strip().lower()
        if t and t not in out:
            if len(t) > MAX_TAG:
                raise TaskError(f"a tag is too long (max {MAX_TAG} characters)")
            out.append(t)
    if len(out) > MAX_TAGS:
        raise TaskError(f"too many tags (max {MAX_TAGS})")
    return out


def _check_choice(value, allowed: tuple[str, ...], what: str):
    if value not in allowed:
        raise TaskError(f"{what} must be one of: {', '.join(allowed)}")
    return value


_CSV_FIELDS = (
    "id", "title", "notes", "status", "priority", "due", "due_tz", "recurrence", "snooze_until", "tags",
    "source", "created_at", "updated_at", "done_at", "deleted_at", "linked_reminder_id",
)


def _csv_safe(text: str) -> str:
    return "'" + text if text[:1] in ("=", "+", "-", "@", "\t", "\r") else text


class TaskStore:
    def __init__(self, db_path: str | Path | None = None):
        self.db_path = Path(db_path).expanduser() if db_path else default_db_path()
        from .basics import ensure_private_file

        self._refuse_foreign(self.db_path)  # BEFORE any change to the file (row 2416, R20)
        ensure_private_file(self.db_path)  # 0600
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False, isolation_level=None, timeout=10)
        try:
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA synchronous=NORMAL")
            self._migrate()
        except Exception:
            self.conn.close()
            raise

    @staticmethod
    def _refuse_foreign(path: Path) -> None:
        """Look at an existing file read-only; refuse a file that is not ours (or is from a newer Jarvis) before
        Jarvis switches it to WAL, changes its permissions or adds tables. Nothing is written here."""
        try:
            if not path.is_file() or path.stat().st_size == 0:
                return
        except OSError:
            return
        refusal = "this file is not a Jarvis tasks database; nothing was changed"
        try:
            conn = sqlite3.connect(f"file:{quote(str(path))}?mode=ro", uri=True, timeout=10)
        except sqlite3.Error as exc:
            raise TaskError(refusal) from exc
        try:
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        except sqlite3.Error as exc:
            raise TaskError(refusal) from exc
        finally:
            conn.close()
        if version > SCHEMA_VERSION:
            raise TaskError(
                f"this tasks file is from a newer Jarvis (version {version}); update Jarvis. Nothing was changed."
            )
        if version == 0 and any(not n.startswith("sqlite_") for n in names):
            raise TaskError(refusal)

    # -- schema -----------------------------------------------------------

    def _tables(self) -> set[str]:
        return {r[0] for r in self.conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}

    def _migrate(self) -> None:
        current = self.conn.execute("PRAGMA user_version").fetchone()[0]
        if current > SCHEMA_VERSION:
            raise TaskError(
                f"this tasks file is from a newer Jarvis (version {current}); update Jarvis. Nothing was changed."
            )
        if current == 0 and "tasks" in self._tables():
            raise TaskError("this file is not a Jarvis tasks database; nothing was changed")
        if current == SCHEMA_VERSION:
            return
        if current > 0:
            self._backup(current)
        for version in range(current + 1, SCHEMA_VERSION + 1):
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                MIGRATIONS[version - 1](self.conn)
                self.conn.execute(f"PRAGMA user_version = {version}")
                self.conn.execute("COMMIT")
            except Exception as exc:
                self.conn.execute("ROLLBACK")
                raise TaskError(
                    f"could not upgrade the tasks file to version {version} ({type(exc).__name__}); "
                    "your data is unchanged"
                ) from exc

    def _backup(self, version: int) -> Path:
        from .basics import ensure_private_file

        target = self.db_path.with_name(f"{self.db_path.name}.bak-v{version}")
        n = 1
        while target.exists():
            n += 1
            target = self.db_path.with_name(f"{self.db_path.name}.bak-v{version}-{n}")
        ensure_private_file(target)
        dest = sqlite3.connect(str(target))
        try:
            self.conn.backup(dest)
        finally:
            dest.close()
        os.chmod(target, 0o600)
        return target

    @contextmanager
    def _tx(self):
        with self._lock:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                yield
            except BaseException:
                self.conn.execute("ROLLBACK")
                raise
            else:
                self.conn.execute("COMMIT")

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    # -- internals --------------------------------------------------------

    def _log(self, task_id: int, kind: str, detail: str, now: datetime) -> None:
        self.conn.execute(
            "INSERT INTO task_events(task_id, at, kind, detail) VALUES (?,?,?,?)",
            (task_id, _iso(now), kind, detail[:500]),
        )

    def _fetch(self, task_id: int) -> Task | None:
        row = self.conn.execute(f"SELECT {_COLUMNS} FROM tasks WHERE id=?", (task_id,)).fetchone()
        return _row_to_task(row) if row else None

    def _require(self, task_id: int, *, include_deleted: bool = False) -> Task:
        t = self._fetch(int(task_id))
        if t is None or (t.deleted_at and not include_deleted):
            raise TaskNotFoundError(f"there is no task #{task_id}")
        return t

    # -- create / read ----------------------------------------------------

    def add(self, title: str, *, notes: str = "", priority: str = "normal", due=None, recurrence: str | None = None,
            tags=None, source: str = "ui", status: str = "todo", linked_reminder_id: int | None = None,
            now: datetime | None = None) -> Task:
        title = _clean_text(title, MAX_TITLE, "title", required=True)
        notes = _clean_text(notes, MAX_NOTES, "notes")
        _check_choice(priority, PRIORITIES, "priority")
        _check_choice(status, STATUSES, "status")
        _check_choice(source, SOURCES, "source")
        tag_list = _clean_tags(tags)
        due_utc = due_tz = due_anchor = None
        all_day = False
        if due not in (None, ""):
            utc, due_tz, all_day, due_anchor = _parse_due_full(due)
            due_utc = _iso(utc)
        if recurrence not in (None, ""):
            _check_choice(recurrence, RECURRENCES, "repeat")
            if due_utc is None:
                raise TaskError("a repeating task needs a due date")
        else:
            recurrence = None
        stamp = _iso(_now(now))
        with self._tx():
            cur = self.conn.execute(
                "INSERT INTO tasks(title, notes, status, priority, due_utc, due_tz, due_all_day, recurrence, tags, "
                "source, created_at, updated_at, done_at, linked_reminder_id, due_anchor) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (title, notes, status, priority, due_utc, due_tz, int(all_day), recurrence, json.dumps(tag_list),
                 source, stamp, stamp, stamp if status == "done" else None, linked_reminder_id, due_anchor),
            )
            tid = int(cur.lastrowid)
            self._log(tid, "created", title, _now(now))
            return self._fetch(tid)

    def get(self, task_id: int, *, include_deleted: bool = False) -> Task | None:
        with self._lock:
            t = self._fetch(int(task_id))
        if t is None or (t.deleted_at and not include_deleted):
            return None
        return t

    def _query(self, where: str, params: Iterable = ()) -> list[Task]:
        with self._lock:
            rows = self.conn.execute(f"SELECT {_COLUMNS} FROM tasks WHERE {where}", tuple(params)).fetchall()
        return [_row_to_task(r) for r in rows]

    @staticmethod
    def _order(items: list[Task]) -> list[Task]:
        rank = {"high": 0, "normal": 1, "low": 2}
        return sorted(items, key=lambda t: (t.due_utc is None, t.due_utc or "", rank.get(t.priority, 1), t.id))

    def list(self, *, status: str | None = None, include_done: bool = False, tag: str | None = None,
             limit: int = 500) -> list[Task]:
        if status is not None:
            _check_choice(status, STATUSES, "status")
            items = self._query("deleted_at IS NULL AND status=?", (status,))
        elif include_done:
            items = self._query("deleted_at IS NULL")
        else:
            items = self._query("deleted_at IS NULL AND status IN ('todo','doing')")
        if tag:
            items = [t for t in items if tag.strip().lower() in t.tags]
        return self._order(items)[: max(1, int(limit))]

    def search(self, text: str, *, include_done: bool = True, limit: int = 100) -> list[Task]:
        needle = str(text or "").strip().lower()
        if not needle:
            return []
        esc = needle.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        like = f"%{esc}%"
        items = self._query(
            "deleted_at IS NULL AND (lower(title) LIKE ? ESCAPE '\\' OR lower(notes) LIKE ? ESCAPE '\\' "
            "OR lower(tags) LIKE ? ESCAPE '\\')",
            (like, like, like),
        )
        if not include_done:
            items = [t for t in items if t.status in ACTIVE]
        return self._order(items)[:limit]

    def find(self, text: str) -> Task:
        """One open task from words or '#id' (for voice: 'mark milk done'). Ambiguous or missing -> TaskError."""
        raw = str(text or "").strip()
        m = re.fullmatch(r"#?(\d+)", raw)
        if m:
            return self._require(int(m.group(1)))
        needle = raw.lower()
        if not needle:
            raise TaskError("which task?")
        open_tasks = self._order(self._query("deleted_at IS NULL AND status IN ('todo','doing')"))
        exact = [t for t in open_tasks if t.title.lower() == needle]
        hits = exact or [t for t in open_tasks if needle in t.title.lower()]
        if not hits:
            raise TaskNotFoundError(f"I could not find an open task called {raw[:60]!r}")
        if len(hits) > 1:
            names = "; ".join(f"#{t.id} {t.title}" for t in hits[:5])
            raise TaskError(f"more than one task matches {raw[:60]!r}: {names}. Which one?")
        return hits[0]

    def _open_visible(self, now: datetime | None) -> list[Task]:
        n = _now(now)
        return [t for t in self._query("deleted_at IS NULL AND status IN ('todo','doing')") if not t.is_snoozed(n)]

    def overdue(self, now: datetime | None = None) -> list[Task]:
        n = _now(now)
        return self._order([t for t in self._open_visible(now) if (d := _parse_utc(t.due_utc)) and d < n])

    def due_today(self, now: datetime | None = None) -> list[Task]:
        n = _now(now)
        today = n.astimezone(local_zone()).date()
        out = []
        for t in self._open_visible(now):
            due = _parse_utc(t.due_utc)
            if due is None:
                continue
            if due >= n and due.astimezone(local_zone()).date() == today:
                out.append(t)
        return self._order(out)

    def upcoming(self, now: datetime | None = None, days: int = 7) -> list[Task]:
        n = _now(now)
        today = n.astimezone(local_zone()).date()
        last = today + timedelta(days=int(days))
        out = []
        for t in self._open_visible(now):
            due = _parse_utc(t.due_utc)
            if due is None:
                continue
            d = due.astimezone(local_zone()).date()
            if today < d <= last:
                out.append(t)
        return self._order(out)

    def events(self, task_id: int | None = None) -> list[dict]:
        sql = "SELECT task_id, at, kind, detail FROM task_events"
        params: tuple = ()
        if task_id is not None:
            sql += " WHERE task_id=?"
            params = (int(task_id),)
        with self._lock:
            rows = self.conn.execute(sql + " ORDER BY id", params).fetchall()
        return [{"task_id": r[0], "at": r[1], "kind": r[2], "detail": r[3]} for r in rows]

    # -- change -----------------------------------------------------------

    def update(self, task_id: int, *, now: datetime | None = None, **fields) -> Task:
        allowed = {"title", "notes", "status", "priority", "due", "recurrence", "tags"}
        unknown = set(fields) - allowed
        if unknown:
            raise TaskError(f"cannot change: {', '.join(sorted(unknown))}")
        n = _now(now)
        with self._tx():
            cur = self._require(task_id)
            sets: dict[str, object] = {}
            changed: list[str] = []
            status = fields.get("status", cur.status)
            if "status" in fields:
                _check_choice(status, STATUSES, "status")
            if "title" in fields:
                sets["title"] = _clean_text(fields["title"], MAX_TITLE, "title", required=True)
                changed.append("title")
            if "notes" in fields:
                sets["notes"] = _clean_text(fields["notes"], MAX_NOTES, "notes")
                changed.append("notes")
            if "priority" in fields:
                sets["priority"] = _check_choice(fields["priority"], PRIORITIES, "priority")
                changed.append(f"priority {cur.priority} -> {fields['priority']}")
            if "tags" in fields:
                sets["tags"] = json.dumps(_clean_tags(fields["tags"]))
                changed.append("tags")
            due_utc, due_tz, all_day = cur.due_utc, cur.due_tz, cur.due_all_day
            if "due" in fields:
                due_anchor = None
                if fields["due"] in (None, ""):
                    due_utc = due_tz = None
                    all_day = False
                else:
                    utc, due_tz, all_day, due_anchor = _parse_due_full(fields["due"])
                    due_utc = _iso(utc)
                sets.update(due_utc=due_utc, due_tz=due_tz, due_all_day=int(all_day), due_anchor=due_anchor)
                changed.append("due")
            rec = fields["recurrence"] if "recurrence" in fields else cur.recurrence
            if rec in ("", None):
                rec = None
            else:
                _check_choice(rec, RECURRENCES, "repeat")
            if rec and not due_utc:
                raise TaskError("a repeating task needs a due date")
            if "recurrence" in fields:
                sets["recurrence"] = rec
                changed.append("repeat")
            if status in ("todo", "doing", "cancelled") and "status" in fields:
                sets["status"] = status
                if cur.status == "done":
                    sets["done_at"] = None
                changed.append(f"status {cur.status} -> {status}")
            if sets:
                sets["updated_at"] = _iso(n)
                cols = ", ".join(f"{k}=?" for k in sets)
                self.conn.execute(f"UPDATE tasks SET {cols} WHERE id=?", (*sets.values(), cur.id))
                self._log(cur.id, "updated", "; ".join(changed) or "changed", n)
        if fields.get("status") == "done" and cur.status != "done":
            return self.complete(task_id, now=now)[0]
        return self._require(task_id)

    def set_link(self, task_id: int, reminder_id: int | None) -> Task:
        """Point the task at its reminder (bookkeeping only: not a user change, not in the history)."""
        with self._tx():
            cur = self._require(task_id, include_deleted=True)
            self.conn.execute("UPDATE tasks SET linked_reminder_id=? WHERE id=?", (reminder_id, cur.id))
            return self._fetch(cur.id)

    def complete(self, task_id: int, *, now: datetime | None = None) -> tuple[Task, Task | None]:
        """Mark done. A repeating task spawns its next occurrence (returned second)."""
        n = _now(now)
        with self._tx():
            cur = self._require(task_id)
            if cur.status == "done":
                return cur, None
            self.conn.execute(
                "UPDATE tasks SET status='done', done_at=?, updated_at=?, snooze_until=NULL WHERE id=?",
                (_iso(n), _iso(n), cur.id),
            )
            self._log(cur.id, "completed", cur.title, n)
            nxt = None
            if cur.recurrence and _parse_utc(cur.due_utc):
                due = next_due(_parse_utc(cur.due_utc), cur.due_tz, cur.recurrence, n, cur.due_anchor)
                cur_row = self.conn.execute(
                    "INSERT INTO tasks(title, notes, status, priority, due_utc, due_tz, due_all_day, recurrence, tags, "
                    "source, created_at, updated_at, due_anchor) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (cur.title, cur.notes, "todo", cur.priority, _iso(due), cur.due_tz, int(cur.due_all_day),
                     cur.recurrence, json.dumps(cur.tags), cur.source, _iso(n), _iso(n), cur.due_anchor),
                )
                nid = int(cur_row.lastrowid)
                self._log(nid, "created", f"{cur.title} (repeat of #{cur.id})", n)
                self._log(cur.id, "spawned", f"next #{nid} due {_iso(due)}", n)
                nxt = self._fetch(nid)
            return self._fetch(cur.id), nxt

    def reopen(self, task_id: int, *, now: datetime | None = None) -> Task:
        n = _now(now)
        with self._tx():
            cur = self._require(task_id)
            if cur.status in ACTIVE:
                return cur
            self.conn.execute(
                "UPDATE tasks SET status='todo', done_at=NULL, updated_at=? WHERE id=?", (_iso(n), cur.id)
            )
            self._log(cur.id, "reopened", cur.title, n)
            return self._fetch(cur.id)

    def snooze(self, task_id: int, *, until: datetime | None = None, minutes: float | None = None,
               now: datetime | None = None) -> Task:
        n = _now(now)
        if until is None and minutes is None:
            raise TaskError("snooze until when? give a time or a number of minutes")
        if until is None:
            if isinstance(minutes, bool) or not isinstance(minutes, (int, float)) or minutes <= 0 or minutes > 60 * 24 * 365:
                raise TaskError("snooze minutes must be a positive number")
            when = n + timedelta(minutes=float(minutes))
        else:
            when = _utc(until if until.tzinfo else until.replace(tzinfo=local_zone()))
            if when <= n:
                raise TaskError("the snooze time is in the past")
        with self._tx():
            cur = self._require(task_id)
            self.conn.execute(
                "UPDATE tasks SET snooze_until=?, updated_at=? WHERE id=?", (_iso(when), _iso(n), cur.id)
            )
            self._log(cur.id, "snoozed", f"until {_iso(when)}", n)
            return self._fetch(cur.id)

    def unsnooze(self, task_id: int, *, now: datetime | None = None) -> Task:
        n = _now(now)
        with self._tx():
            cur = self._require(task_id)
            self.conn.execute("UPDATE tasks SET snooze_until=NULL, updated_at=? WHERE id=?", (_iso(n), cur.id))
            self._log(cur.id, "unsnoozed", "", n)
            return self._fetch(cur.id)

    # -- delete / undo ----------------------------------------------------

    def delete(self, task_id: int, *, now: datetime | None = None) -> Task:
        n = _now(now)
        with self._tx():
            cur = self._require(task_id)
            self.conn.execute(
                "UPDATE tasks SET deleted_at=?, updated_at=? WHERE id=?", (_iso(n), _iso(n), cur.id)
            )
            self._log(cur.id, "deleted", cur.title, n)
            return self._fetch(cur.id)

    def deleted(self, now: datetime | None = None) -> list[Task]:
        """Deleted tasks still inside the undo window, most recently deleted first."""
        edge = _iso(_now(now) - timedelta(days=UNDO_WINDOW_DAYS))
        items = self._query("deleted_at IS NOT NULL AND deleted_at >= ?", (edge,))
        return sorted(items, key=lambda t: (t.deleted_at or "", t.id), reverse=True)

    def restore(self, task_id: int, *, now: datetime | None = None) -> Task:
        n = _now(now)
        with self._tx():
            cur = self._require(task_id, include_deleted=True)
            if not cur.deleted_at:
                return cur
            if (_parse_utc(cur.deleted_at) or n) < n - timedelta(days=UNDO_WINDOW_DAYS):
                raise TaskError(f"task #{cur.id} was deleted more than {UNDO_WINDOW_DAYS} days ago and cannot be undone")
            self.conn.execute("UPDATE tasks SET deleted_at=NULL, updated_at=? WHERE id=?", (_iso(n), cur.id))
            self._log(cur.id, "restored", cur.title, n)
            return self._fetch(cur.id)

    def undo_delete(self, *, now: datetime | None = None) -> Task:
        recent = self.deleted(now)
        if not recent:
            raise TaskError("nothing to undo")
        return self.restore(recent[0].id, now=now)

    def purge_deleted(self, *, now: datetime | None = None) -> int:
        """Remove rows deleted longer ago than the undo window. Never automatic; history stays."""
        n = _now(now)
        edge = _iso(n - timedelta(days=UNDO_WINDOW_DAYS))
        with self._tx():
            rows = self.conn.execute(
                "SELECT id FROM tasks WHERE deleted_at IS NOT NULL AND deleted_at < ?", (edge,)
            ).fetchall()
            for (tid,) in rows:
                self._log(tid, "purged", "removed after the undo window", n)
                self.conn.execute("DELETE FROM tasks WHERE id=?", (tid,))
            return len(rows)

    # -- export / import --------------------------------------------------

    def export_json(self) -> str:
        with self._lock:
            tasks = [_row_to_task(r).to_dict() for r in self.conn.execute(f"SELECT {_COLUMNS} FROM tasks ORDER BY id")]
        return json.dumps(
            {"version": SCHEMA_VERSION, "exported_at": _iso(_now(None)), "tasks": tasks, "events": self.events()},
            indent=2, ensure_ascii=False,
        )

    def export_csv(self) -> str:
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=_CSV_FIELDS, lineterminator="\n")
        writer.writeheader()
        with self._lock:
            rows = [_row_to_task(r) for r in self.conn.execute(f"SELECT {_COLUMNS} FROM tasks ORDER BY id")]
        for t in rows:
            d = t.to_dict()
            d["due"] = t.due.isoformat(timespec="seconds") if t.due else ""
            d["tags"] = ";".join(t.tags)
            for key in ("title", "notes", "tags"):
                d[key] = _csv_safe(str(d[key]))
            writer.writerow({k: ("" if d.get(k) is None else d.get(k)) for k in _CSV_FIELDS})
        return buf.getvalue()

    def export_to(self, path: str | Path) -> Path:
        out = Path(path).expanduser()
        suffix = out.suffix.lower()
        if suffix not in (".json", ".csv"):
            raise TaskError("export to a .json or .csv file")
        data = self.export_json() if suffix == ".json" else self.export_csv()
        out.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(data)
        os.chmod(out, 0o600)
        return out

    def import_reminders(self, reminders, *, now: datetime | None = None) -> int:
        """Copy pending reminders in as tasks (once each). The reminders are left exactly as they are."""
        with self._lock:
            known = {r[0] for r in self.conn.execute("SELECT linked_reminder_id FROM tasks WHERE linked_reminder_id IS NOT NULL")}
        added = 0
        for r in reminders.list_pending():
            if r.id in known or r.kind == "timer":
                continue
            try:
                due = datetime.fromisoformat(r.fire_at)
            except ValueError:
                continue
            rule = None
            if r.recurrence == "interval" and r.interval_s:
                rule = {86400: "daily", 604800: "weekly"}.get(int(r.interval_s))
            try:
                self.add(r.text, due=due, recurrence=rule, source="import", linked_reminder_id=r.id, now=now)
            except TaskError:
                continue
            added += 1
        return added


# --------------------------------------------------------------------- service


def _reminders_path(app_cfg: dict | None) -> Path:
    tools = (app_cfg or {}).get("tools") or {}
    return Path(str(tools.get("reminders_db") or "~/.jarvis/reminders.db")).expanduser()


class TaskService:
    """Store + reminder upkeep. Tools, the UI, the CLI and the phrase handler all go through this."""

    def __init__(self, store: TaskStore, reminders=None, *, reminders_path: str | Path | None = None):
        self.store = store
        self._reminders = reminders
        self._reminders_path = Path(reminders_path).expanduser() if reminders_path else None
        self._reminders_lock = threading.Lock()

    @classmethod
    def open(cls, app_cfg: dict | None = None, db_path: str | Path | None = None) -> "TaskService":
        tools = (app_cfg or {}).get("tools") or {}
        path = db_path or (os.environ.get("JARVIS_TASKS_DB") and default_db_path()) or tools.get("tasks_db")
        return cls(TaskStore(path), reminders_path=_reminders_path(app_cfg))

    def close(self) -> None:
        self.store.close()
        if self._reminders is not None and self._reminders_path is not None:
            self._reminders.close()

    def reminders(self):
        with self._reminders_lock:
            if self._reminders is None and self._reminders_path is not None:
                from .reminders import ReminderStore

                self._reminders = ReminderStore(self._reminders_path)
            return self._reminders

    # reminder upkeep -----------------------------------------------------

    def _cancel_reminder(self, task_id: int) -> None:
        rem = self._reminders if self._reminders is not None else (self.reminders() if self._reminders_path and self._reminders_path.exists() else None)
        if rem is not None:
            rem.cancel_for_task(task_id)

    def _sync_reminder(self, task: Task, *, want: bool, now: datetime | None) -> Task:
        """Make exactly one pending reminder match the task (or none)."""
        self._cancel_reminder(task.id)
        n = _now(now)
        fire = None
        if task.status in ACTIVE and not task.deleted_at and not task.due_all_day:
            fire = task.snoozed_until if task.snoozed_until and task.snoozed_until > n else (
                _parse_utc(task.due_utc))
        if want and fire is not None and fire > n and self.reminders() is not None:
            rid = self.reminders().add(f"Task due: {task.title}", fire, task_id=task.id)
            return self.store.set_link(task.id, rid)
        if task.linked_reminder_id is not None:
            return self.store.set_link(task.id, None)
        return task

    # the same verbs as the store, with reminders kept in step ---------------

    def add(self, title: str, *, remind: bool = True, now: datetime | None = None, **kw) -> Task:
        task = self.store.add(title, now=now, **kw)
        if remind and task.due_utc and not task.due_all_day:
            task = self._sync_reminder(task, want=True, now=now)
        return task

    def complete(self, task_id: int, *, now: datetime | None = None) -> tuple[Task, Task | None]:
        before = self.store._require(task_id)
        done, nxt = self.store.complete(task_id, now=now)
        self._cancel_reminder(done.id)
        if nxt is not None and (before.linked_reminder_id is not None):
            nxt = self._sync_reminder(nxt, want=True, now=now)
        return done, nxt

    def update(self, task_id: int, *, now: datetime | None = None, **fields) -> Task:
        before = self.store._require(task_id)
        status = fields.get("status")
        if "status" in fields:
            _check_choice(status, STATUSES, "status")
        finish = status == "done" and before.status != "done"
        if status == "done":
            fields.pop("status")  # completing goes through complete() (repeat + reminder); any OTHER status is applied below
        task = self.store.update(task_id, now=now, **fields) if fields else before
        if finish:
            return self.complete(task_id, now=now)[0]
        if {"due", "title", "status"} & set(fields):
            reopened = "status" in fields and before.status not in ACTIVE and task.status in ACTIVE
            task = self._sync_reminder(
                task, want=before.linked_reminder_id is not None or ("due" in fields or reopened) and bool(task.due_utc), now=now)
        return task

    def snooze(self, task_id: int, *, now: datetime | None = None, **kw) -> Task:
        before = self.store._require(task_id)
        task = self.store.snooze(task_id, now=now, **kw)
        if before.linked_reminder_id is not None:
            task = self._sync_reminder(task, want=True, now=now)
        return task

    def delete(self, task_id: int, *, now: datetime | None = None) -> Task:
        task = self.store.delete(task_id, now=now)
        self._cancel_reminder(task.id)
        return task

    def restore(self, task_id: int, *, now: datetime | None = None) -> Task:
        task = self.store.restore(task_id, now=now)
        if task.linked_reminder_id is not None or False:
            task = self._sync_reminder(task, want=True, now=now)
        return task

    def undo_delete(self, *, now: datetime | None = None) -> Task:
        recent = self.store.deleted(now)
        if not recent:
            raise TaskError("nothing to undo")
        return self.restore(recent[0].id, now=now)
