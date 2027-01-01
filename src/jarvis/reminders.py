"""Reminders (ADR phase 2, criterion 6): SQLite-backed, poll-thread fired.

Schema pattern ported from OpenJarvis (Apache-2.0): once / interval
recurrence types, SQLite-persisted, background poll thread. One-shot
reminders fire via ReminderPoller (a daemon thread); interval reminders
reschedule their next fire time each time they fire. Cron is out of
scope for phase 2 (noted in the ADR as "if straightforward"; interval
covers the voice-path need without a cron parser dependency).

Tasks persist across restarts: everything lives in the SQLite file at
`tools.reminders_db` (default ~/.jarvis/reminders.db).
"""

import math
import sqlite3
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path


class ReminderError(RuntimeError):
    pass


def to_local_naive(value: datetime) -> datetime:
    """Normalize to naive local time so aware and naive values compare safely."""
    if value.tzinfo is not None:
        return value.astimezone().replace(tzinfo=None)
    return value


@dataclass
class Reminder:
    id: int
    text: str
    fire_at: str  # ISO 8601
    recurrence: str  # "once" | "interval"
    interval_s: float | None
    status: str  # "pending" | "fired" | "cancelled"
    task_id: int | None = None  # the to-do task this reminder belongs to (tasks.py), if any
    kind: str = "reminder"  # "reminder" | "timer" (timers.py; `text` is then the timer's name)


class ReminderStore:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path).expanduser()
        from .config import ensure_private_file

        ensure_private_file(self.db_path)  # 0600 (N-5)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS reminders (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL,
                fire_at TEXT NOT NULL,
                recurrence TEXT NOT NULL DEFAULT 'once',
                interval_s REAL,
                status TEXT NOT NULL DEFAULT 'pending',
                created_at TEXT NOT NULL
            )
            """
        )
        # Older files have no task_id column: add it in place, keep every row.
        columns = {r[1] for r in self.conn.execute("PRAGMA table_info(reminders)")}
        if "task_id" not in columns:
            self.conn.execute("ALTER TABLE reminders ADD COLUMN task_id INTEGER")
        if "kind" not in columns:
            self.conn.execute("ALTER TABLE reminders ADD COLUMN kind TEXT NOT NULL DEFAULT 'reminder'")
        self.conn.commit()
        self._lock = threading.Lock()

    def add(
        self,
        text: str,
        fire_at: datetime,
        recurrence: str = "once",
        interval_s: float | None = None,
        task_id: int | None = None,
        kind: str = "reminder",
    ) -> int:
        if recurrence not in ("once", "interval"):
            raise ReminderError(f"unknown recurrence: {recurrence!r}")
        if recurrence == "interval":
            if not interval_s:
                raise ReminderError("interval recurrence needs interval_s")
            if not isinstance(interval_s, (int, float)) or not math.isfinite(interval_s) or interval_s <= 0:
                raise ReminderError("interval_s must be a positive number")
        fire_at = to_local_naive(fire_at)
        with self._lock:
            cur = self.conn.execute(
                "INSERT INTO reminders(text, fire_at, recurrence, interval_s, status, created_at, task_id, kind) "
                "VALUES (?, ?, ?, ?, 'pending', ?, ?, ?)",
                (
                    text,
                    fire_at.isoformat(),
                    recurrence,
                    interval_s,
                    datetime.now().isoformat(timespec="seconds"),
                    task_id,
                    kind,
                ),
            )
            self.conn.commit()
            return int(cur.lastrowid)

    def list_pending(self) -> list[Reminder]:
        rows = self.conn.execute(
            "SELECT id, text, fire_at, recurrence, interval_s, status, task_id, kind FROM reminders "
            "WHERE status = 'pending' ORDER BY fire_at"
        ).fetchall()
        return [Reminder(*r) for r in rows]

    def list_all(self) -> list[Reminder]:
        rows = self.conn.execute(
            "SELECT id, text, fire_at, recurrence, interval_s, status, task_id, kind FROM reminders "
            "ORDER BY fire_at"
        ).fetchall()
        return [Reminder(*r) for r in rows]

    def due(self, now: datetime | None = None) -> list[Reminder]:
        now = to_local_naive(now or datetime.now())
        due: list[Reminder] = []
        for r in self.list_pending():
            try:
                when = to_local_naive(datetime.fromisoformat(r.fire_at))
            except ValueError:
                # One corrupt row must not stop every other reminder.
                print(f"[reminders] skipping #{r.id}: bad fire_at {r.fire_at!r}", file=sys.stderr)
                continue
            if when <= now:
                due.append(r)
        return due

    def mark_fired(self, rid: int) -> None:
        with self._lock:
            self.conn.execute(
                "UPDATE reminders SET status = 'fired' WHERE id = ?", (rid,)
            )
            self.conn.commit()

    def reschedule(self, rid: int, next_fire: datetime) -> None:
        """Interval recurrence: keep pending, move fire_at forward."""
        with self._lock:
            self.conn.execute(
                "UPDATE reminders SET fire_at = ? WHERE id = ?",
                (next_fire.isoformat(), rid),
            )
            self.conn.commit()

    def cancel(self, rid: int) -> None:
        with self._lock:
            self.conn.execute(
                "UPDATE reminders SET status = 'cancelled' WHERE id = ?", (rid,)
            )
            self.conn.commit()

    def cancel_for_task(self, task_id: int) -> int:
        """Cancel the PENDING reminders that belong to one task; fired ones stay as history."""
        with self._lock:
            cur = self.conn.execute(
                "UPDATE reminders SET status = 'cancelled' WHERE task_id = ? AND status = 'pending'",
                (task_id,),
            )
            self.conn.commit()
            return cur.rowcount

    def close(self) -> None:
        self.conn.close()


def notification_text(text: str, reminder: Reminder, name: str = "Jarvis") -> tuple[str, str]:
    """(title, body) shown when a reminder or a timer fires."""
    if reminder.kind == "timer":
        return f"{name} timer", f"{text} timer is done"
    return f"{name} reminder", text


def notify(title: str, body: str, *, runner=None, platform: str | None = None, sound: bool = True) -> None:
    """A macOS notification, with a sound unless ``sound`` is False. The words travel as arguments, never inside the script."""
    if (platform or sys.platform) != "darwin":
        print(f"[{title}] {body}", file=sys.stderr)
        return
    argv = [
        "osascript",
        "-e", "on run argv",
        "-e", 'display notification (item 1 of argv) with title (item 2 of argv)' + (' sound name "Glass"' if sound else ""),
        "-e", "end run",
        "--", body, title,
    ]
    run = runner or (lambda a: subprocess.run(a, capture_output=True, timeout=10, check=True))
    run(argv)


def notify_fired(text: str, reminder: Reminder, *, name: str = "Jarvis", runner=None,
                 platform: str | None = None) -> None:
    """The default `on_fire` of a started poller."""
    notify(*notification_text(text, reminder, name), runner=runner, platform=platform)


class ReminderPoller:
    """Background daemon thread: fires due reminders, reschedules intervals.

    `on_fire(text, reminder)` is called for each fired reminder or timer. A started
    poller with none shows a macOS notification; `poll_once` alone only records it.
    """

    def __init__(
        self,
        store: ReminderStore,
        poll_interval_s: float = 1.0,
        on_fire=None,
    ):
        self.store = store
        self.poll_interval_s = float(poll_interval_s)
        self.on_fire = on_fire
        self.fired: list[Reminder] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def poll_once(self, now: datetime | None = None) -> list[Reminder]:
        """One poll cycle; returns the reminders fired. Also used by tests."""
        fired = []
        for r in self.store.due(now):
            try:
                if r.recurrence == "interval" and r.interval_s and r.interval_s > 0:
                    self.store.reschedule(r.id, datetime.now() + timedelta(seconds=r.interval_s))
                else:
                    self.store.mark_fired(r.id)
                fired.append(r)
                if self.on_fire:
                    self.on_fire(r.text, r)
            except Exception as exc:  # noqa: BLE001 - one bad reminder must not block the rest
                print(f"[reminders] #{r.id} failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        self.fired.extend(fired)
        return fired

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        if self.on_fire is None:
            self.on_fire = notify_fired
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.poll_once()
            except Exception as exc:  # noqa: BLE001 - a poll failure must not kill the thread
                print(f"[reminders] poll failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            self._stop.wait(self.poll_interval_s)

    def stop(self, timeout_s: float = 5.0) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=timeout_s)
            self._thread = None