"""Read-only job dashboard model for the scheduler (row 2490).

One snapshot of the scheduler database, shaped for the HUD: a card per job
(what it does, when it runs next, how its history went), a summary line, the
upcoming runs in order and the last runs across every job.

Read-only by construction: the database is opened through a ``mode=ro`` URI and
``PRAGMA query_only``, so nothing here can mark a job running, move a schedule
or write history. Nothing here raises on a missing file, a missing table or one
damaged row: a missing database is an empty snapshot with a ``reason``, a
damaged row is skipped and counted in ``corrupt_rows``. Every list is capped at
``CAP`` (200).

The model reads the tables exactly as ``jarvis.scheduler.ScheduleStore`` writes
them (``jobs`` and ``runs``); it never creates or migrates them, and it needs no
scheduler config - a snapshot of a database that does not exist is a valid,
empty one.

A job card's ``success``/``failure``/``skipped`` counters come from the run
history, because that is the only place a skip note (quiet hours, daemon down)
is kept: ``ok`` counts as success, ``failed``/``error`` as failure, and
``skipped``/``missed`` as skipped (a slot that deliberately did not run). A
skipped note never updates the job row itself, so a card reads
``last_status``/``last_run_at`` from the job row and falls back to the newest
history row for a hand-seeded database.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

from .scheduler import DEFAULT_DB

#: Every list in a snapshot stops here: a dashboard renders a screen, not a table dump.
CAP = 200
#: Newest history rows scanned for the counters (a scheduler DB holds far fewer in practice).
MAX_SCAN = 50_000
#: The card's one-line "what": the job prompt, collapsed and shortened (the full prompt stays in the DB).
WHAT_CHARS = 120
#: The recent list's one-line detail (the run's error, else its output).
DETAIL_CHARS = 160
#: ``failing()`` shows a readable line, not a traceback.
ERROR_CHARS = 300

SUCCESS_STATUSES = frozenset({"ok", "success"})
FAILED_STATUSES = frozenset({"failed", "error"})
#: A history row that is a note, never a run (the scheduler's own accounting does the same).
NOT_RUN_STATUSES = frozenset({"skipped", "missed"})

_OLDEST = datetime.min.replace(tzinfo=timezone.utc)

__all__ = [
    "CAP",
    "JobCard",
    "JobDashboard",
    "failing",
    "open_readonly",
    "snapshot",
]


# ---------------------------------------------------------------------------
# the card
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class JobCard:
    """One job as the dashboard shows it: what it is, when it runs, how it went."""

    name: str
    what: str
    schedule: str
    enabled: bool
    next_run_at: str
    last_run_at: str
    last_status: str
    last_error: str
    success: int
    failure: int
    skipped: int
    runs: int
    last_duration_ms: int
    job_id: str = ""
    tz: str = ""  # the zone the schedule is read in ("" = UTC, "local" = this Mac)

    def to_dict(self) -> dict:
        return {
            "id": self.job_id,
            "name": self.name,
            "what": self.what,
            "schedule": self.schedule,
            "enabled": self.enabled,
            "next_run_at": self.next_run_at,
            "last_run_at": self.last_run_at,
            "last_status": self.last_status,
            "last_error": self.last_error,
            "success": self.success,
            "failure": self.failure,
            "skipped": self.skipped,
            "runs": self.runs,
            "last_duration_ms": self.last_duration_ms,
        }


@dataclass
class _Tally:
    """Per-job history counters, filled newest row first."""

    success: int = 0
    failure: int = 0
    skipped: int = 0
    runs: int = 0
    last_status: str = ""
    last_error: str = ""
    last_run_at: str = ""
    last_duration_ms: int = 0
    duration_seen: bool = False


# ---------------------------------------------------------------------------
# database access (read-only, never raises on a bad file)
# ---------------------------------------------------------------------------


def open_readonly(db_path: str | Path) -> sqlite3.Connection:
    """Open the scheduler database read-only (``mode=ro`` + ``query_only``); the caller closes it.

    A write through this connection raises ``sqlite3.OperationalError`` even when
    the file itself is writable, so a dashboard bug cannot change a schedule.
    """
    path = Path(db_path).expanduser()
    conn = sqlite3.connect(f"file:{quote(str(path))}?mode=ro", uri=True, timeout=2.0)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON")
    except sqlite3.Error:
        conn.close()
        raise
    return conn


def _field(row: sqlite3.Row, name: str, default: Any = "") -> Any:
    """One column, or ``default`` when an old database does not have it."""
    try:
        return row[name]
    except (IndexError, KeyError):
        return default


def _moment(value: Any) -> datetime | None:
    """A stored timestamp as an aware UTC datetime, or None when it is missing or unreadable."""
    text = str(value or "").strip()
    if not text:
        return None
    try:
        moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _stamp(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat(timespec="seconds")


def _brief(value: Any, limit: int) -> str:
    """One line, whitespace collapsed, at most ``limit`` characters."""
    text = " ".join(str(value or "").split())
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)].rstrip() + "..."


def _whole(value: Any, label: str) -> int:
    """A strict whole number: a stored string like ``'sometimes'`` marks the row as corrupt."""
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} is not a whole number: {value!r}") from exc


def _bucket(status: str) -> str:
    lowered = status.strip().lower()
    if lowered in SUCCESS_STATUSES:
        return "success"
    if lowered in FAILED_STATUSES:
        return "failure"
    if lowered in NOT_RUN_STATUSES:
        return "skipped"
    return ""


def _is_failing(status: str) -> bool:
    return status.strip().lower() in FAILED_STATUSES


# ---------------------------------------------------------------------------
# snapshot
# ---------------------------------------------------------------------------


def _scan_runs(
    rows: list[sqlite3.Row],
) -> tuple[dict[str, _Tally], list[tuple[datetime, int, str, str, str, int]], int]:
    """Count history per job and collect the renderable rows (newest row id first).

    A row that cannot be read (no usable timestamp, a non-numeric duration) is
    skipped and counted; it never takes the snapshot down with it.
    """
    tallies: dict[str, _Tally] = {}
    recent: list[tuple[datetime, int, str, str, str, int]] = []
    corrupt = 0
    for row in rows:
        try:
            run_id = _whole(_field(row, "id", 0), "run id")
            duration = _whole(_field(row, "duration_ms", 0) or 0, "duration_ms")
        except ValueError:
            corrupt += 1
            continue
        finished = _moment(_field(row, "finished_at")) or _moment(_field(row, "started_at"))
        if finished is None:
            corrupt += 1
            continue
        job_id = str(_field(row, "job_id", "") or "")
        status = str(_field(row, "status", "") or "").strip()
        error = str(_field(row, "error", "") or "")
        output = str(_field(row, "output", "") or "")
        tally = tallies.setdefault(job_id, _Tally())
        tally.runs += 1
        bucket = _bucket(status)
        if bucket == "success":
            tally.success += 1
        elif bucket == "failure":
            tally.failure += 1
        elif bucket == "skipped":
            tally.skipped += 1
        if tally.runs == 1:  # newest row for this job (the scan is newest first)
            tally.last_status = status
            tally.last_error = error
            tally.last_run_at = _stamp(finished)
        if not tally.duration_seen and status.lower() not in NOT_RUN_STATUSES:
            tally.last_duration_ms = max(0, duration)
            tally.duration_seen = True
        recent.append((finished, run_id, job_id, status, _brief(error or output, DETAIL_CHARS), max(0, duration)))
    return tallies, recent, corrupt


def _card(row: sqlite3.Row, tallies: dict[str, _Tally]) -> JobCard:
    """One job row as a card; raises ValueError/TypeError for a corrupt row (the caller counts it)."""
    job_id = str(_field(row, "id", "") or "")
    name = str(_field(row, "name", "") or "").strip() or job_id or "(unnamed job)"
    enabled = bool(_whole(_field(row, "enabled", 1), "enabled"))
    run_count = max(0, _whole(_field(row, "run_count", 0) or 0, "run_count"))
    tally = tallies.get(job_id) or _Tally()
    return JobCard(
        name=name,
        what=_brief(_field(row, "prompt", ""), WHAT_CHARS),
        schedule=str(_field(row, "schedule", "") or ""),
        enabled=enabled,
        next_run_at=str(_field(row, "next_run_at", "") or ""),
        last_run_at=str(_field(row, "last_run_at", "") or "").strip() or tally.last_run_at,
        last_status=str(_field(row, "last_status", "") or "").strip() or tally.last_status,
        last_error=str(_field(row, "last_error", "") or "") or tally.last_error,
        success=tally.success,
        failure=tally.failure,
        skipped=tally.skipped,
        # History rows are the truth; the job's own counter survives a pruned or restored history.
        runs=max(tally.runs, run_count),
        last_duration_ms=tally.last_duration_ms,
        job_id=job_id,
        tz=str(_field(row, "tz", "") or ""),
    )


class JobDashboard:
    """A read-only view over one scheduler database (``~/.jarvis/scheduler.db`` by default)."""

    def __init__(self, db_path: str | Path = DEFAULT_DB, *, cap: int = CAP, scan: int = MAX_SCAN):
        self.db_path = Path(db_path).expanduser()
        self.cap = max(1, min(int(cap), CAP))  # a caller may ask for fewer, never for more
        self.scan = max(1, int(scan))

    # -- public -----------------------------------------------------------

    def snapshot(self) -> dict:
        """Jobs, summary, upcoming and recent, all read-only; never raises.

        ``reason`` is empty for a healthy snapshot and says what was wrong (file
        missing, unreadable history, no jobs table) otherwise. ``corrupt_rows``
        counts rows that could not be read and were skipped.
        """
        data = self._empty()
        if not self.db_path.is_file():
            data["reason"] = f"scheduler database not found: {self.db_path}"
            return data
        try:
            conn = open_readonly(self.db_path)
        except sqlite3.Error as exc:
            data["reason"] = f"cannot open the scheduler database read-only: {type(exc).__name__}: {exc}"
            return data
        try:
            try:
                job_rows = conn.execute("SELECT * FROM jobs").fetchall()
            except sqlite3.Error as exc:
                data["reason"] = f"no readable jobs table: {exc}"
                return data
            names = {str(_field(row, "id", "") or ""): str(_field(row, "name", "") or "") for row in job_rows}
            reason = ""
            try:
                run_rows = conn.execute("SELECT * FROM runs ORDER BY id DESC LIMIT ?", (self.scan,)).fetchall()
            except sqlite3.Error as exc:
                run_rows = []
                reason = f"history is unavailable ({exc}); run counts are zero"
        finally:
            conn.close()

        tallies, recent, corrupt_runs = _scan_runs(run_rows)
        cards, corrupt_jobs = self._cards(job_rows, tallies)
        cards.sort(key=lambda card: (card.name, card.job_id))  # the scheduler lists by name; stale rows cannot break it
        cards = cards[: self.cap]
        return {
            "db_path": str(self.db_path),
            "jobs": cards,
            "summary": self._summary(cards),
            "upcoming": self._upcoming(cards),
            "recent": self._recent(recent, names),
            "reason": reason,
            "corrupt_rows": corrupt_runs + corrupt_jobs,
        }

    def failing(self) -> list[JobCard]:
        """The jobs whose last status is ``error``/``failed``, newest first, each with its error text.

        The list is capped at ``cap`` and the error text at ``ERROR_CHARS``: this is
        a dashboard row, not a log. ``snapshot()`` keeps the full text.
        """
        cards = [card for card in self.snapshot()["jobs"] if _is_failing(card.last_status)]
        cards.sort(key=lambda card: _moment(card.last_run_at) or _OLDEST, reverse=True)
        return [replace(card, last_error=_brief(card.last_error, ERROR_CHARS)) for card in cards[: self.cap]]

    # -- pieces -----------------------------------------------------------

    def _empty(self) -> dict:
        return {
            "db_path": str(self.db_path),
            "jobs": [],
            "summary": {"jobs": 0, "enabled": 0, "success": 0, "failure": 0, "skipped": 0, "failing": 0},
            "upcoming": [],
            "recent": [],
            "reason": "",
            "corrupt_rows": 0,
        }

    def _cards(self, rows: list[sqlite3.Row], tallies: dict[str, _Tally]) -> tuple[list[JobCard], int]:
        cards: list[JobCard] = []
        corrupt = 0
        for row in rows:
            try:
                cards.append(_card(row, tallies))
            except (TypeError, ValueError):
                corrupt += 1
        return cards, corrupt

    @staticmethod
    def _summary(cards: list[JobCard]) -> dict:
        # The summary describes the cards in the list, so its numbers always agree with them.
        return {
            "jobs": len(cards),
            "enabled": sum(1 for card in cards if card.enabled),
            "success": sum(card.success for card in cards),
            "failure": sum(card.failure for card in cards),
            "skipped": sum(card.skipped for card in cards),
            "failing": sum(1 for card in cards if _is_failing(card.last_status)),
        }

    def _upcoming(self, cards: list[JobCard]) -> list[tuple[str, str]]:
        """The next runs in time order; a paused job has no run it will actually take."""
        upcoming: list[tuple[datetime, str]] = []
        for card in cards:
            if not card.enabled:
                continue
            when = _moment(card.next_run_at)
            if when is not None:
                upcoming.append((when, card.name))
        upcoming.sort(key=lambda item: item[0])
        return [(name, _stamp(when)) for when, name in upcoming[: self.cap]]

    def _recent(self, recent: list[tuple], names: dict[str, str]) -> list[tuple[str, str, str, str, int]]:
        recent.sort(key=lambda item: (item[0], item[1]), reverse=True)  # newest time first, id breaks a tie
        return [
            (_stamp(when), names.get(job_id) or job_id or "(unknown job)", status, detail, duration)
            for when, _run_id, job_id, status, detail, duration in recent[: self.cap]
        ]


# ---------------------------------------------------------------------------
# one-shot helpers (what the HUD calls)
# ---------------------------------------------------------------------------


def snapshot(db_path: str | Path = DEFAULT_DB, *, cap: int = CAP, scan: int = MAX_SCAN) -> dict:
    """A read-only snapshot of ``db_path`` (see ``JobDashboard.snapshot``)."""
    return JobDashboard(db_path, cap=cap, scan=scan).snapshot()


def failing(db_path: str | Path = DEFAULT_DB, *, cap: int = CAP) -> list[JobCard]:
    """The failing jobs of ``db_path``, newest first (see ``JobDashboard.failing``)."""
    return JobDashboard(db_path, cap=cap).failing()
