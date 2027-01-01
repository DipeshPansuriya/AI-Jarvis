"""Tests for the read-only job dashboard model (row 2490).

Every test seeds a temporary SQLite database with ``scheduler.SCHEMA`` - the
exact tables and columns the scheduler writes - so the model is exercised
against the real shape, never against the developer's ``~/.jarvis``.
"""

from __future__ import annotations

import hashlib
import sqlite3

import pytest

from jarvis import scheduler
from jarvis.job_dashboard import CAP, ERROR_CHARS, JobCard, failing, open_readonly, snapshot

JOB_DEFAULTS = {
    "enabled": 1,
    "channels": '["console"]',
    "runner": "llm",
    "model_profile": "",
    "created_at": "2026-01-01T00:00:00+00:00",
    "updated_at": "2026-01-01T00:00:00+00:00",
    "next_run_at": "",
    "last_run_at": "",
    "last_status": "",
    "last_error": "",
    "run_count": 0,
    "tz": "",
}
RUN_DEFAULTS = {"manual": 0, "output": "", "error": "", "duration_ms": 0}

#: 2 jobs, hand-seeded: the "briefing" row keeps the last *run* status (a skipped
#: note never touches the job row, exactly like the scheduler), "backup" failed last.
JOBS = [
    {
        "id": "briefing",
        "name": "Morning briefing",
        "prompt": "Summarise today's calendar and the three most important emails.",
        "schedule": "0 7 * * *",
        "tz": "local",
        "next_run_at": "2026-01-02T02:00:00+00:00",
        "last_run_at": "2026-01-02T02:00:00+00:00",
        "last_status": "ok",
        "run_count": 2,
    },
    {
        "id": "backup",
        "name": "Nightly backup",
        "prompt": "Copy ~/notes to the backup drive.",
        "schedule": "every 6 hours",
        "next_run_at": "2026-01-01T20:00:00+00:00",
        "last_run_at": "2026-01-02T06:00:00+00:00",
        "last_status": "failed",
        "last_error": "RuntimeError: disk full",
        "run_count": 3,
    },
]

#: 6 history rows. Row ids are deliberately NOT in time order: the one newest by
#: time ("briefing" skipped) is inserted before the newest-by-id "backup" failure.
RUNS = [
    {"job_id": "briefing", "started_at": "2026-01-01T02:00:00+00:00",
     "finished_at": "2026-01-01T02:00:01+00:00", "status": "ok", "output": "7 tasks today", "duration_ms": 1200},
    {"job_id": "backup", "started_at": "2026-01-01T18:00:00+00:00",
     "finished_at": "2026-01-01T18:00:01+00:00", "status": "failed", "error": "RuntimeError: disk full",
     "duration_ms": 500},
    {"job_id": "briefing", "started_at": "2026-01-02T02:00:00+00:00",
     "finished_at": "2026-01-02T02:00:01+00:00", "status": "ok", "output": "9 tasks today", "duration_ms": 800},
    {"job_id": "backup", "started_at": "2026-01-02T00:00:00+00:00",
     "finished_at": "2026-01-02T00:00:01+00:00", "status": "ok", "output": "backup written", "duration_ms": 900},
    {"job_id": "briefing", "started_at": "2026-01-03T02:00:00+00:00",
     "finished_at": "2026-01-03T02:00:00+00:00", "status": "skipped",
     "output": "skipped: quiet hours (22:00-07:00)", "duration_ms": 0},
    {"job_id": "backup", "started_at": "2026-01-02T06:00:00+00:00",
     "finished_at": "2026-01-02T06:00:01+00:00", "status": "failed", "error": "RuntimeError: disk full",
     "duration_ms": 300},
]

EMPTY_SUMMARY = {"jobs": 0, "enabled": 0, "success": 0, "failure": 0, "skipped": 0, "failing": 0}


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


def seed(path, jobs, runs) -> None:
    """Create ``path`` with the scheduler's own schema and the given rows."""
    conn = sqlite3.connect(path)
    try:
        conn.executescript(scheduler.SCHEMA)
        for job in jobs:
            row = {**JOB_DEFAULTS, **job}
            columns = ", ".join(row)
            marks = ", ".join("?" for _ in row)
            conn.execute(f"INSERT INTO jobs ({columns}) VALUES ({marks})", tuple(row.values()))
        for run in runs:
            row = {**RUN_DEFAULTS, **run}
            columns = ", ".join(row)
            marks = ", ".join("?" for _ in row)
            conn.execute(f"INSERT INTO runs ({columns}) VALUES ({marks})", tuple(row.values()))
        conn.commit()
    finally:
        conn.close()


@pytest.fixture()
def db_path(tmp_path):
    path = tmp_path / "scheduler.db"
    seed(path, JOBS, RUNS)
    return path


# ---------------------------------------------------------------------------
# cards
# ---------------------------------------------------------------------------


def test_snapshot_cards(db_path):
    data = snapshot(db_path)

    assert data["reason"] == ""
    assert data["corrupt_rows"] == 0
    assert [card.name for card in data["jobs"]] == ["Morning briefing", "Nightly backup"]
    assert all(isinstance(card, JobCard) for card in data["jobs"])

    briefing = data["jobs"][0]
    assert briefing.job_id == "briefing"
    assert briefing.what.startswith("Summarise today's calendar")
    assert briefing.schedule == "0 7 * * *"
    assert briefing.enabled is True
    assert briefing.next_run_at == "2026-01-02T02:00:00+00:00"
    assert briefing.last_status == "ok"
    assert briefing.last_run_at == "2026-01-02T02:00:00+00:00"
    assert briefing.last_error == ""
    assert (briefing.success, briefing.failure, briefing.skipped, briefing.runs) == (2, 0, 1, 3)
    # The skipped note is the newest row but not a run: the duration is the last real one.
    assert briefing.last_duration_ms == 800

    backup = data["jobs"][1]
    assert backup.last_status == "failed"
    assert backup.last_error == "RuntimeError: disk full"
    assert (backup.success, backup.failure, backup.skipped, backup.runs) == (1, 2, 0, 3)
    assert backup.last_duration_ms == 300

    assert set(briefing.to_dict()) == {
        "id", "name", "what", "schedule", "enabled", "next_run_at", "last_run_at", "last_status", "last_error",
        "success", "failure", "skipped", "runs", "last_duration_ms",
    }


def test_summary_counts(db_path):
    assert snapshot(db_path)["summary"] == {
        "jobs": 2,
        "enabled": 2,
        "success": 3,
        "failure": 2,
        "skipped": 1,
        "failing": 1,
    }


def test_upcoming_is_time_ordered_not_name_ordered(db_path):
    # Row order by name would put "Morning briefing" first; the next run says otherwise.
    assert snapshot(db_path)["upcoming"] == [
        ("Nightly backup", "2026-01-01T20:00:00+00:00"),
        ("Morning briefing", "2026-01-02T02:00:00+00:00"),
    ]


def test_recent_is_time_ordered_newest_first(db_path):
    recent = snapshot(db_path)["recent"]

    assert [(name, status) for _time, name, status, _detail, _ms in recent] == [
        ("Morning briefing", "skipped"),
        ("Nightly backup", "failed"),
        ("Morning briefing", "ok"),
        ("Nightly backup", "ok"),
        ("Nightly backup", "failed"),
        ("Morning briefing", "ok"),
    ]
    assert recent[0][0] == "2026-01-03T02:00:00+00:00"
    assert recent[0][3] == "skipped: quiet hours (22:00-07:00)"
    assert recent[1][3] == "RuntimeError: disk full"
    assert recent[1][4] == 300
    assert recent[2][4] == 800


def test_paused_job_is_not_upcoming(tmp_path):
    path = tmp_path / "paused.db"
    seed(path, [{"id": "paused", "name": "Paused job", "prompt": "x", "schedule": "0 7 * * *",
                 "enabled": 0, "next_run_at": "2026-01-02T00:00:00+00:00"}], [])

    data = snapshot(path)

    assert data["jobs"][0].enabled is False
    assert data["upcoming"] == []
    assert data["summary"] == {"jobs": 1, "enabled": 0, "success": 0, "failure": 0, "skipped": 0, "failing": 0}


# ---------------------------------------------------------------------------
# failing
# ---------------------------------------------------------------------------


def test_failing_jobs_carry_their_error(db_path):
    cards = failing(db_path)

    assert [card.name for card in cards] == ["Nightly backup"]
    assert cards[0].last_status == "failed"
    assert "disk full" in cards[0].last_error


def test_failing_is_newest_first_and_capped_text(tmp_path):
    path = tmp_path / "failing.db"
    long_error = "RuntimeError: " + ("disk full; " * 60)
    seed(
        path,
        [
            {"id": "older", "name": "Older failure", "prompt": "x", "schedule": "0 7 * * *",
             "last_status": "error", "last_error": "TimeoutError: no route",
             "last_run_at": "2026-01-01T00:00:00+00:00"},
            {"id": "newer", "name": "Newer failure", "prompt": "x", "schedule": "0 7 * * *",
             "last_status": "failed", "last_error": long_error,
             "last_run_at": "2026-01-03T00:00:00+00:00"},
            {"id": "fine", "name": "Healthy job", "prompt": "x", "schedule": "0 7 * * *",
             "last_status": "ok", "last_run_at": "2026-01-04T00:00:00+00:00"},
        ],
        [],
    )

    cards = failing(path)

    assert [card.name for card in cards] == ["Newer failure", "Older failure"]
    assert len(cards[0].last_error) <= ERROR_CHARS
    assert cards[0].last_error.endswith("...")
    assert cards[1].last_error == "TimeoutError: no route"


def test_failing_falls_back_to_the_newest_history_row(tmp_path):
    # A hand-seeded (or restored) DB may have history without the job row moved on.
    path = tmp_path / "derived.db"
    seed(
        path,
        [{"id": "job", "name": "Job", "prompt": "x", "schedule": "0 7 * * *"}],
        [{"job_id": "job", "started_at": "2026-01-02T00:00:00+00:00",
          "finished_at": "2026-01-02T00:00:01+00:00", "status": "failed", "error": "LLM returned an empty reply"}],
    )

    data = snapshot(path)

    assert data["jobs"][0].last_status == "failed"
    assert data["jobs"][0].last_run_at == "2026-01-02T00:00:01+00:00"
    assert [card.name for card in failing(path)] == ["Job"]


# ---------------------------------------------------------------------------
# a missing or damaged database is still a snapshot
# ---------------------------------------------------------------------------


def test_missing_database_is_an_empty_snapshot(tmp_path):
    path = tmp_path / "not-there" / "scheduler.db"

    data = snapshot(path)

    assert data["jobs"] == []
    assert data["upcoming"] == []
    assert data["recent"] == []
    assert data["summary"] == EMPTY_SUMMARY
    assert data["corrupt_rows"] == 0
    assert "not found" in data["reason"]
    assert not path.exists()  # reading a dashboard never creates the database
    assert failing(path) == []


def test_missing_tables_never_raise(tmp_path):
    path = tmp_path / "empty.db"
    sqlite3.connect(path).close()

    data = snapshot(path)

    assert data["jobs"] == []
    assert data["summary"] == EMPTY_SUMMARY
    assert "jobs" in data["reason"]


def test_missing_history_table_keeps_the_cards(tmp_path):
    path = tmp_path / "jobs-only.db"
    conn = sqlite3.connect(path)
    try:
        conn.execute("CREATE TABLE jobs (id TEXT PRIMARY KEY, name TEXT NOT NULL)")
        conn.execute("INSERT INTO jobs (id, name) VALUES ('legacy', 'Legacy job')")
        conn.commit()
    finally:
        conn.close()

    data = snapshot(path)

    assert [card.name for card in data["jobs"]] == ["Legacy job"]
    assert data["jobs"][0].success == data["jobs"][0].failure == data["jobs"][0].runs == 0
    assert data["recent"] == []
    assert "history" in data["reason"]


def test_malformed_rows_are_skipped_and_counted(tmp_path):
    path = tmp_path / "corrupt.db"
    seed(
        path,
        JOBS + [{"id": "broken", "name": "Broken", "prompt": "x", "schedule": "0 7 * * *",
                 "enabled": "sometimes"}],
        RUNS + [
            # unreadable timestamps
            {"job_id": "briefing", "started_at": "yesterday", "finished_at": "later", "status": "ok"},
            # unreadable duration on an otherwise fine row
            {"job_id": "backup", "started_at": "2026-01-04T00:00:00+00:00",
             "finished_at": "2026-01-04T00:00:01+00:00", "status": "ok", "duration_ms": "soon"},
        ],
    )

    data = snapshot(path)

    assert [card.name for card in data["jobs"]] == ["Morning briefing", "Nightly backup"]
    assert data["corrupt_rows"] == 3  # one bad job row, two bad history rows
    assert data["summary"] == {"jobs": 2, "enabled": 2, "success": 3, "failure": 2, "skipped": 1, "failing": 1}
    assert len(data["recent"]) == 6  # the two corrupted runs are not shown


def test_every_list_is_capped(tmp_path):
    path = tmp_path / "many.db"
    jobs = [
        {"id": f"job-{index:03d}", "name": f"Job {index:03d}", "prompt": "x", "schedule": "0 7 * * *",
         "next_run_at": "2026-01-02T00:00:00+00:00"}
        for index in range(CAP + 25)
    ]
    runs = [
        {"job_id": "job-000", "started_at": f"2026-01-01T00:{index // 60:02d}:{index % 60:02d}+00:00",
         "finished_at": f"2026-01-01T00:{index // 60:02d}:{index % 60:02d}+00:00", "status": "ok"}
        for index in range(CAP + 50)
    ]
    seed(path, jobs, runs)

    data = snapshot(path)

    assert len(data["jobs"]) == CAP
    assert data["summary"]["jobs"] == CAP
    assert len(data["upcoming"]) == CAP
    assert len(data["recent"]) == CAP


# ---------------------------------------------------------------------------
# read-only
# ---------------------------------------------------------------------------


def test_snapshot_never_writes(db_path):
    before = hashlib.sha256(db_path.read_bytes()).hexdigest()

    snapshot(db_path)
    failing(db_path)

    assert hashlib.sha256(db_path.read_bytes()).hexdigest() == before
    assert sorted(entry.name for entry in db_path.parent.iterdir()) == ["scheduler.db"]


def test_the_connection_refuses_writes(db_path):
    conn = open_readonly(db_path)
    try:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("DELETE FROM jobs")
        with pytest.raises(sqlite3.OperationalError):
            conn.execute(
                "INSERT INTO runs (job_id, started_at, finished_at, status) "
                "VALUES ('briefing', 'x', 'x', 'ok')"
            )
    finally:
        conn.close()

    # The database is untouched, so the model still sees the seeded rows.
    assert [card.name for card in snapshot(db_path)["jobs"]] == ["Morning briefing", "Nightly backup"]
