"""Row 2399 (lane K3) item 1: time zones, DST, one-run-at-a-time, clock jumps. Fake clock, temp DB, no sleep."""

import logging
import sqlite3
from datetime import UTC, datetime, timedelta

import pytest

from jarvis.scheduler import (
    FakeClock,
    Job,
    ScheduleError,
    Scheduler,
    ScheduleStore,
    local_zone_name,
    parse_cron,
    parse_schedule,
    resolve_tz,
)

NY = resolve_tz("America/New_York")


def utc(*args) -> datetime:
    return datetime(*args, tzinfo=UTC)


# ---- time zones ------------------------------------------------------------------------------------------


def test_cron_runs_on_the_wall_clock_of_its_zone():
    # 07:30 in New York in winter (EST, UTC-5) is 12:30 UTC.
    assert parse_cron("30 7 * * *").next_run(utc(2026, 3, 1, 0, 0), NY) == utc(2026, 3, 1, 12, 30)
    # Same wall clock in summer (EDT, UTC-4) is 11:30 UTC.
    assert parse_cron("30 7 * * *").next_run(utc(2026, 7, 1, 0, 0), NY) == utc(2026, 7, 1, 11, 30)
    # A zone without DST.
    assert parse_cron("30 7 * * *").next_run(utc(2026, 3, 1, 0, 0), resolve_tz("Asia/Kolkata")) == utc(2026, 3, 1, 2, 0)


def test_no_zone_means_utc_like_before():
    assert parse_cron("0 7 * * *").next_run(utc(2026, 3, 1, 7, 0)) == utc(2026, 3, 2, 7, 0)
    assert resolve_tz("") is not None and resolve_tz("").utcoffset(None) == timedelta(0)


def test_weekday_and_month_day_are_read_in_the_zone():
    # 2026-03-02 02:00 UTC is still Sunday 2026-03-01 21:00 in New York, so "Monday 09:00 New York"
    # is 2026-03-02 14:00 UTC, not 09:00 UTC.
    assert parse_cron("0 9 * * 1").next_run(utc(2026, 3, 2, 2, 0), NY) == utc(2026, 3, 2, 14, 0)


def test_spring_forward_gap_runs_once_at_the_shifted_time():
    # New York 2026-03-08: clocks jump 02:00 -> 03:00, so 02:30 does not exist that day.
    daily = parse_cron("30 2 * * *")
    first = daily.next_run(utc(2026, 3, 7, 8, 0), NY)  # after Mar 7 02:30 EST (07:30Z)
    assert first == utc(2026, 3, 8, 7, 30)  # = 03:30 EDT: it runs, once, shifted by the gap
    assert daily.next_run(first, NY) == utc(2026, 3, 9, 6, 30)  # Mar 9 02:30 EDT: back to normal, no double run


def test_spring_forward_hourly_job_has_no_double_fire():
    hourly = parse_cron("30 * * * *")
    # 01:30 EST = 06:30Z, then the 02:30 slot does not exist (maps to 03:30 EDT = 07:30Z), then 04:30 EDT.
    assert hourly.next_run(utc(2026, 3, 8, 6, 30), NY) == utc(2026, 3, 8, 7, 30)
    assert hourly.next_run(utc(2026, 3, 8, 7, 30), NY) == utc(2026, 3, 8, 8, 30)


def test_fall_back_repeat_hour_daily_job_runs_once():
    # New York 2026-11-01: 01:30 happens twice (EDT then EST). A daily 01:30 job uses the first one only.
    daily = parse_cron("30 1 * * *")
    first = daily.next_run(utc(2026, 11, 1, 4, 0), NY)
    assert first == utc(2026, 11, 1, 5, 30)  # 01:30 EDT
    assert daily.next_run(first, NY) == utc(2026, 11, 2, 6, 30)  # next day 01:30 EST, NOT 06:30Z the same day


def test_fall_back_repeat_hour_hourly_job_runs_in_both():
    hourly = parse_cron("30 * * * *")
    assert hourly.next_run(utc(2026, 11, 1, 5, 30), NY) == utc(2026, 11, 1, 6, 30)  # the repeated 01:30 (EST)
    assert hourly.next_run(utc(2026, 11, 1, 6, 30), NY) == utc(2026, 11, 1, 7, 30)  # 02:30 EST


def test_interval_ignores_the_zone():
    assert parse_schedule("every 2 hours").next_run(utc(2026, 3, 8, 6, 0), NY) == utc(2026, 3, 8, 8, 0)


def test_local_zone_follows_the_mac(monkeypatch):
    monkeypatch.setenv("TZ", "Asia/Kolkata")
    assert local_zone_name() == "Asia/Kolkata"
    clock = FakeClock(utc(2026, 3, 1, 0, 0))
    # store a job with tz='local'
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        store = ScheduleStore(Path(tmp) / "s.db", clock=clock)
        job = store.save(Job(id="d", name="d", prompt="p", schedule="daily 07:30", tz="local"))
        assert job.tz == "local" and job.next_run_at == "2026-03-01T02:00:00+00:00"


def test_bad_zone_is_refused(tmp_path):
    store = ScheduleStore(tmp_path / "s.db", clock=FakeClock(utc(2026, 3, 1)))
    with pytest.raises(ScheduleError):
        store.save(Job(id="d", name="d", prompt="p", schedule="daily 07:30", tz="Mars/Olympus"))
    with pytest.raises(ScheduleError):
        resolve_tz("../../etc/passwd")


def test_job_in_a_zone_survives_reopen_and_stays_utc_in_storage(tmp_path):
    clock = FakeClock(utc(2026, 3, 1, 0, 0))
    store = ScheduleStore(tmp_path / "s.db", clock=clock)
    store.save(Job(id="d", name="d", prompt="p", schedule="daily 07:30", tz="America/New_York"))
    again = ScheduleStore(tmp_path / "s.db", clock=clock).get("d")
    assert again.tz == "America/New_York"
    assert again.next_run_at == "2026-03-01T12:30:00+00:00"  # stored as UTC


def test_old_database_without_new_columns_is_upgraded(tmp_path):
    db = tmp_path / "old.db"
    conn = sqlite3.connect(db)
    conn.executescript(
        """
        CREATE TABLE jobs (id TEXT PRIMARY KEY, name TEXT NOT NULL, prompt TEXT NOT NULL, schedule TEXT NOT NULL,
            enabled INTEGER NOT NULL DEFAULT 1, channels TEXT NOT NULL DEFAULT '["console"]',
            runner TEXT NOT NULL DEFAULT 'llm', model_profile TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL, next_run_at TEXT NOT NULL DEFAULT '', last_run_at TEXT NOT NULL DEFAULT '',
            last_status TEXT NOT NULL DEFAULT '', last_error TEXT NOT NULL DEFAULT '', run_count INTEGER NOT NULL DEFAULT 0);
        INSERT INTO jobs (id, name, prompt, schedule, created_at, updated_at, next_run_at)
            VALUES ('old', 'old', 'p', 'every 5 minutes', '2026-03-01T00:00:00+00:00', '2026-03-01T00:00:00+00:00',
                    '2026-03-01T00:05:00+00:00');
        """
    )
    conn.commit()
    conn.close()
    store = ScheduleStore(db, clock=FakeClock(utc(2026, 3, 1, 0, 6)))
    job = store.get("old")
    assert job is not None and job.tz == "" and job.missed == "" and job.max_attempts == 1
    assert [j.id for j in store.due_jobs(utc(2026, 3, 1, 0, 6))] == ["old"]


# ---- one run at a time ------------------------------------------------------------------------------------


def test_a_job_never_overlaps_itself(tmp_path, caplog):
    clock = FakeClock(utc(2026, 3, 1, 7, 0))
    store = ScheduleStore(tmp_path / "s.db", clock=clock)
    store.save(Job(id="j", name="j", prompt="p", schedule="every 1 minute"))
    seen = []
    holder = {}

    def runner(job):
        seen.append(job.id)
        # while this run is in flight, a second start (UI "run now", another tick) must be refused
        holder["inner"] = holder["sched"].run_job("j", manual=True)
        return "done"

    sched = Scheduler(store, runner, clock)
    holder["sched"] = sched
    with caplog.at_level(logging.INFO, logger="jarvis.scheduler"):
        outcome = sched.run_job("j", manual=True)
    assert outcome.status == "ok"
    assert seen == ["j"]  # the runner ran once, not twice
    assert holder["inner"].status == "skipped" and holder["inner"].skipped_reason == "already running"
    assert any("already running" in rec.getMessage() for rec in caplog.records)
    assert store.get("j").run_count == 1
    # the lock is released afterwards: the next run works
    assert sched.run_job("j", manual=True).status == "ok"


def test_lock_is_released_when_the_runner_raises(tmp_path):
    clock = FakeClock(utc(2026, 3, 1, 7, 0))
    store = ScheduleStore(tmp_path / "s.db", clock=clock)
    store.save(Job(id="j", name="j", prompt="p", schedule="every 1 minute"))

    def boom(job):
        raise RuntimeError("x")

    sched = Scheduler(store, boom, clock)
    assert sched.run_job("j", manual=True).status == "failed"
    assert store.get("j").running_since == ""
    assert Scheduler(store, lambda j: "ok", clock).run_job("j", manual=True).status == "ok"


def test_a_second_process_is_refused_by_the_database_lock(tmp_path):
    clock = FakeClock(utc(2026, 3, 1, 7, 0))
    db = tmp_path / "s.db"
    store_a = ScheduleStore(db, clock=clock)
    store_b = ScheduleStore(db, clock=clock)  # another process would open its own store
    store_a.save(Job(id="j", name="j", prompt="p", schedule="every 1 minute"))
    assert store_a.acquire("j", clock.now()) is True
    assert store_b.acquire("j", clock.now()) is False
    store_a.release("j")
    assert store_b.acquire("j", clock.now()) is True


def test_a_stale_lock_from_a_crashed_run_is_broken_after_an_hour(tmp_path):
    clock = FakeClock(utc(2026, 3, 1, 7, 0))
    store = ScheduleStore(tmp_path / "s.db", clock=clock)
    store.save(Job(id="j", name="j", prompt="p", schedule="every 1 minute"))
    assert store.acquire("j", clock.now()) is True  # then the process dies, never releases
    clock.advance(30 * 60)
    assert store.acquire("j", clock.now()) is False
    clock.advance(31 * 60)
    assert store.acquire("j", clock.now()) is True


# ---- clock jumps -----------------------------------------------------------------------------------------


def test_sleep_wake_runs_each_job_once_not_a_burst(tmp_path):
    clock = FakeClock(utc(2026, 3, 1, 7, 0))
    store = ScheduleStore(tmp_path / "s.db", clock=clock)
    store.save(Job(id="m", name="m", prompt="p", schedule="every 1 minute"))
    store.save(Job(id="c", name="c", prompt="p", schedule="*/5 * * * *"))
    calls = []
    sched = Scheduler(store, lambda job: calls.append(job.id) or "ok", clock)
    clock.advance(3 * 24 * 3600)  # the Mac slept for three days
    sched.tick()
    assert sorted(calls) == ["c", "m"]
    sched.tick()  # same instant again: nothing more
    assert sorted(calls) == ["c", "m"]
    assert store.get("m").next_run > clock.now()


def test_clock_set_back_does_not_strand_the_job(tmp_path):
    clock = FakeClock(utc(2026, 3, 1, 12, 0))
    store = ScheduleStore(tmp_path / "s.db", clock=clock)
    store.save(Job(id="h", name="h", prompt="p", schedule="every 1 hour"))  # next 13:00
    calls = []
    sched = Scheduler(store, lambda job: calls.append(job.id) or "ok", clock)
    clock.set(utc(2026, 3, 1, 7, 0))  # the clock was corrected 5 hours back
    sched.tick()
    assert store.get("h").next_run_at == "2026-03-01T08:00:00+00:00"  # healed: one hour from the new now
    assert calls == []
    clock.advance(3600)
    sched.tick()
    assert calls == ["h"]


def test_a_healthy_job_is_not_touched_by_the_heal(tmp_path):
    clock = FakeClock(utc(2026, 3, 1, 7, 0))
    store = ScheduleStore(tmp_path / "s.db", clock=clock)
    store.save(Job(id="d", name="d", prompt="p", schedule="daily 09:00"))
    Scheduler(store, lambda job: "ok", clock).tick()
    assert store.get("d").next_run_at == "2026-03-01T09:00:00+00:00"
