"""P3-04 (B-11): per-job ``quiet_hours``. Fake clock, temp DB, no sleeps, no real jobs.

A scheduled run that comes due inside the job's window is skipped, one
``skipped`` history row says "skipped: quiet hours", the runner never runs, and
the next scheduled slot is kept. Windows are read on the job's wall clock, may
wrap midnight, and survive both DST transitions. A manual run is never blocked.
"""

import logging
import sqlite3
from datetime import UTC, datetime

import pytest

from jarvis.scheduler import (
    FakeClock,
    Job,
    ScheduleError,
    Scheduler,
    ScheduleStore,
    ensure_declared,
    parse_quiet_hours,
    resolve_tz,
)

NY = resolve_tz("America/New_York")


def utc(*args) -> datetime:
    return datetime(*args, tzinfo=UTC)


def window(text: str):
    """``parse_quiet_hours`` for a value that must parse (keeps the type checker honest)."""
    parsed = parse_quiet_hours(text)
    assert parsed is not None, text
    return parsed


def make(tmp_path, start=None):
    clock = FakeClock(start or utc(2026, 3, 1, 5, 0))
    store = ScheduleStore(tmp_path / "s.db", clock=clock)
    ran: list[str] = []
    sched = Scheduler(store, lambda job: ran.append(job.id) or f"ran {job.id}", clock, outbox_dir=tmp_path / "out")
    return clock, store, sched, ran


def add(store, **kwargs) -> Job:
    fields = {"id": "j", "name": "j", "prompt": "p", "schedule": "daily 07:00"}
    fields.update(kwargs)
    return store.save(Job(**fields))


# ---- parsing and window math ----------------------------------------------------------------------------


def test_parse_quiet_hours_forms_and_canonical_label():
    assert parse_quiet_hours("") is None
    assert parse_quiet_hours("   ") is None
    one = parse_quiet_hours("22:00-07:00")
    assert one is not None and one.label == "22:00-07:00"
    assert [(window.start, window.end) for window in one.windows] == [(22 * 60, 7 * 60)]
    many = parse_quiet_hours(" 07:00 - 9:00 , 12:30-13:00 ")
    assert many is not None and many.label == "07:00-09:00, 12:30-13:00"
    assert len(many.windows) == 2


def test_bad_quiet_hours_are_refused():
    for bad in ("22:00", "22:00-", "-07:00", "25:00-07:00", "22:60-07:00", "22:00-22:00",
                "22:00-07:00,", "noon-midnight", "22:00-07:00-08:00"):
        with pytest.raises(ScheduleError):
            parse_quiet_hours(bad)


def test_window_bounds_are_start_inclusive_end_exclusive_and_wrap_midnight():
    quiet = window("22:00-07:00")
    assert quiet.contains(utc(2026, 3, 1, 21, 59), UTC) is False
    assert quiet.contains(utc(2026, 3, 1, 22, 0), UTC) is True
    assert quiet.contains(utc(2026, 3, 1, 23, 59), UTC) is True
    assert quiet.contains(utc(2026, 3, 2, 0, 0), UTC) is True  # the wrap: after midnight is still quiet
    assert quiet.contains(utc(2026, 3, 2, 6, 59), UTC) is True
    assert quiet.contains(utc(2026, 3, 2, 7, 0), UTC) is False  # the end is not quiet


def test_a_same_day_window_does_not_touch_midnight():
    quiet = window("09:00-17:00")
    assert quiet.contains(utc(2026, 3, 1, 9, 0), UTC) is True
    assert quiet.contains(utc(2026, 3, 1, 16, 59), UTC) is True
    assert quiet.contains(utc(2026, 3, 1, 17, 0), UTC) is False
    assert quiet.contains(utc(2026, 3, 2, 0, 0), UTC) is False


def test_windows_are_read_on_the_jobs_wall_clock():
    # 18:00 UTC is 23:30 IST: outside the window for a UTC job, inside it for a Kolkata job.
    job_utc = Job(id="u", name="u", prompt="p", schedule="every 1 hour", quiet_hours="22:00-07:00")
    job_ist = Job(id="i", name="i", prompt="p", schedule="every 1 hour", quiet_hours="22:00-07:00", tz="Asia/Kolkata")
    assert job_utc.in_quiet_hours(utc(2026, 3, 1, 18, 0)) is False
    assert job_ist.in_quiet_hours(utc(2026, 3, 1, 18, 0)) is True


# ---- DST ------------------------------------------------------------------------------------------------


def test_spring_forward_gap_does_not_stretch_the_window():
    # New York 2026-03-08: 02:00 -> 03:00, so a 01:00-03:00 window is one real hour, not two.
    quiet = window("01:00-03:00")
    assert quiet.contains(utc(2026, 3, 8, 5, 30), NY) is False  # 00:30 EST
    assert quiet.contains(utc(2026, 3, 8, 6, 30), NY) is True   # 01:30 EST
    assert quiet.contains(utc(2026, 3, 8, 7, 30), NY) is False  # 03:30 EDT (02:xx never happened)


def test_fall_back_repeated_hour_is_quiet_in_both_passes():
    # New York 2026-11-01: 01:00-02:00 happens twice (EDT, then EST); both are inside the window.
    quiet = window("01:00-02:00")
    assert quiet.contains(utc(2026, 11, 1, 5, 30), NY) is True   # 01:30 EDT
    assert quiet.contains(utc(2026, 11, 1, 6, 30), NY) is True   # 01:30 EST, the repeated hour
    assert quiet.contains(utc(2026, 11, 1, 7, 30), NY) is False  # 02:30 EST


def test_midnight_wrap_across_the_fall_back_night():
    quiet = window("22:00-07:00")
    assert quiet.contains(utc(2026, 11, 1, 4, 30), NY) is True   # 00:30 EDT
    assert quiet.contains(utc(2026, 11, 1, 5, 30), NY) is True   # 00:30 EST (repeated)
    assert quiet.contains(utc(2026, 11, 1, 10, 0), NY) is True   # 05:00 EST
    assert quiet.contains(utc(2026, 11, 1, 12, 0), NY) is False  # 07:00 EST


def test_spring_forward_hourly_job_skips_the_quiet_slot_then_runs(tmp_path):
    # 01:30 EST is quiet; the 02:30 slot does not exist (it becomes 03:30 EDT) and must run.
    clock, store, sched, ran = make(tmp_path, start=utc(2026, 3, 8, 6, 0))
    add(store, id="hourly", name="hourly", schedule="30 * * * *", tz="America/New_York", quiet_hours="01:00-03:00")

    clock.set(utc(2026, 3, 8, 6, 30))
    assert [(o.status, o.skipped_reason) for o in sched.tick()] == [("skipped", "quiet hours")]
    clock.set(utc(2026, 3, 8, 7, 30))  # 03:30 EDT
    outcomes = sched.tick()
    assert [o.status for o in outcomes] == ["ok"] and ran == ["hourly"]
    assert [run.status for run in store.runs("hourly")] == ["ok", "skipped"]


def test_fall_back_hourly_job_is_quiet_in_the_repeated_hour(tmp_path):
    clock, store, sched, ran = make(tmp_path, start=utc(2026, 11, 1, 5, 0))
    add(store, id="hourly", name="hourly", schedule="30 * * * *", tz="America/New_York", quiet_hours="01:00-02:00")

    clock.set(utc(2026, 11, 1, 5, 30))  # 01:30 EDT
    assert [o.status for o in sched.tick()] == ["skipped"]
    clock.set(utc(2026, 11, 1, 6, 30))  # 01:30 EST again: still quiet
    assert [o.status for o in sched.tick()] == ["skipped"]
    clock.set(utc(2026, 11, 1, 7, 30))  # 02:30 EST
    assert [o.status for o in sched.tick()] == ["ok"] and ran == ["hourly"]
    assert store.get("hourly").next_run == utc(2026, 11, 1, 8, 30)  # 03:30 EST


# ---- the skip: history, logs, next slot ----------------------------------------------------------------


def test_a_slot_inside_quiet_hours_is_skipped_recorded_and_not_replayed(tmp_path, caplog):
    clock, store, sched, ran = make(tmp_path, start=utc(2026, 3, 1, 5, 0))
    add(store, id="brief", name="brief", schedule="0 6,9 * * *", quiet_hours="06:00-08:00")

    clock.set(utc(2026, 3, 1, 6, 0))
    with caplog.at_level(logging.INFO, logger="jarvis.scheduler"):
        outcomes = sched.tick()
    assert [(o.status, o.skipped_reason) for o in outcomes] == [("skipped", "quiet hours")]
    assert ran == []  # the runner never ran
    assert not (tmp_path / "out").exists()  # no channel output either

    runs = store.runs("brief")
    assert len(runs) == 1
    assert runs[0].status == "skipped" and runs[0].manual is False
    assert runs[0].output.startswith("skipped: quiet hours")
    assert any("skipped: quiet hours" in record.getMessage() for record in caplog.records)

    job = store.get("brief")
    assert job.run_count == 0 and job.last_run_at == "" and job.last_status == ""  # a skip is not a run
    assert job.next_run == utc(2026, 3, 1, 9, 0)  # the next slot is kept, nothing piles up
    assert sched.tick() == []  # no repeat for the same slot

    clock.set(utc(2026, 3, 1, 9, 0))  # outside the window the job runs normally
    assert [o.status for o in sched.tick()] == ["ok"] and ran == ["brief"]


def test_an_interval_job_skips_only_the_slots_inside_the_window(tmp_path):
    clock, store, sched, ran = make(tmp_path, start=utc(2026, 3, 1, 5, 30))
    add(store, id="tick", name="tick", schedule="every 1 hour", quiet_hours="06:00-08:00")

    clock.set(utc(2026, 3, 1, 6, 30))
    assert [o.status for o in sched.tick()] == ["skipped"]
    clock.set(utc(2026, 3, 1, 7, 30))
    assert [o.status for o in sched.tick()] == ["skipped"]
    clock.set(utc(2026, 3, 1, 8, 30))
    assert [o.status for o in sched.tick()] == ["ok"]
    assert ran == ["tick"]
    assert [run.status for run in store.runs("tick")] == ["ok", "skipped", "skipped"]


def test_midnight_wrap_skips_before_and_after_midnight_in_the_jobs_zone(tmp_path):
    # 23:30 IST = 18:00 UTC and 06:30 IST = 01:00 UTC: both inside 22:00-07:00 in Kolkata.
    clock, store, sched, ran = make(tmp_path, start=utc(2026, 3, 1, 15, 0))
    add(store, id="night", name="night", schedule="daily 23:30", tz="Asia/Kolkata", quiet_hours="22:00-07:00")
    clock.set(utc(2026, 3, 1, 18, 0))
    assert [o.status for o in sched.tick()] == ["skipped"]

    clock, store, sched, ran = make(tmp_path / "morning", start=utc(2026, 3, 1, 0, 0))
    add(store, id="dawn", name="dawn", schedule="daily 06:30", tz="Asia/Kolkata", quiet_hours="22:00-07:00")
    clock.set(utc(2026, 3, 1, 1, 0))
    assert [o.status for o in sched.tick()] == ["skipped"]
    assert ran == []
    assert all(run.output.startswith("skipped: quiet hours") for run in store.runs("dawn"))


def test_a_job_without_quiet_hours_is_untouched(tmp_path):
    clock, store, sched, ran = make(tmp_path, start=utc(2026, 3, 1, 5, 0))
    add(store, id="plain", name="plain", schedule="every 1 hour")
    clock.set(utc(2026, 3, 1, 6, 0))
    assert [o.status for o in sched.tick()] == ["ok"] and ran == ["plain"]


# ---- manual runs and triggers ---------------------------------------------------------------------------


def test_a_manual_run_is_never_blocked_by_quiet_hours(tmp_path):
    clock, store, sched, ran = make(tmp_path, start=utc(2026, 3, 1, 23, 0))
    add(store, id="brief", name="brief", schedule="daily 07:00", quiet_hours="22:00-07:00")
    outcome = sched.run_job("brief", manual=True)
    assert outcome.status == "ok" and ran == ["brief"]
    run = store.runs("brief")[0]
    assert run.status == "ok" and run.manual is True


def test_startup_and_idle_jobs_respect_quiet_hours(tmp_path):
    clock, store, sched, ran = make(tmp_path, start=utc(2026, 3, 1, 23, 30))
    sched.triggers_enabled = True
    add(store, id="boot", name="boot", schedule="on startup", quiet_hours="22:00-07:00")
    add(store, id="tidy", name="tidy", schedule="when idle 10 minutes", quiet_hours="22:00-07:00")

    assert [o.status for o in sched.run_startup()] == ["skipped"]
    assert [o.status for o in sched.tick(idle_seconds=900)] == ["skipped"]
    assert ran == []
    assert store.get("boot").run_count == 0 and store.get("tidy").run_count == 0
    assert [run.job_id for run in store.runs()] == ["tidy", "boot"]

    clock.set(utc(2026, 3, 2, 8, 0))  # outside the window: an idle run works
    assert sched.tick(idle_seconds=5) == []  # the user came back: the idle job re-arms
    assert [o.status for o in sched.tick(idle_seconds=900)] == ["ok"] and ran == ["tidy"]


def test_quiet_skip_rows_do_not_count_against_the_model_daily_cap(tmp_path):
    clock = FakeClock(utc(2026, 3, 1, 12, 0))
    store = ScheduleStore(tmp_path / "s.db", clock=clock)
    add(store, id="m", name="m", schedule="every 1 hour", source="model", quiet_hours="22:00-07:00")
    store.record_skipped("m", when=utc(2026, 3, 1, 23, 0), note="skipped: quiet hours (22:00-07:00)")
    assert store.count_runs_since("m", utc(2026, 3, 1, 0, 0)) == 0
    store.record_run("m", status="ok", started_at=utc(2026, 3, 1, 12, 0), finished_at=utc(2026, 3, 1, 12, 1))
    assert store.count_runs_since("m", utc(2026, 3, 1, 0, 0)) == 1


# ---- persistence and the config job spec ----------------------------------------------------------------


def test_quiet_hours_are_saved_and_an_old_database_gets_the_column(tmp_path):
    clock = FakeClock(utc(2026, 3, 1, 12, 0))
    db = tmp_path / "s.db"
    store = ScheduleStore(db, clock=clock)
    saved = add(store, id="brief", name="brief", schedule="daily 07:00", quiet_hours="22:00-07:00")
    assert saved.quiet_hours == "22:00-07:00"
    assert saved.to_dict()["quiet_hours"] == "22:00-07:00"
    assert saved.public_dict().get("quiet_hours") == "22:00-07:00"
    assert ScheduleStore(db, clock=clock).get("brief").quiet_hours == "22:00-07:00"

    with sqlite3.connect(db) as conn:  # a database written before P3-04
        conn.execute("ALTER TABLE jobs DROP COLUMN quiet_hours")
    reopened = ScheduleStore(db, clock=clock)
    assert reopened.get("brief").quiet_hours == ""  # migrated with the safe default
    reopened.save(Job(id="fresh", name="fresh", prompt="p", schedule="daily 07:00", quiet_hours="23:00-06:00"))
    assert reopened.get("fresh").quiet_hours == "23:00-06:00"


def test_bad_quiet_hours_are_refused_on_save(tmp_path):
    clock = FakeClock(utc(2026, 3, 1, 12, 0))
    store = ScheduleStore(tmp_path / "s.db", clock=clock)
    with pytest.raises(ScheduleError):
        store.save(Job(id="j", name="j", prompt="p", schedule="daily 07:00", quiet_hours="whenever"))


def test_declared_jobs_read_quiet_hours_from_the_config(tmp_path):
    clock = FakeClock(utc(2026, 3, 1, 0, 0))
    store = ScheduleStore(tmp_path / "s.db", clock=clock)
    raw = {"schedules": {"enabled": True, "jobs": [
        {"name": "digest", "schedule": "daily 07:30", "prompt": "p",
         "quiet_hours": {"start": "22:00", "end": "07:00"}},
        {"name": "multi", "schedule": "daily 07:30", "prompt": "p",
         "quiet_hours": ["12:00-13:00", "22:00-07:00"]},
    ]}}
    ensure_declared(store, raw)
    assert store.get("digest").quiet_hours == "22:00-07:00"
    assert store.get("multi").quiet_hours == "12:00-13:00, 22:00-07:00"

    raw["schedules"]["jobs"][0].pop("quiet_hours")  # the config no longer names it: stored state survives
    ensure_declared(store, raw)
    assert store.get("digest").quiet_hours == "22:00-07:00"

    raw["schedules"]["jobs"][0]["quiet_hours"] = "23:00-06:00"  # named again: the config wins
    ensure_declared(store, raw)
    assert store.get("digest").quiet_hours == "23:00-06:00"

    raw["schedules"]["jobs"][0]["quiet_hours"] = "late"  # a typo names the job in the error
    with pytest.raises(ScheduleError) as raised:
        ensure_declared(store, raw)
    assert "digest" in str(raised.value)
