"""Row 2399 (lane K3) item 2: what to do with slots that passed while nothing was running."""

from datetime import UTC, datetime

import pytest

from jarvis.scheduler import (
    FakeClock,
    Job,
    ScheduleError,
    Scheduler,
    ScheduleStore,
    default_missed,
    ensure_declared,
    parse_missed,
)


def utc(*args) -> datetime:
    return datetime(*args, tzinfo=UTC)


def make(tmp_path, schedule="every 1 hour", missed="", runner=None, start=utc(2026, 3, 1, 0, 0)):
    clock = FakeClock(start)
    store = ScheduleStore(tmp_path / "s.db", clock=clock)
    store.save(Job(id="j", name="j", prompt="p", schedule=schedule, missed=missed))
    calls: list[datetime] = []

    def default_runner(job):
        calls.append(clock.now())
        return "ok"

    return clock, store, Scheduler(store, runner or default_runner, clock), calls


def test_parse_missed():
    assert parse_missed("") == ("run_once", 1)  # legacy rows
    assert parse_missed("skip") == ("skip", 1)
    assert parse_missed("run_once") == ("run_once", 1)
    assert parse_missed("run_all:4") == ("run_all", 4)
    assert parse_missed("run_all(max 5)") == ("run_all", 5)
    assert parse_missed("run_all") == ("run_all", 3)
    for bad in ("run_all:0", "run_all:99", "always", "run_twice"):
        with pytest.raises(ScheduleError):
            parse_missed(bad)


def test_default_policy_by_kind():
    assert default_missed("digest") == "run_once"
    assert default_missed("llm") == "skip"


def test_skip_drops_old_slots_and_says_so(tmp_path):
    clock, store, sched, calls = make(tmp_path, missed="skip")
    clock.advance(3600 + 3600)  # the daemon was down for two hours
    outcomes = sched.tick()
    assert calls == []
    assert [(o.status, o.skipped_reason) for o in outcomes] == [("skipped", "missed")]
    job = store.get("j")
    assert job.run_count == 0
    assert job.next_run > clock.now()  # the next slot is in the future: no replay, no burst
    history = store.runs("j")
    assert [r.status for r in history] == ["missed"] and "daemon was not running" in history[0].error


def test_skip_still_runs_a_slot_that_is_only_a_little_late(tmp_path):
    clock, store, sched, calls = make(tmp_path, missed="skip")
    clock.advance(3600 + 20)  # a slow tick, not a missed slot
    sched.tick()
    assert len(calls) == 1


def test_run_once_runs_a_single_catch_up(tmp_path):
    clock, store, sched, calls = make(tmp_path, missed="run_once")
    clock.advance(5 * 3600 + 600)
    outcomes = sched.tick()
    assert len(calls) == 1 and [o.status for o in outcomes] == ["ok"]
    assert store.get("j").next_run > clock.now()


def test_legacy_rows_keep_running_once_when_overdue(tmp_path):
    clock, store, sched, calls = make(tmp_path, missed="")
    clock.advance(5 * 3600)
    sched.tick()
    assert len(calls) == 1  # unchanged behaviour for jobs saved before K3


def test_run_all_runs_the_most_recent_n_and_records_the_rest(tmp_path):
    clock, store, sched, calls = make(tmp_path, missed="run_all:3")
    clock.advance(5 * 3600 + 600)  # slots at 01:00 .. 05:00 passed
    outcomes = sched.tick()
    assert len(calls) == 3 and all(o.status == "ok" for o in outcomes)
    notes = [r for r in store.runs("j", 20) if r.status == "missed"]
    assert len(notes) == 1 and "2 older" in notes[0].error
    assert store.get("j").next_run > clock.now()
    assert sched.tick() == []  # nothing left over


def test_run_all_stops_at_the_first_failure(tmp_path):
    calls = []

    def runner(job):
        calls.append(1)
        raise RuntimeError("model down")

    clock, store, sched, _ = make(tmp_path, missed="run_all:5", runner=runner)
    clock.advance(4 * 3600 + 600)
    outcomes = sched.tick()
    assert len(calls) == 1 and outcomes[0].status == "failed"


def test_daily_digest_runs_once_when_the_mac_was_asleep_at_the_slot(tmp_path):
    clock, store, sched, calls = make(
        tmp_path, schedule="daily 07:30", missed="run_once", start=utc(2026, 3, 1, 8, 0)
    )
    clock.set(utc(2026, 3, 2, 9, 30))  # woke up two hours after the slot
    sched.tick()
    assert len(calls) == 1
    clock.set(utc(2026, 3, 3, 9, 30))
    sched.tick()
    assert len(calls) == 2  # one per day, never two for one day


def test_declared_jobs_get_the_kind_default_only_when_new(tmp_path):
    clock = FakeClock(utc(2026, 3, 1, 0, 0))
    store = ScheduleStore(tmp_path / "s.db", clock=clock)
    store.save(Job(id="old", name="old", prompt="p", schedule="every 1 hour"))  # a row from before K3
    raw = {"schedules": {"enabled": True, "jobs": [
        {"name": "old", "schedule": "every 1 hour", "prompt": "p"},
        {"name": "fresh-llm", "schedule": "every 1 hour", "prompt": "p"},
        {"name": "fresh-digest", "schedule": "daily 07:30", "prompt": "p", "runner": "digest"},
    ]}}
    ensure_declared(store, raw)
    assert store.get("old").missed == ""  # existing job: behaviour preserved
    assert store.get("fresh-llm").missed == "skip"
    assert store.get("fresh-digest").missed == "run_once"
    raw["schedules"]["jobs"][0]["missed"] = "run_all:2"
    ensure_declared(store, raw)
    assert store.get("old").missed == "run_all:2"


def test_bad_policy_is_refused_on_save(tmp_path):
    store = ScheduleStore(tmp_path / "s.db", clock=FakeClock(utc(2026, 3, 1)))
    with pytest.raises(ScheduleError):
        store.save(Job(id="j", name="j", prompt="p", schedule="every 1 hour", missed="whenever"))


def test_resume_after_a_long_pause_is_not_a_missed_slot(tmp_path):
    clock, store, sched, calls = make(tmp_path, missed="skip")
    store.cancel("j")
    clock.advance(10 * 3600)
    store.enable("j")
    assert sched.tick() == []  # no "missed" noise, no run
    assert store.runs("j") == []
    clock.advance(3600)
    sched.tick()
    assert len(calls) == 1
