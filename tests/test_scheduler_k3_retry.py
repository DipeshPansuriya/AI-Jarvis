"""Row 2399 (lane K3) item 3: retry with exponential back-off, then one calm notice. Fake clock, no sleep."""

from datetime import UTC, datetime, timedelta

import pytest

from jarvis import proactive
from jarvis.scheduler import FakeClock, Job, ScheduleError, Scheduler, ScheduleStore


def utc(*args) -> datetime:
    return datetime(*args, tzinfo=UTC)


class Flaky:
    def __init__(self, fail_times):
        self.fail_times = fail_times
        self.calls = 0

    def __call__(self, job):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise RuntimeError("model down")
        return "fine"


def make(tmp_path, runner, *, schedule="every 1 hour", attempts=3, backoff=60, engine=None, speaker=None):
    clock = FakeClock(utc(2026, 3, 1, 8, 0))
    store = ScheduleStore(tmp_path / "s.db", clock=clock)
    store.save(Job(id="j", name="Digest", prompt="p", schedule=schedule, max_attempts=attempts, backoff_s=backoff))
    return clock, store, Scheduler(store, runner, clock, proactive=engine, speaker=speaker)


def make_engine(tmp_path, **cfg):
    events = []
    config = proactive.ProactiveConfig(state_path=str(tmp_path / "state.json"), **cfg)
    return proactive.ProactiveEngine(config, notify=events.append), events


def test_failure_retries_with_doubling_delay_then_gives_up(tmp_path):
    runner = Flaky(fail_times=99)
    clock, store, sched = make(tmp_path, runner)
    clock.set(utc(2026, 3, 1, 9, 0))
    sched.tick()
    job = store.get("j")
    assert job.attempts == 1 and job.next_run_at == "2026-03-01T09:01:00+00:00"  # +60 s
    clock.set(utc(2026, 3, 1, 9, 1))
    sched.tick()
    job = store.get("j")
    assert job.attempts == 2 and job.next_run_at == "2026-03-01T09:03:00+00:00"  # +120 s, no jitter
    clock.set(utc(2026, 3, 1, 9, 3))
    sched.tick()
    job = store.get("j")
    assert runner.calls == 3 and job.attempts == 0  # gave up on this slot
    assert job.next_run_at == "2026-03-01T10:03:00+00:00"  # back to the normal schedule
    assert job.last_status == "failed" and "model down" in job.last_error
    assert [r.status for r in store.runs("j")] == ["failed", "failed", "failed"]


def test_success_after_a_failure_resets_the_count(tmp_path):
    runner = Flaky(fail_times=1)
    clock, store, sched = make(tmp_path, runner)
    clock.set(utc(2026, 3, 1, 9, 0))
    sched.tick()
    clock.set(utc(2026, 3, 1, 9, 1))
    sched.tick()
    job = store.get("j")
    assert job.attempts == 0 and job.last_status == "ok" and job.next_run_at == "2026-03-01T10:01:00+00:00"


def test_retry_never_goes_past_the_next_regular_slot(tmp_path):
    runner = Flaky(fail_times=99)
    clock, store, sched = make(tmp_path, runner, schedule="every 2 minutes", backoff=600)
    clock.set(utc(2026, 3, 1, 9, 0))
    sched.tick()
    job = store.get("j")
    assert job.next_run_at == "2026-03-01T09:02:00+00:00"  # the regular slot is sooner than 600 s
    assert job.attempts == 0


def test_backoff_is_capped_at_an_hour(tmp_path):
    runner = Flaky(fail_times=99)
    clock, store, sched = make(tmp_path, runner, schedule="every 1 day", attempts=4, backoff=2000)
    clock.set(utc(2026, 3, 2, 9, 0))
    sched.tick()
    clock.set(utc(2026, 3, 2, 9, 40))
    sched.tick()
    clock.set(utc(2026, 3, 2, 11, 0))
    sched.tick()
    job = store.get("j")
    assert job.attempts == 3
    assert job.next_run == utc(2026, 3, 2, 12, 0)  # 2000 * 4 = 8000 s, capped to 3600 s


def test_one_try_jobs_do_not_retry(tmp_path):
    runner = Flaky(fail_times=99)
    clock, store, sched = make(tmp_path, runner, attempts=1)
    clock.set(utc(2026, 3, 1, 9, 0))
    sched.tick()
    assert runner.calls == 1 and store.get("j").next_run_at == "2026-03-01T10:00:00+00:00"


def test_manual_failure_does_not_schedule_a_retry_or_notice(tmp_path):
    engine, events = make_engine(tmp_path)
    runner = Flaky(fail_times=99)
    clock, store, sched = make(tmp_path, runner, engine=engine)
    before = store.get("j").next_run_at
    assert sched.run_job("j", manual=True).status == "failed"
    assert store.get("j").attempts == 0 and store.get("j").next_run_at != "" and events == []
    assert before


def test_final_failure_sends_one_calm_notice_without_sound(tmp_path):
    engine, events = make_engine(tmp_path)
    spoken = []
    runner = Flaky(fail_times=99)
    clock, store, sched = make(tmp_path, runner, engine=engine, speaker=spoken.append)
    for moment in (utc(2026, 3, 1, 9, 0), utc(2026, 3, 1, 9, 1), utc(2026, 3, 1, 9, 3)):
        clock.set(moment)
        sched.tick()
    assert len(events) == 1  # not one per try
    event = events[0]
    assert event.kind == "alert" and event.speak is False
    assert "Digest" in event.text and "3" in event.text and "RuntimeError" in event.text
    assert spoken == []  # a failure notice never makes a sound
    assert sched.proactive_events and sched.proactive_events[-1] is event


def test_failure_notice_is_cooled_down_and_capped(tmp_path):
    engine, events = make_engine(tmp_path, cooldown_minutes=60, max_per_day=3)
    runner = Flaky(fail_times=99)
    clock, store, sched = make(tmp_path, runner, engine=engine, attempts=1, schedule="every 5 minutes")
    for step in range(1, 11):  # ten failures, five minutes apart
        clock.set(utc(2026, 3, 1, 8, 0) + timedelta(minutes=5 * step))
        sched.tick()
    assert len(events) == 1  # the cool-down holds the rest back: never a loop


def test_failure_notice_waits_for_quiet_hours_to_end(tmp_path):
    quiet = proactive.QuietHours("22:00", "07:00", tz=UTC)
    engine, events = make_engine(tmp_path, quiet=quiet)
    runner = Flaky(fail_times=99)
    clock, store, sched = make(tmp_path, runner, engine=engine, attempts=1)
    clock.set(utc(2026, 3, 1, 23, 0))
    sched.tick()
    assert events == []  # night: nothing proactive
    clock.set(utc(2026, 3, 2, 7, 30))
    sched.tick()
    assert len(events) == 1 and "Digest" in events[0].text


def test_secrets_in_the_error_are_scrubbed_from_the_notice(tmp_path):
    engine, events = make_engine(tmp_path)

    def runner(job):
        raise RuntimeError("401 for key sk-abcdefghijklmnopqrstuvwxyz123456")

    clock, store, sched = make(tmp_path, runner, engine=engine, attempts=1)
    clock.set(utc(2026, 3, 1, 9, 0))
    sched.tick()
    assert events and "sk-abcdefghijklmnopqrstuvwxyz123456" not in events[0].text


def test_notices_can_be_switched_off(tmp_path):
    engine, events = make_engine(tmp_path, job_failure_notices=False)
    clock, store, sched = make(tmp_path, Flaky(99), engine=engine, attempts=1)
    clock.set(utc(2026, 3, 1, 9, 0))
    sched.tick()
    assert events == []


def test_no_engine_still_records_the_failure(tmp_path):
    clock, store, sched = make(tmp_path, Flaky(99), attempts=1)
    clock.set(utc(2026, 3, 1, 9, 0))
    sched.tick()
    assert store.get("j").last_status == "failed"


def test_attempt_limits_are_validated(tmp_path):
    store = ScheduleStore(tmp_path / "s.db", clock=FakeClock(utc(2026, 3, 1)))
    for kw in ({"max_attempts": 0}, {"max_attempts": 11}, {"backoff_s": 0}, {"backoff_s": 99999}):
        with pytest.raises(ScheduleError):
            store.save(Job(id="x", name="x", prompt="p", schedule="every 1 hour", **kw))


def test_from_config_reads_the_notice_switch():
    on = proactive.from_config({"proactive": {"enabled": True}})
    off = proactive.from_config({"proactive": {"enabled": True, "alerts": {"job_failures": False}}})
    assert on.config.job_failure_notices is True and off.config.job_failure_notices is False
