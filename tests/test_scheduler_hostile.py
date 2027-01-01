"""Hostile-input reading of the scheduler's catch-up, clock-jump repair and the consolidate_job target.

Every test keeps its database, HOME and clock under ``tmp_path``; nothing here touches a real
``~/.jarvis``, launchd, audio or the network. A "hostile" input here is a row or a config that a person,
a crash or another tool could leave behind, and the rule is that one bad row must never stop the rest.
"""

import sqlite3
from datetime import UTC, datetime

import pytest

from jarvis import scheduler as sch
from jarvis.scheduler import FakeClock, Job, ScheduleError, Scheduler, ScheduleStore

BAD_SQL = (
    "INSERT INTO jobs (id, name, prompt, schedule, enabled, channels, runner, created_at, updated_at, "
    "next_run_at, missed, tz) VALUES (?, ?, 'p', ?, 1, '[\"console\"]', 'llm', 'x', 'x', ?, ?, '')"
)


def utc(*args) -> datetime:
    return datetime(*args, tzinfo=UTC)


@pytest.fixture()
def world(tmp_path, monkeypatch):
    """A store on tmp_path with HOME pointed at tmp_path (no real ~/.jarvis anywhere)."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    clock = FakeClock(utc(2026, 3, 1, 0, 0))
    db = tmp_path / "scheduler.db"
    store = ScheduleStore(db, clock=clock)
    return {"home": home, "clock": clock, "db": db, "store": store}


def add_row(world, job_id, schedule, next_run_at, missed=""):
    with sqlite3.connect(world["db"]) as conn:
        conn.execute(BAD_SQL, (job_id, job_id, schedule, next_run_at, missed))


def sched(world, runner=None):
    calls = []

    def default_runner(job):
        calls.append(job.id)
        return "ok"

    return Scheduler(world["store"], runner or default_runner, world["clock"]), calls


# ---------------------------------------------------------------- unreadable rows


def test_one_corrupt_schedule_row_does_not_stop_the_other_jobs(world, caplog):
    world["store"].save(Job(id="good", name="good", prompt="p", schedule="every 1 hour"))
    add_row(world, "bad", "every purple moon", "2026-03-01T00:00:00+00:00")
    world["clock"].advance(2 * 3600)
    s, calls = sched(world)
    outcomes = s.tick()
    assert calls == ["good"] and [o.job.id for o in outcomes] == ["good"]
    assert outcomes[0].status == "ok"
    assert "bad" in caplog.text and "schedule" in caplog.text.lower()


def test_due_jobs_skips_an_unreadable_schedule_row(world, caplog):
    world["store"].save(Job(id="good", name="good", prompt="p", schedule="every 1 hour"))
    add_row(world, "bad", "when the moon is full", "2026-03-01T00:00:00+00:00")
    due = world["store"].due_jobs(utc(2026, 3, 1, 2, 0))
    assert [job.id for job in due] == ["good"]
    assert "bad" in caplog.text


def test_heal_clock_jumps_leaves_an_unreadable_schedule_row_alone(world, caplog):
    world["store"].save(Job(id="good", name="good", prompt="p", schedule="daily 09:00"))
    add_row(world, "bad", "every purple moon", "2030-01-01T00:00:00+00:00")
    s, _ = sched(world)
    s._heal_clock_jumps(utc(2026, 3, 1, 12, 0))  # must not raise
    assert world["store"].get("bad").next_run_at == "2030-01-01T00:00:00+00:00"
    assert "bad" in caplog.text


def test_a_job_whose_schedule_has_no_next_slot_is_skipped_not_fatal(world, caplog):
    """29 February exists, but not within the scheduler's 400-day scan: catch-up must not blow up the tick."""
    world["store"].save(Job(id="good", name="good", prompt="p", schedule="every 1 hour"))
    add_row(world, "feb", "0 9 29 2 *", "2026-02-01T00:00:00+00:00", missed="skip")
    world["clock"].set(utc(2026, 3, 1, 2, 0))
    s, calls = sched(world)
    outcomes = s.tick()
    assert calls == ["good"] and [o.job.id for o in outcomes] == ["good"]
    assert "feb" in caplog.text


def test_a_corrupt_next_run_at_is_repaired_instead_of_stranding_the_job(world, caplog):
    world["store"].save(Job(id="h", name="h", prompt="p", schedule="daily 09:00", tz="UTC"))
    with sqlite3.connect(world["db"]) as conn:
        conn.execute("UPDATE jobs SET next_run_at = 'not-a-date' WHERE id = 'h'")
    s, _ = sched(world)
    s._heal_clock_jumps(utc(2026, 3, 1, 12, 0))
    assert world["store"].get("h").next_run_at == "2026-03-02T09:00:00+00:00"
    assert "h" in caplog.text and "reset" in caplog.text.lower()


def test_a_corrupt_next_run_at_does_not_break_a_listing(world):
    world["store"].save(Job(id="h", name="h", prompt="p", schedule="daily 09:00"))
    with sqlite3.connect(world["db"]) as conn:
        conn.execute("UPDATE jobs SET next_run_at = '???' WHERE id = 'h'")
    data = world["store"].get("h").to_dict()  # the CLI/UI list reads this
    assert data["next_run_at"] == "???" and data["next_run_in_s"] is None


# ---------------------------------------------------------------- catch-up depth


def test_run_all_is_bounded_on_a_ten_year_jump(world):
    world["store"].save(Job(id="m", name="m", prompt="p", schedule="every 1 minute", missed="run_all:20"))
    world["clock"].set(utc(2036, 3, 1, 0, 0))
    s, calls = sched(world)
    outcomes = s.tick()
    assert len(outcomes) == 20 and len(calls) == 20  # never a burst of thousands
    assert world["store"].get("m").run_count == 20


def test_run_all_stops_at_the_first_failed_replay(world):
    world["store"].save(Job(id="f", name="f", prompt="p", schedule="every 1 hour", missed="run_all:3"))
    world["clock"].advance(3 * 3600 + 1)
    tries = {"n": 0}

    def runner(job):
        tries["n"] += 1
        if tries["n"] == 2:
            raise RuntimeError("boom")
        return "ok"

    s, _ = sched(world, runner)
    outcomes = s.tick()
    assert [o.status for o in outcomes] == ["ok", "failed"]
    assert world["store"].get("f").run_count == 2  # not hammered with the third replay


def test_run_all_records_the_slots_it_did_not_replay(world):
    world["store"].save(Job(id="d", name="d", prompt="p", schedule="every 1 hour", missed="run_all:2"))
    world["clock"].advance(5 * 3600 + 1)
    s, _ = sched(world)
    outcomes = s.tick()
    assert len(outcomes) == 2
    missed = [r for r in world["store"].runs("d") if r.status == "missed"]
    assert len(missed) == 1 and "3 older missed slot(s)" in missed[0].error


def test_a_huge_run_all_count_is_refused_at_save_time(world):
    with pytest.raises(ScheduleError):
        world["store"].save(Job(id="c", name="c", prompt="p", schedule="every 1 minute", missed="run_all:999999"))
    assert world["store"].get("c") is None


# ---------------------------------------------------------------- clock jumps


def test_heal_pulls_in_a_far_future_slot(world):
    world["store"].save(Job(id="h", name="h", prompt="p", schedule="daily 09:00", tz="UTC"))
    with sqlite3.connect(world["db"]) as conn:
        conn.execute("UPDATE jobs SET next_run_at = '9999-12-31T00:00:00+00:00' WHERE id = 'h'")
    s, _ = sched(world)
    s._heal_clock_jumps(utc(2026, 3, 1, 12, 0))
    assert world["store"].get("h").next_run_at == "2026-03-02T09:00:00+00:00"


def test_heal_never_touches_a_retry_or_a_disabled_job(world):
    world["store"].save(Job(id="r", name="r", prompt="p", schedule="daily 09:00", tz="UTC"))
    world["store"].save(Job(id="off", name="off", prompt="p", schedule="daily 09:00", tz="UTC"))
    world["store"].set_enabled("off", False)
    with sqlite3.connect(world["db"]) as conn:
        conn.execute("UPDATE jobs SET next_run_at = '2026-03-01T09:00:00+00:00', attempts = 2 WHERE id = 'r'")
        conn.execute("UPDATE jobs SET next_run_at = '2030-01-01T00:00:00+00:00' WHERE id = 'off'")
    s, _ = sched(world)
    s._heal_clock_jumps(utc(2026, 3, 1, 12, 0))
    assert world["store"].get("r").next_run_at == "2026-03-01T09:00:00+00:00"
    assert world["store"].get("off").next_run_at == "2030-01-01T00:00:00+00:00"


# ---------------------------------------------------------------- the consolidate_job target


def test_consolidate_job_never_raises_on_a_hostile_config(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    from jarvis import learning

    off = learning.consolidate_job(["memory", "enabled"])
    assert isinstance(off, str) and "memory is off" in off
    assert "memory is off" in learning.consolidate_job("garbage")
    assert "memory is off" in learning.consolidate_job(42)


def test_consolidate_job_reads_only_the_temp_memory_it_is_given(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    from jarvis import learning

    raw = {"memory": {"enabled": True, "dir": str(tmp_path / "memory"),
                      "db_path": str(tmp_path / "memory.db"), "facts_db": str(tmp_path / "facts.db")}}
    line = learning.consolidate_job(raw)
    assert line.startswith("Tidied what I learned:") and line.endswith("waiting for you.")
    assert "0 expired, 0 faded, 0 merged, 0 old suggestions dropped" in line
    assert not (tmp_path / "home" / ".jarvis").exists()  # nothing went to the default location
