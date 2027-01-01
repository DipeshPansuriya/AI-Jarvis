"""Scheduled/continuous agents: cron/interval math, fake-clock ticks, persistence.

No sleeps and no LLM calls: the clock is injected and runners are fake (or the
read-only digest runner against preset fixtures).
"""

import json
from datetime import UTC, datetime

import pytest

from jarvis import cli
from jarvis.presets import install_preset
from jarvis.scheduler import (
    FakeClock,
    Job,
    ScheduleError,
    Scheduler,
    ScheduleStore,
    declared_jobs_from_config,
    ensure_declared,
    parse_cron,
    parse_schedule,
)


def utc(*args) -> datetime:
    return datetime(*args, tzinfo=UTC)


def test_cron_next_run_basic_and_frequencies():
    # Exact hour with minute 0: after 07:00 the next fire is tomorrow 07:00.
    assert parse_cron("0 7 * * *").next_run(utc(2026, 3, 1, 7, 0)) == utc(2026, 3, 2, 7, 0)
    assert parse_cron("7 7 * * *").next_run(utc(2026, 3, 1, 7, 0)) == utc(2026, 3, 1, 7, 7)
    assert parse_cron("*/15 * * * *").next_run(utc(2026, 3, 1, 7, 0)) == utc(2026, 3, 1, 7, 15)
    assert parse_cron("0 9 * * *").next_run(utc(2026, 3, 1, 9, 0)) == utc(2026, 3, 2, 9, 0)


def test_cron_next_run_weekday_and_month_day():
    # 2026-03-06 is a Friday; Monday 09:00 is 2026-03-09.
    assert parse_cron("0 9 * * 1").next_run(utc(2026, 3, 6, 10, 0)) == utc(2026, 3, 9, 9, 0)
    # First of the month at midnight.
    assert parse_cron("0 0 1 * *").next_run(utc(2026, 1, 15, 12, 0)) == utc(2026, 2, 1, 0, 0)


def test_cron_dom_dow_or_semantics():
    # 1st of month OR Monday: 2026-03-01 is a Sunday, so Monday 2026-03-02 wins.
    schedule = parse_cron("0 0 1 * 1")
    assert schedule.next_run(utc(2026, 3, 1, 0, 0)) == utc(2026, 3, 2, 0, 0)


def test_cron_rejects_invalid_expressions():
    for bad in ("0 7 * *", "0 7 * * * *", "60 * * * *", "*/0 * * * *", "not a cron", "0 7 * 13 *"):
        with pytest.raises(ScheduleError):
            parse_cron(bad)


def test_parse_schedule_forms():
    interval = parse_schedule("every 30 minutes")
    assert interval.seconds == 1800
    assert parse_schedule("every 90 seconds").seconds == 90
    assert parse_schedule("every 2 hours").seconds == 7200
    assert parse_schedule("every 3 days").seconds == 259200
    # Cron is minute-granular: 07:30 exactly is "now", so the next fire is 07:31? No -
    # 07:30 is a valid slot, but next_run is strictly after `after`, so ask for 07:29.
    assert parse_schedule("daily 07:30").next_run(utc(2026, 3, 1, 7, 29)) == utc(2026, 3, 1, 7, 30)
    assert parse_schedule("daily").next_run(utc(2026, 3, 1, 0, 0)) == utc(2026, 3, 1, 7, 0)
    assert parse_schedule("@hourly").next_run(utc(2026, 3, 1, 0, 0)) == utc(2026, 3, 1, 1, 0)
    for bad in ("", "every", "every 0 minutes", "daily 25:00", "sometimes"):
        with pytest.raises(ScheduleError):
            parse_schedule(bad)


def test_store_saves_next_run_with_injected_clock(tmp_path):
    clock = FakeClock(utc(2026, 3, 1, 7, 0))
    store = ScheduleStore(tmp_path / "sched.db", clock=clock)
    job = store.save(Job(id="j1", name="one", prompt="p", schedule="every 5 minutes"))
    assert job.next_run_at == "2026-03-01T07:05:00+00:00"
    assert job.run_count == 0


def test_tick_runs_due_jobs_once_and_advances(tmp_path):
    clock = FakeClock(utc(2026, 3, 1, 7, 0))
    store = ScheduleStore(tmp_path / "sched.db", clock=clock)
    calls = []

    def runner(job):
        calls.append((job.id, clock.now()))
        return f"ran {job.id}"

    sched = Scheduler(store, runner, clock, outbox_dir=tmp_path / "out")
    store.save(Job(id="soon", name="soon", prompt="p", schedule="every 5 minutes"))
    store.save(Job(id="later", name="later", prompt="p", schedule="daily 08:00"))

    assert sched.tick() == []  # nothing due at 07:00 (daily 08:00 is future)
    clock.advance(300)
    outcomes = sched.tick()
    assert [o.job.id for o in outcomes] == ["soon"]
    assert outcomes[0].status == "ok" and outcomes[0].output == "ran soon"
    assert store.get("soon").run_count == 1
    assert store.get("soon").last_status == "ok"
    assert store.get("soon").next_run_at == "2026-03-01T07:10:00+00:00"
    # No catch-up backlog: the missed 07:05 slot is not replayed.
    assert store.get("soon").next_run > clock.now()

    clock.advance(3600)
    outcomes = sched.tick()
    assert [o.job.id for o in outcomes] == ["soon", "later"]
    assert len(store.runs()) == 3


def test_cancel_disable_and_enable_persist(tmp_path):
    clock = FakeClock(utc(2026, 3, 1, 7, 0))
    store = ScheduleStore(tmp_path / "sched.db", clock=clock)
    sched = Scheduler(store, lambda job: "ok", clock)
    store.save(Job(id="j", name="j", prompt="p", schedule="every 1 minute"))

    clock.advance(60)
    assert [o.job.id for o in sched.tick()] == ["j"]
    cancelled = store.cancel("j")
    assert cancelled.enabled is False and cancelled.last_status == "cancelled"
    clock.advance(600)
    assert sched.tick() == []  # disabled jobs never run

    enabled = store.enable("j")
    assert enabled.enabled is True and enabled.last_status == "enabled"
    clock.advance(60)
    assert [o.job.id for o in sched.tick()] == ["j"]


def test_history_survives_store_reopen_and_manual_runs_are_marked(tmp_path):
    clock = FakeClock(utc(2026, 3, 1, 7, 0))
    db = tmp_path / "sched.db"
    store = ScheduleStore(db, clock=clock)
    store.save(Job(id="j", name="j", prompt="p", schedule="every 1 hour"))
    Scheduler(store, lambda job: "manual output", clock).run_job("j", manual=True)

    reopened = ScheduleStore(db, clock=clock)
    job = reopened.get("j")
    assert job.run_count == 1 and job.last_status == "ok"
    runs = reopened.runs("j")
    assert len(runs) == 1 and runs[0].manual is True and runs[0].output == "manual output"
    assert reopened.history(10)[0].job_id == "j"


def test_runner_failure_is_recorded_and_does_not_stop_the_tick(tmp_path):
    clock = FakeClock(utc(2026, 3, 1, 7, 0))
    store = ScheduleStore(tmp_path / "sched.db", clock=clock)
    store.save(Job(id="bad", name="bad", prompt="p", schedule="every 1 minute"))
    store.save(Job(id="good", name="good", prompt="p", schedule="every 1 minute"))
    clock.advance(60)

    def runner(job):
        if job.id == "bad":
            raise RuntimeError("model down")
        return "fine"

    sched = Scheduler(store, runner, clock)
    outcomes = sched.tick()
    assert sorted(o.job.id for o in outcomes) == ["bad", "good"]
    bad = store.get("bad")
    assert bad.last_status == "failed" and "model down" in bad.last_error
    assert store.get("good").last_status == "ok"
    failed_runs = [r for r in store.runs() if r.status == "failed"]
    assert len(failed_runs) == 1 and "model down" in failed_runs[0].error


def test_channels_file_and_memory(tmp_path):
    clock = FakeClock(utc(2026, 3, 1, 7, 0))
    store = ScheduleStore(tmp_path / "sched.db", clock=clock)
    store.save(
        Job(
            id="j",
            name="j",
            prompt="p",
            schedule="every 1 hour",
            channels=("console", "file", "memory"),
        )
    )
    remembered = []

    class FakeMemory:
        def remember(self, fact: str):
            remembered.append(fact)

    sched = Scheduler(
        store,
        lambda job: "channel output",
        clock,
        memory=FakeMemory(),
        outbox_dir=tmp_path / "out",
    )
    outcome = sched.run_job("j", manual=True)
    assert outcome.status == "ok"
    assert outcome.channels["file"] and "appended" in outcome.channels["file"]
    assert outcome.channels["memory"] == "remembered"
    lines = (tmp_path / "out" / "j.jsonl").read_text().strip().splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["output"] == "channel output"
    assert remembered == ["[scheduled:j] channel output"]


def test_disabled_job_cannot_run_unless_manual_flag_and_unknown_job(tmp_path):
    clock = FakeClock(utc(2026, 3, 1, 7, 0))
    store = ScheduleStore(tmp_path / "sched.db", clock=clock)
    store.save(Job(id="j", name="j", prompt="p", schedule="every 1 minute", enabled=False))
    sched = Scheduler(store, lambda job: "x", clock)
    skipped = sched.run_job("j")
    assert skipped.status == "skipped" and skipped.skipped_reason == "disabled"
    assert store.runs("j") == []
    with pytest.raises(ScheduleError, match="unknown job"):
        sched.run_job("missing")


def test_ensure_declared_upserts_and_preserves_runtime_state(tmp_path):
    clock = FakeClock(utc(2026, 3, 1, 7, 0))
    store = ScheduleStore(tmp_path / "sched.db", clock=clock)
    store.save(Job(id="j", name="j", prompt="old", schedule="every 1 hour", channels=("file",)))
    Scheduler(store, lambda job: "out", clock).run_job("j", manual=True)

    raw = {
        "schedules": {
            "enabled": True,
            "jobs": [
                {"name": "j", "schedule": "every 30 minutes", "prompt": "new prompt", "channels": ["console"]},
                {"name": "fresh", "schedule": "daily 05:00", "prompt": "new job"},
            ],
        }
    }
    saved = ensure_declared(store, raw)
    by_id = {job.id: job for job in saved}
    assert by_id["j"].prompt == "new prompt"
    assert by_id["j"].schedule == "every 30 minutes"
    assert by_id["j"].run_count == 1  # runtime stats preserved
    assert by_id["j"].last_status == "ok"
    assert by_id["fresh"].run_count == 0
    assert store.get("j").next_run > clock.now()


def test_declared_jobs_from_config_validates():
    assert declared_jobs_from_config({"schedules": {"enabled": False, "jobs": []}}) == []
    declared = declared_jobs_from_config(
        {
            "schedules": {
                "enabled": True,
                "jobs": [
                    {"name": "a", "schedule": "daily 06:00", "prompt": "p", "channels": ["file", "memory"]}
                ],
            }
        }
    )
    assert [job.id for job in declared] == ["a"]
    assert declared[0].channels == ("file", "memory")
    with pytest.raises(ScheduleError, match="needs a prompt"):
        declared_jobs_from_config(
            {"schedules": {"enabled": True, "jobs": [{"name": "x", "schedule": "daily 06:00"}]}}
        )
    with pytest.raises(ScheduleError, match="bad schedule|unrecognised schedule"):
        declared_jobs_from_config(
            {"schedules": {"enabled": True, "jobs": [{"name": "x", "schedule": "nonsense", "prompt": "p"}]}}
        )
    with pytest.raises(ScheduleError, match="unknown channels"):
        declared_jobs_from_config(
            {
                "schedules": {
                    "enabled": True,
                    "jobs": [{"name": "x", "schedule": "daily 06:00", "prompt": "p", "channels": ["sms"]}],
                }
            }
        )


def test_cli_add_list_run_cancel_with_digest_runner(tmp_path, capsys):
    preset = tmp_path / "digest.yaml"
    install_preset("morning-digest-mac", preset)
    db = tmp_path / "sched.db"

    assert cli.main([
        "schedule", "add", "--name", "cli-digest", "--schedule", "daily 07:30",
        "--prompt", "digest it", "--runner", "digest", "--channels", "console,file",
        "--db", str(db),
    ]) == 0
    listed = cli.main(["schedule", "list", "--json", "--db", str(db)])
    assert listed == 0
    capsys.readouterr()  # discard the "added ..." line from the add command
    assert cli.main(["schedule", "list", "--json", "--db", str(db)]) == 0
    jobs = json.loads(capsys.readouterr().out)
    assert len(jobs) == 1 and jobs[0]["id"] == "cli-digest" and jobs[0]["enabled"] is True

    assert cli.main([
        "schedule", "run", "cli-digest", "--config", str(preset), "--db", str(db),
    ]) == 0
    out = capsys.readouterr().out
    assert "ok (" in out and "Morning digest" in out

    status = cli.main(["schedule", "status", "cli-digest", "--json", "--db", str(db)])
    assert status == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["job"]["run_count"] == 1
    assert payload["job"]["last_status"] == "ok"
    assert len(payload["runs"]) == 1

    assert cli.main(["schedule", "cancel", "cli-digest", "--db", str(db)]) == 0
    assert "cancelled" in capsys.readouterr().out
    assert cli.main(["schedule", "list", "--json", "--db", str(db)]) == 0
    jobs = json.loads(capsys.readouterr().out)
    assert jobs[0]["enabled"] is False

    assert cli.main(["schedule", "enable", "cli-digest", "--db", str(db)]) == 0
    capsys.readouterr()  # discard the "enabled ..." line
    assert cli.main(["schedule", "list", "--json", "--db", str(db)]) == 0
    assert json.loads(capsys.readouterr().out)[0]["enabled"] is True


def test_cli_add_validates_schedule_and_channels(tmp_path, capsys):
    db = tmp_path / "sched.db"
    assert cli.main([
        "schedule", "add", "--name", "bad", "--schedule", "nonsense", "--prompt", "p", "--db", str(db),
    ]) == 1
    assert "error:" in capsys.readouterr().err
    assert cli.main([
        "schedule", "add", "--name", "bad2", "--schedule", "daily 07:00", "--prompt", "p",
        "--channels", "sms", "--db", str(db),
    ]) == 1
    assert "unknown channels" in capsys.readouterr().err
    assert cli.main(["schedule", "status", "missing", "--db", str(db)]) == 1
    assert "unknown job" in capsys.readouterr().err