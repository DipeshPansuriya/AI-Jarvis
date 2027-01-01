"""Idle and startup triggers for the scheduler (ledger row 2352 item 6). Config-gated, fake clock."""

import subprocess
from datetime import UTC, datetime

import pytest

from jarvis import cli
from jarvis.scheduler import (
    FakeClock,
    IdleSchedule,
    Job,
    ScheduleError,
    Scheduler,
    ScheduleStore,
    StartupSchedule,
    parse_schedule,
    system_idle_seconds,
)

START = datetime(2026, 3, 1, 12, 0, tzinfo=UTC)


def make(tmp_path, enabled=True):
    clock = FakeClock(START)
    store = ScheduleStore(tmp_path / "s.db", clock=clock)
    ran = []
    sched = Scheduler(store, lambda job: ran.append(job.id) or f"ran {job.id}", clock,
                      outbox_dir=tmp_path / "out", triggers_enabled=enabled)
    return sched, store, clock, ran


def add(store, id, schedule, enabled=True):
    return store.save(Job(id=id, name=id, prompt="do it", schedule=schedule, enabled=enabled, channels=("file",)))


def test_parse_trigger_schedules():
    assert isinstance(parse_schedule("on startup"), StartupSchedule)
    idle = parse_schedule("when idle 10 minutes")
    assert isinstance(idle, IdleSchedule) and idle.seconds == 600
    assert parse_schedule("when idle 90 seconds").seconds == 90
    assert parse_schedule("on startup").next_run(START) is None
    for bad in ("when idle", "when idle ten minutes", "when idle 0 minutes", "on shutdown"):
        with pytest.raises(ScheduleError):
            parse_schedule(bad)


def test_trigger_jobs_have_no_clock_time_and_are_never_due(tmp_path):
    sched, store, clock, ran = make(tmp_path)
    job = add(store, "boot", "on startup")
    assert job.next_run_at == "" and job.to_dict()["schedule_label"] == "on startup"
    clock.advance(10 * 86400)
    assert sched.tick() == [] and ran == []


def test_startup_jobs_run_once_per_scheduler(tmp_path):
    sched, store, _, ran = make(tmp_path)
    add(store, "boot", "on startup")
    add(store, "off", "on startup", enabled=False)
    add(store, "timed", "every 5 minutes")
    outcomes = sched.run_startup()
    assert [o.job.id for o in outcomes] == ["boot"] and ran == ["boot"]
    assert sched.run_startup() == [] and ran == ["boot"]
    assert store.get("boot").run_count == 1


def test_idle_job_fires_once_per_idle_period_and_rearms(tmp_path):
    sched, store, _, ran = make(tmp_path)
    add(store, "tidy", "when idle 10 minutes")
    assert sched.tick(idle_seconds=60) == [] and ran == []
    assert [o.job.id for o in sched.tick(idle_seconds=601)] == ["tidy"]
    assert sched.tick(idle_seconds=900) == []       # same idle stretch: no repeat
    assert sched.tick(idle_seconds=5) == []         # user came back: re-arm
    assert [o.job.id for o in sched.tick(idle_seconds=700)] == ["tidy"]
    assert ran == ["tidy", "tidy"]


def test_idle_none_means_unknown_and_never_fires(tmp_path):
    sched, store, _, ran = make(tmp_path)
    add(store, "tidy", "when idle 1 minutes")
    assert sched.tick() == [] and sched.tick(idle_seconds=None) == [] and ran == []


def test_triggers_are_off_unless_enabled_but_manual_run_still_works(tmp_path):
    sched, store, _, ran = make(tmp_path, enabled=False)
    add(store, "boot", "on startup")
    add(store, "tidy", "when idle 1 minutes")
    assert sched.run_startup() == [] and sched.tick(idle_seconds=9999) == [] and ran == []
    outcome = sched.run_job("boot", manual=True)
    assert outcome.status == "ok" and ran == ["boot"]
    assert store.get("boot").next_run_at == ""  # no bogus clock time after a run


def test_cancelled_idle_job_does_not_fire(tmp_path):
    sched, store, _, ran = make(tmp_path)
    add(store, "tidy", "when idle 1 minutes")
    store.cancel("tidy")
    assert sched.tick(idle_seconds=600) == [] and ran == []


def test_system_idle_seconds_parses_ioreg_and_fails_soft():
    out = '    | |   "HIDIdleTime" = 4500000000\n'
    ok = lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=out, stderr="")  # noqa: E731
    assert system_idle_seconds(run=ok) == 4.5
    junk = lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout="nothing", stderr="")  # noqa: E731
    assert system_idle_seconds(run=junk) is None

    def boom(*a, **k):
        raise FileNotFoundError("ioreg")

    assert system_idle_seconds(run=boom) is None


def test_cli_daemon_once_honours_the_config_gate(tmp_path, monkeypatch, capsys, cfg):
    import copy

    import yaml

    monkeypatch.setenv("JARVIS_USER_CONFIG", str(tmp_path / "none.yaml"))
    db = str(tmp_path / "d.db")
    ScheduleStore(db).save(Job(id="boot", name="boot", prompt="p", schedule="on startup", channels=("console",)))
    monkeypatch.setattr("jarvis.scheduler.make_runner", lambda *a, **k: (lambda job: "BOOT-RAN"))

    def config(enabled):
        raw = copy.deepcopy(cfg.raw)
        raw["schedules"] = {"enabled": True, "triggers": {"enabled": enabled}, "jobs": []}
        path = tmp_path / f"c-{enabled}.yaml".replace("'", "")
        path.write_text(yaml.safe_dump(raw))
        return str(path)

    assert cli.main(["schedule", "daemon", "--once", "--db", db, "--config", config(False)]) == 0
    assert "BOOT-RAN" not in capsys.readouterr().out
    assert cli.main(["schedule", "daemon", "--once", "--db", db, "--config", config("false")]) == 0
    assert "BOOT-RAN" not in capsys.readouterr().out  # quoted "false" must not enable triggers
    assert cli.main(["schedule", "daemon", "--once", "--db", db, "--config", config(True)]) == 0
    assert "BOOT-RAN" in capsys.readouterr().out


def test_n2_clock_job_edited_into_trigger_never_fires_by_clock(tmp_path):
    sched, store, clock, ran = make(tmp_path, enabled=False)
    job = add(store, "j", "every 1 minutes")
    assert job.next_run_at != ""
    job.schedule = "on startup"
    saved = store.save(job)
    assert saved.next_run_at == ""
    later = datetime(2026, 3, 1, 14, 0, tzinfo=UTC)
    assert sched.tick(now=later) == [] and ran == []
    job.schedule = "when idle 2 minutes"
    assert store.save(job).next_run_at == ""


def test_n2_due_jobs_skips_trigger_rows_even_with_stale_next_run(tmp_path):
    sched, store, _, ran = make(tmp_path, enabled=False)
    add(store, "j", "on startup")
    store.set_next_run("j", datetime(2026, 1, 1, tzinfo=UTC))  # hostile stale value
    assert store.due_jobs(datetime(2026, 3, 2, tzinfo=UTC)) == []
    assert sched.tick(now=datetime(2026, 3, 2, tzinfo=UTC)) == [] and ran == []
