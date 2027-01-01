"""Row 2405 (lane Z1): scheduler `callable` runner + built-in jobs (K4 weekly learning tidy-up).

Temp DB only: nothing is created in the real ~/.jarvis/scheduler.db.
"""

import pytest

from jarvis import cli, learning, scheduler


def run(args, capsys):
    code = cli.main(args)
    out = capsys.readouterr()
    return code, out.out, out.err


def test_callable_is_a_known_runner_and_target_must_be_allowlisted():
    assert "callable" in scheduler.RUNNERS
    ok = scheduler.Job(id="x", name="x", prompt="jarvis.learning:consolidate_job", schedule="30 3 * * 0", runner="callable")
    scheduler._validate_job(ok)
    for evil in ("os:system", "jarvis.learning:__import__", "subprocess:run", ""):
        bad = scheduler.Job(id="x", name="x", prompt=evil, schedule="30 3 * * 0", runner="callable")
        with pytest.raises(scheduler.ScheduleError):
            scheduler._validate_job(bad)


def test_builtin_job_from_the_k4_spec_is_disabled_by_default():
    assert learning.CONSOLIDATE_JOB["id"] in scheduler.builtin_jobs()
    job = scheduler.builtin_job("learning-consolidate")
    assert job.id == "learning-consolidate" and job.schedule == "30 3 * * 0" and job.runner == "callable"
    assert job.prompt == "jarvis.learning:consolidate_job" and job.enabled is False
    assert scheduler.builtin_job("learning-consolidate", enabled=True).enabled is True
    with pytest.raises(scheduler.ScheduleError):
        scheduler.builtin_job("no-such-job")


def test_make_runner_dispatches_callable_to_the_target(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(learning, "consolidate_job", lambda raw=None: seen.append(raw) or "Tidied what I learned: ok")
    runner = scheduler.make_runner(tmp_path / "missing.yaml")
    out = runner(scheduler.builtin_job("learning-consolidate"))
    assert out == "Tidied what I learned: ok" and len(seen) == 1 and isinstance(seen[0], dict)


def test_callable_runner_refuses_a_target_that_is_not_allowlisted(tmp_path):
    runner = scheduler.make_runner(tmp_path / "missing.yaml")
    job = scheduler.Job(id="x", name="x", prompt="os:system", schedule="every 1 hour", runner="callable")
    with pytest.raises(scheduler.ScheduleError):
        runner(job)


def test_add_builtin_saves_disabled_and_is_idempotent(tmp_path, capsys):
    db = tmp_path / "s.db"
    code, out, _ = run(["schedule", "add-builtin", "learning-consolidate", "--db", str(db)], capsys)
    assert code == 0 and "learning-consolidate" in out and "disabled" in out
    job = scheduler.ScheduleStore(db).get("learning-consolidate")
    assert job is not None and job.enabled is False and job.runner == "callable"
    code, out, _ = run(["schedule", "add-builtin", "learning-consolidate", "--enable", "--db", str(db)], capsys)
    assert code == 0 and "already" in out  # an existing job is never overwritten
    assert scheduler.ScheduleStore(db).get("learning-consolidate").enabled is False


def test_add_builtin_enable_flag_and_list_and_unknown(tmp_path, capsys):
    db = tmp_path / "s.db"
    code, out, _ = run(["schedule", "add-builtin", "--list"], capsys)
    assert code == 0 and "learning-consolidate" in out and "Tidy what I learned" in out
    code, out, _ = run(["schedule", "add-builtin", "learning-consolidate", "--enable", "--db", str(db)], capsys)
    assert code == 0 and scheduler.ScheduleStore(db).get("learning-consolidate").enabled is True
    code, _, err = run(["schedule", "add-builtin", "nope", "--db", str(db)], capsys)
    assert code == 1 and "nope" in err
    code, _, err = run(["schedule", "add-builtin", "--db", str(db)], capsys)
    assert code == 2


def test_nothing_is_registered_by_default(tmp_path):
    store = scheduler.ScheduleStore(tmp_path / "s.db")
    assert store.list_jobs() == []
