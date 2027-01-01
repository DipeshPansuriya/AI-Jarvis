"""C-OJ-16: ready-made local jobs; nothing is scheduled until the user adds it."""

from datetime import datetime, timedelta

import pytest
import yaml

from jarvis import builtin_jobs, cli, scheduler
from jarvis.desktop_control import CommandResult
from jarvis.reminders import ReminderStore
from jarvis.tasks import TaskStore

IDS = ("daily-summary", "week-ahead", "weekly-health")


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("JARVIS_TASKS_DB", raising=False)


@pytest.fixture
def notes(monkeypatch):
    seen = []
    monkeypatch.setattr(builtin_jobs, "notify", lambda title, body: seen.append((title, body)))
    return seen


def _cfg(tmp_path):
    return {"tools": {"tasks_db": str(tmp_path / "t.db"), "reminders_db": str(tmp_path / "r.db")}}


def test_presets_are_listed_off_by_default_local_and_quiet_at_night():
    assert set(IDS) <= set(scheduler.builtin_jobs())
    for job_id in IDS:
        job = scheduler.builtin_job(job_id)
        assert (job.enabled, job.runner, job.missed) == (False, "callable", "run_once")
        assert job.prompt in scheduler.CALLABLE_TARGETS
        assert job.in_quiet_hours(datetime(2030, 1, 1, 23, 30).astimezone())


def test_add_builtin_cli_saves_only_what_was_asked(tmp_path, capsys):
    db = tmp_path / "s.db"
    assert cli.main(["schedule", "add-builtin", "--list"]) == 0
    listing = capsys.readouterr().out
    assert all(job_id in listing for job_id in IDS)
    assert scheduler.ScheduleStore(db).list_jobs() == []
    assert cli.main(["schedule", "add-builtin", "daily-summary", "--db", str(db)]) == 0
    assert [(j.id, j.enabled) for j in scheduler.ScheduleStore(db).list_jobs()] == [("daily-summary", False)]


def test_daily_summary(tmp_path, notes):
    now = datetime.now().astimezone().replace(hour=9, minute=0, second=0, microsecond=0)
    tasks = TaskStore(tmp_path / "t.db")
    tasks.add("File the report", due=now - timedelta(days=2), now=now)
    tasks.add("Buy milk", now=now)
    reminders = ReminderStore(tmp_path / "r.db")
    reminders.add("Call mum", now.replace(tzinfo=None) + timedelta(hours=3))
    reminders.add("pasta", now.replace(tzinfo=None) + timedelta(hours=1), kind="timer")
    reminders.add("Next month", now.replace(tzinfo=None) + timedelta(days=30))
    out = builtin_jobs.daily_summary(_cfg(tmp_path), now=now)
    assert "Open tasks: 2 (1 overdue)" in out and "File the report" in out and "Buy milk" in out
    assert "Call mum" in out and "pasta" not in out and "Next month" not in out
    assert notes == [("Jarvis daily summary", "2 open tasks (1 overdue), 1 reminder today")]
    ahead = builtin_jobs.week_ahead(_cfg(tmp_path), now=now)
    assert "Call mum" in ahead and "Next month" not in ahead


def test_summary_with_no_data_creates_no_files(tmp_path, notes):
    out = builtin_jobs.daily_summary(_cfg(tmp_path), now=datetime.now().astimezone())
    assert "Open tasks: 0" in out and not (tmp_path / "t.db").exists() and not (tmp_path / "r.db").exists()


def test_weekly_health(notes):
    outputs = {"pmset": "Now drawing from 'Battery Power'\n -InternalBattery-0\t81%; discharging;",
               "system_profiler": "  Cycle Count: 212\n  Condition: Normal\n  Maximum Capacity: 91%\n"}
    calls = []

    def runner(argv, timeout):
        calls.append(argv[0])
        return CommandResult(argv, 0, stdout=outputs[argv[0]])

    out = builtin_jobs.weekly_health({}, runner=runner, disk_usage=lambda p: (500 * 10**9, 470 * 10**9, 30 * 10**9))
    assert "30 GB free of 500 GB" in out and "low" in out
    assert "81%" in out and "Condition: Normal" in out and "212" in out and "91%" in out
    assert calls == ["pmset", "system_profiler"] and notes[0][0] == "Jarvis health check"


def test_weekly_health_survives_failed_probes_and_notification(monkeypatch):
    def boom(*_a):
        raise OSError("no")

    monkeypatch.setattr(builtin_jobs, "notify", boom)
    out = builtin_jobs.weekly_health({}, runner=lambda a, t: CommandResult(a, 1), disk_usage=boom)
    assert "Disk: could not read" in out and "Battery: could not read" in out


def test_runner_reads_the_config_file_and_runs_the_preset(tmp_path, notes, monkeypatch):
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(_cfg(tmp_path)))
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(tmp_path / "none.yaml"))
    out = scheduler.make_runner(path)(scheduler.builtin_job("daily-summary"))
    assert "Open tasks: 0" in out
