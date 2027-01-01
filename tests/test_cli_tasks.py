"""`jarvis tasks ...` (row 2398)."""

import csv
import io
import json
import os
import stat
from datetime import datetime, timedelta

import pytest

from jarvis import cli_tasks


@pytest.fixture()
def run(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("TZ", "UTC")
    db = str(tmp_path / "tasks.db")
    rdb = str(tmp_path / "reminders.db")

    def _run(*argv, stdin=None):
        if stdin is not None:
            monkeypatch.setattr("sys.stdin", io.StringIO(stdin))
        code = cli_tasks.main(["--db", db, "--reminders-db", rdb, *argv])
        out = capsys.readouterr()
        return code, out.out, out.err

    return _run


def future(days=1):
    return (datetime.now() + timedelta(days=days)).replace(hour=9, minute=0, second=0, microsecond=0).isoformat(timespec="minutes")


def test_add_list_done_round_trip(run):
    code, out, _ = run("add", "Buy milk", "--priority", "high", "--tag", "shop")
    assert code == 0 and "added" in out and "#1" in out
    code, out, _ = run("list")
    assert "Buy milk" in out and "high" in out
    code, out, _ = run("done", "milk")
    assert code == 0 and "done" in out
    assert "no tasks" in run("list")[1].lower()
    assert "Buy milk" in run("list", "--all")[1]


def test_add_with_due_sets_a_reminder_unless_declined(run):
    _, out, _ = run("add", "Call mum", "--due", future())
    assert "reminder" in out
    _, out, _ = run("add", "Quiet one", "--due", future(), "--no-remind")
    assert "reminder" not in out


def test_due_can_be_plain_words(run):
    code, out, _ = run("add", "Pay rent", "--due", "tomorrow at 5pm")
    assert code == 0 and "tomorrow 5:00 PM" in out


def test_json_output(run):
    run("add", "A")
    code, out, _ = run("list", "--json")
    data = json.loads(out)
    assert code == 0 and data[0]["title"] == "A" and data[0]["status"] == "todo"


def test_errors_are_one_clean_line(run):
    code, out, err = run("add", "")
    assert code == 1 and err.startswith("error:") and "Traceback" not in err
    code, _, err = run("done", "zebra")
    assert code == 1 and "could not find" in err
    code, _, err = run("add", "x", "--due", "not a date")
    assert code == 1 and err.startswith("error:")


def test_snooze_by_minutes(run):
    run("add", "Report")
    code, out, _ = run("snooze", "report", "--minutes", "90")
    assert code == 0 and "snoozed" in out
    code, _, err = run("snooze", "report")
    assert code == 1 and "error" in err


def test_delete_needs_yes_then_undo(run):
    run("add", "Temp")
    code, out, err = run("delete", "temp")  # no --yes and no terminal answer
    assert code == 1 and "confirm" in (out + err).lower()
    assert "Temp" in run("list")[1]
    code, out, _ = run("delete", "temp", "--yes")
    assert code == 0 and "deleted" in out and "undo" in out.lower()
    assert "no tasks" in run("list")[1].lower()
    code, out, _ = run("undo")
    assert code == 0 and "restored" in out and "Temp" in run("list")[1]


def test_delete_accepts_a_typed_yes(run):
    run("add", "Temp")
    code, out, _ = run("delete", "temp", stdin="y\n")
    assert code == 0 and "deleted" in out


def test_export_json_csv_and_stdout(run, tmp_path):
    run("add", "Alpha, one", "--notes", "n1")
    out_file = tmp_path / "out.json"
    code, out, _ = run("export", str(out_file))
    assert code == 0 and stat.S_IMODE(os.stat(out_file).st_mode) == 0o600
    assert json.loads(out_file.read_text())["tasks"][0]["title"] == "Alpha, one"
    csv_file = tmp_path / "out.csv"
    run("export", str(csv_file))
    assert list(csv.DictReader(io.StringIO(csv_file.read_text())))[0]["notes"] == "n1"
    code, out, _ = run("export", "-", "--format", "json")
    assert json.loads(out)["tasks"]
    code, _, err = run("export", str(tmp_path / "x.txt"))
    assert code == 1 and "error" in err


def test_import_reminders_leaves_them_alone(run, tmp_path):
    from jarvis.reminders import ReminderStore

    rem = ReminderStore(tmp_path / "reminders.db")
    rem.add("stand up", datetime.now() + timedelta(days=2))
    rem.close()
    code, out, _ = run("import-reminders")
    assert code == 0 and "1" in out
    assert "stand up" in run("list")[1]
    assert "0" in run("import-reminders")[1]
    rem = ReminderStore(tmp_path / "reminders.db")
    assert len(rem.list_pending()) == 1
    rem.close()


def test_history(run):
    run("add", "Log me")
    run("done", "log me")
    code, out, _ = run("history", "#1")
    assert code == 0 and "created" in out and "completed" in out


def test_wired_into_the_main_cli(tmp_path, monkeypatch, capsys):
    from jarvis import cli

    monkeypatch.setenv("TZ", "UTC")
    monkeypatch.setenv("JARVIS_TASKS_DB", str(tmp_path / "t.db"))
    code = cli.main(["tasks", "--reminders-db", str(tmp_path / "r.db"), "add", "From main"])
    assert code == 0 and "added" in capsys.readouterr().out
    assert cli.main(["tasks", "--reminders-db", str(tmp_path / "r.db"), "list"]) == 0
