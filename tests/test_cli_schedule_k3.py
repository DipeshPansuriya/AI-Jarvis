"""Row 2399 (lane K3): `jarvis schedule add --when`, `parse`, `delete`, status. Temp DB, no real ~/.jarvis."""

import json

from jarvis import cli, scheduler


def run(args, capsys):
    code = cli.main(args)
    out = capsys.readouterr()
    return code, out.out, out.err


def test_parse_shows_the_echo(capsys, monkeypatch):
    monkeypatch.setenv("TZ", "Asia/Kolkata")
    code, out, _ = run(["schedule", "parse", "every weekday at 9"], capsys)
    assert code == 0 and "Understood: Every weekday at 9:00 AM (your local time)" in out and "0 9 * * 1-5" in out


def test_parse_refuses_unclear_input(capsys):
    code, _, err = run(["schedule", "parse", "banana"], capsys)
    assert code == 1 and "did not understand" in err


def test_add_when_preview_saves_nothing(tmp_path, capsys):
    db = tmp_path / "s.db"
    code, out, _ = run(["schedule", "add", "--name", "n", "--when", "roz subah 8 baje", "--prompt", "p", "--db", str(db), "--preview"], capsys)
    assert code == 0 and "Understood" in out and "nothing was saved" in out
    assert scheduler.ScheduleStore(db).list_jobs() == []


def test_add_when_without_yes_refuses_in_a_script(tmp_path, capsys, monkeypatch):
    db = tmp_path / "s.db"
    monkeypatch.setattr("sys.stdin", type("S", (), {"isatty": lambda self: False})())
    code, _, err = run(["schedule", "add", "--name", "n", "--when", "every 2 hours", "--prompt", "p", "--db", str(db)], capsys)
    assert code == 1 and "--yes" in err
    assert scheduler.ScheduleStore(db).list_jobs() == []


def test_add_when_yes_saves_with_k3_defaults(tmp_path, capsys):
    db = tmp_path / "s.db"
    code, out, _ = run(["schedule", "add", "--name", "inbox", "--when", "every weekday at 9", "--prompt", "p",
                        "--db", str(db), "--yes", "--tz", "Asia/Kolkata"], capsys)
    assert code == 0
    job = scheduler.ScheduleStore(db).get("inbox")
    assert job.schedule == "0 9 * * 1-5" and job.tz == "Asia/Kolkata"
    assert job.missed == "skip" and job.max_attempts == 3  # new llm job: skip missed slots, retry twice


def test_digest_runner_defaults_to_catch_up_once(tmp_path, capsys):
    db = tmp_path / "s.db"
    run(["schedule", "add", "--name", "d", "--schedule", "daily 07:30", "--prompt", "p", "--runner", "digest", "--db", str(db)], capsys)
    job = scheduler.ScheduleStore(db).get("d")
    assert job.missed == "run_once" and job.tz == "local"


def test_add_needs_when_or_schedule(tmp_path, capsys):
    code, _, err = run(["schedule", "add", "--name", "n", "--prompt", "p", "--db", str(tmp_path / "s.db")], capsys)
    assert code == 2 and "--when" in err
    code, _, err = run(["schedule", "add", "--name", "n", "--prompt", "p", "--db", str(tmp_path / "s.db"),
                        "--when", "daily 07:30", "--schedule", "daily 08:00", "--yes"], capsys)
    assert code == 2


def test_bad_zone_is_a_clean_error(tmp_path, capsys):
    code, _, err = run(["schedule", "add", "--name", "n", "--schedule", "daily 07:30", "--prompt", "p",
                        "--db", str(tmp_path / "s.db"), "--tz", "Mars/Base"], capsys)
    assert code == 1 and "time zone" in err


def test_status_describes_a_cron_job_and_delete_removes_it(tmp_path, capsys):
    db = tmp_path / "s.db"
    run(["schedule", "add", "--name", "j", "--schedule", "daily 07:30", "--prompt", "p", "--db", str(db), "--tz", "UTC"], capsys)
    code, out, _ = run(["schedule", "status", "j", "--db", str(db)], capsys)
    assert code == 0 and "Every day at 7:30 AM (UTC)" in out and "catch-up: skip" in out
    code, out, _ = run(["schedule", "delete", "j", "--db", str(db)], capsys)
    assert code == 0 and "deleted j" in out
    assert scheduler.ScheduleStore(db).get("j") is None
    code, _, err = run(["schedule", "delete", "j", "--db", str(db)], capsys)
    assert code == 1
