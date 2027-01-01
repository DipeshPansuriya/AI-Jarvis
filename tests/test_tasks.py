"""Task store: CRUD, due dates, recurrence (tz/DST), soft delete + undo, history, migration, export (row 2398)."""

import csv
import io
import json
import os
import sqlite3
import stat
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from jarvis import tasks
from jarvis.tasks import TaskError, TaskStore

FIXTURES = Path(__file__).resolve().parent / "fixtures"
NOW = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
KOLKATA = ZoneInfo("Asia/Kolkata")
NEW_YORK = ZoneInfo("America/New_York")


@pytest.fixture()
def store(tmp_path):
    s = TaskStore(tmp_path / "tasks.db")
    yield s
    s.close()


def test_new_db_is_private_wal_and_versioned(tmp_path):
    path = tmp_path / "sub" / "tasks.db"
    s = TaskStore(path)
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert s.conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
    assert s.conn.execute("PRAGMA user_version").fetchone()[0] == tasks.SCHEMA_VERSION
    s.close()


def test_add_get_and_defaults(store):
    t = store.add("  Buy milk  ", now=NOW)
    assert t.id == 1 and t.title == "Buy milk" and t.status == "todo" and t.priority == "normal"
    assert t.source == "ui" and t.tags == [] and t.due is None and t.linked_reminder_id is None
    assert store.get(1).title == "Buy milk"
    assert store.get(99) is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"title": ""},
        {"title": "   "},
        {"title": "x" * 300},
        {"title": "ok", "priority": "huge"},
        {"title": "ok", "status": "weird"},
        {"title": "ok", "recurrence": "hourly", "due": "2026-12-20T09:00"},
        {"title": "ok", "recurrence": "daily"},  # recurrence needs a due date
        {"title": "ok", "source": "alien"},
        {"title": "ok", "due": "not a date"},
    ],
)
def test_validation_rejects_bad_input(store, kwargs):
    with pytest.raises(TaskError):
        store.add(**kwargs)
    assert store.list(include_done=True) == []


def test_secrets_redacted_in_title_notes_tags(store):
    t = store.add(
        "call bank, my password is hunter2xyz",
        notes="token=abcdef123456 and sk-abcdefghijklmnopqrstuvwx",
        tags=["api_key=zzzzzzzz"],
        now=NOW,
    )
    blob = json.dumps(t.to_dict())
    assert "hunter2xyz" not in blob and "abcdef123456" not in blob and "sk-abcdefghijkl" not in blob
    assert "zzzzzzzz" not in blob
    raw = store.conn.execute("SELECT title, notes, tags FROM tasks").fetchone()
    assert "hunter2xyz" not in "".join(raw)


def test_due_is_stored_utc_with_original_zone(store):
    t = store.add("Call mum", due="2026-12-20T09:00:00+05:30", now=NOW)
    assert t.due_utc == "2026-12-20T03:30:00+00:00"
    assert t.due.utcoffset() == timedelta(hours=5, minutes=30)
    t2 = store.add("Zoned", due=datetime(2026, 12, 20, 9, 0, tzinfo=NEW_YORK), now=NOW)
    assert t2.due_tz == "America/New_York" and t2.due_utc == "2026-12-20T14:00:00+00:00"
    assert t2.due.hour == 9  # shown back in the original wall clock


def test_naive_due_means_local_time(store, monkeypatch):
    monkeypatch.setenv("TZ", "Asia/Kolkata")
    t = store.add("Local", due="2026-12-20T09:00", now=NOW)
    assert t.due_utc == "2026-12-20T03:30:00+00:00" and t.due_tz == "Asia/Kolkata"


def test_date_only_due_is_all_day_end_of_day(store, monkeypatch):
    monkeypatch.setenv("TZ", "Asia/Kolkata")
    t = store.add("Renew", due="2026-12-20", now=NOW)
    assert t.due_all_day is True
    assert t.due.hour == 23 and t.due.minute == 59 and t.due.day == 20


def test_update_fields_and_history(store):
    t = store.add("Draft", now=NOW)
    u = store.update(t.id, title="Draft report", priority="high", notes="for Sam", tags=["Work", "work", "q4"], now=NOW)
    assert (u.title, u.priority, u.notes, u.tags) == ("Draft report", "high", "for Sam", ["work", "q4"])
    kinds = [e["kind"] for e in store.events(t.id)]
    assert kinds == ["created", "updated"]
    assert "priority" in store.events(t.id)[-1]["detail"]
    with pytest.raises(TaskError):
        store.update(t.id, priority="nope")
    with pytest.raises(TaskError):
        store.update(t.id, bogus="x")
    with pytest.raises(TaskError):
        store.update(999, title="x")


def test_update_clears_due_and_checks_recurrence(store):
    t = store.add("Gym", due="2026-12-20T07:00+00:00", recurrence="daily", now=NOW)
    with pytest.raises(TaskError):
        store.update(t.id, due=None)  # still recurring
    u = store.update(t.id, due=None, recurrence=None, now=NOW)
    assert u.due is None and u.recurrence is None


def test_complete_and_reopen(store):
    t = store.add("One shot", now=NOW)
    done, nxt = store.complete(t.id, now=NOW)
    assert done.status == "done" and done.done_at and nxt is None
    again, _ = store.complete(t.id, now=NOW)  # idempotent
    assert again.status == "done"
    r = store.reopen(t.id, now=NOW)
    assert r.status == "todo" and r.done_at is None
    assert [e["kind"] for e in store.events(t.id)] == ["created", "completed", "reopened"]


def test_status_changes_doing_and_cancelled(store):
    t = store.add("Work", now=NOW)
    assert store.update(t.id, status="doing", now=NOW).status == "doing"
    assert store.update(t.id, status="cancelled", now=NOW).status == "cancelled"
    assert store.list() == []  # cancelled is hidden from the default list


# ---- recurrence ----


def test_daily_recurrence_spawns_next(store):
    t = store.add("Stand-up", due="2026-12-16T09:00:00+05:30", recurrence="daily", priority="high", tags=["work"], now=NOW)
    done, nxt = store.complete(t.id, now=NOW)  # NOW = 17:30 IST on 16th, so due 09:00 IST already passed
    assert done.status == "done"
    assert nxt is not None and nxt.id != t.id and nxt.status == "todo"
    assert nxt.due_utc == "2026-12-17T03:30:00+00:00"
    assert (nxt.title, nxt.priority, nxt.tags, nxt.recurrence) == ("Stand-up", "high", ["work"], "daily")
    kinds = [e["kind"] for e in store.events(nxt.id)]
    assert kinds == ["created"]
    assert "spawned" in store.events(t.id)[-1]["kind"]


def test_overdue_recurring_skips_missed_days(store):
    t = store.add("Pills", due="2026-12-10T08:00:00+00:00", recurrence="daily", now=NOW)
    _, nxt = store.complete(t.id, now=NOW)
    assert nxt.due_utc == "2026-12-17T08:00:00+00:00"  # first slot after now, no backlog


def test_weekly_and_weekdays(store):
    w = store.add("Review", due="2026-12-16T10:00:00+00:00", recurrence="weekly", now=NOW - timedelta(days=1))
    _, nxt = store.complete(w.id, now=NOW - timedelta(days=1))
    assert nxt.due_utc == "2026-12-23T10:00:00+00:00"
    fri = store.add("Standup", due="2026-12-18T10:00:00+00:00", recurrence="weekdays", now=NOW)
    _, nxt = store.complete(fri.id, now=NOW)
    assert nxt.due_utc == "2026-12-21T10:00:00+00:00"  # Fri -> Mon
    assert nxt.due.weekday() == 0


def test_monthly_clamps_to_month_end(store):
    t = store.add("Rent", due="2027-01-31T10:00:00+00:00", recurrence="monthly", now=NOW)
    _, nxt = store.complete(t.id, now=NOW)
    assert nxt.due_utc == "2027-02-28T10:00:00+00:00"


def test_recurrence_keeps_wall_clock_across_dst(store):
    # US clocks go forward on 2027-03-14: 09:00 New York stays 09:00 (13:00Z -> 13:00Z-1h)
    t = store.add("Call", due=datetime(2027, 3, 13, 9, 0, tzinfo=NEW_YORK), recurrence="daily", now=NOW)
    assert t.due_utc == "2027-03-13T14:00:00+00:00"
    _, nxt = store.complete(t.id, now=datetime(2027, 3, 13, 12, 0, tzinfo=timezone.utc))
    assert nxt.due_utc == "2027-03-14T13:00:00+00:00"
    assert nxt.due.hour == 9 and nxt.due_tz == "America/New_York"


def test_recurrence_into_dst_gap_lands_on_a_real_time(store):
    t = store.add("Early", due=datetime(2027, 3, 13, 2, 30, tzinfo=NEW_YORK), recurrence="daily", now=NOW)
    _, nxt = store.complete(t.id, now=datetime(2027, 3, 13, 12, 0, tzinfo=timezone.utc))
    # 02:30 on 14 Mar does not exist in New York; the result must be a valid instant on that day
    assert nxt.due.astimezone(NEW_YORK).date().isoformat() == "2027-03-14"


# ---- lists ----


def test_today_overdue_upcoming_and_snooze(store, monkeypatch):
    monkeypatch.setenv("TZ", "UTC")
    now = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
    over = store.add("late", due="2026-12-15T09:00+00:00", now=now)
    today = store.add("today", due="2026-12-16T18:00+00:00", now=now)
    soon = store.add("soon", due="2026-12-18T09:00+00:00", now=now)
    far = store.add("far", due="2027-02-01T09:00+00:00", now=now)
    anytime = store.add("anytime", now=now)
    done = store.add("done", due="2026-12-16T08:00+00:00", now=now)
    store.complete(done.id, now=now)
    assert [t.title for t in store.overdue(now)] == ["late"]
    assert [t.title for t in store.due_today(now)] == ["today"]
    assert [t.title for t in store.upcoming(now, days=7)] == ["soon"]
    assert {t.title for t in store.list()} == {"late", "today", "soon", "far", "anytime"}
    # snooze hides it from today/overdue until the time passes
    store.snooze(over.id, until=now + timedelta(hours=3), now=now)
    assert store.overdue(now) == []
    assert [t.title for t in store.overdue(now + timedelta(hours=4))] == ["late"]
    assert store.get(over.id).snooze_until


def test_snooze_by_minutes_and_validation(store):
    t = store.add("x", now=NOW)
    s = store.snooze(t.id, minutes=30, now=NOW)
    assert s.snooze_until == "2026-12-16T12:30:00+00:00"
    with pytest.raises(TaskError):
        store.snooze(t.id, now=NOW)
    with pytest.raises(TaskError):
        store.snooze(t.id, minutes=-5, now=NOW)
    with pytest.raises(TaskError):
        store.snooze(t.id, until=NOW - timedelta(hours=1), now=NOW)


def test_search_title_notes_tags(store):
    store.add("Buy milk", notes="semi skimmed", tags=["shop"], now=NOW)
    store.add("Book flight", notes="to Delhi", now=NOW)
    assert [t.title for t in store.search("milk")] == ["Buy milk"]
    assert [t.title for t in store.search("delhi")] == ["Book flight"]
    assert [t.title for t in store.search("shop")] == ["Buy milk"]
    assert store.search("zzz") == []
    assert store.search("100%_") == []  # LIKE wildcards are literal


def test_find_by_title_for_voice(store):
    store.add("Buy milk", now=NOW)
    store.add("Buy bread", now=NOW)
    assert store.find("milk").title == "Buy milk"
    with pytest.raises(TaskError):
        store.find("buy")  # two matches: ask which one
    with pytest.raises(TaskError):
        store.find("nothing")


# ---- delete / undo ----


def test_soft_delete_hides_and_restores(store):
    t = store.add("Temp", now=NOW)
    gone = store.delete(t.id, now=NOW)
    assert gone.deleted_at and store.get(t.id) is None and store.get(t.id, include_deleted=True)
    assert store.list() == [] and store.search("Temp") == []
    back = store.restore(t.id, now=NOW)
    assert back.deleted_at is None and store.get(t.id).title == "Temp"
    assert [e["kind"] for e in store.events(t.id)] == ["created", "deleted", "restored"]


def test_undo_last_delete_and_window(store):
    a = store.add("A", now=NOW)
    b = store.add("B", now=NOW)
    store.delete(a.id, now=NOW)
    store.delete(b.id, now=NOW + timedelta(minutes=1))
    assert store.undo_delete(now=NOW + timedelta(minutes=2)).title == "B"  # most recent first
    assert [t.title for t in store.deleted(now=NOW + timedelta(minutes=2))] == ["A"]
    late = NOW + timedelta(days=tasks.UNDO_WINDOW_DAYS, minutes=5)
    with pytest.raises(TaskError):
        store.restore(a.id, now=late)  # past the window
    assert store.get(a.id, include_deleted=True) is not None  # still on disk: nothing auto-purges


def test_purge_only_removes_expired_deleted_rows(store):
    a = store.add("A", now=NOW)
    keep = store.add("Keep", now=NOW)
    store.delete(a.id, now=NOW)
    assert store.purge_deleted(now=NOW + timedelta(days=1)) == 0
    assert store.purge_deleted(now=NOW + timedelta(days=tasks.UNDO_WINDOW_DAYS + 1)) == 1
    assert store.get(a.id, include_deleted=True) is None and store.get(keep.id)


def test_event_log_is_append_only(store):
    t = store.add("Log", now=NOW)
    with pytest.raises(sqlite3.DatabaseError):
        store.conn.execute("UPDATE task_events SET kind='x'")
    with pytest.raises(sqlite3.DatabaseError):
        store.conn.execute("DELETE FROM task_events")
    assert store.events(t.id)


# ---- migration / safety ----


def _v1_db(path):
    conn = sqlite3.connect(path)
    conn.executescript((FIXTURES / "tasks_v1.sql").read_text())
    conn.close()


def test_v1_file_upgrades_without_losing_rows(tmp_path):
    path = tmp_path / "tasks.db"
    _v1_db(path)
    s = TaskStore(path)
    assert s.conn.execute("PRAGMA user_version").fetchone()[0] == tasks.SCHEMA_VERSION
    rent = s.get(1)
    assert (rent.title, rent.notes, rent.priority, rent.recurrence, rent.tags, rent.source) == (
        "Pay rent", "bank app", "high", "monthly", ["money"], "voice")
    assert rent.due_utc == "2026-12-20T03:30:00+00:00" and rent.due_tz == "Asia/Kolkata"
    assert s.get(2).status == "done" and s.get(2).done_at
    assert [e["kind"] for e in s.events(1)] == ["created"]
    # new columns work on old rows
    s.delete(1, now=NOW)
    assert s.get(1) is None and s.get(1, include_deleted=True)
    # the old file was kept beside the new one
    backups = sorted(p.name for p in tmp_path.glob("tasks.db.bak-v1*"))
    assert backups
    assert stat.S_IMODE(os.stat(tmp_path / backups[0]).st_mode) == 0o600
    old = sqlite3.connect(tmp_path / backups[0])
    assert old.execute("SELECT count(*) FROM tasks").fetchone()[0] == 2
    old.close()
    s.close()


def test_reopening_is_a_no_op_and_keeps_data(tmp_path):
    path = tmp_path / "tasks.db"
    s = TaskStore(path)
    s.add("Keep me", now=NOW)
    s.close()
    s2 = TaskStore(path)
    assert [t.title for t in s2.list()] == ["Keep me"]
    assert not list(tmp_path.glob("tasks.db.bak-*"))  # no backup when nothing to migrate
    s2.close()


def test_newer_schema_is_refused_untouched(tmp_path):
    path = tmp_path / "tasks.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE tasks (id INTEGER)")
    conn.execute(f"PRAGMA user_version = {tasks.SCHEMA_VERSION + 5}")
    conn.commit()
    conn.close()
    with pytest.raises(TaskError, match="newer"):
        TaskStore(path)
    conn = sqlite3.connect(path)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == tasks.SCHEMA_VERSION + 5
    conn.close()


def test_failed_migration_rolls_back(tmp_path, monkeypatch):
    path = tmp_path / "tasks.db"
    _v1_db(path)

    def boom(conn):
        conn.execute("ALTER TABLE tasks ADD COLUMN half_done TEXT")
        raise RuntimeError("disk full")

    monkeypatch.setattr(tasks, "MIGRATIONS", [tasks.MIGRATIONS[0], boom])
    monkeypatch.setattr(tasks, "SCHEMA_VERSION", 2)
    with pytest.raises(TaskError):
        TaskStore(path)
    conn = sqlite3.connect(path)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == 1
    assert conn.execute("SELECT count(*) FROM tasks").fetchone()[0] == 2
    cols = [r[1] for r in conn.execute("PRAGMA table_info(tasks)")]
    assert "half_done" not in cols
    conn.close()


# ---- export / import ----


def test_export_json_and_csv(store):
    a = store.add("Alpha, with comma", notes='say "hi"', tags=["x", "y"], due="2026-12-20T09:00+00:00", now=NOW)
    store.add("Beta", now=NOW)
    store.delete(2, now=NOW)
    data = json.loads(store.export_json())
    assert data["version"] == tasks.SCHEMA_VERSION and len(data["tasks"]) == 2
    assert {t["title"] for t in data["tasks"]} == {"Alpha, with comma", "Beta"}
    assert any(t["deleted_at"] for t in data["tasks"])
    assert data["events"] and "kind" in data["events"][0]
    rows = list(csv.DictReader(io.StringIO(store.export_csv())))
    assert rows[0]["title"] == "Alpha, with comma" and rows[0]["notes"] == 'say "hi"'
    assert rows[0]["tags"] == "x;y" and rows[0]["id"] == str(a.id)


def test_csv_export_neutralises_formula_cells(store):
    store.add("=HYPERLINK(\"http://x\")", now=NOW)
    cell = list(csv.DictReader(io.StringIO(store.export_csv())))[0]["title"]
    assert cell.startswith("'")


def test_export_to_file_is_private(store, tmp_path):
    store.add("A", now=NOW)
    out = store.export_to(tmp_path / "out" / "tasks.json")
    assert stat.S_IMODE(os.stat(out).st_mode) == 0o600
    assert json.loads(out.read_text())["tasks"]
    csv_out = store.export_to(tmp_path / "tasks.csv")
    assert csv_out.read_text().startswith("id,")
    with pytest.raises(TaskError):
        store.export_to(tmp_path / "tasks.txt")


def test_import_reminders_is_idempotent_and_non_destructive(store, tmp_path):
    from jarvis.reminders import ReminderStore

    rem = ReminderStore(tmp_path / "reminders.db")
    r1 = rem.add("stand up", datetime(2027, 1, 1, 9, 0), "once")
    r2 = rem.add("water plants", datetime(2027, 1, 2, 9, 0), "interval", 86400)
    r3 = rem.add("old", datetime(2020, 1, 1, 9, 0))
    rem.mark_fired(r3)
    assert store.import_reminders(rem, now=NOW) == 2  # fired/cancelled ones are skipped
    assert store.import_reminders(rem, now=NOW) == 0  # second run adds nothing
    items = {t.title: t for t in store.list()}
    assert set(items) == {"stand up", "water plants"} and items["stand up"].linked_reminder_id == r1
    assert items["stand up"].source == "import"
    assert items["water plants"].recurrence == "daily"  # 86400s interval maps to daily
    assert len(rem.list_pending()) == 2  # reminders untouched
    assert {r.id for r in rem.list_all()} == {r1, r2, r3}
    rem.close()


# ---- formatting ----


def test_format_due_is_plain_english(monkeypatch):
    monkeypatch.setenv("TZ", "UTC")
    now = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
    f = tasks.format_due
    assert f(datetime(2026, 12, 16, 17, 0, tzinfo=timezone.utc), now) == "today 5:00 PM"
    assert f(datetime(2026, 12, 17, 9, 0, tzinfo=timezone.utc), now) == "tomorrow 9:00 AM"
    assert f(datetime(2026, 12, 15, 9, 0, tzinfo=timezone.utc), now).startswith("overdue")
    assert f(datetime(2026, 12, 25, 9, 0, tzinfo=timezone.utc), now) == "Fri 25 Dec 9:00 AM"
    assert f(datetime(2026, 12, 16, 23, 59, 59, tzinfo=timezone.utc), now, all_day=True) == "today"
    assert f(None, now) == ""


# ---- damaged rows and two writers ----


def test_one_damaged_row_does_not_break_the_lists(store, monkeypatch):
    monkeypatch.setenv("TZ", "UTC")
    store.add("good", due="2026-12-16T18:00+00:00", now=NOW)
    bad = store.add("bad", due="2026-12-16T19:00+00:00", now=NOW)
    store.conn.execute("UPDATE tasks SET due_utc='garbage', snooze_until='junk' WHERE id=?", (bad.id,))
    assert [t.title for t in store.due_today(NOW)] == ["good"]
    assert store.overdue(NOW) == [] and store.upcoming(NOW) == []
    assert {t.title for t in store.list()} == {"good", "bad"}
    t = store.get(bad.id)
    assert t.due is None and t.is_snoozed(NOW) is False
    done, nxt = store.complete(bad.id, now=NOW)
    assert done.status == "done" and nxt is None


def test_two_connections_can_write_the_same_file(tmp_path):
    import threading

    a = TaskStore(tmp_path / "tasks.db")
    b = TaskStore(tmp_path / "tasks.db")
    errors = []

    def work(s, tag):
        try:
            for i in range(25):
                s.add(f"{tag}{i}", now=NOW)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(s, tag)) for s, tag in ((a, "a"), (b, "b"))]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert errors == [] and len(a.list(limit=500)) == 50
    a.close()
    b.close()


# ---- row 2416 (R13): the repeat keeps the wall-clock anchor across a DST gap -------------------------------------

BERLIN = ZoneInfo("Europe/Berlin")


def test_daily_task_returns_to_its_hour_after_the_spring_gap(store):
    t = store.add("Backup", due=datetime(2027, 3, 27, 2, 30, tzinfo=BERLIN), recurrence="daily", now=NOW)
    assert t.due_anchor == "02:30"
    _, n1 = store.complete(t.id, now=datetime(2027, 3, 27, 12, 0, tzinfo=timezone.utc))
    assert n1.due.date().isoformat() == "2027-03-28" and (n1.due.hour, n1.due.minute) == (3, 30)  # 02:30 does not exist that day
    _, n2 = store.complete(n1.id, now=datetime(2027, 3, 28, 12, 0, tzinfo=timezone.utc))
    assert n2.due.date().isoformat() == "2027-03-29" and (n2.due.hour, n2.due.minute) == (2, 30)  # back to 02:30, not 03:30 forever
    assert n2.due_anchor == "02:30"


def test_anchor_survives_new_york_gap_and_weekly_rule(store):
    t = store.add("Early", due=datetime(2027, 3, 13, 2, 30, tzinfo=NEW_YORK), recurrence="daily", now=NOW)
    _, n1 = store.complete(t.id, now=datetime(2027, 3, 13, 12, 0, tzinfo=timezone.utc))
    _, n2 = store.complete(n1.id, now=datetime(2027, 3, 14, 12, 0, tzinfo=timezone.utc))
    assert (n2.due.hour, n2.due.minute) == (2, 30)
    w = store.add("Weekly", due=datetime(2027, 3, 7, 2, 30, tzinfo=NEW_YORK), recurrence="weekly", now=NOW)
    _, w1 = store.complete(w.id, now=datetime(2027, 3, 7, 12, 0, tzinfo=timezone.utc))
    _, w2 = store.complete(w1.id, now=datetime(2027, 3, 14, 12, 0, tzinfo=timezone.utc))
    assert (w1.due.hour, w1.due.minute) == (3, 30) and (w2.due.hour, w2.due.minute) == (2, 30)


def test_changing_the_due_time_changes_the_anchor(store):
    t = store.add("X", due=datetime(2027, 3, 27, 2, 30, tzinfo=BERLIN), recurrence="daily", now=NOW)
    t = store.update(t.id, due=datetime(2027, 3, 27, 9, 15, tzinfo=BERLIN), now=NOW)
    assert t.due_anchor == "09:15"
    assert store.update(t.id, due=None, recurrence=None, now=NOW).due_anchor is None


def test_old_rows_without_an_anchor_still_repeat(tmp_path):
    path = tmp_path / "tasks.db"
    _v1_db(path)
    s = TaskStore(path)
    assert s.get(1).due_anchor is None
    _, nxt = s.complete(1, now=NOW)
    assert nxt is not None and nxt.due_anchor is None
    s.close()


# ---- row 2416 (R20): a foreign sqlite file is refused BEFORE any change to it -----------------------------------

def test_foreign_sqlite_file_is_left_exactly_as_it_was(tmp_path):
    path = tmp_path / "other.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE tasks (id INTEGER, label TEXT)")
    conn.execute("INSERT INTO tasks VALUES (1, 'not ours')")
    conn.commit()
    conn.close()
    path.chmod(0o644)
    before = path.read_bytes()
    with pytest.raises(TaskError, match="not a Jarvis tasks database"):
        TaskStore(path)
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o644  # not chmod 0600
    assert path.read_bytes() == before  # not switched to WAL, not migrated
    assert not (tmp_path / "other.db-wal").exists() and not list(tmp_path.glob("other.db.bak*"))
    conn = sqlite3.connect(path)
    assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "delete"
    conn.close()


def test_newer_file_keeps_its_permissions_and_journal_mode(tmp_path):
    path = tmp_path / "tasks.db"
    conn = sqlite3.connect(path)
    conn.execute("CREATE TABLE tasks (id INTEGER)")
    conn.execute(f"PRAGMA user_version = {tasks.SCHEMA_VERSION + 1}")
    conn.commit()
    conn.close()
    path.chmod(0o644)
    with pytest.raises(TaskError, match="newer"):
        TaskStore(path)
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o644


def test_a_text_file_is_refused_untouched(tmp_path):
    path = tmp_path / "notes.db"
    path.write_text("this is just a text file, not a database")
    path.chmod(0o644)
    with pytest.raises(TaskError):
        TaskStore(path)
    assert path.read_text().startswith("this is just") and stat.S_IMODE(os.stat(path).st_mode) == 0o644
