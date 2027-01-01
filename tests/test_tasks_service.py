"""TaskService keeps one reminder in step with a task (row 2398)."""

from datetime import datetime, timedelta, timezone

import pytest

from jarvis.reminders import ReminderStore
from jarvis.tasks import TaskError, TaskService, TaskStore

NOW = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)


@pytest.fixture()
def svc(tmp_path):
    s = TaskService(TaskStore(tmp_path / "tasks.db"), ReminderStore(tmp_path / "reminders.db"))
    yield s
    s.close()


def pending(svc):
    return svc.reminders().list_pending()


def test_due_task_gets_one_reminder_and_link(svc):
    t = svc.add("Call mum", due="2026-12-17T09:00+00:00", now=NOW)
    rem = pending(svc)
    assert len(rem) == 1 and rem[0].task_id == t.id and "Call mum" in rem[0].text
    assert t.linked_reminder_id == rem[0].id
    assert svc.store.get(t.id).linked_reminder_id == rem[0].id


def test_no_reminder_without_time_or_when_declined_or_past(svc):
    svc.add("No due", now=NOW)
    svc.add("All day", due="2026-12-20", now=NOW)
    svc.add("Declined", due="2026-12-20T09:00+00:00", remind=False, now=NOW)
    svc.add("Past", due="2026-12-10T09:00+00:00", now=NOW)
    assert pending(svc) == []


def test_complete_cancels_reminder_and_next_occurrence_gets_one(svc):
    t = svc.add("Pills", due="2026-12-17T09:00+00:00", recurrence="daily", now=NOW)
    done, nxt = svc.complete(t.id, now=NOW)
    rem = pending(svc)
    assert done.status == "done" and len(rem) == 1 and rem[0].task_id == nxt.id
    assert nxt.linked_reminder_id == rem[0].id


def test_update_due_moves_reminder_and_snooze_delays_it(svc):
    t = svc.add("Report", due="2026-12-17T09:00+00:00", now=NOW)
    svc.update(t.id, due="2026-12-18T10:00+00:00", now=NOW)
    rem = pending(svc)
    assert len(rem) == 1 and rem[0].fire_at.startswith(
        datetime(2026, 12, 18, 10, tzinfo=timezone.utc).astimezone().replace(tzinfo=None).isoformat()[:13])
    svc.snooze(t.id, minutes=60, now=NOW)
    rem = pending(svc)
    assert len(rem) == 1
    want = (NOW + timedelta(minutes=60)).astimezone().replace(tzinfo=None).isoformat(timespec="minutes")
    assert rem[0].fire_at.startswith(want)


def test_delete_cancels_and_undo_brings_reminder_back(svc):
    t = svc.add("Gym", due="2026-12-17T09:00+00:00", now=NOW)
    svc.delete(t.id, now=NOW)
    assert pending(svc) == []
    back = svc.undo_delete(now=NOW)
    assert back.id == t.id and len(pending(svc)) == 1


def test_done_via_update_goes_through_complete(svc):
    t = svc.add("X", due="2026-12-17T09:00+00:00", recurrence="daily", now=NOW)
    out = svc.update(t.id, status="done", now=NOW)
    assert out.status == "done"
    assert len(svc.store.list()) == 1 and pending(svc)[0].task_id != t.id


def test_fired_reminder_is_not_cancelled_by_completion(svc):
    t = svc.add("Pay", due="2026-12-17T09:00+00:00", now=NOW)
    svc.reminders().mark_fired(pending(svc)[0].id)
    svc.complete(t.id, now=NOW)
    assert [r.status for r in svc.reminders().list_all()] == ["fired"]


def test_old_reminders_db_gets_task_column(tmp_path):
    import sqlite3
    path = tmp_path / "old.db"
    c = sqlite3.connect(path)
    c.execute("CREATE TABLE reminders (id INTEGER PRIMARY KEY AUTOINCREMENT, text TEXT NOT NULL, fire_at TEXT NOT NULL, "
              "recurrence TEXT NOT NULL DEFAULT 'once', interval_s REAL, status TEXT NOT NULL DEFAULT 'pending', created_at TEXT NOT NULL)")
    c.execute("INSERT INTO reminders(text, fire_at, created_at) VALUES ('old one', '2030-01-01T09:00:00', 'x')")
    c.commit()
    c.close()
    store = ReminderStore(path)
    rows = store.list_pending()
    assert [(r.text, r.task_id) for r in rows] == [("old one", None)]
    store.close()


def test_open_uses_env_and_cfg_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("JARVIS_TASKS_DB", str(tmp_path / "t.db"))
    s = TaskService.open({"tools": {"reminders_db": str(tmp_path / "r.db")}})
    s.add("hi", due="2026-12-20T09:00+00:00", now=NOW)
    assert (tmp_path / "t.db").exists() and (tmp_path / "r.db").exists()
    s.close()


# ---- row 2416 (R5): update_task(status=...) must really apply the status -----------------------------------------

@pytest.mark.parametrize("status", ["cancelled", "doing", "todo"])
def test_update_status_is_applied_not_silently_dropped(svc, status):
    t = svc.add("Report", due="2026-12-17T09:00+00:00", now=NOW)
    first = svc.update(t.id, status="doing" if status == "todo" else "todo", now=NOW)
    out = svc.update(t.id, status=status, now=NOW)
    assert out.status == status and svc.store.get(t.id).status == status
    assert first.status != status or status == "todo"


def test_cancelling_removes_the_reminder_and_reopening_restores_it(svc):
    t = svc.add("Report", due="2026-12-17T09:00+00:00", now=NOW)
    assert len(pending(svc)) == 1
    svc.update(t.id, status="cancelled", now=NOW)
    assert pending(svc) == []
    back = svc.update(t.id, status="todo", now=NOW)
    assert back.status == "todo" and len(pending(svc)) == 1


def test_update_status_done_still_completes_and_spawns_the_next(svc):
    t = svc.add("Pills", due="2026-12-17T09:00+00:00", recurrence="daily", now=NOW)
    done = svc.update(t.id, status="done", now=NOW)
    assert done.status == "done"
    assert [x.title for x in svc.store.list()] == ["Pills"]
    assert len(pending(svc)) == 1
    again = svc.update(t.id, status="done", now=NOW)  # already done: no second occurrence
    assert again.status == "done" and len(svc.store.list()) == 1


def test_update_with_a_bad_status_is_an_error(svc):
    t = svc.add("X", now=NOW)
    with pytest.raises(TaskError):
        svc.update(t.id, status="weird", now=NOW)
