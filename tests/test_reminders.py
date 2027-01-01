"""Reminder tests (ADR phase 2, criterion 6): SQLite round-trip,
persistence across restart, one-shot firing via the poll thread,
interval recurrence rescheduling, and the reminder tools.
"""

import threading
import time
from datetime import datetime, timedelta

import pytest

from jarvis.reminders import ReminderPoller, ReminderStore
from jarvis.tools import ToolRegistry, build_reminder_tools


def test_add_list_round_trip(tmp_path):
    store = ReminderStore(tmp_path / "reminders.db")
    rid = store.add("stretch break", datetime.now() + timedelta(minutes=5))
    pending = store.list_pending()
    assert len(pending) == 1
    assert pending[0].id == rid
    assert pending[0].text == "stretch break"
    assert pending[0].status == "pending"


def test_persists_across_restart(tmp_path):
    db = tmp_path / "reminders.db"
    s1 = ReminderStore(db)
    s1.add("call the bank", datetime.now() + timedelta(hours=1))
    s1.close()
    s2 = ReminderStore(db)  # fresh connection = restart
    pending = s2.list_pending()
    assert len(pending) == 1 and pending[0].text == "call the bank"
    s2.close()


def test_one_shot_fires_and_marks(tmp_path):
    store = ReminderStore(tmp_path / "reminders.db")
    store.add("done already", datetime.now() - timedelta(seconds=1))
    fired = ReminderPoller(store, poll_interval_s=0.05).poll_once()
    assert len(fired) == 1 and fired[0].text == "done already"
    assert store.list_pending() == []  # marked fired, gone from pending
    assert store.list_all()[0].status == "fired"


def test_poll_thread_fires_due_reminder(tmp_path):
    store = ReminderStore(tmp_path / "reminders.db")
    store.add("thread fire", datetime.now() - timedelta(seconds=1))
    seen = []
    poller = ReminderPoller(store, poll_interval_s=0.05, on_fire=lambda t, r: seen.append(t))
    poller.start()
    deadline = time.time() + 5
    while not seen and time.time() < deadline:
        time.sleep(0.05)
    poller.stop()
    assert seen == ["thread fire"]
    assert poller._thread is None or not poller._thread.is_alive()


def test_interval_recurrence_reschedules(tmp_path):
    store = ReminderStore(tmp_path / "reminders.db")
    store.add(
        "drink water",
        datetime.now() - timedelta(seconds=1),
        recurrence="interval",
        interval_s=3600,
    )
    fired = ReminderPoller(store).poll_once()
    assert len(fired) == 1
    pending = store.list_pending()
    assert len(pending) == 1  # still pending: rescheduled, not fired-out
    assert datetime.fromisoformat(pending[0].fire_at) > datetime.now()


def test_reminder_tools_round_trip(tmp_path):
    store = ReminderStore(tmp_path / "reminders.db")
    reg = ToolRegistry()
    for spec in build_reminder_tools(store):
        reg.register(spec)
    assert sorted(reg.names()) == ["add_reminder", "current_datetime", "list_reminders"]

    out = reg.execute("add_reminder", {"text": "stand up", "fire_at": "2030-01-01T09:00:00"})
    assert "#1" in out or "reminder" in out.lower()
    listing = reg.execute("list_reminders", {})
    assert "stand up" in listing

    empty = ReminderStore(tmp_path / "other.db")
    reg2 = ToolRegistry()
    for spec in build_reminder_tools(empty):
        reg2.register(spec)
    assert reg2.execute("list_reminders", {}) == "no pending reminders"

# ---------------------------------------------------------------------------
# Lane A: tz-aware reminders, interval validation, date/time tool
# ---------------------------------------------------------------------------


def _tools(store):
    reg = ToolRegistry()
    for spec in build_reminder_tools(store):
        reg.register(spec)
    return reg


def test_tz_aware_and_naive_reminders_both_fire():
    from datetime import timezone

    store = ReminderStore(":memory:")
    aware = datetime(2020, 1, 1, 9, 0, tzinfo=timezone(timedelta(hours=5, minutes=30)))
    store.add("aware", aware)
    store.add("naive", datetime(2020, 1, 1))
    fired = ReminderPoller(store).poll_once()
    assert sorted(r.text for r in fired) == ["aware", "naive"]


def test_corrupt_row_does_not_stop_other_reminders():
    store = ReminderStore(":memory:")
    store.conn.execute(
        "INSERT INTO reminders(text, fire_at, recurrence, status, created_at) VALUES ('bad','not-a-date','once','pending','x')"
    )
    store.add("good", datetime(2020, 1, 1))
    assert [r.text for r in ReminderPoller(store).poll_once()] == ["good"]


def test_add_reminder_tool_rejects_hostile_values(tmp_path):
    store = ReminderStore(tmp_path / "r.db")
    reg = _tools(store)
    future = (datetime.now() + timedelta(days=1)).isoformat(timespec="minutes")
    for args in (
        {"text": "x", "fire_at": future, "recurrence": "interval", "interval_minutes": -5},
        {"text": "x", "fire_at": future, "recurrence": "interval", "interval_minutes": 0},
        {"text": "x", "fire_at": future, "recurrence": "interval", "interval_minutes": float("nan")},
        {"text": "x", "fire_at": future, "recurrence": "interval", "interval_minutes": "soon"},
        {"text": "x", "fire_at": future, "recurrence": "interval"},
        {"text": "x", "fire_at": future, "recurrence": "daily"},
        {"text": "x", "fire_at": "tomorrow 9am"},
        {"text": "x", "fire_at": "2020-01-01T09:00"},
        {"text": "  ", "fire_at": future},
    ):
        out = reg.execute("add_reminder", args)
        assert "error" in out.lower(), args
    assert store.list_pending() == []


def test_add_reminder_tool_accepts_aware_time_and_current_datetime_exists(tmp_path):
    store = ReminderStore(tmp_path / "r.db")
    reg = _tools(store)
    future = (datetime.now().astimezone() + timedelta(days=1)).isoformat(timespec="minutes")
    assert "reminder #" in reg.execute("add_reminder", {"text": "x", "fire_at": future})
    assert str(datetime.now().year) in reg.execute("current_datetime", {})
    assert "+" not in store.list_pending()[0].fire_at  # stored as naive local
