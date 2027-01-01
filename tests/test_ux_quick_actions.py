"""The quick-action dialogs, driven the way a user drives them (UX review items 1 and 17).

Each test fills the fields that are really inside the dialog, clicks its button and
then looks in the store. Calling the handlers directly passed while the dialog had
no input fields at all.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest
from PySide6.QtWidgets import QDialog, QLabel, QLineEdit, QPushButton, QWidget

from jarvis import calendar as calendar_mod
from jarvis.reminders import ReminderStore
from jarvis.settings import SettingsStore
from jarvis.team_bridge import TeamBridge
from jarvis.ui import hud_command
from test_desktop_qt import qapp, pump  # noqa: F401

BASE = Path(__file__).resolve().parents[1] / "config" / "jarvis.yaml"


class Host(QWidget):
    """What the dialogs need from the window: the config path and the settings store."""

    def __init__(self, tmp_path: Path):
        super().__init__()
        self.config_path = str(tmp_path / "jarvis.yaml")
        text = BASE.read_text().replace("~/.jarvis", str(tmp_path / "data"))
        Path(self.config_path).write_text(text)
        self.store = SettingsStore(self.config_path)
        self.reloaded = 0

    def reload_settings(self):
        self.reloaded += 1


@pytest.fixture
def host(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(tmp_path / "user.yaml"))
    return Host(tmp_path)


def field(dialog, label: str):
    """The input a user sees next to ``label``; it must be a child of the dialog."""
    for caption in dialog.findChildren(QLabel):
        if caption.text() == label and caption.buddy() is not None:
            assert dialog.isAncestorOf(caption.buddy())
            return caption.buddy()
    raise AssertionError(f"the dialog has no field labelled {label!r}")


def press(dialog, text: str) -> None:
    [button] = [b for b in dialog.findChildren(QPushButton) if b.text() == text]
    button.click()


def drive(monkeypatch, *steps) -> list[str]:
    """Replace the modal loop: each opened dialog gets the next step. Returns dialog titles."""
    opened: list[str] = []
    queue = list(steps)

    def fake_exec(dialog):
        opened.append(dialog.windowTitle())
        queue.pop(0)(dialog)
        return dialog.result()

    monkeypatch.setattr(QDialog, "exec", fake_exec)
    return opened


def wait_done(qapp, page):
    assert pump(qapp, lambda: not page._busy)
    assert page.quick_error.isHidden(), page.quick_error.text()


@pytest.mark.parametrize(
    "kind,labels",
    [
        ("reminder", ["Remind me to", "When"]),
        ("event", ["Title", "Starts", "Ends", "Calendar"]),
        ("assign", ["Task", "Person", "Project"]),
    ],
)
def test_every_field_is_inside_the_dialog(qapp, kind, labels):
    dialog = hud_command.QuickActionDialog(kind)
    for label in labels:
        field(dialog, label)


def test_a_reminder_typed_in_the_dialog_is_saved(qapp, host, tmp_path, monkeypatch):
    page = hud_command.HudCommandPage(host, provider=lambda: {})

    def fill(dialog):
        field(dialog, "Remind me to").setText("Call mum")
        press(dialog, "Create reminder")

    drive(monkeypatch, fill)
    page._run_quick_action("reminder")
    wait_done(qapp, page)

    saved = ReminderStore(tmp_path / "data" / "reminders.db").list_all()
    assert [item.text for item in saved] == ["Call mum"]


def test_a_task_typed_in_the_dialog_is_assigned(qapp, host, monkeypatch):
    seen = []
    monkeypatch.setattr(TeamBridge, "assign", lambda self, owner, task, project=None: seen.append((owner, task, project)))
    host.hud_roster = lambda: [{"name": "Arjun"}]
    page = hud_command.HudCommandPage(host, provider=lambda: {})

    def fill(dialog):
        field(dialog, "Task").setText("Fix the login page")
        press(dialog, "Assign task")

    drive(monkeypatch, fill)
    page._run_quick_action("assign")
    wait_done(qapp, page)

    assert seen == [("Arjun", "Fix the login page", None)]


@pytest.fixture
def fake_calendar(monkeypatch):
    from datetime import datetime

    then = datetime(2020, 1, 1, 9).astimezone()  # an old event, so the fake has one calendar
    seed = calendar_mod.CalendarEvent("seed", "Seed", then, then + timedelta(hours=1), "Home")
    backend = calendar_mod.FakeCalendarBackend([seed], add_event_enabled=True)
    monkeypatch.setattr(calendar_mod, "build_calendar_backend", lambda cfg, **kw: backend)
    return backend


def fill_event(dialog):
    field(dialog, "Title").setText("Dentist")
    starts = field(dialog, "Starts")
    field(dialog, "Ends").setDateTime(starts.dateTime().addSecs(int(timedelta(hours=1).total_seconds())))
    press(dialog, "Add event")


def saved_titles(backend):
    return [event.title for event in backend._events if event.title != "Seed"]


def test_events_off_says_so_first_and_turn_on_then_saves_the_event(qapp, host, fake_calendar, monkeypatch):
    page = hud_command.HudCommandPage(host, provider=lambda: {})

    def turn_on(dialog):
        assert "Adding events is turned off." in [label.text() for label in dialog.findChildren(QLabel)]
        assert not dialog.findChildren(QLineEdit), "the form must not show yet"
        press(dialog, "Turn on")

    opened = drive(monkeypatch, turn_on, fill_event)
    page._run_quick_action("event")
    wait_done(qapp, page)

    assert len(opened) == 2
    merged = host.store.merged()
    assert merged["calendar"]["enabled"] is True and merged["calendar"]["add_event"] is True
    assert host.reloaded == 1
    assert saved_titles(fake_calendar) == ["Dentist"]


def test_events_off_and_cancel_shows_no_form_and_changes_nothing(qapp, host, fake_calendar, monkeypatch):
    page = hud_command.HudCommandPage(host, provider=lambda: {})
    opened = drive(monkeypatch, lambda dialog: press(dialog, "Cancel"))
    page._run_quick_action("event")

    assert len(opened) == 1
    assert host.store.merged()["calendar"]["add_event"] is False
    assert saved_titles(fake_calendar) == []


def test_events_already_on_opens_the_form_directly(qapp, host, fake_calendar, monkeypatch):
    assert host.store.save({"calendar.enabled": True, "calendar.add_event": True})["ok"]
    page = hud_command.HudCommandPage(host, provider=lambda: {})
    opened = drive(monkeypatch, fill_event)
    page._run_quick_action("event")
    wait_done(qapp, page)

    assert opened == ["Add calendar event"]
    assert saved_titles(fake_calendar) == ["Dentist"]
