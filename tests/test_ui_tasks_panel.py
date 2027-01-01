"""The simple task list under Things > Tasks (row 2398)."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from datetime import datetime, timedelta, timezone  # noqa: E402

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QCheckBox, QLabel, QLineEdit, QPushButton, QToolButton, QWidget  # noqa: E402

from test_desktop_qt import qapp, pump  # noqa: E402,F401

from jarvis import i18n  # noqa: E402
from jarvis.reminders import ReminderStore  # noqa: E402
from jarvis.tasks import TaskService, TaskStore  # noqa: E402
from jarvis.ui.tasks_panel import TasksPanel, snooze_choices  # noqa: E402

NOW = datetime(2026, 12, 16, 9, 0, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def utc(monkeypatch):
    monkeypatch.setenv("TZ", "UTC")


@pytest.fixture()
def svc(tmp_path):
    s = TaskService(TaskStore(tmp_path / "t.db"), ReminderStore(tmp_path / "r.db"))
    yield s
    s.close()


@pytest.fixture()
def panel(qapp, svc):
    p = TasksPanel(service=svc, language="en", now_fn=lambda: NOW)
    p.refresh()
    yield p
    p.deleteLater()
    pump(qapp)


def texts(panel):
    return [w.text() for w in panel.findChildren(QLabel) if w.objectName() == "taskSection"]


def checks(panel):
    return [c for c in panel.findChildren(QCheckBox)]


def test_empty_state_is_one_plain_sentence(panel):
    assert any("Nothing to do" in w.text() for w in panel.findChildren(QLabel))
    assert checks(panel) == []


def test_sections_today_upcoming_done(panel, svc):
    svc.add("late thing", due="2026-12-15T09:00+00:00", now=NOW)
    svc.add("today thing", due="2026-12-16T18:00+00:00", remind=False, now=NOW)
    svc.add("next week thing", due="2026-12-24T09:00+00:00", remind=False, now=NOW)
    svc.add("someday thing", now=NOW)
    done = svc.add("finished thing", now=NOW)
    svc.complete(done.id, now=NOW)
    panel.refresh()
    assert texts(panel) == ["Today", "Upcoming", "Done"]
    titles = [c.text() for c in checks(panel)]
    assert titles == ["late thing", "today thing", "next week thing", "someday thing", "finished thing"]
    assert [c.isChecked() for c in checks(panel)] == [False, False, False, False, True]
    chips = [w.text() for w in panel.findChildren(QLabel) if w.objectName() == "taskDue"]
    assert chips[0].startswith("overdue") and chips[1] == "today 6:00 PM"


def test_add_box_enter_adds_with_due_and_focus_stays(panel, svc):
    box = panel.findChild(QLineEdit, "taskAddBox")
    box.setText("call mum tomorrow at 5pm")
    QTest.keyClick(box, Qt.Key.Key_Return)
    t = svc.store.list()[0]
    assert t.title == "call mum" and t.due_utc == "2026-12-17T17:00:00+00:00"
    assert box.text() == ""
    assert "call mum" in [c.text() for c in checks(panel)]
    assert svc.reminders().list_pending()  # the due time also set a reminder


def test_blank_add_does_nothing(panel, svc):
    box = panel.findChild(QLineEdit, "taskAddBox")
    box.setText("   ")
    QTest.keyClick(box, Qt.Key.Key_Return)
    assert svc.store.list() == []


def test_checkbox_completes_and_reopens(panel, svc):
    svc.add("Buy milk", now=NOW)
    panel.refresh()
    checks(panel)[0].click()
    assert svc.store.get(1).status == "done"
    assert checks(panel)[0].isChecked()
    checks(panel)[0].click()
    assert svc.store.get(1).status == "todo"


def test_space_key_toggles_the_checkbox(panel, svc):
    svc.add("Buy milk", now=NOW)
    panel.refresh()
    cb = checks(panel)[0]
    cb.setFocus()
    QTest.keyClick(cb, Qt.Key.Key_Space)
    assert svc.store.get(1).status == "done"


def test_snooze_menu_has_four_plain_choices_and_applies(panel, svc):
    svc.add("Report", due="2026-12-16T18:00+00:00", now=NOW)
    panel.refresh()
    btn = [b for b in panel.findChildren(QToolButton) if b.objectName() == "taskSnooze"][0]
    labels = [a.text() for a in btn.menu().actions()]
    assert labels[0] == "In 1 hour" and "Tomorrow morning" in labels and "Next week" in labels
    btn.menu().actions()[0].trigger()
    assert svc.store.get(1).snooze_until == "2026-12-16T10:00:00+00:00"
    # snoozed task leaves Today and says so
    assert any("snoozed until" in w.text() for w in panel.findChildren(QLabel))


def test_snooze_choices_skip_evening_when_it_is_already_evening():
    morning = [k for k, _ in snooze_choices(NOW)]
    assert morning == ["1h", "evening", "tomorrow", "week"]
    night = [k for k, _ in snooze_choices(NOW.replace(hour=20))]
    assert night == ["1h", "tomorrow", "week"]
    assert dict(snooze_choices(NOW))["tomorrow"] == datetime(2026, 12, 17, 9, 0, tzinfo=timezone.utc)
    assert dict(snooze_choices(NOW))["week"].weekday() == 0  # next Monday


def test_delete_shows_undo_and_undo_restores(panel, svc):
    svc.add("Temp", now=NOW)
    panel.refresh()
    [b for b in panel.findChildren(QPushButton) if b.objectName() == "taskDelete"][0].click()
    assert svc.store.list() == [] and checks(panel) == []
    undo = panel.findChild(QPushButton, "taskUndo")
    assert undo is not None and undo.isVisibleTo(panel)
    undo.click()
    assert [t.title for t in svc.store.list()] == ["Temp"]
    assert not panel.findChild(QPushButton, "taskUndo").isVisibleTo(panel)


def test_accessible_names_on_every_control(panel, svc):
    svc.add("Buy milk", due="2026-12-17T09:00+00:00", now=NOW)
    panel.refresh()
    assert panel.findChild(QLineEdit, "taskAddBox").accessibleName() == "New task"
    assert checks(panel)[0].accessibleName() == "Mark done: Buy milk"
    snooze = [b for b in panel.findChildren(QToolButton) if b.objectName() == "taskSnooze"][0]
    assert snooze.accessibleName() == "Snooze: Buy milk"
    delete = [b for b in panel.findChildren(QPushButton) if b.objectName() == "taskDelete"][0]
    assert delete.accessibleName() == "Delete: Buy milk"
    chip = [w for w in panel.findChildren(QLabel) if w.objectName() == "taskDue"][0]
    assert chip.accessibleName().startswith("Due: tomorrow")
    for kind in (QCheckBox, QToolButton, QPushButton, QLineEdit):
        for w in panel.findChildren(kind):
            assert w.focusPolicy() != Qt.FocusPolicy.NoFocus
    assert panel.accessibleName() == "My tasks"


def test_tab_order_reaches_add_box_then_rows(panel, svc):
    svc.add("A", now=NOW)
    svc.add("B", now=NOW)
    panel.refresh()
    order = panel.focus_order()
    assert order[0].objectName() == "taskAddBox"
    assert [w.text() for w in order if isinstance(w, QCheckBox)] == ["A", "B"]


def test_hindi_english_labels(panel, svc):
    svc.add("Buy milk", due="2026-12-17T09:00+00:00", now=NOW)
    panel.set_language("hi_en")
    sec = texts(panel)
    assert sec[0] == i18n.t("tasks.section_today", "hi_en")
    assert panel.findChild(QLineEdit, "taskAddBox").placeholderText() == i18n.t("tasks.add_placeholder", "hi_en")
    chip = [w for w in panel.findChildren(QLabel) if w.objectName() == "taskDue"][0]
    assert chip.text().startswith("tomorrow")  # UX 14: English chip in Hindi mode too


def test_weekday_name_in_a_due_chip_is_hindi_in_hi_en(panel, svc):
    # NOW is Wednesday 16 Dec 2026; 18 Dec is a Friday.
    svc.add("Report", due="2026-12-18T09:00+00:00", now=NOW)
    panel.set_language("hi_en")
    chip = [w for w in panel.findChildren(QLabel) if w.objectName() == "taskDue"][0]
    assert chip.text().startswith(i18n.t("tasks.weekday.fri", "hi_en"))
    assert i18n.t("tasks.weekday.fri", "hi_en") == "Fri"  # UX 14


def test_every_key_exists_in_both_languages():
    import re
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "src/jarvis/ui/tasks_panel.py").read_text()
    for key in set(re.findall(r'"(tasks\.[a-z_0-9]+)"', src)):
        assert key in i18n.STRINGS["en"] and key in i18n.STRINGS["hi_en"], key
    for day in ("mon", "tue", "wed", "thu", "fri", "sat", "sun"):
        key = f"tasks.weekday.{day}"
        assert key in i18n.STRINGS["en"] and key in i18n.STRINGS["hi_en"], key


def test_unopenable_store_shows_a_message_not_a_crash(qapp, tmp_path):
    import sqlite3

    bad = tmp_path / "bad.db"
    c = sqlite3.connect(bad)
    c.execute("CREATE TABLE tasks (id INTEGER)")
    c.execute("PRAGMA user_version = 99")
    c.commit()
    c.close()

    def boom():
        return TaskService(TaskStore(bad))

    p = TasksPanel(service_factory=boom, language="en", now_fn=lambda: NOW)
    p.refresh()
    assert any("not available" in w.text() for w in p.findChildren(QLabel))
    assert p.findChild(QLineEdit, "taskAddBox").isEnabled() is False


def test_things_page_uses_the_real_panel_for_the_tasks_tab(qapp, svc, monkeypatch, tmp_path):
    monkeypatch.setenv("JARVIS_TASKS_DB", str(tmp_path / "things-tasks.db"))
    from jarvis.ui.things import ThingsPage

    page = ThingsPage([(k, f"nav.{k}", QWidget()) for k in ("tasks", "approvals", "calendar")], language="en")
    assert isinstance(page.tabs.widget(0), TasksPanel)
    assert not isinstance(page.tabs.widget(1), TasksPanel)
    assert not (tmp_path / "things-tasks.db").exists()  # nothing opened until the tab is shown
    page.set_language("hi_en")
    assert page.tabs.widget(0).language == "hi_en"


def test_rows_are_visible_when_added_after_the_panel_is_shown(qapp, svc):
    svc.add("Buy milk", now=NOW)
    p = TasksPanel(service=svc, language="en", now_fn=lambda: NOW)
    p.show()
    pump(qapp)
    assert checks(p) and checks(p)[0].isVisible()
    svc.add("Second", now=NOW)
    p.refresh()
    assert all(c.isVisible() for c in checks(p)) and len(checks(p)) == 2
    p.hide()
    p.deleteLater()
    pump(qapp)
