"""Plain details popup, schedules in words, and the drill-downs that use them (row 2647)."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("JARVIS_NO_QSETTINGS", "1")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QFrame, QLabel, QPushButton, QVBoxLayout, QWidget  # noqa: E402

from jarvis.ui import details  # noqa: E402
from jarvis.ui.schedule_words import schedule_words  # noqa: E402
from test_desktop_qt import qapp, pump  # noqa: E402,F401


@pytest.mark.parametrize(
    "expression, tz, words",
    [
        ("0 9 * * *", "local", "Every day at 9:00 am"),
        ("daily 18:30", "local", "Every day at 6:30 pm"),
        ("30 0 * * 1-5", "local", "Weekdays at 12:30 am"),
        ("0 10 * * 0,6", "local", "Weekends at 10:00 am"),
        ("0 8 * * 1", "local", "Every Monday at 8:00 am"),
        ("0 8 * * 1,5", "local", "Every Monday and Friday at 8:00 am"),
        ("0 8 3 * *", "local", "Monthly on day 3, 8:00 am"),
        ("*/15 * * * *", "local", "Every 15 minutes"),
        ("0 */2 * * *", "local", "Every 2 hours"),
        ("5 * * * *", "local", "Every hour"),
        ("every 1 hour", "", "Every hour"),
        ("every 30 min", "", "Every 30 minutes"),
        ("every 2 days", "", "Every 2 days"),
        ("on startup", "", "When the app starts"),
        ("when idle 10 minutes", "", "After 10 minutes of no activity"),
        ("0 9 * * *", "", "Every day at 9:00 am (UTC)"),
        ("0 9 * * *", "Asia/Kolkata", "Every day at 9:00 am (Kolkata time)"),
        ("1-59/7 3,9 1 2 *", "local", "Custom schedule"),
        ("nonsense", "local", "Custom schedule"),
    ],
)
def test_schedule_words(expression, tz, words):
    assert schedule_words(expression, tz) == words


def test_empty_schedule_is_blank():
    assert schedule_words("", "") == ""


@pytest.fixture
def host(qapp):  # noqa: F811
    window = QWidget()
    layout = QVBoxLayout(window)
    card = QFrame()
    card.setMinimumSize(120, 40)
    layout.addWidget(card)
    window.show()
    window.activateWindow()
    pump(qapp)
    yield window, card
    window.close()
    window.deleteLater()


def texts(dialog):
    return [label.text() for label in dialog.findChildren(QLabel)]


def test_dialog_hides_missing_values(host):
    window, _card = host
    dialog = details.open_details(window, "Alpha", [("Owner", "Ana"), ("Where", ""), ("Notes", None)])
    assert "Ana" in texts(dialog) and "Alpha" in texts(dialog)
    assert "Where" not in texts(dialog) and "Notes" not in texts(dialog)
    dialog.close()


def test_keyboard_opens_escape_closes_focus_returns(qapp, host):  # noqa: F811
    window, card = host
    opened = []
    details.clickable(card, lambda: opened.append(details.open_details(card, "Alpha", [("Owner", "Ana")])), "Alpha")
    assert card.focusPolicy() != Qt.FocusPolicy.NoFocus
    assert card.accessibleName() == "Alpha"
    card.setFocus()
    pump(qapp)
    QTest.keyClick(card, Qt.Key.Key_Return)
    pump(qapp)
    assert opened and opened[0].isVisible()
    QTest.keyClick(QApplication.activeWindow() or opened[0], Qt.Key.Key_Escape)
    pump(qapp)
    assert not opened[0].isVisible()
    assert QApplication.focusWidget() is card


def test_mouse_click_opens(qapp, host):  # noqa: F811
    _window, card = host
    opened = []
    details.clickable(card, lambda: opened.append(1), "Alpha")
    QTest.mouseClick(card, Qt.MouseButton.LeftButton)
    assert opened == [1]


@pytest.mark.parametrize("answer, ran", [(False, []), (True, [1])])
def test_action_asks_first(host, monkeypatch, answer, ran):
    window, _card = host
    asked, done = [], []
    monkeypatch.setattr(details, "ask", lambda parent, title, text: asked.append(text) or answer)
    dialog = details.open_details(
        window, "Alpha", [], [details.Action("Pause", lambda: done.append(1), "Pause Alpha?")]
    )
    next(b for b in dialog.findChildren(QPushButton) if b.text() == "Pause").click()
    assert asked == ["Pause Alpha?"] and done == ran
    assert dialog.isVisible() is (not answer)
    dialog.close()


class _Backend:
    def __init__(self):
        self.calls = []

    def list_jobs(self):
        return [type("J", (), {"id": "briefing"})()]

    def set_enabled(self, job_id, enabled):
        self.calls.append(("set_enabled", job_id, enabled))

    def run_now(self, job_id):
        self.calls.append(("run_now", job_id))
        return type("R", (), {"status": "ok"})()


JOB = {
    "id": "briefing",
    "name": "Morning briefing",
    "what": "Summarise the day",
    "schedule": "0 9 * * *",
    "tz": "local",
    "enabled": True,
}


def jobs_page(qapp, backend=None):  # noqa: F811
    from jarvis.ui.hud_jobs import HudJobsPage

    page = HudJobsPage(None, provider=lambda: {"jobs": [JOB]})
    if backend is not None:
        page.backend = backend
    page.apply_snapshot({"jobs": [JOB]})
    page.resize(900, 700)
    page.show()
    page.activateWindow()
    pump(qapp)
    return page


def open_dialog(page):
    return next(d for d in page.findChildren(details.DetailsDialog) if d.isVisible())


def button(dialog, text):
    return next(b for b in dialog.findChildren(QPushButton) if b.text() == text)


def test_jobs_table_shows_words_not_cron(qapp):  # noqa: F811
    from jarvis.ui.hud_jobs import COL_SCHEDULE

    page = jobs_page(qapp)
    assert page.table.item(0, COL_SCHEDULE).text() == "Every day at 9:00 am"
    page.close()


def test_job_details_keyboard_run_and_pause(qapp, monkeypatch):  # noqa: F811
    backend = _Backend()
    monkeypatch.setattr(details, "ask", lambda *_: True)
    page = jobs_page(qapp, backend)
    page.threaded = False
    page.table.selectRow(0)
    page.table.setFocus()
    QTest.keyClick(page.table, Qt.Key.Key_Return)
    pump(qapp)
    dialog = open_dialog(page)
    shown = texts(dialog)
    assert "Summarise the day" in shown and "Every day at 9:00 am" in shown
    assert "0 9 * * *" not in shown and "—" not in shown and "briefing" not in shown
    button(dialog, "Pause").click()
    assert backend.calls == [("set_enabled", "briefing", False)]
    assert "Morning briefing" in page.action_label.text()
    page.open_job(0)
    button(open_dialog(page), "Run now").click()
    assert backend.calls[-1] == ("run_now", "briefing")
    page.close()


def test_job_without_a_scheduler_has_no_actions(qapp):  # noqa: F811
    page = jobs_page(qapp)
    page.open_job(0)
    assert [b.text() for b in open_dialog(page).findChildren(QPushButton)] == ["Close"]
    page.close()


def test_calendar_event_details_from_list_and_day_block(qapp):  # noqa: F811
    from datetime import datetime, timedelta

    from jarvis.calendar import CalendarEvent
    from jarvis.ui.hud_calendar import HudCalendarPage

    start = datetime.now().astimezone().replace(hour=10, minute=0, second=0, microsecond=0) + timedelta(days=1)
    later = CalendarEvent("uid-1", "Design review", start, start + timedelta(hours=1), location="Room 2")
    now = start - timedelta(days=1)
    today = CalendarEvent("uid-2", "Standup", now, now + timedelta(hours=1))
    page = HudCalendarPage(None, provider=lambda: {"events": [today, later]})
    page.apply_events({"events": [today, later]})
    page.resize(1000, 800)
    page.show()
    page.activateWindow()
    pump(qapp)
    page.upcoming_list.setFocus()
    QTest.keyClick(page.upcoming_list, Qt.Key.Key_Return)
    shown = texts(open_dialog(page))
    assert "Design review" in shown and "Room 2" in shown and "uid-1" not in shown
    assert [b.text() for b in open_dialog(page).findChildren(QPushButton)] == ["Close"]
    open_dialog(page).close()
    block = page.timeline.widget_for("uid-2")
    QTest.keyClick(block, Qt.Key.Key_Return)
    assert "Standup" in texts(open_dialog(page))
    page.close()


def test_project_and_agent_details(qapp):  # noqa: F811
    from jarvis.ui.hud_projects_team import HudProjectsTeamPage

    page = HudProjectsTeamPage(
        None,
        rows_provider=lambda: [{"project": "Alpha", "owner": "Ana", "status": "In progress", "task": "Ship it"}],
        members_provider=lambda: [{"name": "Ana", "role": "designer"}],
    )
    page.refresh()
    page.resize(1000, 800)
    page.show()
    page.activateWindow()
    pump(qapp)
    card = page.project_cards[0].frame
    card.setFocus()
    QTest.keyClick(card, Qt.Key.Key_Return)
    dialog = open_dialog(page)
    assert "Alpha" in texts(dialog) and "Ana" in texts(dialog) and "—" not in texts(dialog)
    QTest.keyClick(dialog, Qt.Key.Key_Escape)
    pump(qapp)
    assert QApplication.focusWidget() is card
    row = page.roster_rows[0].frame
    QTest.keyClick(row, Qt.Key.Key_Return)
    dialog = open_dialog(page)
    assert "Ana" in texts(dialog) and "Designer" in texts(dialog) and "1 open" in texts(dialog)
    page.close()


def test_workspace_project_card_opens_details(qapp):  # noqa: F811
    from jarvis.ui.hud_workspace import HudWorkspacePage

    projects = [{"name": "Alpha", "pct": 40, "chips": ["2 open"]}]
    page = HudWorkspacePage(None, projects_provider=lambda: projects)
    page.apply_snapshot({"projects": projects})
    page.show()
    pump(qapp)
    QTest.keyClick(page.project_cards[0], Qt.Key.Key_Return)
    shown = texts(open_dialog(page))
    assert "Alpha" in shown and "40%" in shown and "2 OPEN" in shown
    page.close()


@pytest.mark.parametrize("module", ["hud_jobs", "hud_projects_team"])
def test_pages_do_not_repeat_the_window_heading(qapp, module):  # noqa: F811
    import importlib

    page = importlib.import_module(f"jarvis.ui.{module}").build_page(None)
    page.resize(900, 700)
    page.show()
    pump(qapp)
    assert page.brand.isHidden() and page.brand_sub.isHidden()
    page.close()


def test_project_status_heading_is_short_enough_for_its_card(qapp):  # noqa: F811
    from jarvis.ui.hud_workspace import HudWorkspacePage

    page = HudWorkspacePage(None)
    assert page.projects_kicker.text() == "PROJECT STATUS"
    page.close()


def test_a_value_that_arrives_late_is_shown_again(qapp):  # noqa: F811
    from jarvis.ui.hud_command import HudCommandPage

    page = HudCommandPage(None)
    page.apply_payload({})
    page.apply_payload({"briefing": {"meetings": 2}})
    stat = page.briefing["meetings"]
    assert not page.briefing_cells["meetings"].isHidden()
    assert not stat.isHidden() and not stat.value_label.isHidden()
    page.close()


def test_workspace_date_is_not_cut_by_a_zone_name(qapp):  # noqa: F811
    from datetime import datetime, timezone

    from jarvis.ui.hud_workspace import HudWorkspacePage

    page = HudWorkspacePage(None, now_fn=lambda: datetime(2026, 12, 30, 6, tzinfo=timezone.utc))
    assert page.clock_date.text() == "Wed 30 Dec"
    page.close()
