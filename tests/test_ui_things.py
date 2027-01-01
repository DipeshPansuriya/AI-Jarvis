"""The Things page: Tasks + Approvals + Calendar as tabs (row 2365, H3 item 4)."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QLabel, QWidget  # noqa: E402

from test_desktop_qt import win, qapp, pump, _fake_keychain, _fresh_mic_session  # noqa: E402,F401

from jarvis import i18n  # noqa: E402
from jarvis.ui.things import ThingsPage  # noqa: E402


def test_page_groups_widgets_and_selects_by_key(qapp):
    pages = [(k, f"nav.{k}", QWidget()) for k in ("tasks", "approvals", "calendar")]
    page = ThingsPage(pages, language="en")
    got = []
    page.tab_changed.connect(got.append)
    assert page.keys == ["tasks", "approvals", "calendar"] and page.current_key() == "tasks"
    assert [page.tabs.tabText(i) for i in range(3)] == ["Tasks", "Waiting for your OK", "Calendar"]
    assert page.select("calendar") and page.current_key() == "calendar" and got == ["calendar"]
    assert page.select("nope") is False
    page.set_language("hi_en")
    assert page.tabs.tabText(0) == "Tasks"  # UX 14: same label in Hindi mode
    assert page.tabs.tabBar().accessibleName()


def test_rail_has_one_things_entry_instead_of_three(qapp, win):
    from jarvis import desktop_qt

    # Row 2508: the HUD section lists every HUD page, then Things and Settings.
    assert desktop_qt.PRIMARY_NAV == ("hud", "history", "things", "hud-calendar", "hud-memory", "settings")
    assert [(*desktop_qt.PRIMARY_NAV, *desktop_qt.MORE_NAV).count(key) for key in desktop_qt.HUD_PAGE_KEYS] == [1] * 6
    for old in ("tasks", "approvals", "calendar"):
        assert old not in win.nav_buttons
    assert win.nav_buttons["things"].text() == "Tasks"


def test_old_page_names_open_the_matching_tab(qapp, win):
    win.advanced_toggle.setChecked(True)  # the extra tabs show under Advanced
    for name in ("tasks", "approvals", "calendar", "reminders"):
        win.show_panel(name)
        pump(qapp)
        assert win.stack.currentWidget() is win.panels["things"]
        assert win.things.current_key() == ("tasks" if name == "reminders" else name)
        assert win.nav_buttons["things"].isChecked()


def test_tab_change_refreshes_that_view(qapp, win, monkeypatch):
    calls = []
    monkeypatch.setattr(win, "_refresh_calendar", lambda: calls.append("calendar"))
    win.show_panel("things")
    win.things.select("calendar")
    assert "calendar" in calls
    win.refresh_current_panel()
    assert calls.count("calendar") >= 2


def test_all_three_views_still_exist_with_their_content(qapp, win):
    from jarvis.ui.tasks_panel import TasksPanel

    assert isinstance(win.things.tabs.widget(0), TasksPanel)
    assert win.calendar_text is not None
    texts = " ".join(l.text() for l in win._things_views["approvals"].findChildren(QLabel))
    assert "Nothing waiting for your OK" in texts


def test_the_old_readonly_reminders_view_is_gone(qapp, win):
    """J-35: the hidden reminders view must not be built or refreshed any more."""
    from jarvis import desktop_qt

    for name in ("_build_reminders", "_refresh_reminders", "_refresh_tasks"):
        assert not hasattr(desktop_qt.DesktopWindow, name), name
    assert not hasattr(win, "reminders_text")
    assert not hasattr(win, "_legacy_tasks_view")


def test_things_strings_in_both_languages():
    for k in ("nav.things", "panel.things", "things.tabs_name"):
        assert i18n.t(k, "en") != k and i18n.t(k, "hi_en") == i18n.t(k, "en")  # UX 14
