"""Six plain pages in the sidebar; the rest only under Advanced (UX 4, 6, 7, 16, 18)."""

from __future__ import annotations

from PySide6.QtWidgets import QWidget

from jarvis import desktop_qt
from test_desktop_qt import qapp, pump, win  # noqa: F401

EVERYDAY = ["Home", "History", "Tasks", "Calendar", "Memory", "Settings"]


def _shown(win) -> list[str]:
    return [b.text() for b in win.nav_buttons.values() if b.isVisibleTo(win.rail)]


def test_a_new_user_sees_six_pages_and_nothing_technical(qapp, win):
    win.show()
    qapp.processEvents()
    assert win.advanced_toggle.isChecked() is False
    assert _shown(win) == EVERYDAY
    assert not win.more_button.isVisibleTo(win.rail)
    assert not win.clock_label.isVisibleTo(win)
    assert not win.things.tabs.tabBar().isVisibleTo(win.things)


def test_advanced_keeps_every_page_reachable(qapp, win):
    win.show()
    win.advanced_toggle.setChecked(True)
    win.more_button.setChecked(True)
    qapp.processEvents()
    assert set(win.nav_buttons) == set(desktop_qt.PRIMARY_NAV) | set(desktop_qt.MORE_NAV)
    assert len(_shown(win)) == len(win.nav_buttons)
    win.show_panel("hud-dashboard")
    assert win.title_label.text() == "System dashboard"
    win.advanced_toggle.setChecked(False)
    qapp.processEvents()
    assert win._current_key() == "hud" and _shown(win) == EVERYDAY


def test_a_saved_advanced_choice_is_kept(qapp, win):
    win.advanced_toggle.setChecked(True)
    assert win.store.merged()["app"]["advanced"] is True


def test_chat_header_opens_history_and_starts_a_new_chat(qapp, win):
    win.show()
    win._append_chat("user", "hello there")
    win.chat_history_button.click()
    qapp.processEvents()
    assert win.title_label.text() == "History"
    win.history_page.new_requested.emit()
    assert win.title_label.text() == "Home"
    assert win._conversation_id is None and win.history == []


def test_reminder_and_event_buttons_open_the_shared_dialog(qapp, win, monkeypatch):
    asked = []
    monkeypatch.setattr(win, "quick_action", asked.append)
    win.things.reminder_button.click()
    win.panels["hud-calendar"].add_event_button.click()
    assert asked == ["reminder", "event"]


def test_tab_goes_through_the_pages_before_the_bottom_controls(qapp, win):
    win.show()
    win.show_panel("settings")
    order: list[QWidget] = []
    node = win.nav_buttons["hud"]
    for _ in range(400):
        order.append(node)
        node = node.nextInFocusChain()
        if node is win.nav_buttons["hud"]:
            break
    at = [order.index(win.nav_buttons[key]) for key in desktop_qt.PRIMARY_NAV]
    assert at == sorted(at)
    assert at[-1] < order.index(win.advanced_toggle) < order.index(win.search)


def test_a_reply_shows_the_time_only_and_thumbs_wait_for_hover_or_focus(qapp, win):
    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QApplication, QLabel

    win.show()
    row, _body = win._bubble("assistant", "hello")
    metas = [w.text() for w in row.findChildren(QLabel) if w.objectName() == "bubbleMeta" and w.text()]
    assert metas and all(len(text) == 5 and text[2] == ":" for text in metas), metas
    bar = row.findChild(desktop_qt.FeedbackBar)
    assert bar.up.graphicsEffect().opacity() == 0.0 and bar.up.isEnabled()
    frame = row.layout().itemAt(0).widget()
    QApplication.sendEvent(frame, QEvent(QEvent.Type.Enter))
    assert bar.up.graphicsEffect().opacity() == 1.0
