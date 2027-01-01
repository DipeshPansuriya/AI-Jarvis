"""The plain Home screen: real voice state, one Stop, a clickable orb (UX review items 2 and 5)."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QPoint, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel

from jarvis.ui import a11y, home_page, hud_command
from test_desktop_qt import qapp, pump, win  # noqa: F401


def show_home(qapp, win):
    win.resize(1100, 720)
    win.show()
    win.show_panel("hud")
    pump(qapp)
    return win.hud_page


def visible_text(widget) -> str:
    return " | ".join(label.text() for label in widget.findChildren(QLabel) if label.isVisibleTo(widget))


def test_home_is_the_orb_one_state_line_one_hint_and_no_dashboard(qapp, win):
    home = show_home(qapp, win)
    assert isinstance(home, home_page.HomePage)
    assert home.state_label.text() == "Tap the mic and speak"
    assert home.hint_label.text() == "Or type your message in the chat."
    assert not home.stop_button.isVisible()
    shown = visible_text(home)
    for developer_text in ("SYSTEM HEALTH", "CPU", "NETWORK", "BRIEFING", "LISTENING"):
        assert developer_text not in shown
    assert a11y.apply_names(home) == []


def test_the_state_line_and_stop_follow_the_real_voice_state(qapp, win):
    home = show_home(qapp, win)
    for state, line in (("listening", "Listening…"), ("thinking", "Thinking…"), ("speaking", "Speaking…")):
        win._set_voice_state(state)
        assert home.state_label.text() == line
        assert home.stop_button.isVisible()
        assert home.stop_button.text() == "Stop (Esc)"
    win._set_voice_state("idle")
    assert home.state_label.text() == "Tap the mic and speak"
    assert not home.stop_button.isVisible()


def test_stop_on_home_stops_the_voice(qapp, win):
    home = show_home(qapp, win)
    win._set_voice_state("speaking")
    home.stop_button.click()
    assert win._voice_state == "idle"
    assert not home.stop_button.isVisible()


def test_a_typed_turn_shows_thinking_and_stop_and_esc_cancel_it(qapp, win):
    home = show_home(qapp, win)
    stopped = []
    win.chat_dock.set_stopper(lambda: stopped.append(True))
    win.chat_dock.set_busy(True)
    assert home.state_label.text() == "Thinking…"
    assert home.stop_button.isVisible()

    home.stop_button.click()
    QApplication.sendEvent(win.chat_dock.input, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier))
    assert stopped == [True, True]

    win.chat_dock.set_busy(False)
    assert home.state_label.text() == "Tap the mic and speak"


def test_a_failed_turn_says_something_went_wrong_until_the_next_one(qapp, win):
    home = show_home(qapp, win)
    win.chat_dock._add("assistant", "boom", error=True)
    assert home.state_label.text() == "Something went wrong"
    win.chat_dock.append("try again", "user")
    assert home.state_label.text() == "Tap the mic and speak"
    win._last_turn_failed = True
    home.sync_state()
    assert home.state_label.text() == "Something went wrong"


def test_clicking_the_orb_or_pressing_enter_on_it_talks(qapp, win, monkeypatch):
    clicks = []
    monkeypatch.setattr(win, "_on_voice_click", lambda: clicks.append(True))
    home = show_home(qapp, win)
    QTest.mouseClick(home.orb, Qt.MouseButton.LeftButton, pos=home.orb.rect().center())
    QTest.keyClick(home.orb, Qt.Key.Key_Return)
    QTest.mouseClick(home.orb, Qt.MouseButton.LeftButton, pos=QPoint(2, 2))  # outside the circle
    assert clicks == [True, True]
    assert home.orb.accessibleName() == "Talk"


def test_the_dashboard_is_still_there_for_advanced_users(qapp, win):
    home = show_home(qapp, win)
    win._advanced = True
    home.sync_state()
    # Reachable either way: its own sidebar page, or the button when there is none.
    assert home_page.DASHBOARD_KEY in win.panels or home.dashboard_button.isVisible()
    home.dashboard_button.click()
    board = home.dashboard()
    assert isinstance(board, hud_command.HudCommandPage) and board.isVisible()
    assert win.hud_page is home, "the dashboard must not take Home's place"
    home.back_button.click()
    assert home.orb.isVisible() and not board.isVisible()

    win._advanced = False
    home.sync_state()
    assert not home.dashboard_button.isVisible()


def test_no_dashboard_link_once_the_window_has_its_own_dashboard_page(qapp, win):
    home = show_home(qapp, win)
    win._advanced = True
    win.panels["hud-dashboard"] = QLabel()
    home.sync_state()
    assert not home.dashboard_button.isVisible()
    del win.panels["hud-dashboard"]


def test_the_dashboard_listening_label_follows_the_real_state_too(qapp, win):
    board = hud_command.build_dashboard_page(win, provider=lambda: {})
    assert board.listening_label.text() == "TAP THE MIC AND SPEAK"
    win._voice_state = "speaking"
    board._tick_clock()
    assert board.listening_label.text() == "SPEAKING…"
    win._voice_state = "idle"
    board.deleteLater()
