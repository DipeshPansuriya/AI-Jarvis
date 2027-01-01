"""Esc-twice kill switch in the main window (row 2387, W4): wiring, calm 'Stopped' toast, orb, announce."""

import os
import threading

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from jarvis import i18n  # noqa: E402
from jarvis.killswitch import KillSwitch  # noqa: E402
from jarvis.ui import orb as orb_mod, toast as toast_mod  # noqa: E402
from test_desktop_qt import win, qapp, pump, _fake_keychain, _fresh_mic_session  # noqa: E402,F401


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


@pytest.fixture
def ks(win):
    clock = Clock()
    switch = KillSwitch(clock=clock)
    switch.clock = clock
    win.wire_killswitch(switch)
    yield switch
    win.unwire_killswitch()


def test_esc_shortcut_ignores_key_repeat(win):
    assert win._stop_shortcut.autoRepeat() is False


def test_one_esc_only_hints(qapp, win, ks):
    win._set_voice_state("listening")
    fired = []
    ks.register_listener(fired.append)
    win._on_escape()
    assert fired == []
    assert win._voice_state == "idle"          # the old behaviour: Esc stops the voice
    assert not win.toast.isHidden()
    assert win.toast.text() == i18n.t("killswitch.armed", "en")


def test_idle_esc_stays_quiet(qapp, win, ks):
    win._on_escape()
    assert win.toast.isHidden()


def test_two_escs_stop_everything_and_say_stopped(qapp, win, ks):
    stopped = []
    ks.register_action("probe", lambda: stopped.append(1))
    win._set_voice_state("speaking")
    win._on_escape()
    win._set_voice_state("speaking")
    ks.clock.t += 0.5
    win._on_escape()
    pump(qapp)
    assert stopped == [1]
    assert win._voice_state == "idle"
    assert not win.toast.isHidden() and win.toast.text().startswith("Stopped")
    assert win.big_mic.state == "stopped" and win.big_mic.label == "Stopped"
    assert "Press the microphone" in win.toast.accessibleDescription()


def test_stopped_toast_is_announced_to_a_screen_reader(qapp, win, ks, monkeypatch):
    seen = []
    monkeypatch.setattr(toast_mod, "announce", lambda widget, text: seen.append(text))
    win._on_escape()
    ks.clock.t += 0.4
    win._on_escape()
    pump(qapp)
    assert seen and i18n.t("killswitch.announce", "en") in seen[-1]


def test_orb_goes_back_to_normal_after_the_stopped_moment(qapp, win, ks):
    before = win.big_mic.state  # headless: the mic is off, so the resting state is "muted"
    ks.trigger("test")
    pump(qapp)
    assert win.big_mic.state == "stopped"
    win._clear_stopped()
    assert win.big_mic.state == before and before != "stopped"
    assert win.toast.isHidden()


def test_starting_to_talk_again_clears_stopped(qapp, win, ks):
    ks.trigger("test")
    pump(qapp)
    win._set_voice_state("listening")
    assert win.big_mic.state == "listening"


def test_a_trigger_from_another_thread_reaches_the_window(qapp, win, ks):
    t = threading.Thread(target=lambda: ks.trigger("hotkey"))
    t.start()
    t.join(5)
    pump(qapp)
    assert win.big_mic.state == "stopped" and not win.toast.isHidden()


def test_real_esc_key_presses_reach_the_switch(qapp, win, ks):
    win.show()
    win.activateWindow()
    pump(qapp)
    seen = []
    ks.register_listener(seen.append)
    QTest.keyClick(win, Qt.Key.Key_Escape)
    ks.clock.t += 0.4
    QTest.keyClick(win, Qt.Key.Key_Escape)
    pump(qapp)
    assert len(seen) == 1 and seen[0]["reason"] == "esc-twice"


def test_a_disabled_switch_does_nothing_new(qapp, win, ks):
    ks.enabled = False
    win._set_voice_state("listening")
    win._on_escape()
    assert win.toast.isHidden()
    assert win._voice_state == "idle"      # plain Esc-stop still works


def test_toast_is_calm_and_readable(qapp, win, ks):
    ks.trigger("test")
    pump(qapp)
    style = win.toast.styleSheet()
    tokens = win._theme_tokens()
    assert tokens["danger"] not in style and "red" not in style.lower()
    from jarvis.ui import theme

    assert theme.contrast_ratio(tokens["text"], tokens["surface"]) >= 4.5
    assert win.toast.accessibleName() == "Stopped"


def test_a_closed_window_is_unhooked(qapp, win, ks):
    win.unwire_killswitch()
    seen = []
    win.toast.hide()
    ks.trigger("x")
    pump(qapp)
    assert win.toast.isHidden() and seen == []


def test_stopped_state_has_its_own_glyph_and_label():
    assert orb_mod.LABELS["stopped"] == "Stopped"
    pairs = {(orb_mod.GLYPH[s], orb_mod._COLOUR[s]) for s in orb_mod.STATES}
    assert len(pairs) == len(orb_mod.STATES)
