"""Talk key in the window and in Settings (row 2365, H3 item 3). Fake sources only: no keyboard, no audio."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QObject, Qt  # noqa: E402

from test_desktop_qt import win, qapp, pump, _fake_keychain, _fresh_mic_session  # noqa: E402,F401
from test_hotkey import FakeSource, key_event  # noqa: E402

from jarvis import hotkey as hk  # noqa: E402


def press(win, kind, key=Qt.Key.Key_Space, repeat=False, mods=None):
    if mods is None:
        mods = Qt.KeyboardModifier.MetaModifier | Qt.KeyboardModifier.AltModifier  # ctrl+alt on macOS Qt
    return win._hotkey_filter.eventFilter(QObject(), key_event(kind, key, mods, repeat))


@pytest.fixture()
def rig(win, monkeypatch):
    calls = []

    def begin(user_initiated=True):
        calls.append("begin")
        win._voice_state = "listening"

    monkeypatch.setattr(win, "_begin_listening", begin)
    monkeypatch.setattr(win, "_finish_listening", lambda: (calls.append("finish"), setattr(win, "_voice_state", "thinking")))
    monkeypatch.setattr(win, "_stop_voice", lambda: calls.append("stop"))
    return win, calls


def test_in_app_key_is_on_and_system_wide_is_off_by_default(win):
    assert win._hotkey_cfg.in_app is True and win._hotkey_cfg.system_wide is False
    assert win._hotkey_filter is not None
    assert win._hotkey_system.status.state == "off"
    assert "inside this app" in win.hotkey_group.status_label.text()
    assert win.hotkey_group.privacy_button.isHidden()


def test_hold_the_key_to_talk_through_the_orb_path(rig):
    win, calls = rig
    assert win._voice_state == "idle"
    assert press(win, "down") is True and calls == ["begin"]
    assert press(win, "down", repeat=True) is True      # held: no second start
    assert press(win, "up") is True
    assert calls == ["begin", "finish"]


def test_key_while_speaking_stops_and_never_opens_the_mic(rig):
    win, calls = rig
    win._voice_state = "speaking"
    press(win, "down")
    press(win, "up")
    assert calls == ["stop"]


def test_key_inside_the_echo_tail_stops_instead_of_listening(rig):
    win, calls = rig

    class Guard:
        active = True

    win._pipeline = type("P", (), {"echo_guard": Guard()})()
    press(win, "down")
    press(win, "up")
    assert calls == ["stop"]


def test_toggle_mode_and_key_change_apply_live_and_persist(rig):
    win, calls = rig
    win._on_hotkey_changed("hotkey.mode", "toggle")
    win._on_hotkey_changed("hotkey.key", "f6")
    assert win.store.merged()["hotkey"]["mode"] == "toggle"
    assert win.store.merged()["hotkey"]["key"] == "f6"
    assert win._hotkey_hold.mode == "toggle"
    # the old key no longer fires; F6 does, and toggles
    assert press(win, "down") is False
    assert press(win, "down", key=Qt.Key.Key_F6, mods=Qt.KeyboardModifier.NoModifier) is True
    press(win, "up", key=Qt.Key.Key_F6, mods=Qt.KeyboardModifier.NoModifier)
    assert calls == ["begin"]
    press(win, "down", key=Qt.Key.Key_F6, mods=Qt.KeyboardModifier.NoModifier)
    assert calls == ["begin", "finish"]


def test_turning_in_app_off_removes_the_filter(win):
    win._on_hotkey_changed("hotkey.in_app", False)
    assert win._hotkey_filter is None
    win._on_hotkey_changed("hotkey.in_app", True)
    assert win._hotkey_filter is not None


def test_settings_group_validates_the_key_text(qapp, win):
    group = win.hotkey_group
    group.key_edit.setText("k")
    group.key_edit.editingFinished.emit()
    assert group.key_error.isHidden() is False and "modifier" in group.key_error.text()
    assert win.store.merged().get("hotkey", {}).get("key") in (None, hk.DEFAULT_KEY)
    group.key_edit.setText("Ctrl+Option+K")
    group.key_edit.editingFinished.emit()
    assert group.key_error.isHidden() and win.store.merged()["hotkey"]["key"] == "ctrl+alt+k"


def test_system_wide_without_permission_shows_plain_status_and_button(qapp, win, monkeypatch):
    opened = []
    monkeypatch.setattr(hk, "open_privacy_pane", lambda pane="accessibility", opener=None: opened.append(pane) or True)
    source = FakeSource(hk.status_needs_permission())
    win._hotkey_source_factory = lambda: source
    win._on_hotkey_changed("hotkey.system_wide", True)
    group = win.hotkey_group
    assert source.started == 1
    assert group.status_label.text().startswith("Needs permission:")
    assert "System Settings" in group.status_label.text()
    assert not group.privacy_button.isHidden() and group.privacy_button.text() == "Open Privacy settings"
    group.privacy_button.click()
    assert opened == ["accessibility"]
    # the in-app key still works while the system one is blocked
    assert win._hotkey_filter is not None


def test_system_wide_with_missing_quartz_does_not_crash_and_says_so(qapp, win):
    # real source in this venv: PyObjC Quartz is not installed -> "unavailable"
    win._hotkey_source_factory = None
    win._on_hotkey_changed("hotkey.system_wide", True)
    assert win._hotkey_system.status.state in ("unavailable", "needs_permission", "ok")
    assert win.hotkey_group.status_label.text()
    win._on_hotkey_changed("hotkey.system_wide", False)
    assert win._hotkey_system.status.state == "off"


def test_system_wide_ok_dispatches_to_the_orb_path(qapp, rig):
    win, calls = rig
    source = FakeSource()
    win._hotkey_source_factory = lambda: source
    win._on_hotkey_changed("hotkey.system_wide", True)
    mods = frozenset({"ctrl", "alt"})
    source.emit(hk.KeyEvent("down", "space", mods))
    pump(qapp)
    source.emit(hk.KeyEvent("up", "space", frozenset()))
    pump(qapp)
    assert calls == ["begin", "finish"]
    assert "hold ctrl+alt+space" in win.hotkey_group.status_label.text()


def test_shutdown_removes_filter_and_stops_the_system_source(win):
    source = FakeSource()
    win._hotkey_source_factory = lambda: source
    win._on_hotkey_changed("hotkey.system_wide", True)
    win.shutdown()
    assert source.stopped == 1 and win._hotkey_filter is None


def test_hotkey_strings_and_names_in_both_languages(win):
    from jarvis import i18n

    for key in ("hotkey.title", "hotkey.in_app", "hotkey.privacy", "hotkey.status.needs_permission",
                "hotkey.status.off", "hotkey.name.key", "hotkey.name.system"):
        assert i18n.t(key, "hi_en") == i18n.t(key, "en") != key, key  # UX 14
    group = win.hotkey_group
    for widget in (group.in_app_box, group.key_edit, group.mode_combo, group.system_box):
        assert widget.accessibleName()
