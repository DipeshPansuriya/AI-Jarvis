"""A silent mic is not a missing permission, and it recovers without a restart. No real audio."""

from __future__ import annotations

import pytest

from jarvis import doctor, mic
from jarvis import desktop_qt
from jarvis.ui.voice_activity import STATE_TEXT, activity
from test_desktop_qt import BASE, MIC_OK, dispose_window, qapp, pump, win  # noqa: F401

NAME = "Wireless Microphone"
SILENT = dict(MIC_OK, granted=False, peak=0.0, device_peak=0.0, status="authorized")
DENIED = dict(SILENT, status="denied")
NO_DEVICE = dict(SILENT, device_ok=False, device_error="PortAudioError: Error querying device -1")


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setattr(mic, "resolved_label", lambda device: NAME)


def check(qapp, win, monkeypatch, payload):
    """One launch-time mic check with a faked result."""
    win._mic_enabled = True
    monkeypatch.setattr(doctor, "run_mic_check", lambda **kw: dict(payload))
    win.show()
    win.show_panel("hud")
    win._mic_permission = "unknown"
    win._start_mic_check()
    pump(qapp, lambda: win._mic_permission != "unknown")
    pump(qapp)
    win.hud_page.sync_state()


def pill(win):
    win._set_check("llm", True, "splash", "")
    return win.status_pill.text()


@pytest.mark.parametrize("payload,state,orb,line,button", [
    (SILENT, "silent", "mic_silent", "I can't hear your microphone", "Choose microphone"),
    (DENIED, "denied", "needs_permission", "Microphone needs permission", "Open Microphone settings"),
    (dict(DENIED, status="restricted"), "denied", "needs_permission", "Microphone needs permission",
     "Open Microphone settings"),
    (NO_DEVICE, "no_device", "no_mic", "No microphone found", "Choose microphone"),
])
def test_each_case_reads_the_same_everywhere(qapp, win, monkeypatch, payload, state, orb, line, button):
    check(qapp, win, monkeypatch, payload)
    assert win._mic_permission == state
    assert win.big_mic.state == orb
    assert win.voice_state_label.text() == line
    assert win.hud_page.state_label.text() == line
    assert win.notice.isVisibleTo(win) and win.notice.button.text() == button
    assert not win.banner.isVisibleTo(win), "the old technical banner is gone"
    assert "Needs attention" in pill(win)
    for technical in ("peak", "zero", "PortAudio"):
        assert technical not in win.notice.label.text()


def test_the_notice_words(qapp, win, monkeypatch):
    check(qapp, win, monkeypatch, SILENT)
    assert win.notice.label.text() == (
        f"I can't hear your microphone. Check that '{NAME}' is on and not muted.")
    win.notice.hide()
    win.status_pill.click()
    assert NAME in win.notice.label.text(), "the pill brings the same notice back"
    check(qapp, win, monkeypatch, DENIED)
    assert "python3.12" in win.notice.label.text()
    check(qapp, win, monkeypatch, NO_DEVICE)
    assert win.notice.label.text() == (
        "I can't find a microphone. Connect one, or choose it in Settings.")


@pytest.mark.parametrize("language", ["en", "hi_en"])
def test_every_language_has_the_words(language):
    from jarvis import i18n

    for key in ("problem.mic_silent", "problem.mic_denied", "problem.no_mic", "problem.open_mic_privacy"):
        assert i18n.STRINGS[language][key]


def test_the_buttons(qapp, win, monkeypatch):
    opened = []
    monkeypatch.setattr(win, "_open_mic_privacy", lambda: opened.append(1))
    check(qapp, win, monkeypatch, DENIED)
    win.notice.button.click()
    assert opened == [1]
    check(qapp, win, monkeypatch, SILENT)
    win.notice.button.click()
    assert win.stack.currentWidget() is win.panels["settings"]


def assert_recovered(win):
    win.hud_page.sync_state()
    assert win._mic_permission == "granted"
    assert win.big_mic.state == "idle"
    assert win.voice_state_label.text() != "I can't hear your microphone"
    assert win.hud_page.state_label.text() == STATE_TEXT["idle"][0]
    assert not win.notice.isVisibleTo(win)
    assert "Ready" in pill(win)


def test_a_wake_window_with_sound_recovers_without_a_restart(qapp, win, monkeypatch):
    check(qapp, win, monkeypatch, SILENT)
    mic.note_signal(NAME, 0.0, 3.0)
    win._update_meter()
    assert win._mic_permission == "silent"
    mic.note_signal(NAME, 0.02, 1.0)  # the wake loop's next window hears the room
    win._update_meter()
    assert_recovered(win)
    assert win.chat_status.text() == ""


def test_the_level_meter_recovers_too(qapp, win, monkeypatch):
    check(qapp, win, monkeypatch, SILENT)
    monkeypatch.setattr(win.meter, "level", lambda: (0.02, -34.0))
    win._update_meter()
    assert win._mic_permission == "silent", "a stopped meter only holds an old peak"
    monkeypatch.setattr(win.meter, "_stream", object())  # running
    win._update_meter()
    assert_recovered(win)


class Recorder:
    running = True
    peak = max_peak = 0.02

    def elapsed_s(self):
        return 0.5

    def stop(self):
        self.running = False


def test_talk_recovers_too(qapp, win, monkeypatch):
    check(qapp, win, monkeypatch, SILENT)
    real, win.recorder = win.recorder, Recorder()
    try:
        win._update_meter()
        assert win._mic_permission == "granted"
        assert not win.notice.isVisibleTo(win)
    finally:
        win.recorder = real


def test_tapping_the_orb_still_listens_while_silent(qapp, win, monkeypatch):
    check(qapp, win, monkeypatch, SILENT)
    started = []
    monkeypatch.setattr(win, "_begin_listening", lambda **kw: started.append(kw))
    win.big_mic.click()
    assert started


@pytest.mark.parametrize("payload", [SILENT, MIC_OK])
def test_the_wake_loop_runs_even_when_silent(qapp, win, monkeypatch, payload):
    started = []
    monkeypatch.setattr(win, "_wake_loop_wanted", lambda: True)
    monkeypatch.setattr(win, "_start_wake_thread", lambda: started.append(1))
    win._wake_thread = None
    check(qapp, win, monkeypatch, payload)
    assert started


def test_a_later_device_error_keeps_the_plain_reason(qapp, win, monkeypatch):
    check(qapp, win, monkeypatch, NO_DEVICE)
    win._mic_failed(RuntimeError("PortAudioError: no input device"))
    pump(qapp)
    assert win.notice.label.text().startswith("I can't find a microphone.")


def test_the_granted_path_is_unchanged(qapp, win, monkeypatch):
    check(qapp, win, monkeypatch, MIC_OK)
    assert win._mic_permission == "granted"
    assert win.big_mic.state == "idle"
    assert activity(win) == "idle"
    assert not win.notice.isVisibleTo(win)
    assert not win.banner.isVisibleTo(win)


@pytest.mark.parametrize("how", ["finish", "skip", "escape"])
def test_first_start_leaves_the_mic_alone_until_the_welcome_screen_is_closed(
        qapp, monkeypatch, tmp_path, fake_keychain, how):
    for name in ("JARVIS_QT_NO_MIC", "JARVIS_NO_ONBOARDING"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(tmp_path / "config.yaml"))
    monkeypatch.setenv("JARVIS_CONVERSATIONS_DB", str(tmp_path / "conversations.db"))
    opened = []
    monkeypatch.setattr(desktop_qt.DesktopWindow, "_start_device_autodetect",
                        lambda self: opened.append(1))
    welcome = desktop_qt.DesktopWindow.show_onboarding
    monkeypatch.setattr(desktop_qt.DesktopWindow, "show_onboarding", lambda self: None)
    window = desktop_qt.DesktopWindow(
        config_path=BASE, app_log=str(tmp_path / "app.log"), voice_log=str(tmp_path / "voice.log"),
        enable_wake=False, keychain=fake_keychain)
    try:
        pump(qapp)
        assert opened == [] and window._wake_thread is None
        monkeypatch.setattr(desktop_qt.DesktopWindow, "show_onboarding", welcome)
        dialog = window.show_onboarding()
        pump(qapp)
        assert opened == []
        if how == "finish":
            for _ in range(5):
                dialog.next()
        elif how == "skip":
            dialog.skip_button.click()
        else:
            dialog.reject()
        pump(qapp)
        assert opened == [1], "it starts at once, without a restart"
        window.show_onboarding().skip_button.click()  # the tour again, from Help
        pump(qapp)
        assert opened == [1]
    finally:
        dispose_window(qapp, window)


def test_an_already_onboarded_start_opens_the_mic_at_once(qapp, monkeypatch, tmp_path, fake_keychain):
    for name in ("JARVIS_QT_NO_MIC", "JARVIS_NO_ONBOARDING"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / "config.yaml").write_text("app:\n  onboarded: true\n")
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(tmp_path / "config.yaml"))
    monkeypatch.setenv("JARVIS_CONVERSATIONS_DB", str(tmp_path / "conversations.db"))
    opened = []
    monkeypatch.setattr(desktop_qt.DesktopWindow, "_start_device_autodetect",
                        lambda self: opened.append(1))
    window = desktop_qt.DesktopWindow(
        config_path=BASE, app_log=str(tmp_path / "app.log"), voice_log=str(tmp_path / "voice.log"),
        enable_wake=False, keychain=fake_keychain)
    try:
        assert opened == [1]
    finally:
        dispose_window(qapp, window)
