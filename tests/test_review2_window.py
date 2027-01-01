"""Review 2 (row 3003): the window side. Offscreen; no mic, no model, no real home."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QDialog, QDialogButtonBox

from jarvis import desktop_qt, mic
from jarvis.tools import build_memory_tools
from test_desktop_qt import _fake_keychain, _fresh_mic_session, qapp, win  # noqa: F401


def _pump(until, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        QApplication.processEvents()
        if until():
            return True
        time.sleep(0.01)
    return False


def _answer_dialog(button, seen: dict) -> None:
    """Press ``button`` on the real modal dialog, noting how it fits the screen."""
    def press() -> None:
        dialog = QApplication.activeModalWidget()
        if dialog is None:
            QTimer.singleShot(20, press)
            return
        box = dialog.findChild(QDialogButtonBox)
        target = box.button(button) if box else dialog.button(button)
        seen["dialog"] = True
        seen["height"] = dialog.height()
        seen["screen"] = dialog.screen().availableGeometry().height()
        seen["button_bottom"] = target.mapTo(dialog, target.rect().bottomLeft()).y()
        seen["text"] = " ".join(w.toPlainText() for w in dialog.findChildren(desktop_qt.QPlainTextEdit))
        target.click()

    QTimer.singleShot(20, press)


OK = QDialogButtonBox.StandardButton.Ok
CANCEL = QDialogButtonBox.StandardButton.Cancel


class _Memory:
    def __init__(self, count=20):
        self.deleted = False
        self.matches = [{"date": "2026-12-01", "text": f"fact number {i} about home " * 3}
                        for i in range(count)]

    def forget(self, query, delete):
        if delete:
            self.deleted = True
            return {"deleted": len(self.matches)}
        return {"matches": self.matches, "turns": 0}


def _forget(window, memory):
    spec = next(s for s in build_memory_tools(memory, confirm=window._tool_confirm)
                if s.name == "forget_fact")
    return spec.handler(query="home")


# -- H1 ----------------------------------------------------------------------

@pytest.mark.parametrize("button,deleted", [(OK, True), (CANCEL, False)])
def test_forget_fact_asks_in_a_dialog_that_fits_the_screen(win, button, deleted):
    seen: dict = {}
    memory = _Memory()
    _answer_dialog(button, seen)
    _forget(win, memory)
    assert seen.get("dialog")
    assert memory.deleted is deleted
    assert "fact number 19" in seen["text"]
    assert seen["height"] <= seen["screen"] and seen["button_bottom"] < seen["height"]


def test_forget_fact_from_the_voice_thread_asks_too(win):
    seen: dict = {}
    memory = _Memory()
    _answer_dialog(OK, seen)
    thread = threading.Thread(target=_forget, args=(win, memory))
    thread.start()
    assert _pump(lambda: not thread.is_alive())
    assert memory.deleted and seen.get("dialog")


def test_forget_fact_is_no_on_error_and_other_writes_stay_refused(win, monkeypatch):
    def broken(*_a):
        raise RuntimeError("no dialog")

    monkeypatch.setattr(win, "_confirm", broken)
    assert win._tool_confirm("forget_fact", "x") is False
    monkeypatch.setattr(win, "_confirm", lambda *_a: True)
    assert win._tool_confirm("volume_set", "x") is False


# -- H3 ----------------------------------------------------------------------

def test_failed_wake_test_leaves_the_assistant_listening(win, monkeypatch):
    def broken():
        raise RuntimeError("mic busy")

    monkeypatch.setattr(win, "_get_pipeline", broken)
    win._build_command()
    win.test_wake_word()
    assert win._wake_paused
    assert _pump(lambda: win.wake_test_button.isEnabled())
    assert win._wake_paused is False


# -- H4 ----------------------------------------------------------------------

def _clip():
    return SimpleNamespace(samples=np.full(1600, 0.2, dtype=np.float32), sample_rate=16000, duration_s=0.1)


def _outage(win, monkeypatch):
    rearmed: list = []
    notices: list = []
    monkeypatch.setattr(win, "_reattach_barge_in", lambda: rearmed.append(True))
    monkeypatch.setattr(win, "_notify_voice_notice", notices.append)
    win._mic_failed(RuntimeError("device unavailable"))
    assert win._mic_recovery.unavailable and win._problem[0] == "mic"
    return rearmed, notices


def _recovered(win, rearmed, notices):
    assert _pump(lambda: bool(rearmed))
    assert not win._mic_recovery.unavailable
    assert win._problem is None and notices[-1] == ""


def test_wake_capture_ends_the_mic_outage(win, monkeypatch):
    rearmed, notices = _outage(win, monkeypatch)

    class WakeError(Exception):
        pass

    def no_wake(**_k):
        raise WakeError("no wake word")

    win._wake_one_turn(SimpleNamespace(wake=SimpleNamespace(capture_utterance=no_wake)))
    _recovered(win, rearmed, notices)


def test_push_to_talk_capture_ends_the_mic_outage(win, monkeypatch):
    rearmed, notices = _outage(win, monkeypatch)
    monkeypatch.setattr(win, "_run_bg", lambda *a, **k: None)
    monkeypatch.setattr(win, "recorder", SimpleNamespace(stop=_clip, device=None))
    win._mic_recording, win._voice_state = True, "listening"
    win._finish_listening()
    _recovered(win, rearmed, notices)


# -- M6 ----------------------------------------------------------------------

def _run_wake_loop(win, monkeypatch):
    turns: list = []
    monkeypatch.setattr(win, "_haru_settings", None)
    monkeypatch.setattr(win, "_get_pipeline", lambda: SimpleNamespace(wake=None))
    monkeypatch.setattr(win, "_wake_loop_wanted", lambda: True)

    def turn(pipe):
        turns.append(True)
        time.sleep(0.02)

    monkeypatch.setattr(win, "_wake_one_turn", turn)
    win._wake_stop = threading.Event()
    thread = threading.Thread(target=win._wake_loop, args=("wake",), daemon=True)
    return turns, thread


def test_wake_loop_waits_while_talk_records_and_its_turn_runs(win, monkeypatch):
    turns, thread = _run_wake_loop(win, monkeypatch)
    jobs: list = []
    monkeypatch.setattr(win, "_run_bg", lambda work, done=None, label="": jobs.append(work))
    monkeypatch.setattr(win, "recorder", SimpleNamespace(stop=_clip, device=None))

    def broken():
        raise RuntimeError("model down")

    monkeypatch.setattr(win, "_get_pipeline", broken)
    win._mic_recording, win._voice_state = True, "listening"
    monkeypatch.setattr(win, "_get_pipeline", lambda: SimpleNamespace(wake=None))
    thread.start()
    try:
        time.sleep(0.4)
        assert not turns  # recording
        win._finish_listening()
        time.sleep(0.4)
        assert not turns  # the turn is running
        monkeypatch.setattr(win, "_get_pipeline", broken)
        with pytest.raises(RuntimeError):
            jobs[0]()
        assert _pump(lambda: bool(turns), 3)  # resumes after an error
    finally:
        win._wake_stop.set()
        thread.join(3)


def test_cancelled_turn_does_not_keep_the_wake_loop_off(win, monkeypatch):
    monkeypatch.setattr(win, "_run_bg", lambda *a, **k: None)  # a worker that never returns
    monkeypatch.setattr(win, "recorder", SimpleNamespace(stop=_clip, device=None))
    for cancel in (win._stop_voice, win._on_turn_timeout):
        win._mic_recording, win._voice_state = True, "listening"
        win._finish_listening()
        assert win._talk_busy()
        cancel()
        assert not win._talk_busy()


def test_wake_hit_heard_during_a_talk_tap_is_dropped(win):
    ran: list = []

    def capture(**_k):
        win._talk_gen += 1  # Talk was tapped while the wake window was open
        return _clip()

    win._wake_one_turn(SimpleNamespace(
        wake=SimpleNamespace(capture_utterance=capture),
        run_clip=lambda *a, **k: ran.append(True),
    ))
    assert not ran


def test_failed_haru_tap_does_not_leave_the_wake_loop_paused(win, monkeypatch):
    monkeypatch.setattr(win, "_haru_after_stop", lambda **k: None)
    monkeypatch.setattr(win, "_begin_listening", lambda **k: None)
    win._haru_fail("x", "y", user_initiated=False)
    assert win._wake_paused
    win._haru_fail("x", "y", user_initiated=True)
    assert not win._wake_paused


# -- L2 ----------------------------------------------------------------------

def test_silent_mic_warning_clears_when_sound_returns(win, monkeypatch):
    notices: list = []
    monkeypatch.setattr(win, "_notify_voice_notice", notices.append)
    monkeypatch.setattr(win, "_wake_thread", SimpleNamespace(is_alive=lambda: True))
    monkeypatch.setattr(mic, "silent_device", lambda: "USB Mic")
    win._update_meter()
    assert "USB Mic" in win.chat_status.text()
    warning = win.chat_status.text()
    monkeypatch.setattr(mic, "silent_device", lambda: None)
    win._update_meter()
    assert win.chat_status.text() != warning
    assert win.input_label.objectName() != "statusBad" and warning not in win.input_label.text()
    assert notices[-1] == ""


# -- M1 ----------------------------------------------------------------------

def _combo(win, key):
    widget = win._settings_rows[key].widget
    return widget


def test_switching_to_a_cloud_profile_asks_and_cancel_restores(win, monkeypatch):
    asked: list = []
    monkeypatch.setattr(win, "_confirm", lambda title, text: asked.append(text) or False)
    combo = _combo(win, "llm.active_profile")
    before = combo.currentText()
    index = next(i for i in range(combo.count()) if "ollama" in str(combo.itemData(i) or combo.itemText(i)))
    combo.setCurrentIndex(index)
    win._auto_apply()
    assert asked
    assert _combo(win, "llm.active_profile").currentText() == before
    assert win.store.merged()["llm"]["active_profile"] == "splash"


@pytest.mark.parametrize("changes,asks", [
    ({"llm.active_profile": "ollama"}, True),
    ({"llm.active_profile": "hermes"}, True),
    ({"llm.active_profile": "splash"}, False),
    ({"llm.fallback_profile": "ollama"}, True),
    ({"llm.profiles.splash.model": "qwen:cloud"}, True),
    ({"llm.profiles.splash.model": "qwen:7b"}, False),
])
def test_settings_that_send_text_out_ask(win, monkeypatch, changes, asks):
    asked: list = []
    saved: list = []
    monkeypatch.setattr(win, "_confirm", lambda *a: asked.append(a) or True)
    monkeypatch.setattr(win, "_collect_settings_changes", lambda: dict(changes))
    monkeypatch.setattr(win, "_settings_rows", {
        key: SimpleNamespace(spec=SimpleNamespace(label=key), widget=None) for key in changes
    })
    monkeypatch.setattr(win, "save_settings", lambda only: saved.append(only))
    monkeypatch.setattr(win, "_typing_in_settings", lambda: False)
    win._auto_apply()
    assert bool(asked) is asks and saved


# -- M2 ----------------------------------------------------------------------

SECRET = "zebracadabra my passport is in the blue drawer"


def _voice_log(win) -> str:
    return win.voice_log_path.read_text(encoding="utf-8")


def test_voice_log_holds_no_spoken_text_or_reply(win, monkeypatch):
    monkeypatch.setattr(win, "_speak_replies", False)
    monkeypatch.setattr(win, "_haru_after_stop", lambda **k: None)
    monkeypatch.setattr(win, "_begin_listening", lambda **k: None)
    result = SimpleNamespace(quiet=False, transcript_text=SECRET, reply_text=SECRET,
                             llm_profile="splash", output_path="x.wav")
    win._voice_done(result)
    monkeypatch.setattr(win, "_current_key", lambda: "agent")
    monkeypatch.setattr(win, "agent_handle", lambda *a, **k: SECRET)
    win._voice_done(result)
    monkeypatch.undo()
    monkeypatch.setattr(win, "_haru_after_stop", lambda **k: None)
    monkeypatch.setattr(win, "_begin_listening", lambda **k: None)
    win.agent_handle(SECRET)
    win._haru_reason_filter = None
    win._haru_on_text(SECRET)
    win._haru_finalize()
    win._haru_on_error("boom", SECRET)

    class WakeGateError(Exception):
        pass

    def gate(**_k):
        raise WakeGateError(f"name wake: no name (transcript: {SECRET!r})")

    monkeypatch.setattr(win, "_wake_stop", SimpleNamespace(wait=lambda s: None))
    win._wake_one_turn(SimpleNamespace(wake=SimpleNamespace(capture_utterance=gate)))
    win._log_exception("paint", f"Traceback\nValueError: {SECRET}")
    QApplication.processEvents()
    text = _voice_log(win)
    assert "transcript:" in text and "reply" in text
    assert "zebracadabra" not in text and "passport" not in text


# -- M5 / M7 -----------------------------------------------------------------

def test_wake_hit_starts_haru_on_the_gui_thread(win, monkeypatch):
    started: list = []
    monkeypatch.setattr(win, "_haru_settings", SimpleNamespace(enabled=True))
    monkeypatch.setattr(win, "_haru_start",
                        lambda **k: started.append(threading.current_thread() is threading.main_thread()))
    pipe = SimpleNamespace(wake=SimpleNamespace(capture_utterance=lambda **k: _clip()))
    thread = threading.Thread(target=win._wake_one_turn, args=(pipe,))
    thread.start()
    thread.join(5)
    assert _pump(lambda: bool(started))
    assert started == [True]


def test_auto_picked_mic_is_not_saved_as_the_users_choice(win, monkeypatch):
    saved: list = []
    monkeypatch.setattr(win, "_input_device", None)
    monkeypatch.setattr(mic, "autodetect_input", lambda **k: {"device": "Phone Mic", "label": "Phone Mic", "peak": 0.1})
    monkeypatch.setattr(win.store, "save", lambda changes: saved.append(changes) or {"ok": True})
    monkeypatch.setattr(win, "_start_mic_check", lambda: None)
    monkeypatch.setattr(win, "_run_selfcheck", lambda: None)
    monkeypatch.setattr(win, "_run_bg", lambda work, done=None, label="": done(work()))
    win._start_device_autodetect()
    assert win._input_device == "Phone Mic"
    assert not saved
    win._apply_mic_settings()  # any later settings save
    assert win._input_device == "Phone Mic"


# -- logo --------------------------------------------------------------------

@pytest.mark.parametrize("size", [26, 28, 34])
def test_logo_is_the_voice_orb(qapp, size):
    image = desktop_qt.logo_pixmap(size, "#ff0000").toImage()
    at = lambda x, y: image.pixelColor(int(size * 2 * x), int(size * 2 * y)).name()  # noqa: E731
    assert image.width() == size * 2  # device pixel ratio 2
    assert at(0.5, 0.5) == "#050a13" and at(0.5, 0.38) == "#050a13"  # tall middle bar
    assert at(0.16, 0.5) == "#ff0000" and at(0.5, 0.12) == "#ff0000"  # orb
    assert at(0.08, 0.08) == "#050a13"  # tile
