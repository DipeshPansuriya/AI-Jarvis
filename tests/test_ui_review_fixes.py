"""Review 2026-12-24 (row 2943): H3, H4, H5, M5, M6, M7 in the window. Offscreen; no mic, no model."""

import os
import threading

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from test_desktop_qt import pump, qapp, win  # noqa: E402,F401

from jarvis import agent_turn  # noqa: E402
from jarvis.stages.base import AudioClip  # noqa: E402

CLIP = AudioClip(np.ones(1600, np.float32) * 0.001, 16000, "t")


class Quiet:
    quiet = True
    reason = "no_speech"
    transcript_text = ""


class QuietPipe:
    wake = type("W", (), {})()
    stop_hook = None
    tool_registry = None
    barge_in = False

    def __init__(self):
        self.kwargs = []

    def run_clip(self, clip, out, **kw):
        self.kwargs.append(kw)
        return Quiet()

    def cancel_turn(self):
        pass

    def close(self):
        pass


def _turn(qapp, win, user_initiated):
    pipe = win._pipeline = QuietPipe()
    win.recorder.stop = lambda: CLIP
    win._mic_recording = True
    win._turn_user_initiated = user_initiated
    win._set_voice_state("listening")
    win._finish_listening()
    assert pump(qapp, lambda: pipe.kwargs and win._voice_state == "idle", timeout_s=5.0)
    return pipe.kwargs[-1]


# -- H3 ---------------------------------------------------------------------


def test_hands_free_quiet_room_is_quiet_and_backs_off(qapp, win):
    win._hands_free = True
    bubbles = []
    win._append_chat = lambda *a, **k: bubbles.append(a)
    waits = []
    for _ in range(6):
        assert _turn(qapp, win, user_initiated=False)["quiet"] is True
        waits.append(win._handsfree_left)
        win._handsfree_timer.stop()
    assert bubbles == []
    assert win._voice_governor.mode == "backoff" and waits[-1] > waits[0]
    win._pipeline = None


def test_a_mic_tap_is_not_forced_quiet(qapp, win):
    assert "quiet" not in _turn(qapp, win, user_initiated=True)
    assert win._voice_governor.consecutive_empty == 0
    win._pipeline = None


# -- M5 ---------------------------------------------------------------------


def test_with_a_live_wake_loop_hands_free_hands_over_instead_of_sleeping(qapp, win, monkeypatch):
    win._hands_free = True
    monkeypatch.setattr(win, "_wake_listening", lambda: True)
    win._voice_governor._wake_available = win._wake_listening
    for _ in range(6):
        win._handsfree_timer.stop()
        win._rearm_after_empty("no_speech")
    assert win._voice_governor.mode == "wake" and not win._handsfree_timer.isActive()


def test_the_wake_loop_never_sleeps_for_quiet_captures(qapp, win):
    class Wake:
        def capture_utterance(self, mode):
            return CLIP

    pipe = QuietPipe()
    pipe.wake = Wake()
    for _ in range(8):
        win._wake_one_turn(pipe)
    assert win._voice_governor.mode == "backoff" and win._wake_backoff_s == 0.0


# -- H4 ---------------------------------------------------------------------


def _from_thread(qapp, fn, done):
    worker = threading.Thread(target=fn)
    worker.start()
    worker.join(5.0)
    assert done == []  # nothing ran on the calling thread
    assert pump(qapp, lambda: bool(done), timeout_s=3.0)
    assert set(done) == {threading.main_thread()}


def test_llm_offline_notice_runs_on_the_ui_thread(qapp, win, monkeypatch):
    done = []
    monkeypatch.setattr(win, "_notify_voice_notice", lambda text: done.append(threading.current_thread()))
    _from_thread(qapp, lambda: win._notify_llm_offline("offline"), done)


def test_mic_failure_from_the_wake_thread_runs_on_the_ui_thread(qapp, win, monkeypatch):
    done = []
    monkeypatch.setattr(win, "_set_voice_state", lambda s: done.append(threading.current_thread()))
    _from_thread(qapp, lambda: win._mic_failed(RuntimeError("device stalled")), done)


def test_barge_in_runs_on_the_ui_thread(qapp, win, monkeypatch):
    done = []
    monkeypatch.setattr(win, "_set_voice_state", lambda s: done.append(threading.current_thread()))
    monkeypatch.setattr(win, "_get_pipeline", lambda: None)
    _from_thread(qapp, lambda: win._on_barge_in_turn(CLIP), done)


# -- M6 ---------------------------------------------------------------------


def test_a_quiet_barge_in_does_not_stay_on_listening(qapp, win, monkeypatch):
    pipe = QuietPipe()
    monkeypatch.setattr(win, "_get_pipeline", lambda: pipe)
    win._on_barge_in_turn(CLIP)
    assert win._voice_state == "listening"
    assert pump(qapp, lambda: win._voice_state == "idle", timeout_s=5.0)


# -- H5 and M7 --------------------------------------------------------------


class Router:
    def __init__(self):
        self.now = "fallback-llm"

    def turn(self):
        return self.now, "name"


class ChatPipe:
    llm = "primary-llm"
    tool_registry = type("R", (), {"confirm": None})()
    memory = None
    system_prompt = ""

    def __init__(self):
        self.llm_router = Router()

    def close(self):
        pass


def test_typed_chat_picks_the_model_each_turn_without_moving_the_pipeline(qapp, win, monkeypatch):
    pipe = ChatPipe()
    monkeypatch.setattr(win, "_get_pipeline", lambda: pipe)
    used = []
    monkeypatch.setattr(agent_turn, "run_text_turn", lambda **kw: used.append(kw["llm"]) or "ok")
    win._agent_turn("hi", [])
    pipe.llm_router.now = "primary-llm"
    win._agent_turn("hi", [])
    assert used == ["fallback-llm", "primary-llm"] and pipe.llm == "primary-llm"


def test_chat_timeout_cancels_the_turn_and_drops_the_late_reply(qapp, win, monkeypatch):
    gate, seen = threading.Event(), {}

    def slow(text, history):
        seen["cancel"] = win._turn_cancel
        assert gate.wait(10.0)
        return {"ok": True, "data": {"reply": "LATE REPLY"}, "streamed": False}

    monkeypatch.setattr(win, "_agent_turn", slow)
    win._chat_deadline_s = 0.05
    win.chat_input.setText("hello")
    assert win._send_text("hello")
    assert pump(qapp, lambda: not win._chat_busy, timeout_s=3.0)
    assert seen["cancel"].is_set()
    gate.set()
    pump(qapp, lambda: not win._threads, timeout_s=3.0)
    assert all("LATE REPLY" not in str(m.get("content")) for m in win.history)


def test_voice_watchdog_does_not_time_typed_turns(qapp, win, monkeypatch):
    monkeypatch.setattr(win, "_agent_turn", lambda *a: {"ok": True, "data": {"reply": ""}})
    win._send_text("hello")
    assert win._chat_timer.isActive() and not win._turn_timer.isActive()
    assert win._chat_timer.interval() == 120_000
    pump(qapp, lambda: not win._chat_busy, timeout_s=3.0)
