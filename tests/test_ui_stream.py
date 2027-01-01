"""Streaming playback wiring: Stop is instant, sentences play as they arrive (8a)."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

pytest.importorskip("PySide6")

from jarvis.audio_player import NullBackend  # noqa: E402
from jarvis.echo_guard import EchoGuard  # noqa: E402
from jarvis.io import AudioClip  # noqa: E402
from test_desktop_qt import win, qapp, pump, _fake_keychain, _fresh_mic_session  # noqa: E402,F401


class FakeResult:
    transcript_text = "what time is it"
    reply_text = "It is noon. Lunch time."
    llm_profile = "splash"
    output_path = "/tmp/none.wav"


class FakePipe:
    """Hands two sentences to whatever chunk_sink it is given, like VoicePipeline."""

    def __init__(self, guard):
        self.echo_guard = guard
        self.sinks = []
        self.wake = type("W", (), {"name": "x", "always_listen": True})()

    def run_clip(self, clip, out, chunk_sink=None, **kw):
        self.sinks.append(chunk_sink)
        for _ in range(2):
            if chunk_sink is not None and chunk_sink(AudioClip(np.ones(2400, np.float32) * 0.1, 24000, "t")) is False:
                break
        return FakeResult()

    def close(self):
        self.closed = True


def _arm(win):
    win._mic_enabled = True
    win._player_backend = NullBackend()
    win._pipeline = FakePipe(EchoGuard())


def _speak_turn(win, qapp):
    clip = AudioClip(np.ones(1600, np.float32) * 0.1, 16000, "t")
    win.recorder.stop = lambda: clip
    win._mic_recording = True
    win._finish_listening()
    pump(qapp, lambda: win._pipeline.sinks, timeout_s=5.0)
    pump(qapp, lambda: win._voice_state == "speaking", timeout_s=5.0)


def test_a_voice_turn_streams_sentences_into_the_player(qapp, win):
    _arm(win)
    _speak_turn(win, qapp)
    player = win._player
    assert player is not None and player.is_playing
    assert win._pipeline.sinks[0] is not None
    assert win._voice_state == "speaking"
    assert win.big_mic.state == "speaking"
    # drain by hand (no device): the idle event ends the turn
    while player.is_playing:
        player.fill(480)
    pump(qapp, lambda: win._voice_state == "idle", timeout_s=5.0)
    assert win._voice_state == "idle"


def test_stop_is_instant_and_goes_through_the_player(qapp, win):
    _arm(win)
    _speak_turn(win, qapp)
    player = win._player
    assert player.is_playing
    win.stop_button.click()
    assert not player.is_playing                # the queue is empty right now
    assert float(np.abs(player.fill(480)).max()) == 0.0  # the next block is silence
    pump(qapp)
    assert win._voice_state == "idle"
    assert win.big_mic.state in ("idle", "muted")


def test_a_chunk_from_a_stopped_turn_is_dropped(qapp, win):
    _arm(win)
    player = win._get_player(win._pipeline)
    _, sink = win._turn_sink(win._pipeline)
    player.stop()  # Stop pressed before the late sentence arrives
    assert sink(AudioClip(np.ones(2400, np.float32), 24000, "t")) is False


def test_muted_replies_never_build_a_player(qapp, win):
    _arm(win)
    win._speak_replies = False
    assert win._turn_sink(win._pipeline) == (None, None)


def test_hands_free_waits_while_the_echo_guard_is_active(qapp, win):
    _arm(win)
    guard = win._pipeline.echo_guard
    guard.begin_speaking()
    started = []
    win._begin_listening = lambda user_initiated=True: started.append(1)
    win._hands_free = True
    win._handsfree_left = 1
    win._handsfree_tick()
    assert started == [] and win._handsfree_left == 1  # still waiting
    guard.end_speaking()
    guard._quiet_at = 0.0  # tail over
    win._handsfree_tick()
    assert started == [1]


def test_close_closes_the_player_and_the_pipeline(qapp, win):
    _arm(win)
    _speak_turn(win, qapp)
    pipe = win._pipeline
    win.shutdown()
    assert win._player is None
    assert getattr(pipe, "closed", False) is True


class SlowPipe(FakePipe):
    """Holds the first sentence until the test lets it go (a slow LLM/TTS)."""

    def __init__(self, guard):
        super().__init__(guard)
        import threading

        self.gate = threading.Event()
        self.results = []

    def run_clip(self, clip, out, chunk_sink=None, **kw):
        self.sinks.append(chunk_sink)
        assert self.gate.wait(10.0)
        accepted = chunk_sink(AudioClip(np.ones(2400, np.float32) * 0.1, 24000, "t")) if chunk_sink else None
        self.results.append(accepted)
        return FakeResult()


def test_stop_while_thinking_rejects_the_late_chunk_and_never_speaks(qapp, win):
    """C1-01: Stop/Esc in 'thinking' must abandon the turn, not just flip the label."""
    win._mic_enabled = True
    win._player_backend = NullBackend()
    pipe = win._pipeline = SlowPipe(EchoGuard())
    clip = AudioClip(np.ones(1600, np.float32) * 0.1, 16000, "t")
    win.recorder.stop = lambda: clip
    win._mic_recording = True
    win._finish_listening()
    pump(qapp, lambda: pipe.sinks, timeout_s=5.0)
    assert win._voice_state == "thinking"
    assert win._turn_timer.isActive()
    states = []
    original = win._set_voice_state
    win._set_voice_state = lambda s, *a, **k: (states.append(s), original(s, *a, **k))[1]
    try:
        win.stop_button.click()                   # Stop while thinking
        assert win._voice_state == "idle"
        assert win._turn_abandoned is True
        assert not win._turn_timer.isActive()
    finally:
        pipe.gate.set()                           # the late sentence now arrives
    pump(qapp, lambda: pipe.results, timeout_s=5.0)
    pump(qapp)
    assert pipe.results == [False]                # rejected by the bumped generation
    assert win._player is not None and not win._player.is_playing
    assert "speaking" not in states
    assert win._voice_state == "idle"


def test_shutdown_refuses_audio_first_then_joins_workers_then_closes_player_and_pipeline(qapp, win):
    """C1-05: a worker still making a sentence must hit a refusing player, and the
    player and pipeline are closed only after the worker has finished."""
    import threading

    events = []
    win._mic_enabled = True
    win._player_backend = NullBackend()
    pipe = win._pipeline = SlowPipe(EchoGuard())
    orig_run = pipe.run_clip

    def run_clip(*a, **k):
        try:
            return orig_run(*a, **k)
        finally:
            events.append("worker_done")

    pipe.run_clip = run_clip
    pipe.close = lambda: events.append("pipeline_close")
    clip = AudioClip(np.ones(1600, np.float32) * 0.1, 16000, "t")
    win.recorder.stop = lambda: clip
    win._mic_recording = True
    win._finish_listening()
    pump(qapp, lambda: pipe.sinks, timeout_s=5.0)
    player = win._get_player(pipe)
    begin, close = player.begin_close, player.close
    player.begin_close = lambda: (events.append("begin_close"), begin())[1]
    player.close = lambda: (events.append("player_close"), close())[1]
    threading.Timer(0.3, pipe.gate.set).start()   # the worker ends while shutdown joins
    win.shutdown()
    assert pipe.results == [False]                # the late sentence was refused
    assert player._backend.running is False
    assert events.index("begin_close") < events.index("worker_done")
    assert events.index("worker_done") < events.index("player_close")
    assert events.index("worker_done") < events.index("pipeline_close")
