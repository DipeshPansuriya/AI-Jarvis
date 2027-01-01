"""UI feeds the recorder through mic.EarlyStt (row 2387, W4 + Lane W1). Fake recorder, fake pipeline: no audio."""

import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

pytest.importorskip("PySide6")

from jarvis import mic as mic_mod, pipeline as pipeline_mod  # noqa: E402
from jarvis.stages.base import AudioClip  # noqa: E402
from test_desktop_qt import win, qapp, pump, _fake_keychain, _fresh_mic_session  # noqa: E402,F401

FRAME = mic_mod.FRAME_SAMPLES


def _energy_vad(frame):
    return 1.0 if float(np.abs(frame).mean()) > 0.05 else 0.0


def speech(frames):
    return [np.full(FRAME, 0.3, dtype=np.float32) for _ in range(frames)]


def quiet(frames):
    return [np.zeros(FRAME, dtype=np.float32) for _ in range(frames)]


class FakeRecorder:
    """Looks like desktop_qt.MicRecorder; blocks are pushed by the test."""

    sample_rate = 16000
    peak = 0.0
    running = True

    def __init__(self):
        self.blocks, self._fed, self.device = [], 0, None

    def start(self):
        self.blocks, self._fed = [], 0

    def unfed_blocks(self):
        out, self._fed = self.blocks[self._fed:], len(self.blocks)
        return out

    def stop(self):
        blocks, self.blocks = self.blocks, []
        return AudioClip(np.concatenate(blocks), 16000, "mic") if blocks else None

    def elapsed_s(self):
        return 5.0


class Pipe:
    def __init__(self):
        self.fast_path = None
        self.wake = type("W", (), {})()  # not name-gated
        self.stop_hook = None
        self.tool_registry = None
        self.transcribed = []
        self.runs = []

    def transcribe_clip(self, clip):
        self.transcribed.append(clip)
        return "what time is it"

    def cancel_turn(self):
        pass

    def run_clip(self, clip, path, **kw):
        self.runs.append((clip, kw))
        raise pipeline_mod.StopRequested("test ends the turn quietly")


def _setup(win, monkeypatch, enabled=True):
    monkeypatch.setenv("JARVIS_ALLOW_REAL_PIPELINE", "1")
    monkeypatch.setattr(mic_mod, "default_frame_vad", lambda *a, **k: _energy_vad)
    pipe = Pipe()
    monkeypatch.setattr(pipeline_mod.VoicePipeline, "from_config", classmethod(lambda cls, *a, **k: pipe))
    monkeypatch.setattr(win.store, "merged", lambda: {"voice": {"early_stt": {"enabled": enabled}}})
    win._get_pipeline()
    win.recorder = FakeRecorder()
    win.recorder.start()
    win._mic_recording = True
    win._set_voice_state("listening")
    win._early_begin()
    return pipe


def _feed(win, blocks):
    for block in blocks:
        win.recorder.blocks.append(block)
        win._feed_early()


def _wait_for_run(qapp, pipe):
    deadline = time.monotonic() + 8
    while not pipe.runs and time.monotonic() < deadline:
        pump(qapp)
        time.sleep(0.02)
    assert pipe.runs, "run_clip was never called"
    return pipe.runs[0]


def test_a_pause_before_the_stop_hands_the_transcript_to_run_clip(qapp, win, monkeypatch):
    pipe = _setup(win, monkeypatch)
    _feed(win, quiet(3) + speech(15) + quiet(14))  # speech, then 0.45 s of quiet (> trigger 0.3 s)
    win._finish_listening()
    clip, kw = _wait_for_run(qapp, pipe)
    assert kw.get("transcript") == "what time is it"
    assert len(pipe.transcribed) == 1                      # STT ran once, inside the pause
    assert np.array_equal(clip.samples, pipe.transcribed[0].samples)  # and for exactly this audio


def test_speech_that_continues_discards_the_early_text(qapp, win, monkeypatch):
    pipe = _setup(win, monkeypatch)
    _feed(win, speech(15) + quiet(11) + speech(10) + quiet(2))  # paused, then kept talking
    win._finish_listening()
    _clip, kw = _wait_for_run(qapp, pipe)
    assert kw.get("transcript") is None                    # a wrong transcript is never used


def test_flag_off_means_the_normal_path(qapp, win, monkeypatch):
    pipe = _setup(win, monkeypatch, enabled=False)
    assert win._early is None
    _feed(win, speech(15) + quiet(14))
    win._finish_listening()
    clip, kw = _wait_for_run(qapp, pipe)
    assert kw.get("transcript") is None and pipe.transcribed == []
    assert clip.samples.size == 29 * FRAME


def test_no_pipeline_yet_means_no_early_stt(qapp, win):
    win._pipeline = None
    win._early_begin()
    win._feed_early()  # nothing to feed, must not raise


def test_a_broken_early_stage_falls_back_to_normal_stt(qapp, win, monkeypatch):
    pipe = _setup(win, monkeypatch)

    def boom(_block):
        raise RuntimeError("vad broke")

    monkeypatch.setattr(win._early, "feed", boom)
    _feed(win, speech(15) + quiet(14))
    win._finish_listening()
    clip, kw = _wait_for_run(qapp, pipe)
    assert kw.get("transcript") is None and clip.samples.size == 29 * FRAME


def test_recorder_hands_out_each_block_once():
    rec = mic_mod_recorder()
    rec._blocks = [np.zeros(4, dtype=np.float32), np.ones(4, dtype=np.float32)]
    assert len(rec.unfed_blocks()) == 2
    assert rec.unfed_blocks() == []
    rec._blocks.append(np.zeros(4, dtype=np.float32))
    assert len(rec.unfed_blocks()) == 1


def mic_mod_recorder():
    from jarvis.desktop_qt import MicRecorder

    return MicRecorder()


def test_the_shipped_default_is_on():
    from pathlib import Path

    import yaml

    raw = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "jarvis.yaml").read_text())
    assert raw["voice"]["early_stt"]["enabled"] is True
