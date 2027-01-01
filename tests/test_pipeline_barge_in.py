"""Row 2510: pipeline wiring for barge-in — stop once, echo-gated, flag off keeps old order.

Every stage is a stub, the clock is a fake and the player is a fake: no model,
mic, speaker or sleep anywhere.
"""

import copy

import numpy as np
import pytest

from jarvis.echo_guard import EchoGuard
from jarvis.pipeline import VoicePipeline
from jarvis.stages.base import AudioClip, LlmReply, SpeechSegment, Transcript

FRAME = 512
STEP = FRAME / 16000  # 32 ms


class FakeClock:
    def __init__(self, start: float = 100.0):
        self.t = start

    def __call__(self) -> float:
        return self.t


class FakePlayer:
    """The small part of AudioPlayer barge-in uses; stop() ends the echo guard's speech."""

    def __init__(self, guard):
        self.guard = guard
        self.playing = False
        self.stops = 0
        self.generation = 0
        self.level = 0.0

    @property
    def is_playing(self) -> bool:
        return self.playing

    @property
    def output_level(self) -> float:
        return self.level

    def begin(self) -> None:
        self.playing = True
        self.guard.begin_speaking()

    def stop(self) -> None:
        self.stops += 1
        self.generation += 1
        self.playing = False
        self.guard.end_speaking()

    def enqueue(self, clip, generation=None) -> bool:
        return True


class _Vad:
    def detect(self, clip):
        return [SpeechSegment(clip.samples, clip.sample_rate, 0.0, clip.duration_s)]


class _Stt:
    def __init__(self, text="jarvis, what is up?"):
        self.text = text

    def transcribe(self, clip):
        return Transcript(text=self.text, language="en", duration_s=clip.duration_s)


class _Tts:
    name = "stub-tts"

    def __init__(self):
        self.calls = []

    def synthesize(self, text):
        self.calls.append(text)
        return AudioClip(samples=np.full(2400, 0.5, dtype=np.float32), sample_rate=24000)


class _BufferedLlm:
    def __init__(self, text):
        self.text = text

    def complete(self, messages, tools=None):
        return LlmReply(text=self.text, model="stub")


class _Registry:
    def schemas(self):
        return []

    def execute(self, name, args):
        return "ok"


def _clip():
    return AudioClip(samples=np.zeros(1600, dtype=np.float32), sample_rate=16000)


def _pipe(llm, tts=None, registry=None, **kw):
    return VoicePipeline(
        wake=None, vad=_Vad(), stt=_Stt(), llm=llm, tts=tts or _Tts(),
        system_prompt="", llm_profile_name="stub", turn_deadline_s=30.0,
        tool_registry=registry, **kw,
    )


def _rig(**kw):
    clock = FakeClock()
    guard = EchoGuard(clock=clock)
    player = FakePlayer(guard)
    pipe = _pipe(_BufferedLlm("A reply that is long enough to speak."),
                 echo_guard=guard, barge_in=True, barge_in_clock=clock, **kw)
    pipe._killswitch = lambda: None
    pipe.bind_player(player)
    return pipe, player, guard, clock


def _feed(pipe, clock, n, peak=0.0):
    events = []
    for _ in range(n):
        events.append(pipe.feed_barge_in(np.full(FRAME, peak, dtype=np.float32), now=clock.t))
        clock.t += STEP
    return events


def _arm(pipe, player, clock, peak=0.1):
    player.begin()
    return _feed(pipe, clock, 5, peak=peak)  # 160 ms arm window


# -- the core behaviour ------------------------------------------------------


def test_speech_during_playback_stops_audio_once_and_opens_the_next_turn():
    pipe, player, guard, clock = _rig()
    got = []
    pipe.attach_barge_in(handler=got.append)

    assert "trigger" not in _arm(pipe, player, clock, peak=0.1)
    events = _feed(pipe, clock, 7, peak=0.6)
    assert "trigger" in events
    assert player.stops == 1  # playback stopped immediately, once

    # The monitor keeps capturing; when the user stops, the fresh utterance is handed over.
    assert "utterance_ready" in _feed(pipe, clock, 25, peak=0.02)
    assert len(got) == 1 and got[0].sample_rate == 16000
    assert got[0].duration_s > 0.2

    # One interrupt per turn: shouting again does not stop anything twice.
    assert "trigger" not in _feed(pipe, clock, 20, peak=0.9)
    assert player.stops == 1
    assert pipe._barge_stats["triggers"] == 1
    assert pipe._barge_stats["stopped"] == 1
    assert pipe._barge_stats["utterances"] == 1


def test_a_short_blip_does_not_stop_playback():
    pipe, player, guard, clock = _rig()
    _arm(pipe, player, clock, peak=0.1)
    _feed(pipe, clock, 5, peak=0.6)   # 160 ms
    _feed(pipe, clock, 3, peak=0.02)  # it ended
    _feed(pipe, clock, 10, peak=0.02)
    assert player.stops == 0


def test_our_own_playback_is_not_a_trigger():
    pipe, player, guard, clock = _rig()
    _arm(pipe, player, clock, peak=0.45)
    _feed(pipe, clock, 30, peak=0.45)  # the reply leaking back into the mic
    assert player.stops == 0
    assert pipe._barge_stats["triggers"] == 0


def test_barge_in_cancels_the_in_flight_turn():
    pipe, player, guard, clock = _rig()
    _arm(pipe, player, clock, peak=0.1)
    before = pipe._cancel_before
    assert "trigger" in _feed(pipe, clock, 7, peak=0.6)
    assert pipe._cancel_before > before  # TTS/LLM checks raise TurnCancelled


def test_a_handler_failure_never_breaks_the_capture():
    pipe, player, guard, clock = _rig()
    pipe.attach_barge_in(handler=lambda clip: (_ for _ in ()).throw(RuntimeError("boom")))
    _arm(pipe, player, clock, peak=0.1)
    _feed(pipe, clock, 7, peak=0.6)
    assert "utterance_ready" in _feed(pipe, clock, 25, peak=0.02)
    assert player.stops == 1


# -- the old loop stays intact ----------------------------------------------


def test_flag_off_keeps_the_old_one_by_one_order_and_never_stops(tmp_path):
    tts = _Tts()
    got = []
    player = FakePlayer(EchoGuard())

    def sink(clip):
        got.append(len(tts.calls))
        return True

    pipe = _pipe(_BufferedLlm("First sentence is here. Second one follows now. Third and last."),
                 tts=tts, registry=_Registry(), chunk_sink=sink, barge_in=False)
    pipe._killswitch = lambda: None
    pipe.bind_player(player)
    assert pipe.barge_monitor is None  # flag off: no monitor, no capture thread

    player.begin()
    for _ in range(40):
        assert pipe.feed_barge_in(np.full(FRAME, 0.9, dtype=np.float32)) == "off"
    assert player.stops == 0

    result = pipe._run(_clip(), tmp_path / "o.wav")
    assert tts.calls == ["First sentence is here.", "Second one follows now.", "Third and last."]
    assert got == [1, 2, 3]  # sentence 1 played while 2 and 3 were still synthesized
    assert result.reply_text.startswith("First sentence")


def test_flag_off_keeps_the_echo_guard_frame_behaviour():
    guard = EchoGuard()
    guard.begin_speaking()
    assert guard.accept_frame(0.9) == "ignore"  # the old "mic closed while speaking"
    guard.end_speaking()


def test_hands_free_rearm_still_waits_for_the_echo_tail_after_a_barge_in():
    pipe, player, guard, clock = _rig()
    _arm(pipe, player, clock, peak=0.1)
    assert "trigger" in _feed(pipe, clock, 7, peak=0.6)
    # stop() ended our speech: the old tail keeps hands-free from listening too early.
    assert guard.active is True
    assert 0.0 < guard.remaining_tail_s() <= 0.8
    clock.t += 0.9
    assert guard.active is False


# -- config ------------------------------------------------------------------


def test_shipped_config_defaults_barge_in_on(shipped_cfg):
    assert shipped_cfg.raw["app"]["barge_in"] is True


def test_config_rejects_a_non_boolean(shipped_cfg):
    from jarvis.config import ConfigError, JarvisConfig

    raw = copy.deepcopy(shipped_cfg.raw)
    raw["app"]["barge_in"] = "yes"
    with pytest.raises(ConfigError, match="app.barge_in"):
        JarvisConfig.from_dict(raw)


def test_from_config_reads_the_flag(shipped_cfg, monkeypatch):
    from jarvis import pipeline as pl
    from jarvis.config import JarvisConfig

    for name in ("build_wake", "build_vad", "build_stt", "build_tts", "build_llm"):
        monkeypatch.setattr(pl, name, lambda *a, **k: object())

    def build(raw):
        raw = copy.deepcopy(raw)
        raw["tools"]["enabled"] = False
        raw["memory"]["enabled"] = False
        return pl.VoicePipeline.from_config(JarvisConfig.from_dict(raw))

    on = build(shipped_cfg.raw)
    try:
        assert on.barge_in is True
        assert on.barge_in_source is not None  # armed for the live capture thread
        assert on._barge_thread is None        # no device until bind_player
        assert on.barge_in_auto_turn is True
    finally:
        on.close()

    raw = copy.deepcopy(shipped_cfg.raw)
    raw["app"]["barge_in"] = False
    off = build(raw)
    try:
        assert off.barge_in is False and off.barge_in_source is None
        assert off.barge_monitor is None
    finally:
        off.close()
