"""TTS warmup test: the one-time Kokoro load must overlap with the LLM.

Measured on this Mac: the first Kokoro synth costs ~6.5 s of model load on
top of ~0.9 s of synthesis. The pipeline now starts a daemon warmup thread
before the LLM stage, so a slow LLM hides the load behind inference. These
tests use a fake TTS with the same lazy-load contract and a controllable
LLM latency; they prove the load is not added twice and is overlapped when
the LLM is slower than the load.
"""

import threading
import time

import numpy as np

from jarvis.pipeline import VoicePipeline
from jarvis.stages.base import AudioClip, LlmReply, SpeechSegment, Transcript


class _StubVad:
    def detect(self, clip):
        return [SpeechSegment(clip.samples, clip.sample_rate, 0.0, clip.duration_s)]


class _StubStt:
    def transcribe(self, clip):
        return Transcript(text="jarvis, what time is it?", language="en",
                          duration_s=clip.duration_s)


class _LoadingTts:
    """Mimics KokoroTts: lazy _load under a lock, idempotent, with warmup."""

    name = "loading-tts"

    def __init__(self, load_s=1.0, synth_s=0.02):
        self.load_s = load_s
        self.synth_s = synth_s
        self.loaded = False
        self.load_calls = 0
        self._lock = threading.Lock()

    @property
    def is_loaded(self):
        return self.loaded

    def _load(self):
        with self._lock:
            if self.loaded:
                return
            time.sleep(self.load_s)
            self.loaded = True
            self.load_calls += 1

    def warmup(self):
        self._load()

    def synthesize(self, text):
        self._load()
        time.sleep(self.synth_s)
        return AudioClip(
            samples=np.full(2400, 0.5, dtype=np.float32), sample_rate=24000
        )


class _SlowLlm:
    name = "slow"

    def __init__(self, delay_s):
        self.delay_s = delay_s

    def complete(self, messages, tools=None):
        time.sleep(self.delay_s)
        return LlmReply(text="One short reply.", model="slow")


class _FastLlm:
    name = "fast"

    def complete(self, messages, tools=None):
        time.sleep(0.05)
        return LlmReply(text="One short reply.", model="fast")


def _pipeline(llm, tts, logger=None, stt=None):
    return VoicePipeline(
        wake=None,
        vad=_StubVad(),
        stt=stt or _StubStt(),
        llm=llm,
        tts=tts,
        system_prompt="",
        llm_profile_name="stub",
        logger=logger,
        turn_deadline_s=30.0,
    )


def _clip():
    return AudioClip(samples=np.zeros(1600, dtype=np.float32), sample_rate=16000)


def test_tts_load_overlaps_a_slow_llm(tmp_path):
    tts = _LoadingTts(load_s=1.0)
    lines: list[str] = []
    pipe = _pipeline(_SlowLlm(2.5), tts, logger=lines.append)

    result = pipe._run(_clip(), tmp_path / "reply.wav")

    # The 1.0 s load happened during the 2.5 s LLM call, not before TTS.
    assert tts.load_calls == 1
    assert result.first_audio_s < 2.5 + 0.5
    assert result.first_audio_s >= 2.5  # after the LLM reply
    # Buffered complete path logs first_audio == total; it must not include
    # the 1 s model load after the LLM returned.
    assert result.first_audio_s < 3.0


def test_tts_load_not_duplicated_when_the_llm_is_fast(tmp_path):
    tts = _LoadingTts(load_s=1.0)
    pipe = _pipeline(_FastLlm(), tts)

    result = pipe._run(_clip(), tmp_path / "reply.wav")

    # The warmup and the first synthesize race, but the lock loads once and
    # the turn still completes (it may wait for the load, never twice).
    assert tts.load_calls == 1
    assert result.reply_text == "One short reply."
    assert result.first_audio_s is not None


def test_warmup_beats_cold_load(tmp_path):
    """Deterministic A/B: a 2.5 s LLM with a 1.0 s TTS load.

    Warming during the LLM must finish the load before TTS is needed; the
    cold path pays the load after the LLM. The delta is the load itself.
    """

    def run(warmup: bool):
        tts = _LoadingTts(load_s=1.0)
        pipe = _pipeline(_SlowLlm(2.5), tts)
        if not warmup:
            # Simulate the pre-change behavior: no prefetch, so the model
            # load lands in the first synthesize() on the critical path.
            pipe.tts.warmup = lambda: None  # type: ignore[method-assign]
        result = pipe._run(_clip(), tmp_path / f"{'warm' if warmup else 'cold'}.wav")
        return result, tts

    warm, warm_tts = run(True)
    cold, cold_tts = run(False)
    assert warm_tts.load_calls == 1
    assert cold_tts.load_calls == 1
    assert cold.first_audio_s - warm.first_audio_s >= 0.8
    assert warm.first_audio_s < 3.0


def test_tts_without_warmup_still_works(tmp_path):
    """A remote TTS provider without warmup()/is_loaded is untouched."""

    class PlainTts:
        name = "plain"

        def __init__(self):
            self.load_calls = 0
            self._lock = threading.Lock()

        def _load(self):
            with self._lock:
                self.load_calls += 1

        def synthesize(self, text):
            self._load()
            return AudioClip(
                samples=np.full(2400, 0.5, dtype=np.float32), sample_rate=24000
            )

    tts = PlainTts()
    pipe = _pipeline(_FastLlm(), tts)
    result = pipe._run(_clip(), tmp_path / "reply.wav")
    assert result.reply_text == "One short reply."
    assert tts.load_calls == 1


class _WarmupStt(_StubStt):
    """Maya-like STT: lazy load, warmup() on a daemon thread."""

    name = "warmup-stt"

    def __init__(self):
        self.loaded = False
        self.load_calls = 0
        self.events = []
        self._lock = threading.Lock()

    @property
    def is_loaded(self):
        return self.loaded

    def warmup(self):
        with self._lock:
            self.load_calls += 1
        self.events.append("stt-warmup")
        time.sleep(0.2)
        self.loaded = True

    def transcribe(self, clip):
        self.events.append("stt-transcribe")
        return Transcript(text="jarvis, what time is it?", language="en",
                          duration_s=clip.duration_s)


class _OrderLlm(_SlowLlm):
    def __init__(self, delay_s, events):
        super().__init__(delay_s)
        self.events = events

    def complete(self, messages, tools=None):
        self.events.append("llm")
        return super().complete(messages)


def test_stt_warmup_starts_before_the_llm(tmp_path):
    stt = _WarmupStt()
    events = stt.events
    pipe = _pipeline(_OrderLlm(1.0, events), _LoadingTts(load_s=0.01), stt=stt)

    result = pipe._run(_clip(), tmp_path / "reply.wav")

    assert result.reply_text == "One short reply."
    assert stt.load_calls == 1
    # The STT prefetch thread starts before the LLM call, like the TTS one.
    assert events.index("stt-warmup") < events.index("llm")