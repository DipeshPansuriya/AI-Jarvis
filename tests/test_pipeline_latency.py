"""Latency-path tests: TTFA must be measured on both pipeline paths.

The shipped default has tools enabled, so a voice turn takes the buffered
tool-loop path: the full reply is synthesized before playback, and first
audio == total. The plain-chat path streams and synthesizes sentence by
sentence, so first audio lands before the reply ends. Both paths must report
a real number (the old code returned None on the buffered path, which hid
the gap from the logs and from benchmarks).
"""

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


def _pipeline(llm, logger=None, tts=None):
    return VoicePipeline(
        wake=None,
        vad=_StubVad(),
        stt=_StubStt(),
        llm=llm,
        tts=tts or _DelayedTts(),
        system_prompt="",
        llm_profile_name="stub",
        logger=logger,
        turn_deadline_s=30.0,
    )


def _clip():
    return AudioClip(samples=np.zeros(1600, dtype=np.float32), sample_rate=16000)


class _DelayedTts:
    """Synthesizes on a fixed budget and records the order of calls."""

    name = "stub-tts"

    def __init__(self, per_call_s=0.3, samples=2400):
        self.per_call_s = per_call_s
        self.samples = samples
        self.calls = []

    def synthesize(self, text):
        import time

        self.calls.append(text)
        time.sleep(self.per_call_s)
        return AudioClip(
            samples=np.full(self.samples, 0.5, dtype=np.float32), sample_rate=24000
        )


class _StreamingLlm:
    name = "stub-stream"

    def __init__(self, sentences, delay_s=0.2):
        self.sentences = sentences
        self.delay_s = delay_s

    def stream(self, messages):
        import time

        for sentence in self.sentences:
            time.sleep(self.delay_s)
            yield sentence


class _BufferedLlm:
    name = "stub-buffered"

    def __init__(self, text, delay_s=2.0):
        self.text = text
        self.delay_s = delay_s

    def complete(self, messages, tools=None):
        import time

        time.sleep(self.delay_s)
        return LlmReply(text=self.text, model="stub-buffered")


def test_streaming_path_first_audio_before_reply_ends(tmp_path):
    sentences = ["First sentence. ", "Second sentence. ", "Third sentence."]
    llm = _StreamingLlm(sentences, delay_s=0.2)
    tts = _DelayedTts(per_call_s=0.3)
    lines: list[str] = []
    pipe = _pipeline(llm, logger=lines.append, tts=tts)

    result = pipe._run(_clip(), tmp_path / "stream.wav")

    # Three sentences, each synthesized after its delta arrives: the first
    # audio must land well before the whole reply has been generated.
    assert result.first_audio_s is not None
    assert result.first_audio_s < 1.5  # 0.2s delta + 0.3s tts, not 3x
    assert len(tts.calls) == 3
    logged = "\n".join(lines)
    assert "ttft" in logged
    assert "buffered" not in logged


def test_buffered_path_reports_first_audio_equal_to_total(tmp_path):
    llm = _BufferedLlm("One short reply. ", delay_s=1.0)
    tts = _DelayedTts(per_call_s=0.4)
    lines: list[str] = []
    pipe = _pipeline(llm, logger=lines.append, tts=tts)

    result = pipe._run(_clip(), tmp_path / "buffered.wav")

    # No stream(): the complete() path buffers LLM+TTS, so first audio is
    # the whole turn, and the log must say so instead of reporting None.
    assert result.first_audio_s is not None
    assert result.first_audio_s >= 1.0  # after the LLM delay
    assert "buffered" in "\n".join(lines)
    assert "first_audio" in "\n".join(lines)


def test_pipeline_builds_stages_once_and_reuses_them(tmp_path):
    """A turn must not rebuild the stage objects (no repeated model loads)."""

    class CountingLlm:
        name = "counting"

        def __init__(self):
            self.complete_calls = 0

        def complete(self, messages, tools=None):
            self.complete_calls += 1
            return LlmReply(text="hello there.", model="counting")

    class CountingTts(_DelayedTts):
        def __init__(self):
            super().__init__(per_call_s=0.0)
            self.loads = 0
            self._done = False

        def _load(self):
            if not self._done:
                self.loads += 1
                self._done = True

        def synthesize(self, text):
            self._load()
            return super().synthesize(text)

    llm = CountingLlm()
    tts = CountingTts()
    pipe = _pipeline(llm, tts=tts)
    for i in range(2):
        pipe._run(_clip(), tmp_path / f"turn{i}.wav")
    assert llm.complete_calls == 2
    # The stage instance is the one built at construction; _load runs once
    # and is reused by the second turn.
    assert tts.loads == 1
    assert pipe.tts is tts
    assert pipe.llm is llm