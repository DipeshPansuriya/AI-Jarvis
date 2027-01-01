"""Row 2598: silence is a quiet outcome, not an error.

- a capture with no VAD speech / an empty / too-short transcript returns a
  quiet RunResult when the caller asks for it (hands-free/wake turns), and
  still raises PipelineError for the interactive path (mic tap) so the window
  can decide;
- the always-on loop's governor logs at most a couple of lines for 100 silent
  captures and backs off instead of spinning.
"""

from __future__ import annotations

import numpy as np
import pytest

from jarvis.io import read_wav, write_wav
from jarvis.pipeline import PipelineError, VoicePipeline
from jarvis.stages.base import AudioClip, LlmReply, SpeechSegment, Transcript
from jarvis.stages.wake import PushToTalkWake
from jarvis.voice_loop import SilenceGovernor

HELLO = "tests/fixtures/hello.wav"


def _silent_wav(tmp_path):
    path = tmp_path / "silent.wav"
    write_wav(path, AudioClip(samples=np.zeros(16000, dtype=np.float32), sample_rate=16000))
    return path


def _pipeline(vad, stt, tmp_path):
    wake = PushToTalkWake(
        {"capture": "file", "sample_rate": 16000, "duration_s": 2},
        capture_fn=lambda sample_rate, window_s: read_wav(HELLO, target_rate=sample_rate),
    )

    class StubLlm:
        name = "stub"
        timeout_s = 30.0

        def complete(self, messages):
            return LlmReply(text="Hello there", model="stub")

    class StubTts:
        def synthesize(self, text):
            return AudioClip(samples=np.zeros(2400, dtype=np.float32), sample_rate=24000)

    return VoicePipeline(
        wake=wake, vad=vad, stt=stt, llm=StubLlm(), tts=StubTts(),
        system_prompt="be brief", llm_profile_name="stub",
    )


class _SilentVad:
    def detect(self, clip):
        return []


class _TalkingVad:
    def detect(self, clip):
        return [SpeechSegment(clip.samples, clip.sample_rate, 0.0, clip.duration_s)]


class _EmptyStt:
    def transcribe(self, clip):
        return Transcript(text="", language="en", duration_s=clip.duration_s)


class _ShortStt:
    def transcribe(self, clip):
        return Transcript(text="x", language="en", duration_s=clip.duration_s)


def test_silent_capture_is_quiet_when_asked_and_an_error_when_not(tmp_path):
    pipe = _pipeline(_SilentVad(), _EmptyStt(), tmp_path)
    clip = read_wav(_silent_wav(tmp_path), target_rate=16000)
    out = tmp_path / "reply.wav"

    quiet = pipe.run_clip(clip, out, quiet=True)

    assert quiet.quiet is True
    assert quiet.reason == "no_speech"
    assert quiet.reply_text == ""
    assert quiet.output_path == out  # the turn still closes with its output path


def test_empty_transcript_is_quiet_when_asked(tmp_path):
    pipe = _pipeline(_TalkingVad(), _EmptyStt(), tmp_path)
    clip = read_wav(HELLO, target_rate=16000)

    quiet = pipe.run_clip(clip, tmp_path / "reply.wav", quiet=True)

    assert quiet.quiet is True
    assert quiet.reason == "empty_transcript"


def test_too_short_transcript_is_quiet_when_asked(tmp_path):
    pipe = _pipeline(_TalkingVad(), _ShortStt(), tmp_path)
    clip = read_wav(HELLO, target_rate=16000)

    quiet = pipe.run_clip(clip, tmp_path / "reply.wav", quiet=True)

    assert quiet.quiet is True
    assert quiet.reason == "too_short"


def test_interactive_path_still_reports_silence_as_an_error(tmp_path):
    """A mic tap is user intent: it must not be swallowed silently."""
    pipe = _pipeline(_SilentVad(), _EmptyStt(), tmp_path)
    clip = read_wav(_silent_wav(tmp_path), target_rate=16000)

    with pytest.raises(PipelineError):
        pipe.run_clip(clip, tmp_path / "reply.wav")


def test_a_real_turn_still_answers(tmp_path):
    pipe = _pipeline(_TalkingVad(), _EmptyStt(), tmp_path)
    # Replace the empty STT with a real transcript for this one turn.
    class _Stt(_EmptyStt):
        def transcribe(self, clip):
            return Transcript(text="hello jarvis", language="en", duration_s=clip.duration_s)

    pipe.stt = _Stt()
    result = pipe.run_clip(read_wav(HELLO, target_rate=16000), tmp_path / "reply.wav")

    assert result.quiet is False
    assert result.transcript_text == "hello jarvis"
    assert result.reply_text == "Hello there"
    assert result.llm_profile == "stub"


def test_hundred_silent_captures_produce_at_most_three_log_lines():
    lines: list[str] = []
    governor = SilenceGovernor(logger=lines.append, wake_available=lambda: False)

    actions = [governor.note_empty("no_speech", after_wake=True) for _ in range(100)]

    assert len(lines) <= 3, lines
    assert len(lines) <= 3, lines
    # The first capture re-arms; after the streak limit every one backs off,
    # and the backoff saturates at the 30 s cap instead of spinning at 1 s.
    assert all(action == "backoff" for action, _ in actions[1:])
    assert actions[-1][1] == 30.0
    assert governor.empty_captures == 100


def test_a_real_utterance_clears_the_empty_streak():
    governor = SilenceGovernor(logger=lambda _m: None, wake_available=lambda: False)
    governor.note_empty("no_speech", after_wake=True)
    governor.note_empty("no_speech", after_wake=True)
    assert governor.mode == "backoff"

    governor.note_utterance()

    assert governor.consecutive_empty == 0
    assert governor.mode == "active"