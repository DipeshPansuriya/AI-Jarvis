"""Row 2357 lane E: pipeline end_turn in finally (N9), stop closes the LLM stream (N15),
current date/time in the system prompt every turn (NEW-03). All stubs."""

import datetime as dt

import numpy as np
import pytest

from jarvis import pipeline as pipeline_mod
from jarvis.pipeline import PipelineError, VoicePipeline
from jarvis.stages.base import AudioClip, SpeechSegment, Transcript


class _Vad:
    def detect(self, clip):
        return [SpeechSegment(clip.samples, clip.sample_rate, 0.0, clip.duration_s)]


class _Stt:
    def transcribe(self, clip):
        return Transcript(text="jarvis, what day is it?", language="en", duration_s=clip.duration_s)


class _Tts:
    name = "stub"

    def __init__(self):
        self.calls = []

    def synthesize(self, text):
        self.calls.append(text)
        return AudioClip(samples=np.full(2400, 0.5, dtype=np.float32), sample_rate=24000)


class _StreamLlm:
    def __init__(self, deltas, boom=False):
        self.deltas, self.boom, self.messages, self.closed, self.pulled = deltas, boom, None, False, 0

    def stream(self, messages):
        self.messages = messages
        try:
            for d in self.deltas:
                self.pulled += 1
                yield d
            if self.boom:
                raise RuntimeError("stream died")
        finally:
            self.closed = True


def _clip():
    return AudioClip(samples=np.zeros(1600, dtype=np.float32), sample_rate=16000)


def _pipe(llm, **kw):
    return VoicePipeline(wake=None, vad=_Vad(), stt=_Stt(), llm=llm, tts=_Tts(), system_prompt="be brief",
                         llm_profile_name="stub", turn_deadline_s=30.0, **kw)


class _Player:
    def __init__(self):
        self.ended = 0

    def enqueue(self, clip):
        return True

    def end_turn(self):
        self.ended += 1


def test_n9_end_turn_runs_even_when_the_turn_errors(tmp_path):
    player = _Player()
    pipe = _pipe(_StreamLlm(["Hello there friend. ", "More text here."], boom=True), chunk_sink=player.enqueue)
    with pytest.raises(RuntimeError):
        pipe._run(_clip(), tmp_path / "o.wav")
    assert player.ended == 1


def test_n9_end_turn_runs_on_success_and_on_empty_reply(tmp_path):
    player = _Player()
    pipe = _pipe(_StreamLlm(["Hello there friend."]), chunk_sink=player.enqueue)
    pipe._run(_clip(), tmp_path / "o.wav")
    assert player.ended == 1
    empty = _pipe(_StreamLlm(["   "]), chunk_sink=player.enqueue)
    with pytest.raises(PipelineError):
        empty._run(_clip(), tmp_path / "o2.wav")
    assert player.ended == 2


def test_n9_explicit_turn_end_hook_is_called(tmp_path):
    calls = []
    pipe = _pipe(_StreamLlm(["Hi there, nice day."]), chunk_sink=lambda c: True)
    pipe.turn_end = lambda: calls.append(1)
    pipe._run(_clip(), tmp_path / "o.wav")
    assert calls == [1]


def test_n15_after_user_stop_the_llm_stream_is_closed_not_drained(tmp_path):
    llm = _StreamLlm(["First sentence is here. "] + ["Another sentence follows. "] * 50)
    pipe = _pipe(llm, chunk_sink=lambda clip: False)  # the user stopped playback
    result = pipe._run(_clip(), tmp_path / "o.wav")
    assert llm.closed is True and llm.pulled < 5
    assert result.reply_text.startswith("First sentence is here.")


def test_new03_current_local_datetime_is_in_the_system_prompt_every_turn(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline_mod, "_local_now", lambda: dt.datetime(2026, 12, 16, 14, 49, tzinfo=dt.timezone.utc))
    llm = _StreamLlm(["It is Wednesday."])
    pipe = _pipe(llm)
    pipe._run(_clip(), tmp_path / "o.wav")
    system = llm.messages[0]
    assert system.role == "system"
    assert "2026-12-16" in system.content and "Wednesday" in system.content and "14:49" in system.content
    assert system.content.startswith("be brief")
    monkeypatch.setattr(pipeline_mod, "_local_now", lambda: dt.datetime(2027, 1, 2, 9, 5, tzinfo=dt.timezone.utc))
    pipe._run(_clip(), tmp_path / "o2.wav")
    assert "2027-01-02" in llm.messages[0].content and "2026-12-16" not in llm.messages[0].content


def test_new03_date_is_added_even_with_no_base_prompt(tmp_path):
    llm = _StreamLlm(["ok then."])
    pipe = VoicePipeline(wake=None, vad=_Vad(), stt=_Stt(), llm=llm, tts=_Tts(), system_prompt="",
                         llm_profile_name="stub", turn_deadline_s=30.0)
    pipe._run(_clip(), tmp_path / "o.wav")
    assert llm.messages[0].role == "system" and "Current local date" in llm.messages[0].content
