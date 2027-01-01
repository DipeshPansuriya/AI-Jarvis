"""P3-10 / C-FF-14: the two small robustness patterns.

* a tool call whose arguments do not parse raises ToolCallParseError from the
  client and the tool loop retries the LLM call exactly once (fake LLM only:
  no model, no network);
* a stream chunk the server re-delivers is neither appended to the reply nor
  synthesized/enqueued a second time.
"""

import numpy as np
import pytest

from jarvis.pipeline import VoicePipeline
from jarvis.stages.base import (
    AudioClip,
    ChatMessage,
    LlmReply,
    SpeechSegment,
    ToolCallParseError,
    Transcript,
)


class _Vad:
    def detect(self, clip):
        return [SpeechSegment(clip.samples, clip.sample_rate, 0.0, clip.duration_s)]


class _Stt:
    def __init__(self, text="jarvis, remind me about the call"):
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


class _Registry:
    def __init__(self):
        self.executed = []

    def schemas(self):
        return []

    def execute(self, name, args):
        self.executed.append((name, args))
        return "ok"


class _ParseErrorLlm:
    """Fake Ollama-backed client: `fail_times` unparseable tool calls, then an answer."""

    def __init__(self, fail_times=1, text="The forecast says rain later."):
        self.fail_times = fail_times
        self.text = text
        self.calls = 0

    def complete(self, messages, tools=None):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise ToolCallParseError(
                "Ollama tool call 'add_reminder' arguments are not valid JSON"
            )
        return LlmReply(text=self.text, model="fake")


class _StreamLlm:
    def __init__(self, deltas):
        self.deltas = list(deltas)

    def stream(self, messages):
        yield from self.deltas


def _clip():
    return AudioClip(samples=np.zeros(1600, dtype=np.float32), sample_rate=16000)


def _pipe(llm, tts=None, registry=None, **kw):
    return VoicePipeline(
        wake=None, vad=_Vad(), stt=_Stt(), llm=llm, tts=tts or _Tts(),
        system_prompt="", llm_profile_name="stub", turn_deadline_s=30.0,
        tool_registry=registry, **kw,
    )


# ---------- retry once on a tool-call parse error ----------


def test_a_tool_call_parse_error_is_retried_once_and_the_turn_completes(tmp_path):
    llm, registry, tts = _ParseErrorLlm(), _Registry(), _Tts()
    result = _pipe(llm, tts=tts, registry=registry)._run(_clip(), tmp_path / "o.wav")
    assert result.reply_text == "The forecast says rain later."
    assert tts.calls == ["The forecast says rain later."]
    assert llm.calls == 2  # one failed call, one retry that answered
    assert registry.executed == []  # the unparseable call never ran a tool


def test_a_second_parse_error_fails_the_turn_and_never_runs_the_tool(tmp_path):
    llm, registry = _ParseErrorLlm(fail_times=99), _Registry()
    with pytest.raises(ToolCallParseError):
        _pipe(llm, registry=registry)._run(_clip(), tmp_path / "o.wav")
    assert llm.calls == 2  # exactly one retry: it does not loop
    assert registry.executed == []


def test_ollama_complete_raises_tool_call_parse_error_instead_of_using_empty_args(monkeypatch):
    from jarvis.stages import llm as llm_mod
    from jarvis.stages.llm import OllamaNativeLlm

    payload = {
        "model": "m",
        "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "add_reminder", "arguments": '{"text": "'}}],
        },
    }
    monkeypatch.setattr(llm_mod, "_post_json", lambda *a, **k: payload)
    client = OllamaNativeLlm({"base_url": "http://127.0.0.1:9", "model": "m"})
    with pytest.raises(ToolCallParseError):
        client.complete(
            [ChatMessage(role="user", content="remind me")], tools=[{"type": "function"}]
        )


def test_ollama_string_arguments_are_still_parsed(monkeypatch):
    from jarvis.stages import llm as llm_mod
    from jarvis.stages.llm import OllamaNativeLlm

    payload = {
        "model": "m",
        "message": {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "add_reminder", "arguments": '{"text": "call mom"}'}}],
        },
    }
    monkeypatch.setattr(llm_mod, "_post_json", lambda *a, **k: payload)
    reply = OllamaNativeLlm({"base_url": "http://127.0.0.1:9", "model": "m"}).complete(
        [ChatMessage(role="user", content="remind me")], tools=[{"type": "function"}]
    )
    assert reply.tool_calls[0].name == "add_reminder"
    assert reply.tool_calls[0].arguments == {"text": "call mom"}


# ---------- a re-delivered stream chunk is never enqueued twice ----------


def test_a_re_delivered_stream_chunk_is_not_spoken_or_enqueued_twice(tmp_path):
    tts, texts, enqueued = _Tts(), [], []
    pipe = _pipe(
        _StreamLlm(["Hello there. ", "Hello there. ", "How are you today?"]),
        tts=tts,
        text_sink=texts.append,
        chunk_sink=lambda clip: enqueued.append(clip) or True,
    )
    result = pipe._run(_clip(), tmp_path / "o.wav")
    assert tts.calls == ["Hello there.", "How are you today?"]
    assert texts == ["Hello there.", "How are you today?"]
    assert len(enqueued) == 2
    assert result.reply_text == "Hello there. How are you today?"


def test_a_duplicate_fragment_mid_sentence_is_fed_to_the_segmenter_once(tmp_path):
    tts = _Tts()
    pipe = _pipe(
        _StreamLlm(["The weather in Pune ", "The weather in Pune ", "is thirty degrees today."]),
        tts=tts,
    )
    result = pipe._run(_clip(), tmp_path / "o.wav")
    assert tts.calls == ["The weather in Pune is thirty degrees today."]
    assert result.reply_text == "The weather in Pune is thirty degrees today."


def test_a_sentence_repeated_later_in_the_reply_is_still_delivered(tmp_path):
    tts = _Tts()
    pipe = _pipe(
        _StreamLlm(["The sky is blue today. ", "Was that thunder? ", "The sky is blue today. "]),
        tts=tts,
    )
    result = pipe._run(_clip(), tmp_path / "o.wav")
    assert tts.calls == ["The sky is blue today.", "Was that thunder?", "The sky is blue today."]
    assert result.reply_text.strip() == "The sky is blue today. Was that thunder? The sky is blue today."
