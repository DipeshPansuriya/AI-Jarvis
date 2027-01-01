"""End-to-end tests.

The file-mode loop (fixed wav -> VAD -> STT -> LLM -> TTS -> wav) runs the shipped
splash and ollama profiles against a stub model server on a free loopback port, so no
model server is needed and nothing leaves this Mac.

JARVIS_LIVE_LLM=1 runs the same tests against the real servers instead. A cloud or
non-loopback model is refused (skipped), and there is no fallback profile.
"""

import copy
import time
import wave

import numpy as np
import pytest

import model_guard
from jarvis.config import JarvisConfig
from jarvis.pipeline import VoicePipeline, PipelineError
from jarvis.stages.base import AudioClip, LlmReply, SpeechSegment, ToolCall, Transcript


@pytest.fixture()
def llm_server(cfg: JarvisConfig):
    """``llm_server(config)`` -> (config to run, stub or None on a live run)."""
    with model_guard.StubModelServer(
        tuple(p["model"] for p in cfg.raw["llm"]["profiles"].values())
    ) as stub, model_guard.model_ports():
        def point(config: JarvisConfig):
            raw = copy.deepcopy(config.raw)
            if model_guard.live():
                raw["llm"]["fallback_profile"] = ""  # the fallback is a cloud tag
                return JarvisConfig.from_dict(raw, config.path), None
            raw["llm"]["profiles"]["ollama"]["base_url"] = stub.url
            raw["llm"]["profiles"]["splash"]["base_url"] = stub.url + "/v1"
            return JarvisConfig.from_dict(raw, config.path), stub

        yield point


def _check_reply(result, stub, path: str):
    """The reply is the stub's text, fetched over the profile's own API."""
    if stub is None:
        assert result.reply_text.strip()
        return
    assert result.reply_text == "It is ten o'clock. Have a good day."
    assert [p for p, _ in stub.requests] == [path]


def test_splash_profile_wiring_selects_openai_client(cfg: JarvisConfig):
    pipe = VoicePipeline.from_config(cfg, llm_profile="splash")
    assert pipe.llm.name == "openai_compatible"
    assert pipe.llm.base_url == "http://127.0.0.1:8000/v1"


def _isolated_router_cfg(cfg: JarvisConfig, tmp_path) -> JarvisConfig:
    """The shipped profile wiring, but every store on tmp_path and no tools.

    The router tests below need the real splash/ollama profiles, so they cannot
    use ``make_cfg`` (it rewrites the memory section and leaves the profile
    table alone). They still must not open the developer's ``~/.jarvis``:
    memory stays off, fact extraction off, and every DB path is under tmp_path.
    """
    raw = copy.deepcopy(cfg.raw)
    raw["memory"] = {
        **(raw.get("memory") or {}),
        "enabled": False,
        "auto_facts": False,
        "dir": str(tmp_path / "memory"),
        "db_path": str(tmp_path / "memory.db"),
        "facts_db": str(tmp_path / "facts.db"),
        "conversations_db": str(tmp_path / "conversations.db"),
        "index_paths": [],
    }
    raw["tools"]["enabled"] = False
    return JarvisConfig.from_dict(raw, cfg.path)


def test_end_to_end_file_mode_splash_default_profile(cfg: JarvisConfig, hello_wav, tmp_path, llm_server):
    # Runs the DEFAULT profile from config end to end. Per the row 2116
    # decision (2026-12-12) the default is splash.
    #
    # Row 2654: fallback_turns == 0 pins "the active profile answered", not
    # "either the active or the fallback profile answered".
    served, stub = llm_server(_isolated_router_cfg(cfg, tmp_path))
    active = served.raw["llm"]["active_profile"]
    pipe = VoicePipeline.from_config(served)
    if stub is None:
        model_guard.require_local(pipe.llm)
    out = tmp_path / "reply_default.wav"
    result = pipe.run_file(hello_wav, out)

    assert result.transcript_text.strip()
    _check_reply(result, stub, "/v1/chat/completions")
    assert result.llm_profile == active
    if stub is not None:  # a live run has no fallback, so no router
        assert pipe.llm_router is not None
        assert pipe.llm_router.fallback_turns == 0
    # The splash path must have gone through the OpenAI-compatible client.
    assert pipe.llm.name == "openai_compatible"
    assert pipe.llm.base_url == served.llm_profile("splash")["base_url"]
    assert out.exists() and out.stat().st_size > 1000
    with wave.open(str(out), "rb") as w:
        assert w.getframerate() == 24000
        assert w.getnchannels() == 1
        assert w.getnframes() > 2400  # > 0.1 s of speech


def test_splash_probe_down_falls_back_and_notifies_once(
    cfg: JarvisConfig, hello_wav, tmp_path, monkeypatch
):
    """Row 2598/2654: the down-probe arm, deterministic and hermetic.

    The probe reports splash down and ollama up; the router must swap to the
    fallback profile for the turn and fire its notice exactly once. The
    fallback client is a stub, so no Ollama answer is required.
    """
    from jarvis import stages as stages_mod
    from jarvis.stages import llm_router

    active = cfg.raw["llm"]["active_profile"]
    fallback = cfg.llm_fallback_profile()
    assert fallback and fallback != active

    def probe(profile, timeout_s):
        if profile.get("_name") == active:
            return False, "connection refused"
        return True, "ok"

    monkeypatch.setattr(llm_router, "_probe_models", probe)

    class StubFallbackLlm:
        name = "stub-fallback"
        timeout_s = 30

        def complete(self, messages, tools=None, **kwargs):
            return LlmReply(text="Fallback answer.", model="stub-fallback")

    # build_router_from_config imports build_llm late, so this only affects the
    # router's client for the fallback profile.
    monkeypatch.setattr(stages_mod, "build_llm", lambda profile: StubFallbackLlm())

    notices: list[str] = []
    isolated = _isolated_router_cfg(cfg, tmp_path)
    pipe = VoicePipeline.from_config(isolated, llm_notice=notices.append)
    out = tmp_path / "reply_fallback.wav"
    result = pipe.run_file(hello_wav, out)

    assert result.transcript_text.strip()
    assert result.reply_text == "Fallback answer."
    assert result.llm_profile == fallback
    model = cfg.llm_profile(fallback)["model"]
    assert len(notices) == 1
    assert notices[0].startswith(f"Local model offline. Using fallback {fallback} ({model})")
    router = pipe.llm_router
    assert router is not None
    assert router.outages == 1
    assert router.fallback_turns == 1
    assert out.exists() and out.stat().st_size > 1000


def test_end_to_end_file_mode_ollama(cfg: JarvisConfig, hello_wav, tmp_path, llm_server):
    served, stub = llm_server(_isolated_router_cfg(cfg, tmp_path))
    pipe = VoicePipeline.from_config(served, llm_profile="ollama")
    if stub is None:
        model_guard.require_local(pipe.llm)
    out = tmp_path / "reply.wav"
    result = pipe.run_file(hello_wav, out)

    assert result.transcript_text.strip()
    _check_reply(result, stub, "/api/chat")
    assert result.llm_profile == "ollama"
    assert pipe.llm_router is None or pipe.llm_router.fallback_turns == 0
    assert out.exists() and out.stat().st_size > 1000
    with wave.open(str(out), "rb") as w:
        assert w.getframerate() == 24000
        assert w.getnchannels() == 1
        assert w.getnframes() > 2400  # > 0.1 s of speech


def test_end_to_end_reports_empty_transcript_as_error(cfg: JarvisConfig, tmp_path, llm_server):
    import numpy as np

    from jarvis.io import write_wav
    from jarvis.stages.base import AudioClip

    silent = tmp_path / "silent.wav"
    write_wav(silent, AudioClip(samples=np.zeros(16000, dtype=np.float32), sample_rate=16000))
    served, _ = llm_server(_isolated_router_cfg(cfg, tmp_path))
    pipe = VoicePipeline.from_config(served, llm_profile="ollama")
    with pytest.raises(PipelineError):
        pipe.run_file(silent, tmp_path / "out.wav")


def test_mic_mode_record_then_process_with_injected_capture(cfg: JarvisConfig, hello_wav, tmp_path):
    """Hermetic mic-mode e2e: the wake stage's capture_fn is injected (reads
    the hello fixture instead of a live mic), then the real record-then-process
    flow runs with stub VAD/STT/LLM/TTS. No microphone, no network, no models.
    """
    from jarvis.io import read_wav
    from jarvis.stages.base import (
        AudioClip,
        ChatMessage,
        LlmReply,
        SpeechSegment,
        Transcript,
    )
    from jarvis.stages.wake import PushToTalkWake

    captured: list = []

    def fake_capture(sample_rate: int, window_s: float) -> AudioClip:
        captured.append((sample_rate, window_s))
        return read_wav(hello_wav, target_rate=sample_rate)

    class StubVad:
        def detect(self, clip):
            return [SpeechSegment(clip.samples, clip.sample_rate, 0.0, clip.duration_s)]

    class StubStt:
        def transcribe(self, clip):
            return Transcript(text="hello jarvis", language="en", duration_s=clip.duration_s)

    class StubLlm:
        name = "stub"

        def complete(self, messages):
            assert messages[-1] == ChatMessage(role="user", content="hello jarvis")
            return LlmReply(text="Hello! How can I help?", model="stub")

    class StubTts:
        def synthesize(self, text):
            import numpy as np

            assert "Hello" in text
            return AudioClip(
                samples=np.zeros(24000, dtype=np.float32), sample_rate=24000
            )

    wake = PushToTalkWake(
        {"capture": "file", "sample_rate": 16000, "duration_s": 2},
        capture_fn=fake_capture,
    )
    pipe = VoicePipeline(
        wake=wake,
        vad=StubVad(),
        stt=StubStt(),
        llm=StubLlm(),
        tts=StubTts(),
        system_prompt="be brief",
        llm_profile_name="stub",
    )
    out = tmp_path / "mic_reply.wav"
    result = pipe.run_mic(out)

    # The injected capture ran with the configured window, not a live mic.
    assert captured == [(16000, 2.0)]
    assert result.transcript_text == "hello jarvis"
    assert result.reply_text == "Hello! How can I help?"
    assert result.llm_profile == "stub"
    assert out.exists() and out.stat().st_size > 0


class _RecordingTts:
    """Stand-in TTS for GAP-1 tests: records calls, returns a fixed clip."""

    def __init__(self, events: list, clip_samples: int = 2400, amplitude: float = 0.5):
        self.events = events
        self.clip_samples = clip_samples
        self.amplitude = amplitude

    def synthesize(self, text):
        self.events.append(("tts", text))
        return AudioClip(
            samples=np.full(self.clip_samples, self.amplitude, dtype=np.float32),
            sample_rate=24000,
        )


def _streaming_pipeline(llm, events, logger=None, turn_deadline_s: float = 50.0):
    """Plain-chat pipeline (no tool registry) with stub VAD/STT and a
    recording TTS (QA GAP-1 tests)."""
    class StubVad:
        def detect(self, clip):
            return [SpeechSegment(clip.samples, clip.sample_rate, 0.0, clip.duration_s)]

    class StubStt:
        def transcribe(self, clip):
            return Transcript(text="hello jarvis", language="en", duration_s=0.1)

    return VoicePipeline(
        wake=None,
        vad=StubVad(),
        stt=StubStt(),
        llm=llm,
        tts=_RecordingTts(events),
        system_prompt="",
        llm_profile_name="stub-stream",
        logger=logger,
        turn_deadline_s=turn_deadline_s,
    )


def test_streaming_llm_synthesizes_per_sentence_into_one_valid_wav(tmp_path):
    """QA GAP-1: the plain-chat path streams tokens, synthesizes TTS
    sentence-by-sentence (first audio BEFORE the stream ends), and file
    mode writes one complete valid wav that is the concatenation of all
    chunks. Hermetic: stub streaming LLM + recording TTS, no network."""
    import wave

    deltas = [
        "Hello there. ",
        "How are you?",
        " ",
        "Great to hear.",
        " Glad to help!",
    ]
    events: list = []

    class StubStreamLlm:
        name = "stub-stream"

        def stream(self, messages):
            assert messages[-1].content == "hello jarvis"
            for i, d in enumerate(deltas):
                events.append(("delta", i))
                yield d

        def complete(self, messages, tools=None):
            raise AssertionError("streaming path must not call complete()")

    pipe = _streaming_pipeline(StubStreamLlm(), events)
    out = tmp_path / "reply_stream.wav"
    clip = AudioClip(samples=np.zeros(1600, dtype=np.float32), sample_rate=16000)
    result = pipe._run(clip, out)

    # one wav per sentence chunk, concatenated into a complete file
    tts_texts = [text for kind, text in events if kind == "tts"]
    assert tts_texts == [
        "Hello there.",
        "How are you?",
        "Great to hear.",
        "Glad to help!",
    ]
    assert result.reply_text == "Hello there. How are you? Great to hear. Glad to help!"

    # incrementality: the first synthesize() happens strictly before the
    # last delta was yielded (first audio starts while the reply streams)
    delta_idx = [i for i, (kind, _) in enumerate(events) if kind == "delta"]
    tts_idx = [i for i, (kind, _) in enumerate(events) if kind == "tts"]
    assert tts_idx[0] > delta_idx[0]
    assert tts_idx[0] < delta_idx[-1]
    assert result.first_audio_s is not None and result.first_audio_s >= 0

    # the file-mode wav is valid and equals the concatenation of all chunks
    assert out.exists()
    with wave.open(str(out), "rb") as w:
        assert w.getframerate() == 24000
        assert w.getnchannels() == 1
        assert w.getsampwidth() == 2
        assert w.getnframes() == 2400 * len(tts_texts)  # every chunk is in
        raw = w.readframes(w.getnframes())
    pcm = np.frombuffer(raw, dtype="<i2")
    assert len(pcm) == 2400 * len(tts_texts)
    assert (pcm == 16383).all()  # concatenated chunk content, not partial


def test_streaming_empty_reply_raises_clean_pipeline_error(tmp_path):
    """GAP-1 + P1-4: a stream that yields only whitespace must raise a
    clean PipelineError (no traceback), not produce a silent/empty wav."""

    class EmptyStreamLlm:
        name = "stub-empty"

        def stream(self, messages):
            yield ""
            yield "   \n"
            yield ""

        def complete(self, messages, tools=None):
            raise AssertionError("streaming path must not call complete()")

    events: list = []
    pipe = _streaming_pipeline(EmptyStreamLlm(), events)
    clip = AudioClip(samples=np.zeros(1600, dtype=np.float32), sample_rate=16000)
    with pytest.raises(PipelineError, match="empty reply"):
        pipe._run(clip, tmp_path / "out.wav")
    assert not (tmp_path / "out.wav").exists()
    assert [kind for kind, _ in events] == []  # nothing synthesized


def test_streaming_plain_chat_on_ollama(make_cfg, hello_wav, tmp_path, llm_server):
    """GAP-1 proof: plain chat (no tools) streams Ollama's NDJSON
    token deltas, synthesizes TTS sentence by sentence as chunks arrive,
    and writes one valid concatenated wav with first_audio_s measured.
    The tool-loop path is untouched (it needs complete() + full replies).
    Memory writes stay in tmp (never ~/.jarvis)."""
    cfg = make_cfg(
        llm={"active_profile": "ollama"},
        tools={"enabled": False},
        memory={"enabled": False},
    )
    served, stub = llm_server(cfg)
    pipe = VoicePipeline.from_config(served)
    if stub is None:
        model_guard.require_local(pipe.llm)
    assert pipe.tool_registry is None
    out = tmp_path / "reply_stream_ollama.wav"
    result = pipe.run_file(hello_wav, out)

    _check_reply(result, stub, "/api/chat")
    if stub is not None:
        assert stub.requests[0][1]["stream"] is True
    assert result.first_audio_s is not None  # streaming path was used
    assert result.tool_iterations == 0
    assert out.exists()
    with wave.open(str(out), "rb") as w:
        assert w.getframerate() == 24000
        assert w.getnframes() > 2400  # every chunk concatenated in


def test_pipeline_logs_stage_timings(tmp_path):
    """Every stage is timed so a slow turn can be diagnosed from the log."""
    lines: list[str] = []
    events: list = []

    class FastStreamLlm:
        name = "fast"

        def stream(self, messages):
            yield "Hello there. "
            yield "How are you?"

        def complete(self, messages, tools=None):
            raise AssertionError("streaming path must not call complete()")

    pipe = _streaming_pipeline(
        FastStreamLlm(), events, logger=lines.append, turn_deadline_s=30
    )
    clip = AudioClip(samples=np.zeros(1600, dtype=np.float32), sample_rate=16000)
    result = pipe._run(clip, tmp_path / "reply_timing.wav")

    assert result.reply_text
    logged = "\n".join(lines)
    assert "stage vad" in logged
    assert "stage stt" in logged
    assert "stage llm+tts" in logged
    assert "ttft" in logged          # first-audio latency, separate from total
    assert "total " in logged        # whole-turn breakdown


def test_pipeline_deadline_bounds_a_stalled_stream(tmp_path):
    """A turn that outlives the budget fails with a stage-named error instead
    of running until the desktop watchdog cancels it and drops the result."""
    class StallingLlm:
        name = "stalling"
        timeout_s = 120

        def stream(self, messages):
            for _ in range(200):
                time.sleep(0.05)
                yield "tick "

        def complete(self, messages, tools=None):
            raise AssertionError("streaming path must not call complete()")

    lines: list[str] = []
    pipe = _streaming_pipeline(
        StallingLlm(), [], logger=lines.append, turn_deadline_s=0.5
    )
    clip = AudioClip(samples=np.zeros(1600, dtype=np.float32), sample_rate=16000)
    started = time.monotonic()
    with pytest.raises(PipelineError, match="turn exceeded"):
        pipe._run(clip, tmp_path / "out.wav")
    assert time.monotonic() - started < 3.0
    # the stages before the stall are in the log, so the next occurrence is
    # diagnosable without guessing
    assert any("stage vad" in line for line in lines)


def test_pipeline_clamps_the_llm_socket_timeout_to_the_turn_budget():
    """A 120s client timeout must not outlive the 50s turn (2026-12-15 stall:
    the UI watchdog cancelled the turn while the worker was still running)."""
    class LimitedLlm:
        name = "limited"
        timeout_s = 120

        def stream(self, messages):
            yield "hi"

        def complete(self, messages, tools=None):
            raise AssertionError("streaming path must not call complete()")

    lines: list[str] = []
    pipe = _streaming_pipeline(
        LimitedLlm(), [], logger=lines.append, turn_deadline_s=45
    )
    assert pipe.llm.timeout_s == 40   # budget - 5s, still under the 60s watchdog
    assert any(
        "llm socket timeout 120s -> 40s" in line for line in lines
    )

# ---------- row 2327: reasoning never reaches the voice transcript/reply ----------


def _tool_pipeline(llm, tts, registry):
    class StubVad:
        def detect(self, clip):
            return [SpeechSegment(clip.samples, clip.sample_rate, 0.0, clip.duration_s)]

    class StubStt:
        def transcribe(self, clip):
            return Transcript(text="remember my car", language="en", duration_s=0.1)

    return VoicePipeline(
        wake=None,
        vad=StubVad(),
        stt=StubStt(),
        llm=llm,
        tts=tts,
        system_prompt="be brief",
        llm_profile_name="stub-tool",
        tool_registry=registry,
    )


def _noop_registry():
    from jarvis.tools import ToolRegistry, ToolSpec

    reg = ToolRegistry()
    reg.register(
        ToolSpec(
            name="noop",
            description="records a no-op call",
            parameters={"type": "object", "properties": {}, "required": []},
            handler=lambda args: "ok",
        )
    )
    return reg


def test_pipeline_tool_path_drops_reasoning_from_final_reply(tmp_path):
    """Tool path: the final answer is cleaned before TTS/speech, and the
    tool loop still runs and returns normally."""
    tts_texts: list[str] = []

    class RecordingTts:
        def synthesize(self, text):
            tts_texts.append(text)
            return AudioClip(
                samples=np.zeros(2400, dtype=np.float32), sample_rate=24000
            )

    class TwoStepLlm:
        name = "stub-tool"

        def __init__(self):
            self.calls = 0

        def complete(self, messages, tools=None):
            self.calls += 1
            if self.calls == 1:
                # Reasoning in the tool-call turn must not be echoed either.
                return LlmReply(
                    text="<think>call the tool</think>",
                    model="stub",
                    tool_calls=[
                        ToolCall(id="c1", name="noop", arguments={})
                    ],
                )
            return LlmReply(
                text="<reasoning>hidden</reasoning>All set. Your car is in bay 4.",
                model="stub",
            )

    pipe = _tool_pipeline(TwoStepLlm(), RecordingTts(), _noop_registry())
    clip = AudioClip(samples=np.zeros(1600, dtype=np.float32), sample_rate=16000)
    result = pipe._run(clip, tmp_path / "out.wav")

    assert result.tool_iterations == 1
    assert result.reply_text == "All set. Your car is in bay 4."
    assert tts_texts == ["All set. Your car is in bay 4."]
    assert "hidden" not in result.reply_text


def test_pipeline_stream_drops_reasoning_and_keeps_incremental_tts(tmp_path):
    """Voice/stream path: tagged reasoning, reasoning deltas and a leading
    prose preamble never reach the transcript or the synthesizer, while
    sentence-by-sentence synthesis stays incremental."""
    events: list = []
    deltas = [
        "Let me think about how to answer. ",
        "<think>hidden reasoning",
        " more</think>Hello there. ",
        "How are you?",
    ]

    class StreamLlm:
        name = "stub-stream"

        def stream(self, messages):
            for d in deltas:
                events.append(("delta", d))
                yield d

        def complete(self, messages, tools=None):
            raise AssertionError("streaming path must not call complete()")

    pipe = _streaming_pipeline(StreamLlm(), events)
    clip = AudioClip(samples=np.zeros(1600, dtype=np.float32), sample_rate=16000)
    result = pipe._run(clip, tmp_path / "out.wav")

    assert result.reply_text == "Hello there. How are you?"
    tts_texts = [text for kind, text in events if kind == "tts"]
    assert tts_texts == ["Hello there.", "How are you?"]
    assert all("think" not in text and "Let me think" not in text for text in tts_texts)

    # Incrementality preserved: first audio before the last delta.
    delta_idx = [i for i, (kind, _) in enumerate(events) if kind == "delta"]
    tts_idx = [i for i, (kind, _) in enumerate(events) if kind == "tts"]
    assert tts_idx[0] > delta_idx[0]
    assert tts_idx[0] < delta_idx[-1]
    assert out_exists(tmp_path / "out.wav")


def out_exists(path) -> bool:
    return path.exists() and path.stat().st_size > 0


def test_pipeline_stream_reasoning_only_raises_clean_error(tmp_path):
    """A reasoning-only stream must not produce audio or an empty reply."""

    class ReasoningOnlyLlm:
        name = "stub-reasoning"

        def stream(self, messages):
            yield "<think>"
            yield "hidden reasoning only"
            yield "</think>"

        def complete(self, messages, tools=None):
            raise AssertionError("streaming path must not call complete()")

    events: list = []
    pipe = _streaming_pipeline(ReasoningOnlyLlm(), events)
    clip = AudioClip(samples=np.zeros(1600, dtype=np.float32), sample_rate=16000)
    with pytest.raises(PipelineError, match="empty reply"):
        pipe._run(clip, tmp_path / "out.wav")
    assert [kind for kind, _ in events] == []
    assert not (tmp_path / "out.wav").exists()


def test_pipeline_buffered_complete_drops_reasoning(tmp_path):
    """Buffered path (no stream(), e.g. a client without streaming): the
    final text is cleaned before TTS."""

    class CompleteLlm:
        name = "stub-complete"

        def complete(self, messages, tools=None):
            return LlmReply(
                text="Let me think about the question. The answer is 42.",
                model="stub",
            )

    tts_texts: list[str] = []

    class RecordingTts:
        def synthesize(self, text):
            tts_texts.append(text)
            return AudioClip(
                samples=np.zeros(2400, dtype=np.float32), sample_rate=24000
            )

    class StubVad:
        def detect(self, clip):
            return [SpeechSegment(clip.samples, clip.sample_rate, 0.0, clip.duration_s)]

    class StubStt:
        def transcribe(self, clip):
            return Transcript(text="hello jarvis", language="en", duration_s=0.1)

    pipe = VoicePipeline(
        wake=None,
        vad=StubVad(),
        stt=StubStt(),
        llm=CompleteLlm(),
        tts=RecordingTts(),
        system_prompt="",
        llm_profile_name="stub-complete",
    )
    clip = AudioClip(samples=np.zeros(1600, dtype=np.float32), sample_rate=16000)
    result = pipe._run(clip, tmp_path / "out.wav")

    assert result.reply_text == "The answer is 42."
    assert tts_texts == ["The answer is 42."]


def test_llm_profiles_disable_reasoning_by_default(cfg: JarvisConfig):
    """Row 2327: the shipped profiles ask the model for no reasoning, so the
    leak cannot be produced in the first place (output filtering is the
    second layer)."""
    splash = VoicePipeline.from_config(cfg, llm_profile="splash")
    assert splash.llm.reasoning_effort == "none"
    ollama = VoicePipeline.from_config(cfg, llm_profile="ollama")
    assert ollama.llm.think is False
