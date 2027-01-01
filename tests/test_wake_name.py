"""Name-based wake: matching, window loop, PTT gate, pipeline integration.

No microphone and no model: the capture and STT are injected, and the pipeline
test uses fake stages. PTT (push_to_talk) is covered separately in
test_wake.py and here by asserting build_wake still returns it.
"""

import copy

import numpy as np
import pytest

from jarvis.config import JarvisConfig
from jarvis.pipeline import VoicePipeline
from jarvis.stages.base import AudioClip, LlmReply, SpeechSegment, Transcript
from jarvis.stages.stt import FasterWhisperStt
from jarvis.stages import build_wake
from jarvis.stages.wake import PushToTalkWake, WakeError
from jarvis.stages.wake_name import NameWake, WakeGateError


def clip(seconds: float = 0.5, rate: int = 16000, fill: float = 0.1) -> AudioClip:
    return AudioClip(
        samples=np.full(int(rate * seconds), fill, dtype=np.float32),
        sample_rate=rate,
        source="fake",
    )


class FakeStt:
    name = "fake"

    def __init__(self, texts):
        self.texts = list(texts)
        self.calls = 0

    def transcribe(self, clip):
        text = self.texts[min(self.calls, len(self.texts) - 1)]
        self.calls += 1
        return Transcript(text=text, language="en", duration_s=clip.duration_s)


def fake_capture(clips):
    """One window per call, cycling back to the last clip."""
    clips = list(clips)

    def capture(sample_rate, window_s):
        return clips.pop(0) if clips else clips[-1] if clips else clip()

    return capture


def name_cfg(**overrides):
    cfg = {
        "name": "Mira",
        "always_listen": True,
        "sensitivity": 0.6,
        "window_s": 3.0,
        "max_windows": 5,
        "match_position": "start",
        "alternate_wake_word": "hey jarvis",
    }
    cfg.update(overrides)
    return cfg


# --- matching -------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Mira, what's the weather?",
        "mira hello",
        "MIRA !  hi",
        "  Mira   ,  there  ",
    ],
)
def test_match_accepts_case_punctuation_and_spacing(text):
    wake = NameWake(name_cfg())
    ok, reason = wake.match(text)
    assert ok, reason


def test_match_tolerates_stt_drift_within_sensitivity():
    wake = NameWake(name_cfg(sensitivity=0.6))
    assert wake.match("Myra, hi")[0]
    strict = NameWake(name_cfg(sensitivity=1.0))
    assert not strict.match("Myra, hi")[0]
    assert strict.match("Mira, hi")[0]


def test_match_does_not_fire_inside_a_longer_word():
    wake = NameWake(name_cfg())
    ok, reason = wake.match("mirage, look at that")
    assert not ok, reason


def test_short_names_need_a_near_exact_token():
    wake = NameWake(name_cfg(name="Max", sensitivity=0.6))
    # "mac" is similar but the 3-letter floor keeps a 0.6 sensitivity honest.
    assert not wake.match("mac, hello")[0]
    assert wake.match("Max, hello")[0]
    # A 4-letter name tolerates drift; a 3-letter one does not.
    assert NameWake(name_cfg(name="Mira", sensitivity=0.6)).match("Myra, hi")[0]


def test_match_position_any_finds_a_mid_sentence_name():
    wake = NameWake(name_cfg(match_position="any"))
    assert wake.match("tell Mira to wait")[0]
    strict = NameWake(name_cfg(match_position="start"))
    ok, _reason = strict.match("tell Mira to wait")
    assert not ok


def test_alternate_phrase_wakes_too():
    wake = NameWake(name_cfg())
    assert wake.match("hey jarvis, open the door")[0]
    strict_start = NameWake(name_cfg(match_position="start"))
    assert not strict_start.match("please hey jarvis now")[0]
    anywhere = NameWake(name_cfg(match_position="any"))
    assert anywhere.match("please hey jarvis now")[0]


def test_empty_transcript_never_matches():
    ok, reason = NameWake(name_cfg()).match("   ")
    assert not ok and "empty" in reason


# --- window loop ----------------------------------------------------------


def test_always_listen_wakes_on_the_second_window():
    first, second = clip(0.4), clip(0.4)
    stt = FakeStt(["nothing useful here", "Mira, what's the time?"])
    wake = NameWake(
        name_cfg(), capture_fn=fake_capture([first, second]), stt=stt
    )
    got = wake.capture_utterance(mode="mic")
    assert got is second
    assert wake.last_event["windows"] == 2
    assert "Mira" in wake.last_event["transcript"]
    assert stt.calls == 2


def test_always_listen_gives_up_after_the_window_budget():
    stt = FakeStt(["nope"] * 10)
    wake = NameWake(name_cfg(max_windows=3), capture_fn=fake_capture([clip()] * 5), stt=stt)
    with pytest.raises(WakeGateError, match="3 window"):
        wake.capture_utterance(mode="mic")
    assert stt.calls == 3


def test_always_listen_false_listens_one_window_only():
    stt = FakeStt(["hello there"])
    wake = NameWake(name_cfg(always_listen=False), capture_fn=fake_capture([clip()]), stt=stt)
    with pytest.raises(WakeGateError, match="1 window"):
        wake.capture_utterance(mode="mic")
    assert stt.calls == 1  # never kept listening


def test_always_listen_false_accepts_a_name_at_the_start():
    stt = FakeStt(["Mira, turn it off"])
    wake = NameWake(name_cfg(always_listen=False), capture_fn=fake_capture([clip()]), stt=stt)
    assert wake.capture_utterance(mode="mic") is not None
    assert wake.last_event["windows"] == 1


def test_file_mode_requires_a_match(tmp_path):
    from jarvis.io import write_wav

    path = tmp_path / "clip.wav"
    write_wav(path, clip(0.5))
    ok_wake = NameWake(name_cfg(), stt=FakeStt(["Mira, hello"]))
    assert ok_wake.capture_utterance(source=str(path)) is not None

    bad_wake = NameWake(name_cfg(), stt=FakeStt(["hello there"]))
    with pytest.raises(WakeGateError, match="Mira"):
        bad_wake.capture_utterance(source=str(path))


def test_check_transcript_is_the_ptt_gate():
    wake = NameWake(name_cfg(always_listen=False))
    wake.check_transcript("Mira, turn it off")  # raises nothing
    with pytest.raises(WakeGateError, match="Say your name first"):
        wake.check_transcript("turn it off")


def test_missing_stt_is_a_clear_error():
    wake = NameWake(name_cfg())
    with pytest.raises(WakeError, match="needs an STT stage"):
        wake.capture_utterance(mode="mic")


# --- build_wake wiring ---------------------------------------------------


def test_build_wake_name_mode_injects_the_pipeline_stt(cfg):
    raw = copy.deepcopy(cfg.raw)
    raw["wake"]["mode"] = "name"
    raw["app"]["name"] = "Mira"
    cfg2 = JarvisConfig.from_dict(raw)
    stt = FakeStt(["Mira, hi"])
    wake = build_wake(cfg2, stt=stt)
    assert isinstance(wake, NameWake)
    assert wake.stt is stt
    assert wake.name == "Mira"


def test_build_wake_name_mode_without_stt_builds_it_lazily(cfg):
    raw = copy.deepcopy(cfg.raw)
    raw["wake"]["mode"] = "name"
    cfg2 = JarvisConfig.from_dict(raw)
    wake = build_wake(cfg2)
    assert isinstance(wake, NameWake)
    assert wake.stt is None and callable(wake.stt_factory)
    assert isinstance(wake.stt_factory(), FasterWhisperStt)


def test_build_wake_push_to_talk_is_unchanged(cfg):
    wake = build_wake(cfg)
    assert isinstance(wake, PushToTalkWake)


# --- pipeline gate (one STT pass, no LLM on a miss) ------------------------


class FakeVad:
    def detect(self, clip):
        return [SpeechSegment(samples=clip.samples, sample_rate=clip.sample_rate,
                             start_s=0.0, end_s=clip.duration_s)]


class FakeLlm:
    name = "fake"

    def __init__(self):
        self.calls = 0

    def complete(self, messages):
        self.calls += 1
        return LlmReply(text="done", model="fake")


class FakeTts:
    name = "fake"

    def synthesize(self, text):
        return AudioClip(samples=np.zeros(1600, dtype=np.float32),
                        sample_rate=16000, source="fake")


def make_pipeline(stt_text: str, wake_text: str | None = None):
    turn_stt = FakeStt([stt_text])
    wake = NameWake(name_cfg(), stt=FakeStt([wake_text or stt_text]))
    llm = FakeLlm()
    pipeline = VoicePipeline(
        wake=wake,
        vad=FakeVad(),
        stt=turn_stt,
        llm=llm,
        tts=FakeTts(),
        system_prompt="sys",
        llm_profile_name="fake",
    )
    return pipeline, turn_stt, llm


def test_run_clip_require_wake_accepts_a_named_utterance(tmp_path):
    pipeline, turn_stt, llm = make_pipeline("Mira, turn it off")
    result = pipeline.run_clip(clip(0.5), tmp_path / "out.wav", require_wake=True)
    assert result.transcript_text == "Mira, turn it off"
    assert llm.calls == 1
    assert turn_stt.calls == 1, "the gated path must transcribe exactly once"


def test_run_clip_require_wake_blocks_an_unnamed_utterance(tmp_path):
    pipeline, turn_stt, llm = make_pipeline("turn it off")
    with pytest.raises(WakeGateError, match="Say your name first"):
        pipeline.run_clip(clip(0.5), tmp_path / "out.wav", require_wake=True)
    assert llm.calls == 0, "no LLM call before the name is heard"
    assert turn_stt.calls == 1