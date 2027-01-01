"""Lane V: Kokoro stage routes each sentence to the English or Hindi voice (flag-gated)."""

import numpy as np
import pytest

from jarvis.stages.tts import KokoroTts, TtsError

CFG = {
    "model_repo": "hexgrad/Kokoro-82M",
    "voice": "af_heart",
    "lang_code": "a",
    "speed": 1.0,
    "sample_rate": 24000,
}


class _Fake:
    def __init__(self, tag, fail=False):
        self.tag, self.fail, self.calls = tag, fail, []

    def __call__(self, text, voice=None, speed=None):
        self.calls.append({"text": text, "voice": voice, "speed": speed})
        if self.fail:
            raise RuntimeError("voice file missing")
        yield "g", "p", np.full(2400, 0.2, dtype=np.float32)  # 0.1 s


def make(routing=True, **extra):
    cfg = dict(CFG)
    if routing is not None:
        cfg["routing"] = {"enabled": routing, "hindi_voice": "hf_alpha", "gap_ms": 50, **extra}
    tts = KokoroTts(cfg)
    en, hi = _Fake("en"), _Fake("hi")
    tts._pipeline = en
    tts._extra_pipelines = {"h": hi}
    return tts, en, hi


def test_routing_off_by_default_uses_english_pipeline_only():
    tts, en, hi = make(routing=None)
    tts.synthesize("नमस्ते दोस्त")
    assert len(en.calls) == 1 and hi.calls == []
    assert en.calls[0]["voice"] == "af_heart"


def test_routing_flag_false_is_the_old_behaviour():
    tts, en, hi = make(routing=False)
    tts.synthesize("नमस्ते दोस्त")
    assert len(en.calls) == 1 and hi.calls == []


def test_devanagari_goes_to_hindi_pipeline_and_voice():
    tts, en, hi = make()
    clip = tts.synthesize("नमस्ते, आप कैसे हैं?")
    assert en.calls == []
    assert hi.calls[0]["voice"] == "hf_alpha"
    assert clip.sample_rate == 24000 and clip.source == "kokoro"


def test_romanized_hindi_is_transliterated_before_synthesis():
    tts, en, hi = make()
    tts.synthesize("Aaj mausam bahut accha hai")
    assert hi.calls[0]["text"] == "आज मौसम बहुत अच्छा है"


def test_mixed_utterance_uses_both_voices_with_a_gap_between():
    tts, en, hi = make()
    clip = tts.synthesize("Hello there. आज मौसम अच्छा है। Thanks.")
    assert [c["voice"] for c in en.calls] == ["af_heart", "af_heart"]
    assert [c["voice"] for c in hi.calls] == ["hf_alpha"]
    # 3 clips x 0.1 s + 2 gaps x 50 ms
    assert len(clip.samples) == 3 * 2400 + 2 * 1200


def test_numbers_are_spoken_in_the_sentence_language():
    tts, en, hi = make()
    tts.synthesize("यह ₹500 का है")
    assert "पाँच सौ रुपये" in hi.calls[0]["text"]
    tts.synthesize("It costs Rs. 500.")
    assert "five hundred rupees" in en.calls[0]["text"]


def test_hindi_voice_failure_falls_back_to_the_english_voice():
    tts, en, hi = make()
    hi.fail = True
    clip = tts.synthesize("नमस्ते")
    assert len(clip.samples) == 2400
    assert en.calls and en.calls[0]["voice"] == "af_heart"


def test_hindi_overrides_from_routing_config():
    tts, en, hi = make(hindi_overrides={"Jarvis": "जार्विस"})
    tts.synthesize("नमस्ते Jarvis")
    assert "जार्विस" in hi.calls[0]["text"]


def test_routing_rejects_a_non_hindi_hindi_voice():
    with pytest.raises(TtsError, match="routing.hindi_voice"):
        KokoroTts({**CFG, "routing": {"enabled": True, "hindi_voice": "af_bella"}})


def test_routing_with_hindi_primary_voice_is_disabled_not_an_error():
    tts = KokoroTts({**CFG, "voice": "hf_alpha", "lang_code": "h",
                     "routing": {"enabled": True, "hindi_voice": "hf_alpha"}})
    assert tts.routing is None


def test_empty_text_is_an_error_with_routing_too():
    tts, *_ = make()
    with pytest.raises(TtsError):
        tts.synthesize("   ")
    with pytest.raises(TtsError):
        tts.synthesize("...")


# ---- Lane W1 (row 2384): date order from config, edge silence trim ----


def test_date_order_from_routing_config():
    tts, en, _hi = make(date_order="dmy")
    assert tts.spoken_text("Due 03/04/2026.") == "Due third of April, twenty twenty-six."
    tts, en, _hi = make()  # default auto: English month-first
    assert tts.spoken_text("Due 03/04/2026.") == "Due March fourth, twenty twenty-six."
