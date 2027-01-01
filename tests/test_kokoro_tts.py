"""Kokoro TTS contract tests with a fake pipeline (no model download).

Kokoro-82M always emits 24 kHz mono and each voice encodes its language family
in the id (af_heart = English, hm_saara = Hindi). These tests pin that the
stage rejects configs that would mislabel the audio or request the wrong
language, and that it passes the voice/speed through to the pipeline.
"""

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


class _FakePipeline:
    """Yields (grafemes, phonemes, audio) like kokoro.KPipeline."""

    def __init__(self, rate: int = 24000, chunks=(0.4, 0.6)):
        self.rate = rate
        self.chunks = chunks
        self.calls: list[dict] = []

    def __call__(self, text, voice=None, speed=None):
        self.calls.append({"text": text, "voice": voice, "speed": speed})
        for i, seconds in enumerate(self.chunks):
            n = int(seconds * self.rate)
            yield f"g{i}", f"p{i}", np.full(n, 0.25, dtype=np.float32)


def make_tts(**overrides) -> KokoroTts:
    cfg = dict(CFG)
    cfg.update(overrides)
    tts = KokoroTts(cfg)
    tts._pipeline = _FakePipeline()  # bypass the real model load
    return tts


def test_synthesize_concatenates_chunks_and_claims_24k():
    tts = make_tts()
    clip = tts.synthesize("hello there")
    assert clip.sample_rate == 24000
    assert clip.source == "kokoro"
    # 0.4 s + 0.6 s at 24 kHz
    assert len(clip.samples) == int(1.0 * 24000)
    assert tts._pipeline.calls == [
        {"text": "hello there", "voice": "af_heart", "speed": 1.0}
    ]


def test_rejects_a_sample_rate_other_than_the_engine_output():
    with pytest.raises(TtsError, match="24 kHz"):
        KokoroTts({**CFG, "sample_rate": 22050})


def test_rejects_a_lang_code_that_does_not_match_the_voice():
    # hm_saara is Hindi (lang_code h); "a" would ask for English.
    with pytest.raises(TtsError, match="does not match voice"):
        KokoroTts({**CFG, "voice": "hm_saara", "lang_code": "a"})


def test_derives_the_lang_code_from_the_voice_when_omitted():
    cfg = {k: v for k, v in CFG.items() if k != "lang_code"}
    cfg["voice"] = "hm_saara"
    tts = KokoroTts(cfg)
    assert tts.lang_code == "h"
    tts._pipeline = _FakePipeline()
    clip = tts.synthesize("नमस्ते")
    assert clip.sample_rate == 24000
    assert tts._pipeline.calls[0]["voice"] == "hm_saara"


def test_rejects_a_voice_with_an_unknown_language_prefix():
    with pytest.raises(TtsError, match="not a Kokoro voice id"):
        KokoroTts({**CFG, "voice": "xx_heart"})


def test_rejects_a_malformed_voice_id():
    with pytest.raises(TtsError, match="not a Kokoro voice id"):
        KokoroTts({**CFG, "voice": "heart"})


def test_rejects_a_non_positive_or_non_numeric_speed():
    with pytest.raises(TtsError, match="speed"):
        KokoroTts({**CFG, "speed": 0})
    with pytest.raises(TtsError, match="speed"):
        KokoroTts({**CFG, "speed": -1})
    with pytest.raises(TtsError, match="speed"):
        KokoroTts({**CFG, "speed": "fast"})


def test_empty_text_is_rejected_without_calling_the_pipeline():
    tts = make_tts()
    with pytest.raises(TtsError, match="empty text"):
        tts.synthesize("   ")
    assert tts._pipeline.calls == []


def test_a_known_prefix_with_an_unknown_name_is_left_to_the_model():
    # The stage cannot know a custom repo's voice names; a typo like this is
    # reported by the model loader, not here. The lang contract still holds.
    tts = KokoroTts({**CFG, "voice": "af_heartx"})
    assert tts.lang_code == "a"
    tts._pipeline = _FakePipeline()
    assert tts.synthesize("hi").sample_rate == 24000


def test_shipped_kokoro_config_is_self_consistent():
    from pathlib import Path

    from jarvis.config import JarvisConfig

    repo = Path(__file__).resolve().parents[1]
    cfg = JarvisConfig.load(repo / "config/jarvis.yaml", user_config=False)
    tts = KokoroTts(cfg.raw["tts"]["kokoro"])
    assert (tts.voice, tts.lang_code, tts.sample_rate) == ("af_heart", "a", 24000)