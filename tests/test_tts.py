"""TTS stage smoke: fixed text in, audible wav-shaped audio out.
Voice and model repo come from config, never hardcoded."""

import numpy as np
import pytest

from jarvis.stages.tts import KokoroTts


def test_kokoro_synthesizes_speech(cfg):
    import spacy

    if not spacy.util.is_package("en_core_web_sm"):
        pytest.skip(
            "en_core_web_sm is not installed (Install AI-OS.command downloads it; "
            "see tests/test_kokoro_tts.py for the contract with a fake pipeline)"
        )
    tts = KokoroTts(cfg.raw["tts"]["kokoro"])
    clip = tts.synthesize("Jarvis online.")
    assert clip.sample_rate == 24000
    assert clip.duration_s > 0.4
    assert float(np.abs(clip.samples).max()) > 0.01  # not silent