"""The shipped config's model ids must be the ids the providers accept.

This is the cross-check that catches a wrong default at the config layer (the
Sarvam bug): the YAML, the adapter defaults and the UI catalog must agree.
"""

from pathlib import Path

import pytest

from jarvis.config import JarvisConfig
from jarvis.stages.tts import KokoroTts

REPO = Path(__file__).resolve().parents[1]


def test_shipped_config_uses_valid_sarvam_ids_and_a_kokoro_voice():
    cfg = JarvisConfig.load(REPO / "config/jarvis.yaml", user_config=False)
    sel = cfg.raw["voice_selection"]["sarvam"]
    assert sel["tts"]["model"] == "bulbul:v3"
    assert sel["tts"]["persona"] == "ritu"
    assert sel["tts"]["max_text_chars"] == 2500
    assert sel["tts"]["sample_rate"] in (8000, 16000, 22050, 24000, 32000, 44100, 48000)
    assert sel["stt"]["model"] == "saaras:v4"
    assert cfg.raw["voice_selection"]["provider"] == "kokoro"

    kokoro = KokoroTts(cfg.raw["tts"]["kokoro"])
    assert (kokoro.voice, kokoro.lang_code, kokoro.sample_rate) == (
        "af_heart",
        "a",
        24000,
    )


def test_shipped_config_sarvam_block_validates_with_the_adapter():
    """The config-level ids are exactly what the adapter accepts (no 400)."""
    cfg = JarvisConfig.load(REPO / "config/jarvis.yaml", user_config=False)
    sel = cfg.raw["voice_selection"]["sarvam"]
    from jarvis.voice_models import SARVAM_TTS_MODELS, SARVAM_TTS_SPEAKERS

    assert sel["tts"]["model"] in SARVAM_TTS_MODELS
    speakers = SARVAM_TTS_SPEAKERS[sel["tts"]["model"]]
    assert speakers is not None and sel["tts"]["persona"] in speakers
    assert sel["stt"]["model"] in ("saaras:v4", "saaras:v3")


@pytest.mark.parametrize(
    "model",
    ["bulbul:v1", "bulbul:v2", "sarvam-medium", "bulbul:v3x"],
)
def test_a_rejected_model_id_fails_config_load(tmp_path, model):
    """A model id the provider would 400 must fail loading, not at the API."""
    import yaml

    raw = yaml.safe_load((REPO / "config/jarvis.yaml").read_text())
    raw["voice_selection"]["sarvam"]["tts"]["model"] = model
    path = tmp_path / "jarvis.yaml"
    path.write_text(yaml.safe_dump(raw))

    with pytest.raises(Exception) as excinfo:
        JarvisConfig.load(path, user_config=False)
    assert "model" in str(excinfo.value).lower()