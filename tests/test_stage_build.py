"""BUG-3: selecting a registered stage whose config section is missing must
raise a clean ConfigError naming the section, never a raw KeyError.

QA repro: `vad: passthrough` is registered and selectable by name, but the
shipped config has no `vad.passthrough` section, so build_vad did
cfg.raw["vad"]["passthrough"] -> KeyError: 'passthrough'.
"""

import copy

import pytest

from jarvis.config import JarvisConfig, ConfigError
from jarvis.stages import build_stt, build_tts, build_vad, build_wake


def _cfg_without_section(cfg: JarvisConfig, section: str, name: str) -> JarvisConfig:
    raw = copy.deepcopy(cfg.raw)
    raw[section].pop(name, None)
    return JarvisConfig.from_dict(raw)


def test_build_vad_passthrough_without_section_raises_config_error(cfg):
    """The exact QA repro: passthrough selected, no vad.passthrough section."""
    raw = copy.deepcopy(cfg.raw)
    raw["pipeline"]["stages"]["vad"] = "passthrough"
    broken = JarvisConfig.from_dict(raw)  # no vad.passthrough section
    assert "passthrough" not in broken.raw["vad"]
    with pytest.raises(ConfigError) as ei:
        build_vad(broken)
    assert "vad" in str(ei.value) and "passthrough" in str(ei.value)
    # and NOT a raw KeyError
    assert not isinstance(ei.value, KeyError)


@pytest.mark.parametrize(
    "builder,section,name",
    [
        (build_wake, "wake", "push_to_talk"),
        (build_stt, "stt", "faster_whisper"),
        (build_tts, "tts", "kokoro"),
    ],
)
def test_build_stage_missing_section_raises_config_error(cfg, builder, section, name):
    broken = _cfg_without_section(cfg, section, name)
    with pytest.raises(ConfigError) as ei:
        builder(broken)
    assert section in str(ei.value) and name in str(ei.value)


def test_build_vad_passthrough_with_empty_section_still_builds(cfg):
    """With the section present (even empty), passthrough builds fine."""
    raw = copy.deepcopy(cfg.raw)
    raw["pipeline"]["stages"]["vad"] = "passthrough"
    raw["vad"]["passthrough"] = {}
    vad = build_vad(JarvisConfig.from_dict(raw))
    assert vad.name == "passthrough"


def test_build_tts_falls_back_to_kokoro_when_sarvam_has_no_key(cfg, monkeypatch):
    """Sarvam selected with no key/Keychain entry: build Kokoro, never a dead SarvamTts."""
    from jarvis import keychain
    from jarvis.stages.sarvam import SarvamTts
    from jarvis.stages.tts import KokoroTts
    from tests.fakes import FakeKeychain

    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    monkeypatch.setattr(keychain, "_default", FakeKeychain())
    raw = copy.deepcopy(cfg.raw)
    raw["voice_selection"]["provider"] = "sarvam"
    raw["pipeline"]["stages"]["tts"] = "sarvam"
    built = build_tts(JarvisConfig.from_dict(raw))
    assert isinstance(built, KokoroTts)
    assert not isinstance(built, SarvamTts)


def test_build_tts_uses_sarvam_when_the_key_exists(cfg, monkeypatch):
    """With a key (env or Keychain) the Sarvam stage still builds SarvamTts."""
    from jarvis import keychain
    from jarvis.stages.sarvam import SarvamTts
    from tests.fakes import FakeKeychain

    monkeypatch.setenv("SARVAM_API_KEY", "dummy")
    monkeypatch.setattr(keychain, "_default", FakeKeychain())
    raw = copy.deepcopy(cfg.raw)
    raw["voice_selection"]["provider"] = "sarvam"
    raw["pipeline"]["stages"]["tts"] = "sarvam"
    built = build_tts(JarvisConfig.from_dict(raw))
    assert isinstance(built, SarvamTts)

def test_every_name_in_stages_all_exists():
    from jarvis import stages

    assert [name for name in stages.__all__ if not hasattr(stages, name)] == []
