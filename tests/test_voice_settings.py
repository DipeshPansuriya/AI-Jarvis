"""Voice selection + name-wake config and Settings > Voice schema.

Asserts the contract that matters operationally:
  * Sarvam is only selectable/savable with SARVAM_API_KEY set; the config
    stores the env-var NAME, never the key.
  * The provider and pipeline.stages.tts cannot disagree.
  * Name-wake bounds are validated; wake.mode resolves predictably.
  * The UI schema exposes language mode + provider in the Voice group and
    the name-wake controls in the Wake word group.
"""

import copy
from pathlib import Path

import numpy as np
import pytest

from jarvis.config import (
    ConfigError,
    JarvisConfig,
    name_wake_cfg,
    voice_selection_cfg,
    wake_mode,
)
from jarvis.settings import (
    KOKORO_VOICES,
    TTS_MODEL_KEY,
    SettingsStore,
    field_groups,
    tts_model_options,
    tts_model_target,
    tts_model_value,
    validate_tts_model,
)
from jarvis.stages import (
    FasterWhisperStt,
    KokoroTts,
    SarvamStt,
    SarvamTts,
    build_stt,
    build_tts,
)
from jarvis.stages.base import AudioClip

REPO = Path(__file__).resolve().parents[1]
BASE = REPO / "config" / "jarvis.yaml"


@pytest.fixture(autouse=True)
def _fake_keychain(fake_keychain):
    """No real Keychain entries in tests: an empty in-memory backend."""
    return fake_keychain


@pytest.fixture()
def store(tmp_path, monkeypatch, fake_keychain):
    override = tmp_path / "config.yaml"
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(override))
    return SettingsStore(BASE, user_config=override, keychain=fake_keychain)


@pytest.fixture()
def shipped() -> JarvisConfig:
    return JarvisConfig.load(BASE, user_config=False)


# --- schema ---------------------------------------------------------------


def test_voice_group_has_language_provider_and_sarvam_fields(store):
    groups = {group.title: group for group in field_groups(store.merged())}
    voice = {field.key: field for field in groups["Voice"].fields}
    assert "app.language" in voice  # language mode lives in Settings > Voice
    assert "voice_selection.provider" in voice
    assert "voice_selection.sarvam.tts.persona" in voice
    assert "voice_selection.sarvam.caps.monthly_usd" in voice
    assert "voice_selection.sarvam.caps.enabled" in voice
    assert "voice_selection.sarvam.enabled" in voice
    # General no longer duplicates the language setting
    general_keys = {field.key for group in groups.values() for field in group.fields
                    if group.title == "General"}
    assert "app.language" not in general_keys


def test_wake_group_exposes_name_mode_controls(store):
    groups = {group.title: group for group in field_groups(store.merged())}
    keys = {field.key for field in groups["Wake word"].fields}
    assert {
        "wake.mode",
        "wake.name.always_listen",
        "wake.name.sensitivity",
        "wake.name.window_s",
        "wake.name.max_windows",
        "wake.name.match_position",
        "wake.name.alternate_wake_word",
    } <= keys


def test_provider_is_disabled_without_the_key_and_enabled_with_it(store, monkeypatch):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    groups = {g.title: g for g in field_groups(store.merged())}
    provider = next(f for f in groups["Voice"].fields
                    if f.key == "voice_selection.provider")
    assert "sarvam" in provider.disabled
    assert "SARVAM_API_KEY" in provider.disabled["sarvam"]

    monkeypatch.setenv("SARVAM_API_KEY", "dummy")
    groups = {g.title: g for g in field_groups(store.merged())}
    provider = next(f for f in groups["Voice"].fields
                    if f.key == "voice_selection.provider")
    assert provider.disabled == {}


# --- saving: key required, no secret stored --------------------------------


def test_save_refuses_sarvam_without_the_key(store, monkeypatch):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    result = store.save({"voice_selection.provider": "sarvam"})
    assert result["ok"] is False
    assert "SARVAM_API_KEY" in result["error"]
    assert not store.user_path.exists()


def test_save_sarvam_with_the_key_writes_provider_and_stage_and_no_secret(
    store, monkeypatch
):
    sentinel = "sk-sentinel-1234567890"
    monkeypatch.setenv("SARVAM_API_KEY", sentinel)
    result = store.save({"voice_selection.provider": "sarvam"})
    assert result["ok"], result
    merged = store.merged()
    assert merged["voice_selection"]["provider"] == "sarvam"
    assert merged["pipeline"]["stages"]["tts"] == "sarvam"
    text = store.user_path.read_text()
    assert sentinel not in text, "the key value must never land in the override"
    assert "sk-sentinel" not in text


def test_reset_provider_falls_back_to_kokoro(store, monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "dummy")
    assert store.save({"voice_selection.provider": "sarvam"})["ok"]
    result = store.reset(["voice_selection.provider"])
    assert result["ok"], result
    merged = store.merged()
    assert merged["voice_selection"]["provider"] == "kokoro"
    assert merged["pipeline"]["stages"]["tts"] == "kokoro"


def test_override_file_contains_no_secret_value(store, monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "another-sentinel-value")
    assert store.save({"voice_selection.sarvam.tts.persona": "ritu"})["ok"]
    text = store.user_path.read_text()
    assert "another-sentinel-value" not in text
    assert "persona: ritu" in text


# --- config validation ----------------------------------------------------


def test_voice_selection_defaults(shipped):
    selection = voice_selection_cfg(shipped.raw)
    assert selection["provider"] == "kokoro"
    assert selection["sarvam"]["api_key_env"] == "SARVAM_API_KEY"
    assert selection["sarvam"]["tts"]["model"] == "bulbul:v3"
    assert selection["sarvam"]["tts"]["persona"] == "ritu"
    assert selection["sarvam"]["caps"]["monthly_usd"] == 5.0


def test_provider_stage_mismatch_is_a_config_error(shipped):
    raw = copy.deepcopy(shipped.raw)
    raw["voice_selection"]["provider"] = "sarvam"
    # pipeline.stages.tts stays kokoro
    with pytest.raises(ConfigError, match="requires pipeline.stages.tts"):
        JarvisConfig.from_dict(raw)


def test_sarvam_selected_but_disabled_is_a_config_error(shipped):
    raw = copy.deepcopy(shipped.raw)
    raw["voice_selection"]["provider"] = "sarvam"
    raw["voice_selection"]["sarvam"]["enabled"] = False
    with pytest.raises(ConfigError, match="voice.sarvam.enabled is false"):
        JarvisConfig.from_dict(raw)


@pytest.mark.parametrize(
    "override,match",
    [
        ({"api_key_env": "lowercase-key"}, "NAME of an environment variable"),
        ({"api_key_env": "KEY WITH SPACE"}, "NAME of an environment variable"),
        ({"caps": {"monthly_usd": 0}}, "monthly_usd"),
        ({"caps": {"alert_fraction": 1.5}}, "alert_fraction"),
        ({"caps": {"per_request_usd": -1}}, "per_request_usd"),
        ({"tts": {"persona": ""}}, "persona is required"),
        ({"tts": {"sample_rate": 1000}}, "sample_rate"),
        ({"stt": {"model": ""}}, "stt.model is required"),
        ({"pricing": {"usd_per_million_chars": -1}}, "usd_per_million_chars"),
    ],
)
def test_voice_selection_validation_errors(shipped, override, match):
    raw = copy.deepcopy(shipped.raw)
    section = raw["voice_selection"]["sarvam"]
    for key, value in override.items():
        if key in ("caps", "tts", "stt", "pricing"):
            section[key].update(value)
        else:
            section[key] = value
    with pytest.raises(ConfigError, match=match):
        JarvisConfig.from_dict(raw)


def test_bad_wake_mode_is_a_config_error(shipped):
    raw = copy.deepcopy(shipped.raw)
    raw["wake"]["mode"] = "wakeword"
    with pytest.raises(ConfigError, match="wake.mode"):
        JarvisConfig.from_dict(raw)


@pytest.mark.parametrize(
    "key,value,match",
    [
        ("sensitivity", 1.5, "sensitivity"),
        ("sensitivity", 0.1, "sensitivity"),
        ("window_s", 0.1, "window_s"),
        ("window_s", 20, "window_s"),
        ("max_windows", 0, "max_windows"),
        ("max_windows", 500, "max_windows"),
        ("match_position", "middle", "match_position"),
        ("always_listen", "yes", "always_listen"),
    ],
)
def test_name_wake_validation(shipped, key, value, match):
    raw = copy.deepcopy(shipped.raw)
    raw["wake"]["name"][key] = value
    with pytest.raises(ConfigError, match=match):
        JarvisConfig.from_dict(raw)


def test_openwakeword_mode_requires_the_engine_enabled(shipped):
    raw = copy.deepcopy(shipped.raw)
    raw["wake"]["mode"] = "openwakeword"
    raw["wake"]["wake_word"]["enabled"] = False
    with pytest.raises(ConfigError, match="requires wake.wake_word.enabled"):
        JarvisConfig.from_dict(raw)


# --- wake.mode resolution --------------------------------------------------


def test_wake_mode_derivation(shipped):
    assert wake_mode(shipped.raw) == "openwakeword"
    assert shipped.wake_mode() == "openwakeword"

    raw = copy.deepcopy(shipped.raw)
    raw["wake"]["wake_word"]["enabled"] = False
    raw["wake"]["mode"] = ""
    raw["pipeline"]["stages"]["wake"] = "push_to_talk"
    assert wake_mode(raw) == "push_to_talk"

    # Legacy selector: pipeline.stages.wake = openwakeword with the engine
    # disabled still resolves to openwakeword, and building refuses it.
    raw_legacy = copy.deepcopy(shipped.raw)
    raw_legacy["wake"]["wake_word"]["enabled"] = False
    raw_legacy["wake"]["mode"] = ""
    assert wake_mode(raw_legacy) == "openwakeword"
    from jarvis.stages import build_wake

    with pytest.raises(ConfigError, match="requires wake.wake_word.enabled"):
        build_wake(JarvisConfig.from_dict(raw_legacy))

    raw["wake"]["mode"] = "name"
    assert wake_mode(raw) == "name"

    # An explicit push_to_talk beats an enabled wake word.
    raw2 = copy.deepcopy(shipped.raw)
    raw2["wake"]["mode"] = "push_to_talk"
    assert wake_mode(raw2) == "push_to_talk"

    # An explicit openwakeword beats a disabled engine flag in the selector,
    # but config validation then requires the engine to be enabled.
    raw3 = copy.deepcopy(shipped.raw)
    raw3["wake"]["mode"] = "openwakeword"
    assert wake_mode(raw3) == "openwakeword"


def test_name_wake_config_fills_the_assistant_name(shipped):
    raw = copy.deepcopy(shipped.raw)
    raw["app"]["name"] = "Mira"
    cfg = JarvisConfig.from_dict(raw)
    block = cfg.name_wake_config()
    assert block["name"] == "Mira"
    assert block["always_listen"] is True
    assert block["match_position"] == "start"
    assert block["alternate_wake_word"] == "hey jarvis"
    assert name_wake_cfg(raw)["name"] == "Mira"


def test_name_wake_cfg_defaults_when_the_block_is_partial(shipped):
    raw = copy.deepcopy(shipped.raw)
    raw["wake"]["name"] = {"sensitivity": 0.8}
    block = name_wake_cfg(raw)
    assert block["name"] == "Jarvis"
    assert block["sensitivity"] == 0.8
    assert block["always_listen"] is True
    assert block["match_position"] == "start"


def test_missing_voice_selection_section_behaves_like_kokoro(shipped):
    raw = copy.deepcopy(shipped.raw)
    raw.pop("voice_selection")
    cfg = JarvisConfig.from_dict(raw)
    assert cfg.voice_selection()["provider"] == "kokoro"
    assert cfg.wake_mode() == "openwakeword"

# --- pipeline wiring behind the flags --------------------------------------


def _sarvam_pipeline_cfg(shipped: JarvisConfig, monkeypatch) -> JarvisConfig:
    monkeypatch.setenv("SARVAM_API_KEY", "dummy")
    raw = copy.deepcopy(shipped.raw)
    raw["voice_selection"]["provider"] = "sarvam"
    raw["pipeline"]["stages"]["tts"] = "sarvam"
    raw["pipeline"]["stages"]["stt"] = "sarvam"
    return JarvisConfig.from_dict(raw)


def test_build_tts_uses_the_selected_provider(shipped, monkeypatch):
    assert isinstance(build_tts(shipped), KokoroTts)
    assert isinstance(build_tts(_sarvam_pipeline_cfg(shipped, monkeypatch)), SarvamTts)


def test_build_stt_uses_the_selected_stage(shipped, monkeypatch):
    assert isinstance(build_stt(shipped), FasterWhisperStt)
    assert isinstance(build_stt(_sarvam_pipeline_cfg(shipped, monkeypatch)), SarvamStt)


def test_sarvam_stt_is_lazy_about_the_key(shipped, monkeypatch):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    raw = copy.deepcopy(shipped.raw)
    raw["pipeline"]["stages"]["stt"] = "sarvam"
    cfg = JarvisConfig.from_dict(raw)
    stt = build_stt(cfg)  # construction must not read the key or call out
    assert isinstance(stt, SarvamStt)
    with pytest.raises(Exception, match="SARVAM_API_KEY"):
        stt.transcribe(
            AudioClip(samples=np.zeros(1000, dtype=np.float32), sample_rate=16000)
        )


# --- TTS model catalog (Settings > Voice > Model) --------------------------


def test_kokoro_model_catalog_is_complete(shipped):
    options = tts_model_options(shipped.raw)
    assert len(options) == 36 == len(KOKORO_VOICES)
    assert [o["id"] for o in options] == list(KOKORO_VOICES)
    assert options[0]["id"] == "af_heart"
    assert options[-1]["id"] == "bm_dora"
    assert all(o["provider"] == "kokoro" for o in options)
    assert all(o["provider_name"] == "Kokoro" for o in options)
    assert all(o["model"] == "hexgrad/Kokoro-82M" for o in options)
    assert all(o["voice"] == o["id"] for o in options)


def test_kokoro_catalog_follows_the_configured_model_repo(shipped):
    raw = copy.deepcopy(shipped.raw)
    raw["tts"]["kokoro"]["model_repo"] = "example/Kokoro-82M"
    options = tts_model_options(raw)
    assert {o["model"] for o in options} == {"example/Kokoro-82M"}
    assert len(options) == 36


def test_kokoro_catalog_marks_the_reply_language(shipped):
    raw = copy.deepcopy(shipped.raw)
    raw["app"]["language"] = "hi_en"
    assert {o["language"] for o in tts_model_options(raw)} == {"Hindi + English"}


def test_sarvam_catalog_needs_the_key(shipped, monkeypatch):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    raw = copy.deepcopy(shipped.raw)
    raw["voice_selection"]["provider"] = "sarvam"
    assert tts_model_options(raw) == []
    ok, message = validate_tts_model(raw, "bulbul:v3")
    assert ok is False
    assert "SARVAM_API_KEY" in message
    ok, message = validate_tts_model(raw, "bulbul:v3")
    assert ok is False and "SARVAM_API_KEY" in message  # no key: nothing selectable


def test_sarvam_catalog_offers_bulbul_with_the_key(shipped, monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "dummy")
    raw = copy.deepcopy(shipped.raw)
    raw["voice_selection"]["provider"] = "sarvam"
    options = tts_model_options(raw)
    assert [o["id"] for o in options] == ["bulbul:v3"]
    assert options[0]["voice"] == "ritu"
    assert options[0]["provider_name"] == "Sarvam"
    assert validate_tts_model(raw, "bulbul:v3") == (True, "")


def test_sarvam_keeps_an_already_configured_model_selectable(shipped, monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "dummy")
    raw = copy.deepcopy(shipped.raw)
    raw["voice_selection"]["provider"] = "sarvam"
    raw["voice_selection"]["sarvam"]["tts"]["model"] = "bulbul:v4-flash"
    raw["voice_selection"]["sarvam"]["tts"]["persona"] = "shubh"
    assert [o["id"] for o in tts_model_options(raw)] == ["bulbul:v4-flash", "bulbul:v3"]
    # a v4-flash persona that is not a bare v3 name is still offered for v4 only
    raw["voice_selection"]["sarvam"]["tts"]["persona"] = "shubh_enhi_ads"
    assert [o["id"] for o in tts_model_options(raw)] == ["bulbul:v4-flash"]
    # a v2/v1 id is not offered (the default v3 with a valid speaker is)
    raw["voice_selection"]["sarvam"]["tts"]["model"] = "bulbul:v2"
    raw["voice_selection"]["sarvam"]["tts"]["persona"] = "ritu"
    assert [o["id"] for o in tts_model_options(raw)] == ["bulbul:v3"]
    raw["voice_selection"]["sarvam"]["tts"]["model"] = "bulbul:v3"
    raw["voice_selection"]["sarvam"]["tts"]["persona"] = "anushka"
    assert tts_model_options(raw) == []  # a v3 speaker that does not exist


def test_validate_rejects_unknown_models(shipped):
    ok, message = validate_tts_model(shipped.raw, "not-a-voice")
    assert ok is False
    assert "not an available kokoro model" in message
    assert "af_heart" in message and "bm_dora" in message
    assert validate_tts_model(shipped.raw, "af_bella") == (True, "")


def test_model_value_and_target_follow_the_provider(shipped):
    assert tts_model_target("kokoro") == "tts.kokoro.voice"
    assert tts_model_target("sarvam") == "voice_selection.sarvam.tts.model"
    assert tts_model_value(shipped.raw) == "af_heart"
    raw = copy.deepcopy(shipped.raw)
    raw["voice_selection"]["provider"] = "sarvam"
    assert tts_model_value(raw) == "bulbul:v3"


# --- saving the model: provider-specific key, validation, reset ------------


def test_save_model_writes_the_provider_key_not_the_alias(store):
    result = store.save({TTS_MODEL_KEY: "af_bella"})
    assert result["ok"], result
    override = store.override()
    assert override["tts"]["kokoro"]["voice"] == "af_bella"
    assert TTS_MODEL_KEY not in override  # the alias is a UI view, never persisted
    assert store.merged()["tts"]["kokoro"]["voice"] == "af_bella"


def test_saved_model_survives_a_reload(store):
    assert store.save({TTS_MODEL_KEY: "am_adam"})["ok"]
    reloaded = SettingsStore(BASE, user_config=store.user_path)
    assert reloaded.merged()["tts"]["kokoro"]["voice"] == "am_adam"
    assert reloaded.config().raw["tts"]["kokoro"]["voice"] == "am_adam"


def test_save_unknown_model_is_refused_and_writes_nothing(store):
    result = store.save({TTS_MODEL_KEY: "not-a-voice"})
    assert result["ok"] is False
    assert "not an available kokoro model" in result["error"]
    assert not store.user_path.exists()


def test_save_model_uses_the_new_provider_in_the_same_save(store, monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "dummy")
    result = store.save(
        {"voice_selection.provider": "sarvam", TTS_MODEL_KEY: "bulbul:v3"}
    )
    assert result["ok"], result
    merged = store.merged()
    assert merged["voice_selection"]["provider"] == "sarvam"
    assert merged["pipeline"]["stages"]["tts"] == "sarvam"
    assert merged["voice_selection"]["sarvam"]["tts"]["model"] == "bulbul:v3"


def test_save_kokoro_model_is_not_accepted_as_sarvam(store, monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "dummy")
    result = store.save(
        {"voice_selection.provider": "sarvam", TTS_MODEL_KEY: "af_bella"}
    )
    assert result["ok"] is False
    assert "Bulbul" in result["error"]
    assert not store.user_path.exists()


def test_reset_model_falls_back_to_the_shipped_voice(store):
    assert store.save({TTS_MODEL_KEY: "af_bella"})["ok"]
    assert store.reset([TTS_MODEL_KEY])["ok"]
    assert store.merged()["tts"]["kokoro"]["voice"] == "af_heart"


def test_config_load_keeps_an_explicit_kokoro_voice(shipped):
    # i18n.apply_language must not silently override the Settings > Voice
    # model choice with af_heart (that made the control look like it worked
    # while the engine always spoke af_heart).
    raw = copy.deepcopy(shipped.raw)
    raw["tts"]["kokoro"]["voice"] = "af_bella"
    assert JarvisConfig.from_dict(raw).raw["tts"]["kokoro"]["voice"] == "af_bella"


def test_save_ignores_an_empty_model_change(store):
    # Editors that leave the model box empty (or prefill it with "") must not
    # wipe the model; the current value survives.
    assert store.save({"voice_selection.tts.model": ""})["ok"]
    assert store.merged()["tts"]["kokoro"]["voice"] == "af_heart"
    assert store.override() == {}


def test_settings_schema_has_appearance_theme_group(shipped):
    """Settings > Appearance carries the persisted theme choice."""
    from jarvis.settings import THEME_CHOICES, field_groups

    groups = field_groups(shipped.raw)
    assert groups[0].title == "Appearance"
    fields = {field.key: field for field in groups[0].fields}
    assert set(fields) == {"app.theme"}
    assert fields["app.theme"].choices == THEME_CHOICES
    assert fields["app.theme"].choice_labels["system"] == "theme.system"


def test_app_theme_defaults_follow_system_and_validates(cfg):
    """app.theme is validated (dark/light/system) and ships 'system' (follow OS)."""
    from jarvis.config import ConfigError, JarvisConfig

    assert cfg.raw["app"].get("theme", "system") == "system"

    broken = copy.deepcopy(cfg.raw)
    broken["app"]["theme"] = "neon"
    with pytest.raises(ConfigError):
        JarvisConfig.from_dict(broken)
