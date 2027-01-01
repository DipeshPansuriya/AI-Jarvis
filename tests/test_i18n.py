"""Two-language support: catalog parity, fallback, and the voice/reply wiring.

Pure functions plus config, no display and no models: the point is that one
setting (`app.language`) reaches STT, TTS and the LLM prompt, and that a
missing key can never crash a panel.
"""

import copy
from pathlib import Path

import pytest
import yaml

from jarvis import i18n
from jarvis.config import JarvisConfig
from jarvis.settings import SettingsStore

BASE = "config/jarvis.yaml"


def _raw(language: str) -> dict:
    raw = copy.deepcopy(yaml.safe_load(Path(BASE).read_text(encoding="utf-8")))
    raw.setdefault("app", {})["language"] = language
    return raw


def test_catalog_covers_both_languages_with_the_same_keys():
    en = set(i18n.STRINGS["en"])
    hi = set(i18n.STRINGS["hi_en"])
    assert en == hi, f"missing in hi_en: {sorted(en - hi)}; extra: {sorted(hi - en)}"
    assert en  # not empty


def test_every_ui_key_the_desktop_app_needs_exists():
    keys = ["nav.command", "nav.core", "nav.chat", "nav.tasks", "nav.approvals",
            "nav.calendar", "nav.memory", "nav.media", "nav.browser", "nav.settings",
            "panel.command", "panel.chat", "panel.settings",
            "chip.llm", "chip.mic", "chip.wake",
            "nav.agent", "panel.agent", "agent.header", "agent.intro",
            "agent.placeholder", "button.agent_ask", "voice.greeting",
            "agent.action.launch_app.label", "agent.action.open_url.hint",
            "agent.disabled.delete", "agent.unknown", "agent.confirm.run",
            "talk.placeholder", "talk.hold", "button.save", "button.reload",
            "button.reset", "button.test", "button.send", "button.talk",
            "selfcheck.llm", "selfcheck.mic", "selfcheck.wake", "voice.status"]
    for key in keys:
        assert i18n.t(key, "en") != key, key
        assert i18n.t(key, "hi_en") != key, key


def test_hindi_keeps_the_english_word_in_parentheses():
    assert i18n.STRINGS["hi_en"]["nav.chat"] == "चैट (Chat)" and i18n.t("nav.chat", "hi_en") == "Chat"
    assert i18n.STRINGS["hi_en"]["nav.memory"] == "मेमोरी (Memory)" and i18n.t("nav.memory", "hi_en") == "Memory"
    assert i18n.STRINGS["hi_en"]["nav.settings"] == "सेटिंग्स (Settings)" and i18n.t("nav.settings", "hi_en") == "Settings"
    assert "एलएलएम" in i18n.STRINGS["hi_en"]["chip.llm"] and i18n.t("chip.llm", "hi_en") == i18n.t("chip.llm", "en")
    assert "बोलिए" in i18n.STRINGS["hi_en"]["talk.placeholder"]


def test_unknown_key_and_unknown_language_fall_back_to_english():
    assert i18n.t("does.not.exist", "hi_en") == "does.not.exist"
    assert i18n.t("nav.chat", "klingon") == "Chat"
    assert i18n.normalize("hi") == "hi_en"
    assert i18n.normalize("HINDI") == "hi_en"
    assert i18n.normalize("fr") == "en"
    assert i18n.normalize(None) == "en"


def test_english_sets_whisper_en_and_the_english_kokoro_voice():
    cfg = JarvisConfig.from_dict(_raw("en"))
    assert cfg.raw["app"]["language"] == "en"
    assert cfg.raw["stt"]["faster_whisper"]["language"] == "en"
    assert cfg.raw["tts"]["kokoro"]["lang_code"] == "a"
    assert cfg.raw["tts"]["kokoro"]["voice"] == "af_heart"
    assert "Reply in English." in cfg.raw["llm"]["system_prompt"]


def test_hindi_sets_auto_stt_and_the_hindi_kokoro_voice():
    cfg = JarvisConfig.from_dict(_raw("hi_en"))
    assert cfg.raw["app"]["language"] == "hi_en"
    # null = auto-detect: Hindi speech is detected, English still transcribes.
    assert cfg.raw["stt"]["faster_whisper"]["language"] is None
    # The primary Kokoro voice stays English; Hindi sentences are routed per sentence
    # (tts.kokoro.routing) to the Hindi voice instead of switching the whole stage.
    assert cfg.raw["tts"]["kokoro"]["lang_code"] == "a"
    assert cfg.raw["tts"]["kokoro"]["voice"] == "af_heart"
    prompt = cfg.raw["llm"]["system_prompt"]
    assert "Reply in Hinglish" in prompt
    # Lane V (row 2366): the shipped config routes Hindi to the Hindi Kokoro voice, so
    # `app.reply_script: auto` asks for Devanagari Hindi + Latin English (flag: latin = old text).
    assert "Devanagari script and English words in Latin" in prompt
    raw = _raw("hi_en")
    raw["app"]["reply_script"] = "latin"
    assert "Never use Devanagari script" in JarvisConfig.from_dict(raw).raw["llm"]["system_prompt"]


def test_language_application_is_idempotent_and_does_not_mutate_the_source():
    raw = _raw("hi_en")
    before = copy.deepcopy(raw)
    first = JarvisConfig.from_dict(raw).raw["llm"]["system_prompt"]
    second = JarvisConfig.from_dict(raw).raw["llm"]["system_prompt"]
    assert first == second
    assert raw == before  # from_dict works on a copy


def test_settings_store_saves_app_language(tmp_path):
    store = SettingsStore(BASE, user_config=tmp_path / "config.yaml")
    result = store.save({"app.language": "hi_en"})
    assert result["ok"] is True
    written = yaml.safe_load((tmp_path / "config.yaml").read_text())
    assert written["app"]["language"] == "hi_en"
    # the effective config switches voice + STT from the same key
    assert store.config().raw["tts"]["kokoro"]["voice"] == "af_heart"
    assert store.config().raw["stt"]["faster_whisper"]["language"] is None


def test_settings_schema_exposes_the_two_language_choice():
    from jarvis.settings import field_groups

    groups = field_groups(JarvisConfig.from_dict(_raw("en")).raw)
    # Language mode lives in Settings > Voice (it drives voice + STT replies).
    voice = next(group for group in groups if group.title == "Voice")
    field = next(spec for spec in voice.fields if spec.key == "app.language")
    assert field.kind == "choice"
    assert field.choices == ("en", "hi_en")


def test_assistant_name_is_not_hardcoded_in_the_catalog():
    # The brand is a template: the configured name is interpolated at render
    # time, so "Jarvis" appears nowhere as a fixed brand string.
    assert i18n.t("brand.name", "en") == "{name}"
    assert i18n.t("brand.name", "hi_en") == "{name}"
    assert i18n.t("window.title", "en").startswith("{name} —")
    assert i18n.t("voice.greeting", "en").startswith("{name} here")
    assert i18n.t("agent.header", "hi_en").startswith("{name}")


def test_config_prompt_and_default_name_follow_app_name():
    raw = _raw("en")
    raw["app"]["name"] = "Mira"
    cfg = JarvisConfig.from_dict(raw)
    assert cfg.assistant_name() == "Mira"
    assert "You are Mira, a concise voice assistant" in cfg.raw["llm"]["system_prompt"]
    assert "Jarvis" not in cfg.raw["llm"]["system_prompt"]

    default = JarvisConfig.from_dict(_raw("en"))
    assert default.assistant_name() == "Jarvis"
    assert "You are Jarvis, a concise voice assistant" in default.raw["llm"]["system_prompt"]


def test_wake_word_stays_english_in_both_languages():
    for language in ("en", "hi_en"):
        cfg = JarvisConfig.from_dict(_raw(language))
        assert cfg.raw["wake"]["wake_word"]["model"] == "hey_jarvis_v0.1"
        assert cfg.raw["wake"]["wake_word"]["enabled"] is True
