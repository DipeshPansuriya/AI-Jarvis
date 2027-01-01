"""Lane V: the script of Hindi words in hi_en replies follows what the voice can say."""

import copy

import pytest

from jarvis.i18n import REPLY_INSTRUCTION, REPLY_INSTRUCTION_DEVANAGARI, apply_language, reply_script


def raw(**app):
    return {
        "app": {"language": "hi_en", **app},
        "stt": {"faster_whisper": {"model": "small"}},
        "tts": {"kokoro": {"voice": "af_heart", "routing": {"enabled": False}}},
        "llm": {"system_prompt": "You are Jarvis."},
    }


def prompt_of(r):
    return apply_language(copy.deepcopy(r))["llm"]["system_prompt"]


def test_auto_stays_latin_without_a_hindi_capable_voice():
    assert reply_script(raw()) == "latin"
    assert REPLY_INSTRUCTION["hi_en"] in prompt_of(raw())


def test_auto_is_devanagari_when_kokoro_routing_is_on():
    r = raw()
    r["tts"]["kokoro"]["routing"]["enabled"] = True
    assert reply_script(r) == "devanagari"
    p = prompt_of(r)
    assert REPLY_INSTRUCTION_DEVANAGARI in p and "Never use Devanagari" not in p


def test_auto_is_devanagari_for_sarvam():
    r = raw()
    r["voice_selection"] = {"provider": "sarvam"}
    assert reply_script(r) == "devanagari"


@pytest.mark.parametrize("choice,routing,expect", [
    ("latin", True, "latin"), ("devanagari", False, "devanagari"), ("LATIN", True, "latin"),
    ("bogus", False, "latin"), ("bogus", True, "devanagari"),
])
def test_explicit_flag_wins_and_junk_means_auto(choice, routing, expect):
    r = raw(reply_script=choice)
    r["tts"]["kokoro"]["routing"]["enabled"] = routing
    assert reply_script(r) == expect


def test_english_mode_is_untouched():
    r = raw()
    r["app"]["language"] = "en"
    r["tts"]["kokoro"]["routing"]["enabled"] = True
    assert "Reply in English." in prompt_of(r)


def test_hinglish_stt_prompt_is_opt_in():
    base = raw()
    assert "initial_prompt" not in apply_language(copy.deepcopy(base))["stt"]["faster_whisper"]
    base["stt"]["faster_whisper"]["hinglish_prompt"] = True
    assert "Hinglish" in apply_language(copy.deepcopy(base))["stt"]["faster_whisper"]["initial_prompt"]
