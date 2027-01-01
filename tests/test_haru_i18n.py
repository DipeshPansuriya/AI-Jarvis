"""New i18n keys exist in both supported languages and interpolate."""

from jarvis import i18n

KEYS = [
    "voice.haru_loading",
    "voice.haru_loading_hint",
    "voice.haru_listening",
    "voice.haru_listening_hint",
    "voice.haru_speaking",
    "voice.haru_speaking_hint",
    "voice.haru_stopped",
    "voice.haru_fallback",
    "voice.haru_start_failed",
    "voice.haru_resource",
    "voice.haru_splash",
    "voice.haru_splash_restore_failed",
    "voice.haru_not_configured",
    "voice.haru_audio_error",
    "voice.haru_off",
    "voice.haru_input_label",
]


def test_keys_exist_in_both_languages():
    for language in i18n.LANGUAGES:
        for key in KEYS:
            assert key in i18n.STRINGS[language], (language, key)
            text = i18n.t(key, language)
            assert text and text != key, (language, key)


def test_fallback_interpolates_reason():
    text = i18n.t("voice.haru_fallback", "en").format(reason="boom")
    assert "boom" in text and "standard voice pipeline" in text
    text_hi = i18n.t("voice.haru_fallback", "hi_en").format(reason="boom")
    assert "boom" in text_hi


def test_unknown_key_falls_back_without_crashing():
    assert i18n.t("voice.does_not_exist", "en") == "voice.does_not_exist"