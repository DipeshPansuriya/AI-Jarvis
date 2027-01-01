"""Settings Basic/Advanced split and the Voice extras Lane V asked for (row 2365, H3 item 4)."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from test_desktop_qt import win, qapp, pump, _fake_keychain, _fresh_mic_session  # noqa: E402,F401

from jarvis.ui import settings_split  # noqa: E402
from jarvis.ui.voice_extras import STT_VALUES, VoiceExtrasGroup, cached_voices, stt_choice_of  # noqa: E402


def test_split_rule_is_pure_data():
    assert settings_split.group_is_basic("Voice") and not settings_split.group_is_basic("Email")
    assert settings_split.field_is_basic("General", "app.name")
    assert settings_split.field_is_basic("Wake word", "wake.mode")
    assert not settings_split.field_is_basic("Wake word", "wake.wake_word.threshold")
    assert not settings_split.field_is_basic("Memory", "memory.enabled")


def visible_keys(win):
    return {k for k, row in win._settings_rows.items() if not row.container.isHidden()}


def test_basic_shows_everyday_fields_and_advanced_shows_the_rest(qapp, win):
    win._set_advanced(False)          # the "basic" view is advanced off
    pump(qapp)
    basic = visible_keys(win)
    assert {"app.theme", "app.name", "app.speak_replies", "wake.mode", "app.language"} <= basic
    assert "wake.wake_word.threshold" not in basic and "memory.enabled" not in basic
    assert "voice_selection.sarvam.caps.monthly_usd" not in basic
    boxes_shown = [  # each group now sits in a closed, titled section (UX 8)
        g.title for section, (g, _box, _k) in zip(win._group_sections, win._settings_boxes) if not section.isHidden()
    ]
    assert "Email" not in boxes_shown and "Browser" not in boxes_shown and "Voice" in boxes_shown
    assert not win.settings_more_note.isHidden()
    win._set_advanced(True)
    pump(qapp)
    assert "wake.wake_word.threshold" in visible_keys(win) and "memory.enabled" in visible_keys(win)
    assert all(not s.isHidden() for s, (_g, _b, keys) in zip(win._group_sections, win._settings_boxes) if keys)  # Appearance is all in Basics now
    assert win.settings_more_note.isHidden()
    win._set_advanced(False)
    pump(qapp)
    assert "memory.enabled" not in visible_keys(win)


def test_search_finds_an_advanced_setting_even_in_basic_view(qapp, win):
    win.settings_filter.setText("imap host")
    pump(qapp)
    assert "email.imap.host" in visible_keys(win)


def test_voice_extras_write_the_keys_lane_v_reads(qapp, win):
    g = win.voice_extras
    g.hindi_box.setChecked(True)
    g.preset_combo.setCurrentIndex(g.preset_combo.findData("calm"))
    g.stt_combo.setCurrentIndex(g.stt_combo.findData("hi_en"))
    g.normalize_box.setChecked(False)
    m = win.store.merged()
    assert m["tts"]["kokoro"]["routing"]["enabled"] is True
    assert m["tts"]["kokoro"]["routing"]["normalize"] is False
    assert m["voice"]["preset"] == "calm"
    assert m["stt"]["faster_whisper"]["language_candidates"] == ["hi", "en"]


def test_voice_extras_open_with_current_values_and_nothing_is_written_on_load(win):
    g = win.voice_extras
    assert g.preset_combo.currentData() == "none"
    assert g.hindi_box.isChecked() is True  # routing default became true in row 2366 (947e7d6)
    assert not win.store.override()  # building the page wrote nothing


def test_hindi_voices_not_downloaded_are_listed_but_not_selectable():
    g = VoiceExtrasGroup({}, voices_available=lambda: {"hf_alpha"})
    items = {g.voice_combo.itemData(i): g.voice_combo.model().item(i).isEnabled() for i in range(g.voice_combo.count())}
    assert items == {"hf_alpha": True, "hf_beta": False, "hm_omega": False, "hm_psi": False}
    assert "needs a download first" in g.voice_combo.itemText(g.voice_combo.findData("hf_beta"))


def test_stt_choice_round_trips_and_cache_probe_never_raises(tmp_path):
    for choice, values in STT_VALUES.items():
        cands = values["stt.faster_whisper.language_candidates"]
        assert stt_choice_of(cands, values["stt.faster_whisper.language"]) == choice
    assert cached_voices(str(tmp_path)) == set()
    v = tmp_path / "hub" / "models--hexgrad--Kokoro-82M" / "snapshots" / "abc" / "voices"
    v.mkdir(parents=True)
    (v / "hf_alpha.pt").write_text("x")
    assert cached_voices(str(tmp_path)) == {"hf_alpha"}


def test_voice_extras_strings_and_names_in_both_languages(win):
    from jarvis import i18n

    keys = [k for k in i18n.STRINGS["en"] if k.startswith("voice.extras.") or k == "settings.more_note"]
    assert len(keys) >= 20
    for k in keys:
        assert i18n.t(k, "hi_en") == i18n.t(k, "en") != k, k  # UX 14: labels stay English
    g = win.voice_extras
    for w in (g.hindi_box, g.voice_combo, g.romanized_box, g.normalize_box, g.stt_combo, g.preset_combo):
        assert w.accessibleName()


# ---- Lane V2 (row 2372): the three controls Lane V left without a UI ----

def test_voice_extras_v2_controls_write_their_keys(qapp, win):
    g = win.voice_extras
    g.reply_script_combo.setCurrentIndex(g.reply_script_combo.findData("latin"))
    g.hinglish_prompt_box.setChecked(True)
    g.preset_combo.setCurrentIndex(g.preset_combo.findData("calm"))
    g.english_only_box.setChecked(True)
    g.run_level_box.setChecked(True)
    m = win.store.merged()
    assert m["app"]["reply_script"] == "latin"
    assert m["stt"]["faster_whisper"]["hinglish_prompt"] is True
    assert m["voice"]["preset_english_only"] == ["calm"]
    assert m["tts"]["kokoro"]["routing"]["run_level"] is True
    g.english_only_box.setChecked(False)
    assert win.store.merged()["voice"]["preset_english_only"] == []


def test_f28_english_only_touches_only_the_current_preset(qapp):
    g = VoiceExtrasGroup({"voice": {"preset": "deep", "preset_english_only": ["jarvis", "my_custom"]}},
                         voices_available=lambda: {"hf_alpha"})
    seen: list[dict] = []
    g.changed.connect(seen.append)
    assert g.english_only_box.isEnabled() and not g.english_only_box.isChecked()
    g.english_only_box.setChecked(True)
    assert seen[-1] == {"voice.preset_english_only": ["jarvis", "my_custom", "deep"]}
    g.english_only_box.setChecked(False)
    assert seen[-1] == {"voice.preset_english_only": ["jarvis", "my_custom"]}  # the custom list survives
    g.preset_combo.setCurrentIndex(g.preset_combo.findData("jarvis"))
    assert g.english_only_box.isChecked()  # follows the chosen preset, writes nothing extra
    g.preset_combo.setCurrentIndex(g.preset_combo.findData("none"))
    assert not g.english_only_box.isEnabled()  # nothing to keep English-only on the plain voice


def test_f28_unknown_hindi_voice_is_shown_as_a_disabled_item_not_as_hf_alpha(qapp):
    g = VoiceExtrasGroup({"tts": {"kokoro": {"routing": {"hindi_voice": "hf_custom"}}}},
                         voices_available=lambda: {"hf_alpha"})
    idx = g.voice_combo.currentIndex()
    assert g.voice_combo.itemData(idx) == "hf_custom"
    assert not g.voice_combo.model().item(idx).isEnabled()
    assert "hf_custom" in g.voice_combo.itemText(idx)


def test_voice_extras_v2_controls_open_with_current_values_and_write_nothing(qapp, win):
    g = win.voice_extras
    assert g.reply_script_combo.currentData() == "auto"
    assert g.hinglish_prompt_box.isChecked() is False  # measured worse, off by default
    assert g.english_only_box.isChecked() is False
    assert not win.store.override()
    g2 = VoiceExtrasGroup({"app": {"reply_script": "devanagari"},
                           "voice": {"preset": "deep", "preset_english_only": ["deep"]},
                           "stt": {"faster_whisper": {"hinglish_prompt": True}}},
                          voices_available=lambda: set())
    assert g2.reply_script_combo.currentData() == "devanagari"
    assert g2.hinglish_prompt_box.isChecked() and g2.english_only_box.isChecked()


def test_voice_extras_v2_names_and_both_language_strings(qapp, win):
    from jarvis import i18n

    g = win.voice_extras
    for w in (g.reply_script_combo, g.hinglish_prompt_box, g.english_only_box, g.run_level_box):
        assert w.accessibleName()
    for k in ("voice.extras.reply_script", "voice.extras.reply_script.auto", "voice.extras.reply_script.devanagari",
              "voice.extras.reply_script.latin", "voice.extras.reply_script_note", "voice.extras.hinglish_prompt",
              "voice.extras.hinglish_prompt_note", "voice.extras.english_only", "voice.extras.run_level"):
        assert i18n.t(k, "hi_en") == i18n.t(k, "en") != k and i18n.STRINGS["hi_en"][k], k  # UX 14
    g.set_language("hi_en")
    assert g.reply_script_combo.accessibleName() == i18n.t("voice.extras.reply_script", "hi_en")
