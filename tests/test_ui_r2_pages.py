"""Round 2 (row 2376, lane R2): F29 accessible names + retranslation, F30 page strings in i18n."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from test_desktop_qt import win, qapp, pump, _fake_keychain, _fresh_mic_session  # noqa: E402,F401

from jarvis import hotkey as hk  # noqa: E402
from jarvis import i18n  # noqa: E402
from jarvis.ui.hotkey_settings import HotkeySettingsGroup  # noqa: E402


def has_devanagari(text: str) -> bool:
    return any("ऀ" <= ch <= "ॿ" for ch in text)


def switch(win, language):
    win.language = language
    win._apply_language_ui()


def test_teams_accessible_names_come_from_the_catalog_and_follow_the_language(win):
    assert win.teams_list.accessibleName() == i18n.t("teams.name.list", "en")
    assert win.teams_actor.accessibleName() == i18n.t("teams.name.actor", "en")
    assert win.teams_actor.accessibleDescription() == i18n.t("teams.desc.actor", "en")
    switch(win, "hi_en")
    try:
        assert not has_devanagari(win.teams_list.accessibleName())
        assert not has_devanagari(win.teams_actor.accessibleName())
        assert not has_devanagari(win.teams_list.accessibleDescription())
    finally:
        switch(win, "en")
    assert win.teams_list.accessibleName() == "Teams"


def test_teams_act_as_label_and_placeholders_retranslate(win):
    switch(win, "hi_en")
    try:
        assert not has_devanagari(win.teams_task.placeholderText())
        assert win.teams_output.placeholderText() == i18n.t("teams.output", "hi_en")
        labels = [w.text() for w in win.panels["teams"].findChildren(type(win.teams_header)) if "Act as" in w.text()]
        assert labels, "the Act-as label must follow the language"
    finally:
        switch(win, "en")
    assert win.teams_task.placeholderText() == i18n.t("teams.task_placeholder", "en")


@pytest.mark.parametrize("attr,caps", [
    ("core_stats", ["Profile", "Model", "Timeout", "Wake word"]),
    ("memory_stats", ["Chunks", "Index"]),
    ("media_stats", ["Used", "Cap", "Calls"]),
    ("browser_stats", ["Backend", "Dry run", "Entries", "Shots"]),
])
def test_stat_captions_are_translated_but_the_refresh_keys_stay_english(win, attr, caps):
    stats = getattr(win, attr)
    assert list(stats) == caps  # refresh code reads these keys
    captions = [stats[c].parentWidget().layout().itemAt(0).widget() for c in caps]
    assert [c.text() for c in captions] == [c.upper() for c in caps]  # English unchanged
    switch(win, "hi_en")
    try:
        assert not any(has_devanagari(c.text()) for c in captions)  # UX 14
    finally:
        switch(win, "en")
    assert [c.text() for c in captions] == [c.upper() for c in caps]


def test_memory_search_and_core_note_follow_the_language(win):
    switch(win, "hi_en")
    try:
        assert not has_devanagari(win.memory_query.placeholderText())
        assert not has_devanagari(win.core_hidden_note.text())
    finally:
        switch(win, "en")
    assert win.memory_query.placeholderText() == "Search memory (full-text, FTS5)…"


def test_page_modules_have_no_hard_coded_english_strings():
    import inspect

    from jarvis.ui import browser_page, core_page, media_page, memory_page, teams_page

    leaks = {
        core_page: ("These are technical",),  # stat keys stay English: the refresh code reads them
        memory_page: ('QPushButton("Search")', "Search memory"),
        teams_page: ('"Teams"', '"Act as"', '"Which team member'),
    }
    for mod, literals in leaks.items():
        src = inspect.getsource(mod)
        for literal in literals:
            assert literal not in src, (mod.__name__, literal)


# -- F29: hotkey settings -----------------------------------------------------------


def test_invalid_hotkey_text_is_reverted_and_the_error_is_announced(qapp):
    group = HotkeySettingsGroup(hk.HotkeyConfig(), hk.HotkeyStatus("off", ""), language="en")
    emitted = []
    group.changed.connect(lambda k, v: emitted.append((k, v)))
    good = group.key_edit.text()
    group.key_edit.setText("not-a-real-key")
    group.key_edit.editingFinished.emit()
    assert group.key_edit.text() == good  # reverted, never left looking saved
    assert emitted == []
    assert not group.key_error.isHidden() and group.key_error.text()
    assert group.key_error.accessibleName() == i18n.t("hotkey.name.error", "en")
    assert group.key_error.accessibleDescription() == group.key_error.text()
    group.key_edit.setText("ctrl+alt+space")
    group.key_edit.editingFinished.emit()
    assert emitted == [("hotkey.key", "ctrl+alt+space")] and group.key_error.isHidden()
