"""Command Center: three plain tiles (row 2365, H3 item 4)."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QLabel, QPushButton  # noqa: E402

from test_desktop_qt import win, qapp, pump, _fake_keychain, _fresh_mic_session  # noqa: E402,F401


def test_three_tiles_with_plain_titles(qapp, win):
    from jarvis.desktop_qt import HudHeader

    assert len(win.command_cards) == 3
    titles = []
    for card in win.command_cards:
        header = card.findChildren(HudHeader)[0]
        titles.append(header._text)
    assert [t.upper() for t in titles] == ["TASKS", "THIS MAC", "BRAIN AND MEMORY"]


def test_tiles_share_one_row_and_activity_is_advanced_only(qapp, win):
    win.show()
    win.show_panel("command")
    pump(qapp)
    assert win.command_grid.rowStretch(0) >= 1
    win.advanced_toggle.setChecked(True)  # off by default (UX 4)
    win.show_panel("command")
    pump(qapp)
    assert win.command_activity.isVisible()
    win.advanced_toggle.setChecked(False)
    pump(qapp)
    assert not win.command_activity.isVisible()  # raw log lines: Advanced only
    win.advanced_toggle.setChecked(True)
    pump(qapp)
    assert win.command_activity.isVisible()


def test_no_duplicate_quick_actions(qapp, win):
    labels = [b.text() for b in win.panels["command"].findChildren(QPushButton)]
    assert labels.count("Test mic") == 1 and labels.count("Test wake") == 1
    assert "Refresh" not in labels and "Start chat" not in labels


def test_tile_strings_exist_in_both_languages():
    from jarvis import i18n

    for key in ("command.tile.tasks", "command.tile.mac", "command.tile.brain",
                "command.memory.some", "command.memory.none"):
        assert i18n.t(key, "en") != key and i18n.t(key, "hi_en") != key
        assert i18n.t(key, "hi_en") == i18n.t(key, "en")  # UX 14
        assert i18n.STRINGS["hi_en"][key] != i18n.STRINGS["en"][key]


def test_activity_strip_never_overlaps_the_tiles_at_any_width(qapp, win):
    win.advanced_toggle.setChecked(True)
    win.show_panel("command")
    for width in (1100, 1320, 1700):
        win.resize(width, 780)
        win._command_columns = 0
        win._reflow_cards()
        pump(qapp)
        for card in win.command_cards:
            assert card.geometry().bottom() <= win.command_activity_card.geometry().top() + 1, width
