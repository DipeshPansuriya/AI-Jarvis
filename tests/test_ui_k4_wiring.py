"""Row 2400 lane K4: the two panels are registered on the real Settings page and follow the language."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from jarvis.ui.learned_panel import LearnedPanel  # noqa: E402
from jarvis.ui.update_panel import UpdatePanel  # noqa: E402
from test_desktop_qt import win, qapp, pump, _fake_keychain, _fresh_mic_session  # noqa: E402,F401


@pytest.fixture(autouse=True)
def _home(monkeypatch, tmp_path):
    """Runs before `win`: the panels must never open the real ~/.jarvis."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))


def test_settings_page_has_both_panels(qapp, win):
    win.show_panel("settings")
    assert isinstance(win.learned_panel, LearnedPanel) and isinstance(win.update_panel, UpdatePanel)
    bodies = [section.body for section in win.settings_sections]  # each in its own closed section (UX 8)
    assert win.learned_panel in bodies and win.update_panel in bodies


def test_language_change_reaches_both_panels(qapp, win):
    win.show_panel("settings")
    from jarvis.ui import k4_panels

    k4_panels.set_language(win, "hi_en")
    assert "(Updates)" not in win.update_panel.title.text()
    assert "(What I learned about you)" not in win.learned_panel.title.text()
    k4_panels.set_language(win, "en")
    assert win.update_panel.title.text() == "Updates"
