"""A rename while the app is open reaches every built page, without a restart."""

from __future__ import annotations

import re

from PySide6.QtWidgets import QAbstractButton, QLabel, QLineEdit

from test_desktop_qt import qapp, pump, win  # noqa: F401


def old_name_texts(win) -> list[str]:
    """The HUD pages and the chat dock. Settings help text spells "Jarvis" even after a restart."""
    roots = [win.panels[key] for key in ("hud-dashboard", "hud-workspace", "hud")] + [win.chat_dock]
    texts = [w.text() for root in roots for kind in (QLabel, QAbstractButton) for w in root.findChildren(kind)]
    texts += [w.placeholderText() for root in roots for w in root.findChildren(QLineEdit)]
    # The wake phrase keeps its own words; a path or project name is not the assistant.
    texts = [re.sub(r"hey[ _]jarvis|\S*[/\\]\S*jarvis\S*|AI-Jarvis", "", t, flags=re.I) for t in texts]
    # A bare lowercase "jarvis" is one of the memory card's sample search words, not the name.
    return [t for t in texts if "jarvis" in t.lower() and t != "jarvis"]


def build_pages(qapp, win):
    for key in ("hud-dashboard", "hud-workspace", "hud"):
        win.show_panel(key)
        pump(qapp)


def test_a_live_rename_reaches_every_built_page(qapp, win):
    build_pages(qapp, win)
    assert old_name_texts(win), "the pages do spell the name"
    assert win.store.save({"app.name": "Mira"})["ok"]
    win.reload_settings()
    pump(qapp)
    assert old_name_texts(win) == []


def test_the_welcome_screen_name_goes_the_same_way(qapp, win):
    build_pages(qapp, win)
    assert win._onboarding_actions().save_name("Mira") is None
    pump(qapp)
    assert old_name_texts(win) == []


def test_one_broken_page_does_not_stop_the_others(qapp, win, monkeypatch):
    build_pages(qapp, win)

    def boom(name):
        raise RuntimeError("broken page")

    monkeypatch.setattr(win.chat_dock, "set_agent_name", boom)
    assert win.store.save({"app.name": "Mira"})["ok"]
    win.reload_settings()
    pump(qapp)
    assert "MIRA" in [w.text() for w in win.panels["hud-workspace"].findChildren(QLabel)]
