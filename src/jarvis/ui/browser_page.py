"""The Browser page: backend / dry-run / audit strip and the audit readout.

Extracted unchanged from ``desktop_qt.DesktopWindow._build_browser`` (row 2369).
Sets ``browser_stats`` and ``browser_text`` on the window for the refresh code.
"""

from __future__ import annotations

from PySide6.QtWidgets import QWidget

from .page_text import translate_chips


def build_browser_page(window) -> QWidget:
    panel, labels, text = window._readonly_panel(
        "browser", [("Backend", "…"), ("Dry run", "…"), ("Entries", "…"), ("Shots", "…")]
    )
    translate_chips(window, labels, {
        "Backend": "browser.stat.backend", "Dry run": "browser.stat.dry_run",
        "Entries": "browser.stat.entries", "Shots": "browser.stat.shots",
    })
    window.browser_stats = labels
    window.browser_text = text
    return panel
