"""The Media page: spend strip (used / cap / calls) and the call log readout.

Extracted unchanged from ``desktop_qt.DesktopWindow._build_media`` (row 2369).
Sets ``media_stats`` and ``media_text`` on the window for the refresh code.
"""

from __future__ import annotations

from PySide6.QtWidgets import QWidget

from .page_text import translate_chips


def build_media_page(window) -> QWidget:
    panel, labels, text = window._readonly_panel(
        "media", [("Used", "…"), ("Cap", "…"), ("Calls", "…")]
    )
    translate_chips(window, labels, {
        "Used": "media.stat.used", "Cap": "media.stat.cap", "Calls": "media.stat.calls",
    })
    window.media_stats = labels
    window.media_text = text
    return panel
