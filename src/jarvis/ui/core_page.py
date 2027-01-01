"""The AI Core page: brain/profile strip, technical readout and the Advanced note.

Extracted unchanged from ``desktop_qt.DesktopWindow._build_core`` (row 2369).
The strip and readout are Advanced-only; ``core_hidden_note`` explains that
when Advanced is off. Sets ``core_stats``, ``core_readout`` and
``core_hidden_note`` on the window (the refresh code and ``_set_advanced`` use them).
"""

from __future__ import annotations

from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from .page_text import translate_chips


def build_core_page(window) -> QWidget:
    panel = QWidget()
    layout = QVBoxLayout(panel)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(10)
    strip, window.core_stats = window._stat_strip(
        [("Profile", "…"), ("Model", "…"), ("Timeout", "…"), ("Wake word", "…")]
    )
    translate_chips(window, window.core_stats, {
        "Profile": "core.stat.profile", "Model": "core.stat.model",
        "Timeout": "core.stat.timeout", "Wake word": "core.stat.wake",
    })
    layout.addWidget(strip)
    readout = window._readout()
    layout.addWidget(readout, 1)
    window.core_readout = readout
    window._advanced_only(readout)
    window._advanced_only(strip)
    window.core_hidden_note = QLabel(window._t("core.hidden_note"))
    window._bind(window.core_hidden_note, "core.hidden_note")
    window.core_hidden_note.setObjectName("muted")
    window.core_hidden_note.setWordWrap(True)
    window.core_hidden_note.setVisible(not window._advanced)
    layout.insertWidget(0, window.core_hidden_note)
    return panel
