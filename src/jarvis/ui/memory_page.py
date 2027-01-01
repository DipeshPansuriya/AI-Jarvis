"""The Memory page: stats strip, search box and the read-only results readout.

Extracted unchanged from ``desktop_qt.DesktopWindow._build_memory`` (row 2369).
``window`` is the DesktopWindow: the page uses its ``_readonly_panel`` helper,
and sets ``memory_query``, ``memory_stats`` and ``memory_text`` on it because the
refresh code and the tests read them there.
"""

from __future__ import annotations

from PySide6.QtWidgets import QHBoxLayout, QLineEdit, QPushButton, QVBoxLayout, QWidget

from .page_text import translate_chips


def build_memory_page(window) -> QWidget:
    panel, labels, text = window._readonly_panel(
        "memory", [("Chunks", "…"), ("Index", "…")]
    )
    search_row = QHBoxLayout()
    search_row.setSpacing(8)
    window.memory_query = QLineEdit()
    window.memory_query.setPlaceholderText(window._t("memory.search_placeholder"))
    window._bind(window.memory_query, "memory.search_placeholder", "placeholder")
    window.memory_query.returnPressed.connect(window._refresh_memory)
    search_row.addWidget(window.memory_query, 1)
    search = QPushButton(window._t("memory.search"))
    window._bind(search, "memory.search")
    search.clicked.connect(window._refresh_memory)
    search_row.addWidget(search)
    layout: QVBoxLayout = panel.layout()  # type: ignore[assignment]
    layout.insertLayout(1, search_row)
    translate_chips(window, labels, {"Chunks": "memory.stat.chunks", "Index": "memory.stat.index"})
    window.memory_stats = labels
    window.memory_text = text
    return panel
