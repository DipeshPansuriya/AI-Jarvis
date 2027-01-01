"""The Approvals tab inside Things: the empty PENDING APPROVALS card.

Extracted unchanged from ``desktop_qt.DesktopWindow._build_approvals`` (J-26).
Sets ``approvals_card`` on the window."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QLabel,
    QVBoxLayout,
    QWidget,
)


def build_approvals_page(window) -> QWidget:
    panel = QWidget()
    layout = QVBoxLayout(panel)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(10)
    card, body = window._panel_card("PENDING APPROVALS")
    headline = QLabel("Nothing waiting for your OK")
    headline.setObjectName("cardValue")
    body.addWidget(headline)
    text = QLabel(
        "Actions the tools layer cannot take on its own (sending mail, spending "
        "media budget, driving the browser outside the allow-list) will queue "
        "here for one-click approval. No approval is pending right now, and "
        "nothing is approved automatically."
    )
    text.setObjectName("muted")
    text.setWordWrap(True)
    body.addWidget(text)
    body.addStretch(1)
    layout.addWidget(card)
    layout.addStretch(1)
    window.approvals_card = card
    return panel
