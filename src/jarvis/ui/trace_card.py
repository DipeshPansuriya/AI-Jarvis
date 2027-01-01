"""Tool-call trace card: collapsed by default, one line per tool when opened.

The end user sees "Used 2 tools" under an answer and nothing else. Click (or
Space) to see what ran. Text comes from `trace.TraceRecorder.drain()`, which
has already shortened and scrubbed it.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QLabel, QPushButton, QVBoxLayout

from .. import i18n
from . import a11y


def summary_text(cards: list[dict], language: str | None = None) -> str:
    n = len(cards)
    failed = sum(1 for c in cards if c.get("ok") is False)
    base = i18n.t("trace.used_one" if n == 1 else "trace.used_many", language).format(count=n)
    return base + (" " + i18n.t("trace.failed", language).format(count=failed) if failed else "")


def detail_text(cards: list[dict], language: str | None = None) -> str:
    lines = []
    for card in cards:
        mark = i18n.t("trace.ok" if card.get("ok") is not False else "trace.failed_word", language)
        ms = card.get("duration_ms")
        took = i18n.t("trace.took", language).format(ms=int(ms)) if isinstance(ms, (int, float)) else ""
        args = card.get("args_summary") or ""
        lines.append(f"{card.get('name', 'tool')}({args}) - {mark}{took}")
        result = card.get("result_summary") or ""
        if result:
            lines.append(f"    {result}")
    return "\n".join(lines)


class TraceCard(QFrame):
    def __init__(self, cards: list[dict], parent=None, language: str | None = None,
                 on_save_routine=None):
        super().__init__(parent)
        self.cards = list(cards)
        self.language = i18n.normalize(language)
        self.on_save_routine = on_save_routine
        self.setObjectName("traceCard")
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 2, 0, 0)
        box.setSpacing(4)
        self.toggle = QPushButton(summary_text(self.cards, self.language) + "  ▸")
        self.toggle.setObjectName("typeLink")
        self.toggle.setCheckable(True)
        self.toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        a11y.describe(self.toggle, summary_text(self.cards, self.language),
                      i18n.t("trace.toggle_desc", self.language))
        self.toggle.toggled.connect(self._toggled)
        box.addWidget(self.toggle, 0, Qt.AlignmentFlag.AlignLeft)
        self.detail = QLabel(detail_text(self.cards, self.language))
        self.detail.setObjectName("bubbleMeta")
        self.detail.setWordWrap(True)
        self.detail.setTextFormat(Qt.TextFormat.PlainText)
        self.detail.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.detail.setVisible(False)  # collapsed by default
        box.addWidget(self.detail)
        # P3-14 (C-FF-10): only when the app passes a callback (routines flag on).
        self.save_button = None
        if on_save_routine is not None:
            self.save_button = QPushButton(i18n.t("routine.save", self.language))
            self.save_button.setObjectName("typeLink")
            self.save_button.setCursor(Qt.CursorShape.PointingHandCursor)
            a11y.describe(self.save_button, i18n.t("routine.save", self.language),
                          i18n.t("routine.save_desc", self.language))
            self.save_button.clicked.connect(lambda: self.on_save_routine())
            box.addWidget(self.save_button, 0, Qt.AlignmentFlag.AlignLeft)

    def _toggled(self, on: bool) -> None:
        self.detail.setVisible(bool(on))
        arrow = "▾" if on else "▸"
        self.toggle.setText(f"{summary_text(self.cards, self.language)}  {arrow}")
