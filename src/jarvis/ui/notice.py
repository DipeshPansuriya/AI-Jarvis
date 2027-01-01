"""One plain notice for a failure: what happened, and one button that helps.

The raw error never reaches the screen; the caller writes it to app.log.
"""

from __future__ import annotations

import re

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QWidget

from .. import i18n

# Order matters: a missing key often also says "request failed".
_KINDS = (
    ("key", r"api[ _-]?key|_api_key|\b401\b|unauthori[sz]ed|no key\b|missing key|key (is )?(not set|missing)"),
    ("mic", r"portaudio|inputstream|input device|input stream|microphone|\bmic\b|device (stalled|unavailable)"),
    ("model", r"connection refused|errno 61|urlopen|llmerror|model (is )?unreachable|failed to establish|"
              r"connecterror|connection ?error|/v1/|\b(llm|model)\b.*(offline|not running|timed out)"),
)
_BUTTONS = {"model": "problem.try_again", "mic": "problem.choose_mic", "key": "problem.open_settings",
            "mic_silent": "problem.choose_mic", "no_mic": "problem.choose_mic",
            "mic_denied": "problem.open_mic_privacy"}


def classify(raw: str, where: str = "") -> str:
    """``model`` | ``mic`` | ``key`` | ``other`` for a raw error line."""
    text = str(raw or "").lower()
    for kind, pattern in _KINDS:
        if re.search(pattern, text):
            return kind
    return "mic" if where == "mic" else "other"


class Notice(QWidget):
    """A single line with at most one action; a new failure replaces the old one."""

    action = Signal(str)  # the kind whose button was pressed
    dismissed = Signal()  # the user closed it

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.kind = ""
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        self.label = QLabel("")
        self.label.setObjectName("banner")
        self.label.setProperty("bad", "true")
        self.label.setWordWrap(True)
        self.label.setTextFormat(Qt.TextFormat.PlainText)
        row.addWidget(self.label, 1)
        self.button = QPushButton("")
        self.button.clicked.connect(lambda _=False: self._press())
        row.addWidget(self.button)
        self.close_button = QPushButton("\u2715")
        self.close_button.clicked.connect(lambda _=False: self._dismiss())
        row.addWidget(self.close_button)
        self.button.setAccessibleName("Fix this")
        self.close_button.setAccessibleName("Dismiss")
        self.hide()

    def show_problem(self, kind: str, text: str, lang: str | None = None, button: str = "") -> None:
        self.kind = kind
        self.label.setText(text)
        key = button or _BUTTONS.get(kind, "")
        self.button.setText(i18n.t(key, lang) if key else "")
        self.button.setVisible(bool(key))
        self.button.setAccessibleName(self.button.text() or "Fix this")
        close = i18n.t("problem.dismiss", lang)
        self.close_button.setToolTip(close)
        self.close_button.setAccessibleName(close)
        self.setAccessibleName(text)
        self.show()

    def _dismiss(self) -> None:
        self.hide()
        self.dismissed.emit()

    def _press(self) -> None:
        self.hide()
        self.action.emit(self.kind)
