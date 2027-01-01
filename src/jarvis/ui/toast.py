"""A calm, short message that fades away by itself: used for "Stopped".

Row 2387 (Lane W4). No alarm colour, no sound, no animation (so it is the same with Reduce motion): the
surface colour of the theme, a visible border (3:1), text at 4.5:1 or better. A screen reader gets the
words through an accessibility alert event, so the message is not only something to look at.
"""

from __future__ import annotations

import logging

from PySide6.QtCore import QEvent, Qt, QTimer
from PySide6.QtWidgets import QLabel, QWidget

from . import design

log = logging.getLogger(__name__)

DEFAULT_MS = 4000
BOTTOM_GAP = 36
MAX_WIDTH = 520
SIDE_GAP = 16


def announce(widget: QWidget, text: str) -> None:
    """Ask assistive technology to read the widget out now (best effort, never raises)."""
    try:
        from PySide6.QtGui import QAccessible, QAccessibleEvent

        widget.setProperty("announcement", text)
        QAccessible.updateAccessibility(QAccessibleEvent(widget, QAccessible.Event.Alert))
    except Exception:  # noqa: BLE001 - accessibility is never a reason to crash
        log.debug("toast: could not announce", exc_info=True)


class Toast(QLabel):
    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setObjectName("toast")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setWordWrap(True)
        self.setMaximumWidth(MAX_WIDTH)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.hide_message)
        parent.installEventFilter(self)  # follow the window when it is resized
        self.hide()

    def eventFilter(self, obj, event) -> bool:  # noqa: N802 - Qt API
        try:
            if obj is self.parentWidget() and event.type() == QEvent.Type.Resize and self.isVisible():
                self._fit()
        except Exception:  # noqa: BLE001 - never let an exception leave a Qt virtual
            log.debug("toast: could not follow a resize", exc_info=True)
        return False

    def style_from(self, tokens: dict[str, str]) -> None:
        # One rule, from the design builder: no font-size here, so the toast
        # takes the app text size (which already follows the UI scale).
        self.setStyleSheet(design.toast_qss(tokens))

    def show_message(self, text: str, detail: str = "", ms: int = DEFAULT_MS,
                     announce_text: str | None = None) -> None:
        self.setText(text if not detail else f"{text}\n{detail}")
        self.setAccessibleName(text)
        self.setAccessibleDescription(detail)
        self._fit()
        self.raise_()
        self.show()
        self._timer.start(max(500, int(ms)))
        announce(self, announce_text or (f"{text}. {detail}" if detail else text))

    def _fit(self) -> None:
        """Size to the text (never wider than the window), then sit centred above the bottom edge."""
        parent = self.parentWidget()
        if parent is not None:
            self.setMaximumWidth(max(120, min(MAX_WIDTH, parent.width() - 2 * SIDE_GAP)))
        self.adjustSize()
        self._place()

    def _place(self) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        self.move(max(0, (parent.width() - self.width()) // 2),
                  max(0, parent.height() - self.height() - BOTTOM_GAP))

    def hide_message(self) -> None:
        self._timer.stop()
        self.hide()
