"""The one details popup every drill-down uses (row 2647).

``clickable`` makes a card or row reachable by mouse and keyboard;
``open_details`` shows label/value pairs (a missing value is left out) and the
few real actions. Esc closes and focus goes back to where it was. An action
with a ``confirm`` text asks first.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from shiboken6 import isValid

from .. import i18n
from . import a11y

_KEYS = (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space)


@dataclass(frozen=True)
class Action:
    label: str
    run: Callable[[], object]
    confirm: str = ""  # asked before running; "" = harmless


def ask(parent: QWidget, title: str, text: str) -> bool:
    answer = QMessageBox.question(
        parent,
        title,
        text,
        QMessageBox.StandardButton.Cancel | QMessageBox.StandardButton.Ok,
        QMessageBox.StandardButton.Cancel,
    )
    return answer == QMessageBox.StandardButton.Ok


class _Activate(QObject):
    def __init__(self, parent: QObject, open_it: Callable[[], object], *, mouse: bool):
        super().__init__(parent)
        self.open_it = open_it
        self.mouse = mouse

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API
        kind = event.type()
        if kind == QEvent.Type.KeyPress and event.key() in _KEYS:
            self.open_it()
            return True
        if (
            self.mouse
            and kind == QEvent.Type.MouseButtonRelease
            and event.button() == Qt.MouseButton.LeftButton
            and watched.rect().contains(event.position().toPoint())
        ):
            self.open_it()
            return True
        return False


def clickable(widget: QWidget, open_it: Callable[[], object], name: str) -> None:
    """Click, Return or Space on ``widget`` calls ``open_it``."""
    widget.setProperty("clickable", True)
    widget.setCursor(Qt.CursorShape.PointingHandCursor)
    widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    a11y.describe(widget, name, "Press Return to see details.")
    widget.installEventFilter(_Activate(widget, open_it, mouse=True))


def activatable(view: QAbstractItemView, open_row: Callable[[int], object]) -> None:
    """The same for a table or list: click a row, or select it and press Return."""

    def current() -> None:
        index = view.currentIndex()
        row = index.row() if index.isValid() else 0
        if row < view.model().rowCount():
            open_row(row)

    view.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    view.setCursor(Qt.CursorShape.PointingHandCursor)
    view.clicked.connect(lambda index: open_row(index.row()))
    view.installEventFilter(_Activate(view, current, mouse=False))


class DetailsDialog(QDialog):
    def __init__(
        self,
        parent: QWidget,
        title: str,
        rows: Iterable[tuple[str, object]],
        actions: Iterable[Action] = (),
        *,
        language: str | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setWindowModality(Qt.WindowModality.WindowModal)
        self.setMinimumWidth(420)
        self.setMaximumWidth(560)
        body = QVBoxLayout(self)
        body.setContentsMargins(20, 18, 20, 16)
        body.setSpacing(12)
        heading = QLabel(title)
        heading.setObjectName("hudBrandLine")
        heading.setTextFormat(Qt.TextFormat.PlainText)
        heading.setWordWrap(True)
        body.addWidget(heading)
        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        form.setHorizontalSpacing(16)
        form.setVerticalSpacing(8)
        for label, value in rows:
            text = str(value or "").strip()
            if not text:
                continue
            caption = QLabel(label)
            caption.setObjectName("hudDetail")
            shown = QLabel(text)
            shown.setObjectName("hudRowValue")
            shown.setTextFormat(Qt.TextFormat.PlainText)
            shown.setWordWrap(True)
            form.addRow(caption, shown)
        body.addLayout(form)
        strip = QHBoxLayout()
        strip.addStretch(1)
        for action in actions:
            button = QPushButton(action.label)
            button.setObjectName("ghost")
            button.setAutoDefault(False)
            button.clicked.connect(lambda *_, chosen=action: self._act(chosen))
            strip.addWidget(button)
        self.close_button = QPushButton(i18n.t("details.close", language))
        self.close_button.clicked.connect(self.reject)
        self.close_button.setDefault(True)
        strip.addWidget(self.close_button)
        body.addLayout(strip)
        self.close_button.setFocus()

    def _act(self, action: Action) -> None:
        if action.confirm and not ask(self, action.label, action.confirm):
            return
        self.accept()
        action.run()


def open_details(
    owner: QWidget,
    title: str,
    rows: Iterable[tuple[str, object]],
    actions: Iterable[Action] = (),
    *,
    language: str | None = None,
    fallback: Callable[[], QWidget | None] | None = None,
) -> DetailsDialog:
    """Show the popup for ``owner``; on close, focus goes back where it was.

    ``fallback`` finds that place again when a refresh rebuilt the row meanwhile.
    """
    origin = QApplication.focusWidget()
    dialog = DetailsDialog(owner, title, rows, actions, language=language)

    def give_back(_result: int) -> None:
        target = origin if origin is not None and isValid(origin) else None
        if target is None and fallback is not None:
            target = fallback()
        if target is not None:
            target.window().activateWindow()
            target.setFocus(Qt.FocusReason.OtherFocusReason)
        dialog.deleteLater()

    dialog.finished.connect(give_back)
    dialog.open()
    return dialog
