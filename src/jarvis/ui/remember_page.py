"""The plain Memory page: "What I remember about you".

A list, a search box, Delete on each row and Forget everything. The graph and
timings console (``hud_memory``) stays behind one button for Advanced users.
"""

from __future__ import annotations

import logging

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from . import a11y
from .hud import hud_qss, page_theme, paint_backdrop, paint_theme_of, qss_colour
from .memory_store import Memory, forget_all, forget_one, list_memories, memory_config

log = logging.getLogger(__name__)

ROWS_SHOWN = 200
TITLE = "What I remember about you"
EMPTY = "I don't remember anything about you yet. Try saying: “Remember that I like tea.”"


def _qss(theme: str) -> str:
    c = lambda role: qss_colour(role, theme)  # noqa: E731
    return f"""
    QLabel#rememberTitle {{ color: {c('text_hi')}; font-size: 24px; font-weight: 700; }}
    QLabel#rememberText {{ color: {c('text_hi')}; font-size: 15px; }}
    QLabel#rememberNote {{ color: {c('dim')}; font-size: 13px; }}
    QFrame#rememberRow {{ border: none; border-bottom: 1px solid {c('dim')}; }}
    QScrollArea, QWidget#rememberList {{ background: transparent; }}
    """


class RememberPage(QWidget):
    def __init__(self, window=None):
        super().__init__()
        self.setObjectName("hudPage")
        self.window_ref = window
        self._theme = page_theme(window)
        self._console = None
        self._items: list[Memory] = []
        self._problem = ""
        self._build()
        self.apply_theme()
        self.refresh()

    # -- layout ------------------------------------------------------------

    def _build(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.stack = QStackedWidget(self)
        outer.addWidget(self.stack)

        plain = QWidget()
        layout = QVBoxLayout(plain)
        layout.setContentsMargins(24, 16, 24, 16)
        layout.setSpacing(10)
        self.title_label = QLabel(TITLE)
        self.title_label.setObjectName("rememberTitle")
        self.title_label.setWordWrap(True)
        layout.addWidget(self.title_label)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search what I remember")
        self.search.setAccessibleName("Search what I remember")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(lambda *_: self._show_rows())
        layout.addWidget(self.search)
        self.empty_label = QLabel()
        self.empty_label.setObjectName("rememberNote")
        self.empty_label.setWordWrap(True)
        layout.addWidget(self.empty_label)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.viewport().setAutoFillBackground(False)
        layout.addWidget(self.scroll, 1)

        footer = QHBoxLayout()
        self.graph_button = QPushButton("Graph and timings")
        self.graph_button.setObjectName("ghost")
        self.graph_button.clicked.connect(lambda *_: self.show_console())
        footer.addWidget(self.graph_button)
        footer.addStretch(1)
        self.forget_button = QPushButton("Forget everything")
        self.forget_button.setObjectName("danger")
        self.forget_button.clicked.connect(lambda *_: self.forget_everything())
        footer.addWidget(self.forget_button)
        layout.addLayout(footer)
        self.stack.addWidget(plain)

    # -- data --------------------------------------------------------------

    def refresh(self) -> None:
        cfg = memory_config(self.window_ref)
        self._items, self._problem = [], ""
        if cfg is None or not cfg.get("enabled"):
            self._problem = "Memory is turned off."
        else:
            try:
                self._items = list_memories(cfg)
            except Exception as exc:  # noqa: BLE001 - say it plainly, keep the reason in the log
                log.warning("remember page: read failed: %s: %s", type(exc).__name__, exc)
                self._problem = "I couldn't read my memory. Please try again."
        self.graph_button.setVisible(bool(getattr(self.window_ref, "_advanced", False)))
        self._show_rows()

    def _show_rows(self) -> None:
        query = " ".join(self.search.text().casefold().split())
        shown = [m for m in self._items if query in " ".join(m.text.casefold().split())]
        holder = QWidget()
        holder.setObjectName("rememberList")
        rows = QVBoxLayout(holder)
        rows.setContentsMargins(0, 0, 0, 0)
        rows.setSpacing(0)
        for item in shown[:ROWS_SHOWN]:
            rows.addWidget(self._row(item))
        rows.addStretch(1)
        self.scroll.setWidget(holder)  # drops the previous rows
        if self._problem:
            note = self._problem
        elif not self._items:
            note = EMPTY
        elif not shown:
            note = "Nothing matches that."
        elif len(shown) > ROWS_SHOWN:
            note = f"Showing {ROWS_SHOWN} of {len(shown)}. Search to find the rest."
        else:
            note = ""
        self.empty_label.setText(note)
        self.empty_label.setVisible(bool(note))
        self.forget_button.setEnabled(bool(self._items))

    def _row(self, item: Memory) -> QFrame:
        frame = QFrame()
        frame.setObjectName("rememberRow")
        layout = QHBoxLayout(frame)
        layout.setContentsMargins(4, 8, 4, 8)
        words = QVBoxLayout()
        words.setSpacing(2)
        label = QLabel(item.text)
        label.setObjectName("rememberText")
        label.setTextFormat(Qt.TextFormat.PlainText)
        label.setWordWrap(True)
        words.addWidget(label)
        if item.waiting:
            note = QLabel("Waiting for your OK, not used yet")
            note.setObjectName("rememberNote")
            words.addWidget(note)
        layout.addLayout(words, 1)
        delete = QPushButton("Delete")
        delete.setObjectName("ghost")
        a11y.describe(delete, f"Delete: {item.text}")
        delete.clicked.connect(lambda *_, m=item: self.delete(m))
        layout.addWidget(delete, 0, Qt.AlignmentFlag.AlignVCenter)
        return frame

    # -- actions -----------------------------------------------------------

    def _confirm(self, title: str, body: str) -> bool:
        no = QMessageBox.StandardButton.No
        yes = QMessageBox.StandardButton.Yes
        return QMessageBox.question(self, title, body, yes | no, no) == yes

    def _change(self, action) -> None:
        try:
            note = action(memory_config(self.window_ref))
        except Exception as exc:  # noqa: BLE001 - never pretend it was deleted
            log.warning("remember page: delete failed: %s: %s", type(exc).__name__, exc)
            self.refresh()
            self.empty_label.setText("I couldn't delete that. Please try again.")
            self.empty_label.setVisible(True)
            return
        self.refresh()
        if note:
            self.empty_label.setText(note)
            self.empty_label.setVisible(True)

    def delete(self, item: Memory) -> None:
        if self._confirm("Delete", f"Forget this?\n\n{item.text}"):
            self._change(lambda cfg: forget_one(cfg, item))

    def forget_everything(self) -> None:
        if self._confirm(
            "Forget everything",
            "Forget everything I remember about you? This cannot be undone. "
            "Your saved chats in History stay.",
        ):
            self._change(forget_all)

    # -- console (Advanced) ------------------------------------------------

    def console(self):
        """The graph and timings console, built the first time someone needs it."""
        if self._console is None:
            from .hud_memory import build_console

            self._console = build_console(self.window_ref)
            self._console.facts_card.setVisible(False)  # deleting lives on the plain page
            holder = QWidget()
            layout = QVBoxLayout(holder)
            layout.setContentsMargins(0, 0, 0, 0)
            self.back_button = QPushButton("Back")
            self.back_button.setObjectName("ghost")
            self.back_button.clicked.connect(lambda *_: self.stack.setCurrentIndex(0))
            layout.addWidget(self.back_button, 0, Qt.AlignmentFlag.AlignLeft)
            layout.addWidget(self._console, 1)
            self.stack.addWidget(holder)
        return self._console

    def show_console(self) -> None:
        self.console()
        self.stack.setCurrentIndex(1)

    @property
    def ask_input(self):
        """The command palette's "ask memory" box: it lives in the Advanced console."""
        if not getattr(self.window_ref, "_advanced", False):
            return None
        self.show_console()
        return self._console.ask_input

    # -- window hooks ------------------------------------------------------

    def set_language(self, language: str | None) -> None:
        if self._console is not None:
            self._console.set_language(language)

    def set_reduced_motion(self, on: bool) -> None:
        setter = getattr(self._console, "set_reduced_motion", None)
        if callable(setter):
            setter(on)

    def apply_theme(self, theme: str | None = None) -> None:
        self._theme = page_theme(self.window_ref, theme)
        self.setStyleSheet(hud_qss(self._theme) + _qss(self._theme))
        if self._console is not None:
            self._console.apply_theme(self._theme)
        self.update()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        if page_theme(self.window_ref) != self._theme:
            self.apply_theme()
        self.refresh()

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        paint_backdrop(painter, QRectF(self.rect()), paint_theme_of(self))
        painter.end()
