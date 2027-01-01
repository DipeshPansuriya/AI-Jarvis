"""Thumbs under an assistant reply: "Helpful" / "Not helpful", saved on this Mac.

Row 2387 (Lane W4). Two small toggle buttons with plain words (state is the tick and the text, never
colour only), reachable by Tab, activated with Space or Enter, each with its own accessible name. After a
rating a quiet second line offers an optional reason and "Add to my checks" (the personal regression set).

`FeedbackBar` is only the widget. `FeedbackBinding` joins one bar to the `FeedbackStore` for one reply, so the
window and the tests share the same logic.
"""

from __future__ import annotations

import logging

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtWidgets import QGraphicsOpacityEffect, QHBoxLayout, QLabel, QLineEdit, QPushButton, QVBoxLayout, QWidget

from .. import i18n
from . import a11y

log = logging.getLogger(__name__)


class _GatedButton(QPushButton):
    """A checkable button that may leave the flip to its owner: while `gated`, a click only asks.

    The owner (the binding) shows the new state after the store saved it, so the screen never shows
    something that is not in the database.
    """

    def __init__(self, bar: "FeedbackBar"):
        super().__init__()
        self._bar = bar

    def nextCheckState(self) -> None:  # noqa: N802 - Qt API
        try:
            if not self._bar.gated:
                super().nextCheckState()
        except Exception:  # noqa: BLE001 - never let an exception leave a Qt virtual
            log.debug("feedback: nextCheckState failed", exc_info=True)


class FeedbackBar(QWidget):
    rated = Signal(str)            # "up" | "down" (a new or changed rating)
    cleared = Signal()             # the same button pressed again
    reason_committed = Signal(str)
    check_toggled = Signal(bool, str)   # added?, expected words
    expected_committed = Signal(str)

    def __init__(self, language: str | None = None, parent=None):
        super().__init__(parent)
        self.language = i18n.normalize(language)
        self._rating: str | None = None
        self.gated = False  # True once a binding owns the state: clicks only ask, the binding shows the result
        self.setObjectName("feedbackBar")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 2, 0, 0)
        outer.setSpacing(4)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(10)
        self.up = self._thumb("up")
        self.down = self._thumb("down")
        top.addWidget(self.up)
        top.addWidget(self.down)
        self.status = QLabel("")
        self.status.setObjectName("bubbleMeta")
        top.addWidget(self.status)
        top.addStretch(1)
        outer.addLayout(top)

        self.more = QWidget()
        more = QHBoxLayout(self.more)
        more.setContentsMargins(0, 0, 0, 0)
        more.setSpacing(8)
        self.reason = QLineEdit()
        self.reason.setMaxLength(500)
        self.reason.editingFinished.connect(lambda: self.reason_committed.emit(self.reason.text()))
        more.addWidget(self.reason, 1)
        self.check = _GatedButton(self)
        self.check.setObjectName("typeLink")
        self.check.setCheckable(True)
        self.check.setCursor(Qt.CursorShape.PointingHandCursor)
        self.check.clicked.connect(self._check_clicked)
        more.addWidget(self.check)
        outer.addWidget(self.more)

        self.expected = QLineEdit()
        self.expected.setMaxLength(500)
        self.expected.editingFinished.connect(lambda: self.expected_committed.emit(self.expected.text()))
        outer.addWidget(self.expected)

        self.retranslate()
        self._sync()

    # -- quiet until wanted (UX 13) -------------------------------------------

    def reveal_on(self, frame: QWidget) -> None:
        """Show the thumbs on hover or keyboard focus. They fade rather than hide, so Tab still reaches them."""
        self._host = frame
        for button in (self.up, self.down):
            button.setGraphicsEffect(QGraphicsOpacityEffect(button))
            button.installEventFilter(self)
        frame.installEventFilter(self)
        self._reveal(False)

    def _reveal(self, hovering: bool) -> None:
        wanted = hovering or self._rating is not None or self.up.hasFocus() or self.down.hasFocus()
        for button in (self.up, self.down):
            effect = button.graphicsEffect()
            if effect is not None:
                effect.setOpacity(1.0 if wanted else 0.0)

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API
        kind = event.type()
        if kind in (QEvent.Type.Enter, QEvent.Type.Leave) and watched is getattr(self, "_host", None):
            self._reveal(kind == QEvent.Type.Enter)
        elif kind in (QEvent.Type.FocusIn, QEvent.Type.FocusOut):
            self._reveal(False)
        return False

    # -- construction ---------------------------------------------------------

    def _thumb(self, which: str) -> QPushButton:
        button = _GatedButton(self)
        button.setObjectName("typeLink")
        button.setCheckable(True)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.clicked.connect(lambda _checked=False, w=which: self._clicked(w))
        return button

    def _t(self, key: str) -> str:
        return i18n.t(key, self.language)

    def retranslate(self, language: str | None = None) -> None:
        if language is not None:
            self.language = i18n.normalize(language)
        up, down = self._t("feedback.up"), self._t("feedback.down")
        self._labels = {"up": up, "down": down}
        a11y.describe(self.up, self._t("feedback.up.name"), self._t("feedback.group.name"))
        a11y.describe(self.down, self._t("feedback.down.name"), self._t("feedback.group.name"))
        self.reason.setPlaceholderText(self._t("feedback.reason_placeholder"))
        a11y.describe(self.reason, self._t("feedback.reason.name"))
        self.expected.setPlaceholderText(self._t("feedback.expected_placeholder"))
        a11y.describe(self.expected, self._t("feedback.expected.name"))
        a11y.describe(self.check, self._t("feedback.add_check"), self._t("feedback.add_check.desc"))
        self._sync()

    # -- state ------------------------------------------------------------------

    @property
    def rating(self) -> str | None:
        return self._rating

    def set_rating(self, rating: str | None) -> None:
        """Show a stored rating (no signal)."""
        self._rating = rating if rating in ("up", "down") else None
        self._sync()
        if getattr(self, "_host", None) is not None:
            self._reveal(self._host.underMouse())

    def set_in_eval(self, on: bool, expected: str = "") -> None:
        """Show a stored 'my checks' state (no signal)."""
        self.check.blockSignals(True)
        self.check.setChecked(bool(on))
        self.check.blockSignals(False)
        self.expected.setText(expected or "")
        self._sync()

    def set_reason_text(self, text: str) -> None:
        self.reason.setText(text or "")

    def set_status(self, text: str) -> None:
        self.status.setText(text)

    def _sync(self) -> None:
        for which, button in (("up", self.up), ("down", self.down)):
            on = self._rating == which
            button.blockSignals(True)
            button.setChecked(on)
            button.blockSignals(False)
            button.setText(("✓ " if on else "") + self._labels.get(which, which))
        rated = self._rating is not None
        self.more.setVisible(rated)
        self.reason.setVisible(self._rating == "down")
        checked = self.check.isChecked()
        self.check.setText(("✓ " if checked else "") + self._t(
            "feedback.remove_check" if checked else "feedback.add_check"))
        self.expected.setVisible(rated and checked)

    # -- user actions -------------------------------------------------------------

    # While `gated`, a click changes nothing here: the signal is a request and the binding calls
    # `set_rating` / `set_in_eval` once the store call succeeded. Ungated, the bar flips itself.
    # Qt sends the one accessibility state-change event itself whenever the checked state really changes.

    def _clicked(self, which: str) -> None:
        if self._rating == which:  # same button again: take the rating back
            if not self.gated:
                self._rating = None
                self._sync()
            self.cleared.emit()
            return
        if not self.gated:
            self._rating = which
            self._sync()
        self.rated.emit(which)

    def _check_clicked(self, _checked: bool = False) -> None:
        # gated: the button did not flip, so the wish is the opposite of what is shown
        on = (not self.check.isChecked()) if self.gated else self.check.isChecked()
        if not self.gated:
            self._sync()
        self.check_toggled.emit(bool(on), self.expected.text())


class FeedbackBinding:
    """One bar, one reply: keeps the store in step with what the person clicks."""

    def __init__(self, bar: FeedbackBar, store_provider, *, prompt: str, reply: str,
                 conversation_id: int | None = None, message_id: int | None = None):
        self.bar = bar
        self._store_provider = store_provider
        self.prompt = prompt
        self.reply = reply
        self.conversation_id = conversation_id
        self.message_id = message_id
        self.feedback_id: int | None = None
        bar.gated = True  # from now on the screen changes only after the store call worked
        bar.rated.connect(self._rated)
        bar.cleared.connect(self._cleared)
        bar.reason_committed.connect(self._reason)
        bar.check_toggled.connect(self._check)
        bar.expected_committed.connect(self._expected)

    def _store(self):
        return self._store_provider()

    def load(self) -> None:
        """Show the saved rating of this reply (a reopened chat)."""
        if self.conversation_id is None or self.message_id is None:
            return
        try:
            row = self._store().get(conversation_id=self.conversation_id, message_id=self.message_id)
        except Exception as exc:  # noqa: BLE001 - feedback never blocks a chat
            log.warning("feedback: could not read a rating: %s: %s", type(exc).__name__, exc)
            return
        if row is None:
            return
        self.feedback_id = row.id
        self.bar.set_rating(row.rating)
        self.bar.set_reason_text(row.reason)
        self.bar.set_in_eval(row.in_eval, row.expected)

    def _fail(self, exc: Exception) -> None:
        log.warning("feedback: %s: %s", type(exc).__name__, exc)
        self.bar.set_status(i18n.t("feedback.failed", self.bar.language))

    def _rated(self, rating: str) -> None:
        try:
            self.feedback_id = self._store().record(
                rating, self.prompt, self.reply, reason=self.bar.reason.text() if rating == "down" else "",
                conversation_id=self.conversation_id, message_id=self.message_id,
            )
        except Exception as exc:  # noqa: BLE001
            self._fail(exc)  # the bar keeps what it showed before, plus the calm message
            return
        self.bar.set_rating(rating)
        self.bar.set_status(i18n.t("feedback.saved", self.bar.language))

    def _cleared(self) -> None:
        if self.feedback_id is not None:
            try:
                self._store().delete(self.feedback_id)
            except Exception as exc:  # noqa: BLE001
                self._fail(exc)
                return
        self.feedback_id = None
        self.bar.set_rating(None)
        self.bar.set_in_eval(False, "")
        self.bar.set_reason_text("")
        self.bar.set_status("")

    def _reason(self, text: str) -> None:
        if self.feedback_id is None:
            return
        try:
            self._store().set_reason(self.feedback_id, text)
        except Exception as exc:  # noqa: BLE001
            self._fail(exc)

    def _check(self, on: bool, expected: str) -> None:
        if self.feedback_id is None:
            return
        try:
            if on:
                self._store().mark_for_eval(self.feedback_id, expected=expected)
            else:
                self._store().unmark_for_eval(self.feedback_id)
        except Exception as exc:  # noqa: BLE001
            self._fail(exc)
            return
        self.bar.set_in_eval(on, expected)
        self.bar.set_status(i18n.t("feedback.added" if on else "feedback.removed", self.bar.language))

    def _expected(self, text: str) -> None:
        if self.feedback_id is None or not self.bar.check.isChecked():
            return
        try:
            self._store().mark_for_eval(self.feedback_id, expected=text)
        except Exception as exc:  # noqa: BLE001
            self._fail(exc)
