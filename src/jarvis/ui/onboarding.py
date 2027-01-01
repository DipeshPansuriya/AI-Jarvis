"""First-run welcome: four short steps, skippable at any point.

1. name   - what to call the assistant
2. mic    - why the microphone, then let macOS ask (explained first, never a surprise)
3. brain  - is the language model reachable; a plain line and Retry if not
4. voice  - hear the voice once

The dialog holds no business logic: the window passes in callbacks, so the
steps can be tested without a microphone, a model or a speaker.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from .. import i18n
from . import a11y

STEPS = ("name", "mic", "brain", "voice")


@dataclass
class OnboardingActions:
    """What the window does for each step. Every callback is optional."""

    save_name: Callable[[str], str | None] | None = None   # returns an error text or None
    request_mic: Callable[[Callable[..., None]], None] | None = None
    check_brain: Callable[[Callable[[bool, str], None]], None] | None = None
    play_sample: Callable[[], None] | None = None
    finish: Callable[[bool], None] | None = None           # True = skipped
    open_privacy_settings: Callable[[], None] | None = None


class OnboardingDialog(QDialog):
    def __init__(self, actions: OnboardingActions, name: str = "Jarvis", parent=None,
                 language: str | None = None):
        super().__init__(parent)
        self.actions = actions
        self.language = i18n.normalize(language)
        self.setObjectName("onboarding")
        self.setWindowTitle(self._t("onboarding.window"))
        self.setModal(True)
        self.setMinimumWidth(460)
        self.setMinimumHeight(380)
        self._done = False
        self.mic_ok: bool | None = None
        self.brain_ok: bool | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 18)
        root.setSpacing(12)
        self.progress = QLabel("")
        self.progress.setObjectName("muted")
        root.addWidget(self.progress)
        self.title = QLabel("")
        self.title.setObjectName("panelTitle")
        self.title.setWordWrap(True)
        root.addWidget(self.title)
        self.stack = QStackedWidget()
        root.addWidget(self.stack, 1)
        self.stack.addWidget(self._page_name(name))
        self.stack.addWidget(self._page_mic())
        self.stack.addWidget(self._page_brain())
        self.stack.addWidget(self._page_voice())

        nav = QHBoxLayout()
        self.skip_button = QPushButton(self._t("onboarding.skip"))
        self.skip_button.setObjectName("typeLink")
        self.skip_button.clicked.connect(lambda: self._end(skipped=True))
        nav.addWidget(self.skip_button)
        nav.addStretch(1)
        self.back_button = QPushButton(self._t("onboarding.back"))
        self.back_button.clicked.connect(self.back)
        nav.addWidget(self.back_button)
        self.next_button = QPushButton(self._t("onboarding.next"))
        self.next_button.setObjectName("accent")
        self.next_button.clicked.connect(self.next)
        nav.addWidget(self.next_button)
        root.addLayout(nav)
        for widget, text in (
            (self.skip_button, self._t("onboarding.skip_desc")),
            (self.back_button, self._t("onboarding.back")),
            (self.next_button, self._t("onboarding.next")),
        ):
            a11y.describe(widget, text)
        self._show(0)

    def _t(self, key: str, **kw) -> str:
        text = i18n.t(key, self.language)
        return text.format(**kw) if kw else text

    # -- pages ----------------------------------------------------------------

    def _page(self) -> tuple[QWidget, QVBoxLayout]:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        return page, layout

    def _note(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setWordWrap(True)
        label.setObjectName("muted")
        return label

    def _page_name(self, name: str) -> QWidget:
        page, layout = self._page()
        layout.addWidget(self._note(self._t("onboarding.name_note")))
        self.name_edit = QLineEdit(name)
        self.name_edit.setMaxLength(40)
        a11y.describe(self.name_edit, self._t("onboarding.name_label"), self._t("onboarding.name_desc"))
        layout.addWidget(self.name_edit)
        self.name_error = QLabel("")
        self.name_error.setObjectName("error")
        self.name_error.setWordWrap(True)
        layout.addWidget(self.name_error)
        layout.addStretch(1)
        return page

    def _page_mic(self) -> QWidget:
        page, layout = self._page()
        layout.addWidget(self._note(self._t("onboarding.mic_explain")))
        self.mic_button = QPushButton(self._t("onboarding.mic_button"))
        a11y.describe(self.mic_button, self._t("onboarding.mic_button"), self._t("onboarding.mic_desc"))
        self.mic_button.clicked.connect(self._ask_mic)
        layout.addWidget(self.mic_button, 0, Qt.AlignmentFlag.AlignLeft)
        self.mic_result = QLabel("")
        self.mic_result.setWordWrap(True)
        layout.addWidget(self.mic_result)
        self.privacy_button = QPushButton(self._t("onboarding.privacy"))
        a11y.describe(self.privacy_button, self._t("onboarding.privacy"))
        self.privacy_button.clicked.connect(
            lambda: self.actions.open_privacy_settings and self.actions.open_privacy_settings()
        )
        self.privacy_button.setVisible(False)
        layout.addWidget(self.privacy_button, 0, Qt.AlignmentFlag.AlignLeft)
        layout.addStretch(1)
        return page

    def _page_brain(self) -> QWidget:
        page, layout = self._page()
        layout.addWidget(self._note(self._t("onboarding.brain_note")))
        self.brain_button = QPushButton(self._t("onboarding.brain_button"))
        a11y.describe(self.brain_button, self._t("onboarding.brain_button"), self._t("onboarding.brain_desc"))
        self.brain_button.clicked.connect(self._check_brain)
        layout.addWidget(self.brain_button, 0, Qt.AlignmentFlag.AlignLeft)
        self.brain_result = QLabel("")
        self.brain_result.setWordWrap(True)
        layout.addWidget(self.brain_result)
        layout.addStretch(1)
        return page

    def _page_voice(self) -> QWidget:
        page, layout = self._page()
        layout.addWidget(self._note(self._t("onboarding.voice_note")))
        self.voice_button = QPushButton(self._t("onboarding.voice_button"))
        a11y.describe(self.voice_button, self._t("onboarding.voice_button"), self._t("onboarding.voice_desc"))
        self.voice_button.clicked.connect(self._play)
        layout.addWidget(self.voice_button, 0, Qt.AlignmentFlag.AlignLeft)
        self.voice_result = QLabel("")
        self.voice_result.setWordWrap(True)
        layout.addWidget(self.voice_result)
        layout.addStretch(1)
        return page

    # -- flow -----------------------------------------------------------------

    @property
    def index(self) -> int:
        return self.stack.currentIndex()

    @property
    def step(self) -> str:
        return STEPS[self.index]

    def _show(self, index: int) -> None:
        index = max(0, min(len(STEPS) - 1, index))
        self.stack.setCurrentIndex(index)
        self.progress.setText(self._t("onboarding.step", index=index + 1, total=len(STEPS)))
        self.title.setText(self._t(f"onboarding.title.{STEPS[index]}"))
        self.back_button.setEnabled(index > 0)
        last = index == len(STEPS) - 1
        label = self._t("onboarding.finish" if last else "onboarding.next")
        self.next_button.setText(label)
        self.next_button.setAccessibleName(label)
        self._fit()

    def _fit(self) -> None:
        """Grow the dialog until the current step shows every wrapped line."""
        layout = self.stack.currentWidget().layout()
        width = max(self.stack.width() if self.isVisible() else 0, self.minimumWidth() - 48)
        self.stack.setMinimumHeight(max(layout.totalHeightForWidth(width), layout.totalMinimumSize().height()))

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        self._fit()  # the real width and style are only known now

    def next(self) -> None:
        if self.step == "name":
            error = None
            if self.actions.save_name is not None:
                error = self.actions.save_name(self.name_edit.text().strip())
            if error:
                self.name_error.setText(error)
                return
            self.name_error.setText("")
        if self.index == len(STEPS) - 1:
            self._end(skipped=False)
            return
        self._show(self.index + 1)

    def back(self) -> None:
        self._show(self.index - 1)

    def _end(self, skipped: bool) -> None:
        if self._done:
            return
        self._done = True
        if self.actions.finish is not None:
            self.actions.finish(skipped)
        self.accept()

    # -- step actions ---------------------------------------------------------

    def _ask_mic(self) -> None:
        self.mic_button.setEnabled(False)
        self.mic_result.setText(self._t("onboarding.mic_asking"))
        if self.actions.request_mic is None:
            self._mic_done(True, "")
            return
        self.actions.request_mic(self._mic_done)

    def _mic_done(self, ok: bool, detail: str, reason: str = "") -> None:
        """``reason`` (silent / no_device / denied): ``detail`` is then the whole plain sentence."""
        self.mic_ok = bool(ok)
        self.mic_button.setEnabled(True)
        if ok:
            self.mic_result.setText(self._t("onboarding.mic_ok"))
            self.mic_button.setText(self._t("onboarding.check_again"))
            self.privacy_button.setVisible(False)
        else:
            self.mic_result.setText(detail if reason else (
                self._t("onboarding.mic_blocked") + " "
                + (detail or self._t("onboarding.mic_blocked_hint"))
            ))
            self.mic_button.setText(self._t("onboarding.check_again"))
            self.privacy_button.setVisible(reason in ("", "denied"))
        self._fit()

    def _check_brain(self) -> None:
        self.brain_button.setEnabled(False)
        self.brain_result.setText(self._t("onboarding.brain_checking"))
        if self.actions.check_brain is None:
            self._brain_done(True, "")
            return
        self.actions.check_brain(self._brain_done)

    def _brain_done(self, ok: bool, detail: str) -> None:
        self.brain_ok = bool(ok)
        self.brain_button.setEnabled(True)
        if ok:
            self.brain_result.setText(self._t("onboarding.brain_ok"))
            self.brain_button.setText(self._t("onboarding.check_again"))
        else:
            self.brain_result.setText(
                self._t("onboarding.brain_fail") + " "
                + (detail or self._t("onboarding.brain_fail_hint"))
            )
            self.brain_button.setText(self._t("onboarding.retry"))
        self._fit()

    def _play(self) -> None:
        if self.actions.play_sample is not None:
            self.actions.play_sample()
        self.voice_result.setText(self._t("onboarding.voice_playing"))
