"""Onboarding step 2 with the microphone refused: nothing clipped or overlapping (UX review item 11)."""

from __future__ import annotations

import pytest
from PySide6.QtWidgets import QWidget

from jarvis import doctor, i18n, mic
from jarvis.ui import design
from jarvis.ui.onboarding import OnboardingActions, OnboardingDialog
from test_desktop_qt import MIC_OK, qapp, pump, win  # noqa: F401

LONG = "PortAudio could not open the input device. " * 3


@pytest.mark.parametrize("detail", ["", LONG])
@pytest.mark.parametrize("language", ["en", "hi_en"])
def test_the_refused_microphone_step_shows_every_line(qapp, detail, language):
    previous = qapp.styleSheet()
    qapp.setStyleSheet(design.build_qss("light"))
    dialog = OnboardingDialog(
        OnboardingActions(request_mic=lambda done: done(False, detail)), language=language
    )
    try:
        dialog.next()
        dialog.show()
        pump(qapp)
        dialog.mic_button.click()
        pump(qapp)

        page = dialog.stack.currentWidget()
        shown = [w for w in page.findChildren(QWidget) if w.parentWidget() is page and w.isVisible()]
        assert dialog.privacy_button in shown
        for widget in shown:
            need = widget.heightForWidth(widget.width()) if widget.hasHeightForWidth() else 0
            need = max(need, widget.minimumSizeHint().height())
            assert widget.height() >= need, (type(widget).__name__, widget.height(), need)
            assert page.rect().contains(widget.geometry()), (widget.geometry(), page.rect())
        for first, second in zip(shown, shown[1:]):
            assert first.geometry().bottom() < second.geometry().top()
    finally:
        dialog.close()
        dialog.deleteLater()
        qapp.setStyleSheet(previous)


@pytest.mark.parametrize("language", ["en", "hi_en"])
@pytest.mark.parametrize("reason,key,privacy", [
    ("silent", "problem.mic_silent", False),
    ("no_device", "problem.no_mic", False),
    ("denied", "problem.mic_denied", True),
])
def test_the_step_says_only_the_real_reason(qapp, language, reason, key, privacy):
    sentence = i18n.t(key, language).format(name="Wireless Microphone")
    dialog = OnboardingDialog(
        OnboardingActions(request_mic=lambda done: done(False, sentence, reason)), language=language
    )
    try:
        dialog.next()
        dialog.mic_button.click()
        assert dialog.mic_result.text() == sentence
        assert dialog.privacy_button.isVisibleTo(dialog) is privacy
        assert dialog.mic_button.text() == i18n.t("onboarding.check_again", language)
        assert dialog.next_button.isEnabled() and dialog.skip_button.isEnabled()
        dialog.next()
        assert dialog.step == "brain"
    finally:
        dialog.deleteLater()


@pytest.mark.parametrize("status,peak,reason", [("authorized", 0.0, "silent"), ("denied", 0.0, "denied")])
def test_the_window_tells_the_step_why(qapp, win, monkeypatch, status, peak, reason):
    monkeypatch.setattr(mic, "resolved_label", lambda device: "Wireless Microphone")
    monkeypatch.setattr(doctor, "run_mic_check", lambda **kw: dict(
        MIC_OK, granted=False, peak=peak, status=status))
    got = []
    win._onboarding_actions().request_mic(lambda *args: got.append(args))
    pump(qapp, lambda: bool(got))
    assert got == [(False, win._problem[1], reason)]
