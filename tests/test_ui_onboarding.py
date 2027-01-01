"""First-run welcome: 4 steps, skippable, nothing runs until asked (row 2351)."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
import yaml

pytest.importorskip("PySide6")

from jarvis.ui.onboarding import STEPS, OnboardingActions, OnboardingDialog  # noqa: E402
from test_desktop_qt import win, qapp, pump, _fake_keychain, _fresh_mic_session  # noqa: E402,F401


def test_four_steps_in_order_with_names_for_a_screen_reader(qapp):
    assert STEPS == ("name", "mic", "brain", "voice")
    dialog = OnboardingDialog(OnboardingActions(), name="Jarvis")
    seen = []
    for _ in STEPS:
        seen.append((dialog.step, dialog.title.text(), dialog.progress.text()))
        dialog.next() if dialog.step != "voice" else None
    assert [s[0] for s in seen] == list(STEPS)
    assert seen[0][2] == "Step 1 of 4" and seen[3][2] == "Step 4 of 4"
    assert dialog.next_button.text() == "Finish"
    for button in (dialog.skip_button, dialog.back_button, dialog.next_button,
                   dialog.mic_button, dialog.brain_button, dialog.voice_button):
        assert button.accessibleName()


def test_name_step_validates_and_saves_before_moving_on(qapp):
    saved = []
    dialog = OnboardingDialog(
        OnboardingActions(save_name=lambda t: saved.append(t) or ("Too odd" if t == "bad" else None)),
        name="Jarvis",
    )
    dialog.name_edit.setText("bad")
    dialog.next()
    assert dialog.step == "name" and dialog.name_error.text() == "Too odd"
    dialog.name_edit.setText("Mira")
    dialog.next()
    assert dialog.step == "mic" and saved == ["bad", "Mira"]


def test_mic_step_explains_first_then_reports_allowed_or_blocked(qapp):
    asked = []
    dialog = OnboardingDialog(OnboardingActions(request_mic=lambda cb: asked.append(cb)))
    dialog.next()
    assert "Nothing is recorded in the background" in dialog.stack.currentWidget().findChildren(
        type(dialog.mic_result))[0].text()
    assert asked == []  # explained, not asked yet
    dialog.mic_button.click()
    assert not dialog.mic_button.isEnabled() and len(asked) == 1
    asked[0](False, "")
    assert dialog.mic_ok is False and "not allowed" in dialog.mic_result.text()
    assert not dialog.privacy_button.isHidden()
    dialog.mic_button.click()
    asked[1](True, "")
    assert dialog.mic_ok is True and "allowed" in dialog.mic_result.text()
    assert dialog.privacy_button.isHidden()


def test_brain_step_gives_one_plain_line_and_retry(qapp):
    calls = []
    dialog = OnboardingDialog(OnboardingActions(check_brain=lambda cb: calls.append(cb)))
    dialog.next(); dialog.next()
    dialog.brain_button.click()
    calls[0](False, "")
    assert "could not reach" in dialog.brain_result.text() and dialog.brain_button.text() == "Retry"
    dialog.brain_button.click()
    calls[1](True, "")
    assert "ready" in dialog.brain_result.text()


def test_finish_and_skip_report_to_the_window_once(qapp):
    ends = []
    dialog = OnboardingDialog(OnboardingActions(finish=ends.append))
    dialog.skip_button.click()
    dialog.skip_button.click()
    assert ends == [True]
    dialog = OnboardingDialog(OnboardingActions(finish=ends.append))
    for _ in range(3):
        dialog.next()
    played = []
    dialog.actions.play_sample = lambda: played.append(1)
    dialog.voice_button.click()
    dialog.next()
    assert played == [1] and ends == [True, False]


def test_window_runs_the_tour_and_remembers_it(qapp, win, tmp_path, monkeypatch):
    from jarvis import doctor

    monkeypatch.setattr(doctor, "run_mic_check", lambda **kw: {"granted": True, "device_error": None})
    dialog = win.show_onboarding()
    pump(qapp)
    dialog.name_edit.setText("Mira")
    dialog.next()
    assert yaml.safe_load((tmp_path / "config.yaml").read_text())["app"]["name"] == "Mira"
    assert win.name == "Mira"
    dialog.mic_button.click()
    pump(qapp, lambda: dialog.mic_ok is not None)
    assert dialog.mic_ok is True and win._mic_permission == "granted"
    dialog.next()
    dialog.next()
    dialog.next()
    assert yaml.safe_load((tmp_path / "config.yaml").read_text())["app"]["onboarded"] is True


def test_the_tour_is_not_offered_when_headless_or_already_done(qapp, win, monkeypatch):
    shown = []
    monkeypatch.setattr(win, "show_onboarding", lambda: shown.append(1))
    win._onboard_checked = False
    win._maybe_onboard()  # JARVIS_QT_NO_MIC is set in the test env
    pump(qapp, timeout_s=1.0)
    assert shown == []
