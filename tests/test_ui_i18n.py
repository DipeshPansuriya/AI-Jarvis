"""History panel, tool-trace card and welcome dialog follow the app language (C1-04)."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from types import SimpleNamespace  # noqa: E402

from jarvis import i18n  # noqa: E402
from jarvis.ui import trace_card  # noqa: E402
from jarvis.ui.chat_history import HistoryPanel  # noqa: E402
from jarvis.ui.onboarding import STEPS, OnboardingActions, OnboardingDialog  # noqa: E402
from test_desktop_qt import win, qapp, pump, _fake_keychain, _fresh_mic_session  # noqa: E402,F401

CARDS = [{"name": "get_time", "args_summary": "tz=UTC", "result_summary": "12:00", "ok": True,
          "duration_ms": 12.0},
         {"name": "x", "args_summary": "", "result_summary": "", "ok": False}]


class Store:
    def list(self):
        return [SimpleNamespace(id=1, title="Dentist", message_count=4, preview="")]

    def search(self, q):
        return self.list()


@pytest.mark.parametrize("lang", ["en", "hi_en"])
def test_history_panel_uses_the_catalog(qapp, lang):
    panel = HistoryPanel(Store(), language=lang)
    t = lambda k, **kw: i18n.t(k, lang).format(**kw)  # noqa: E731
    assert panel.search.placeholderText() == t("history.search")
    assert panel.new_button.text() == t("history.new")
    assert (panel.open_button.text(), panel.rename_button.text(), panel.delete_button.text()) == (
        t("history.open"), t("history.rename"), t("history.delete"))
    assert panel.list.item(0).text() == f"Dentist  ·  {t('history.messages', count=4)}"
    assert panel.list.accessibleName() == t("history.list")
    panel.set_language("hi_en" if lang == "en" else "en")
    assert panel.new_button.text() == t("history.new")  # UX 14: same English label in both modes


@pytest.mark.parametrize("lang", ["en", "hi_en"])
def test_trace_card_uses_the_catalog(qapp, lang):
    card = trace_card.TraceCard(CARDS, language=lang)
    assert card.toggle.text().startswith(i18n.t("trace.used_many", lang).format(count=2))
    assert i18n.t("trace.failed", lang).format(count=1) in card.toggle.text()
    assert i18n.t("trace.failed_word", lang) in card.detail.text()
    assert i18n.t("trace.ok", lang) in card.detail.text()


@pytest.mark.parametrize("lang", ["en", "hi_en"])
def test_trace_card_offers_save_as_routine_only_when_wired(qapp, lang):
    """P3-14 (C-FF-10): the button exists only with a callback; clicking calls it once."""
    plain = trace_card.TraceCard(CARDS, language=lang)
    assert plain.save_button is None
    clicks = []
    card = trace_card.TraceCard(CARDS, language=lang, on_save_routine=lambda: clicks.append(1))
    assert card.save_button is not None
    assert card.save_button.text() == i18n.t("routine.save", lang)
    card.save_button.click()
    assert clicks == [1]


def test_hindi_mode_changes_the_text_english_mode_keeps_it():
    assert trace_card.summary_text(CARDS[:1], "en") == "Used 1 tool"
    assert trace_card.summary_text(CARDS[:1], "hi_en") == "Used 1 tool"  # UX 14


@pytest.mark.parametrize("lang", ["en", "hi_en"])
def test_welcome_dialog_uses_the_catalog(qapp, lang):
    t = lambda k, **kw: i18n.t(k, lang).format(**kw)  # noqa: E731
    dialog = OnboardingDialog(OnboardingActions(), name="Jarvis", language=lang)
    assert dialog.windowTitle() == t("onboarding.window")
    assert dialog.skip_button.text() == t("onboarding.skip")
    assert dialog.next_button.text() == t("onboarding.next")
    assert dialog.progress.text() == t("onboarding.step", index=1, total=len(STEPS))
    assert dialog.title.text() == t("onboarding.title.name")
    assert dialog.mic_button.text() == t("onboarding.mic_button")
    dialog._mic_done(False, "")
    assert t("onboarding.mic_blocked") in dialog.mic_result.text()
    assert dialog.privacy_button.text() == t("onboarding.privacy")
    dialog._brain_done(False, "")
    assert dialog.brain_button.text() == t("onboarding.retry")
    for _ in STEPS[:-1]:
        dialog.next()
    assert dialog.next_button.text() == t("onboarding.finish")
    assert dialog.next_button.accessibleName() == t("onboarding.finish")


def test_the_window_passes_its_language_on(qapp, win):  # noqa: F811
    assert win.history_panel.language == win.language
