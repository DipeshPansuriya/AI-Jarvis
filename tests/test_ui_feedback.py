"""Thumbs under an assistant reply (row 2387, W4): named, keyboard reachable, saved, localised."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from jarvis import i18n  # noqa: E402
from jarvis.ui.feedback_bar import FeedbackBar  # noqa: E402
from test_desktop_qt import win, qapp, pump, _fake_keychain, _fresh_mic_session  # noqa: E402,F401


def _bars(win):
    return win.transcript_host.findChildren(FeedbackBar)


def test_assistant_reply_has_named_thumbs_and_user_message_has_none(qapp, win):
    win._append_chat("user", "what is the capital of France")
    assert _bars(win) == []
    win._append_chat("assistant", "Paris.")
    bar = _bars(win)[0]
    assert bar.up.accessibleName() == "Mark this reply as helpful"
    assert bar.down.accessibleName() == "Mark this reply as not helpful"
    assert bar.up.focusPolicy() != Qt.FocusPolicy.NoFocus
    assert bar.down.focusPolicy() != Qt.FocusPolicy.NoFocus
    assert bar.more.isHidden()  # quiet until a rating is given


def test_thumbs_down_is_saved_with_the_question_and_the_reply(qapp, win):
    win._append_chat("user", "capital of France?")
    win._append_chat("assistant", "Lyon.")
    bar = _bars(win)[0]
    bar.down.click()
    row = win.feedback_store().list()[0]
    assert (row.rating, row.prompt, row.reply) == ("down", "capital of France?", "Lyon.")
    assert row.conversation_id == win._conversation_id and row.message_id is not None
    assert not bar.more.isHidden() and not bar.reason.isHidden()
    bar.reason.setText("wrong city")
    bar.reason.editingFinished.emit()
    assert win.feedback_store().list()[0].reason == "wrong city"


def test_change_and_take_back_a_rating(qapp, win):
    win._append_chat("user", "q")
    win._append_chat("assistant", "a")
    bar = _bars(win)[0]
    bar.up.click()
    bar.down.click()
    store = win.feedback_store()
    assert store.count() == 1 and store.list()[0].rating == "down"
    assert bar.up.text() == "Helpful" and bar.down.text().startswith("✓ ")  # not colour only
    bar.down.click()
    assert store.count() == 0 and bar.rating is None and bar.more.isHidden()


def test_keyboard_space_rates_the_reply(qapp, win):
    win.show()
    win.show_panel("chat")
    win._append_chat("user", "q")
    win._append_chat("assistant", "a")
    pump(qapp)
    bar = _bars(win)[0]
    bar.up.setFocus()
    QTest.keyClick(bar.up, Qt.Key.Key_Space)
    assert win.feedback_store().list()[0].rating == "up"


def test_add_to_my_checks_with_an_expected_note(qapp, win):
    win._append_chat("user", "weather in Pune")
    win._append_chat("assistant", "Snowing.")
    bar = _bars(win)[0]
    bar.down.click()
    assert bar.expected.isHidden()
    bar.check.click()
    assert not bar.expected.isHidden()
    bar.expected.setText("sunny | Pune")
    bar.expected.editingFinished.emit()
    row = win.feedback_store().list()[0]
    assert row.in_eval and row.expected == "sunny | Pune"
    bar.check.click()
    assert win.feedback_store().list()[0].in_eval is False


def test_rating_survives_reopening_the_conversation(qapp, win):
    win._append_chat("user", "q1")
    win._append_chat("assistant", "a1")
    _bars(win)[0].down.click()
    cid = win._conversation_id
    win._new_conversation()
    assert _bars(win) == []
    win._open_conversation(cid)
    bar = _bars(win)[0]
    assert bar.rating == "down"
    assert bar.binding.feedback_id is not None


def test_a_secret_in_the_reply_is_not_stored(qapp, win):
    win._append_chat("user", "show my key")
    win._append_chat("assistant", "It is sk-abcdefghijklmnop1234")
    _bars(win)[0].down.click()
    row = win.feedback_store().list()[0]
    assert "sk-abcdefghijklmnop1234" not in row.reply


def test_a_broken_store_never_breaks_the_chat(qapp, win):
    win._append_chat("user", "q")
    win._append_chat("assistant", "a")
    bar = _bars(win)[0]

    class Broken:
        def record(self, *a, **k):
            raise OSError("disk full")

    bar.binding._store_provider = lambda: Broken()
    bar.down.click()  # must not raise
    assert bar.status.text() == i18n.t("feedback.failed", "en")


@pytest.mark.parametrize("lang", ["en", "hi_en"])
def test_bar_uses_the_catalog(qapp, lang):
    bar = FeedbackBar(language=lang)
    t = lambda k: i18n.t(k, lang)  # noqa: E731
    assert bar.up.text() == t("feedback.up") and bar.down.text() == t("feedback.down")
    assert bar.down.accessibleName() == t("feedback.down.name")
    assert bar.reason.placeholderText() == t("feedback.reason_placeholder")
    bar.retranslate("hi_en" if lang == "en" else "en")
    assert bar.up.text() == t("feedback.up")  # UX 14: same English label in both modes


def test_every_w4_key_exists_in_both_languages():
    en, hi = i18n.STRINGS["en"], i18n.STRINGS["hi_en"]
    keys = [k for k in en if k.startswith(("feedback.", "privacy.", "killswitch."))]
    assert keys and all(k in hi and hi[k].strip() for k in keys)
