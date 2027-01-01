"""A failure reads as one plain notice with one button (UX review items 3 and 12)."""

from __future__ import annotations

import pytest
from PySide6.QtWidgets import QLabel

from jarvis.ui.notice import classify
from test_desktop_qt import qapp, pump, win  # noqa: F401

DOWN = "chat failed: request to http://127.0.0.1:8000/v1/chat/completions failed: <urlopen error [Errno 61] Connection refused>"
MIC = "PortAudioError: Error opening InputStream: Invalid number of channels [PaErrorCode -9998]"


@pytest.mark.parametrize("raw,kind", [
    (DOWN, "model"),
    (MIC, "mic"),
    ("RuntimeError: SARVAM_API_KEY is not set", "key"),
    ("ValueError: boom", "other"),
])
def test_raw_errors_are_sorted_into_the_four_kinds(raw, kind):
    assert classify(raw, "voice") == kind


def _visible_text(win) -> str:
    return "\n".join(label.text() for label in win.findChildren(QLabel))


def test_a_failed_chat_shows_one_notice_and_no_raw_text(qapp, win):
    win._chat_done({"ok": False, "error": DOWN, "hint": "", "streamed": False})
    qapp.processEvents()
    assert win.notice.isVisibleTo(win)
    assert win.notice.label.text().startswith("I can't reach my brain.")
    assert win.notice.button.text() == "Try again"
    assert "urlopen" not in _visible_text(win)
    assert "urlopen" in win.log.path.read_text()


def test_try_again_sends_the_last_message_once(qapp, win, monkeypatch):
    sent = []
    monkeypatch.setattr(win, "_send_text", lambda text, **_: sent.append(text))
    win._last_user_text = "what time is it"
    win.history.append({"role": "user", "content": "what time is it"})
    win._chat_done({"ok": False, "error": DOWN, "hint": "", "streamed": False})
    win.notice.button.click()
    assert sent == ["what time is it"]
    assert win.history == []


def test_the_pill_agrees_with_the_notice_and_clears_on_success(qapp, win):
    win._set_check("llm", True, "splash", "")
    win._set_check("mic", True, "ok", "")
    assert "Ready" in win.status_pill.text()
    win._on_task_error("voice", MIC)
    assert "Needs attention" in win.status_pill.text()
    assert win.notice.button.text() == "Choose microphone"
    win.notice.hide()
    win.status_pill.click()
    assert win.notice.isVisibleTo(win), "clicking the pill says what to do"
    win._chat_done({"ok": True, "data": {"reply": "hello"}, "streamed": False})
    assert "Ready" in win.status_pill.text()
    assert not win.notice.isVisibleTo(win)


def test_a_secret_in_an_error_is_scrubbed_from_the_log(qapp, win):
    win._on_task_error("voice", "RuntimeError: api_key=sk-abcdefghijklmnopqrstuvwxyz123456 rejected")
    assert "abcdefghijklmnopqrstuvwxyz" not in win.log.path.read_text()
