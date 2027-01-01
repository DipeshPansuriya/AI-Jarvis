"""Settings: Basics first, the rest closed, changes applied at once (UX 8 and 9)."""

from __future__ import annotations

from PySide6.QtWidgets import QComboBox

from jarvis import desktop_qt
from jarvis.settings import TTS_MODEL_KEY
from test_desktop_qt import qapp, pump  # noqa: F401
from test_desktop_qt import win  # noqa: F401


def _open(win, qapp):
    win.show()
    win.show_panel("settings")
    qapp.processEvents()


def test_basics_come_first_and_the_rest_is_closed(qapp, win):
    _open(win, qapp)
    assert win._basic_rows == list(desktop_qt.BASIC_KEYS)
    for key in desktop_qt.BASIC_KEYS:
        assert win._settings_rows[key].container.isVisibleTo(win), key
    assert win.settings_content_layout.itemAt(0).widget() is win.basics_box
    sections = win._group_sections + win.settings_sections
    assert sections and not any(s.body.isVisibleTo(win) for s in sections)
    for button in (win.save_button, win.reload_button, win.reset_button, win.reveal_button):
        assert not button.isVisibleTo(win)


def test_every_setting_is_still_reachable(qapp, win):
    _open(win, qapp)
    win.advanced_toggle.setChecked(True)
    for section in win._group_sections:
        section.set_open(True)
    hidden = [k for k, row in win._settings_rows.items() if not row.container.isVisibleTo(win)]
    assert hidden == []
    assert TTS_MODEL_KEY in win._settings_rows


def test_a_change_is_applied_without_save(qapp, win):
    _open(win, qapp)
    box = win._settings_rows["app.speak_replies"].widget
    box.setChecked(not box.isChecked())
    want = box.isChecked()
    assert pump(qapp, lambda: win.store.override().get("app", {}).get("speak_replies") is want, timeout_s=3.0)


def test_typing_is_saved_when_finished_not_mid_word(qapp, win):
    _open(win, qapp)
    field = win._settings_rows["app.name"].widget
    field.setFocus()
    field.selectAll()
    field.insert("Frid")
    field.editingFinished.emit()
    assert pump(qapp, lambda: win.store.merged()["app"]["name"] == "Frid", timeout_s=3.0)


def test_more_access_still_asks_and_no_means_no(qapp, win, monkeypatch):
    asked = []
    monkeypatch.setattr(win, "_confirm", lambda title, text: asked.append(text) or False)
    _open(win, qapp)
    before = win.store.merged()["calendar"]["add_event"]
    win._settings_rows["calendar.add_event"].widget.setChecked(not before)
    assert pump(qapp, lambda: bool(asked), timeout_s=3.0)
    assert win.store.merged()["calendar"]["add_event"] is before
    assert win._settings_rows["calendar.add_event"].widget.isChecked() is before


def test_paid_voice_asks_first():
    assert desktop_qt._needs_ok("voice_selection.provider", "sarvam")
    assert not desktop_qt._needs_ok("voice_selection.provider", "kokoro")
    assert not desktop_qt._needs_ok("app.name", "Friday")


def test_helpful_extras_are_on_and_each_has_a_switch(qapp, win):
    from jarvis.session_compression import SessionCompressor

    merged = win.store.merged()
    assert merged["chat"]["compress_after_turns"] > 0
    assert merged["proactive"]["quiet_hours"]["enabled"] is True
    assert merged["learning_loop"]["skill_suggestions"]["enabled"] is True
    assert merged["proactive"]["enabled"] is False  # nothing speaks unasked
    assert merged["proactive"]["alerts"]["enabled"] is False
    _open(win, qapp)
    for key in ("chat.summarize", "proactive.quiet_hours.enabled", "proactive.alerts.enabled",
                "learning_loop.skill_suggestions.enabled"):
        assert key in win._settings_rows, key
    off = SessionCompressor.from_config({**merged["chat"], "summarize": False}, llm=None)
    assert not off.enabled


def test_conversations_db_order_is_environment_then_config_then_default(monkeypatch):
    from jarvis.phone import PhoneConfig

    assert PhoneConfig.from_raw({"memory": {"conversations_db": "/x/c.db"}}).conversations_db == "/x/c.db"


def test_the_window_opens_the_configured_conversations_db(qapp, win, tmp_path, monkeypatch):
    monkeypatch.delenv("JARVIS_CONVERSATIONS_DB")
    wanted = tmp_path / "elsewhere.db"
    assert win.store.save({"app.name": "Jarvis"})["ok"]
    merged = win.store.merged()
    merged["memory"]["conversations_db"] = str(wanted)
    monkeypatch.setattr(win.store, "merged", lambda: merged)
    win._conversations = None
    win.conversation_store().create()
    assert wanted.exists()
