"""Faults an ordinary user would notice, left over after the usability redesign."""

from __future__ import annotations

import time
from datetime import datetime

import pytest

from jarvis.i18n import t
from jarvis.reminders import Reminder, notification_text
from jarvis.ui import chat_dock, settings_split
from jarvis.ui.chat_history import HistoryPanel
from test_desktop_qt import qapp, pump, win  # noqa: F401
from test_ux_home import show_home

IDLE = "Tap the mic and speak"


def fail_a_turn(win):
    win._chat_done({"ok": False, "error": "[Errno 61] Connection refused", "hint": "", "streamed": False})


def test_home_shows_no_second_error_line_while_the_notice_is_up(qapp, win):
    home = show_home(qapp, win)
    fail_a_turn(win)
    home.sync_state()
    assert not win.notice.isHidden()
    assert home.state_label.text() == ""
    assert home.hint_label.text() == ""


def test_dismissing_the_notice_ends_the_error_everywhere(qapp, win):
    home = show_home(qapp, win)
    fail_a_turn(win)
    win.chat_dock._add("assistant", "boom", error=True)
    win.notice.close_button.click()
    home.sync_state()
    assert win.notice.isHidden()
    assert home.state_label.text() == IDLE
    assert win._problem is None


def test_open_settings_from_the_notice_leaves_no_stale_error_on_home(qapp, win):
    home = show_home(qapp, win)
    win._on_task_error("mic", "PortAudioError: no input device")
    win.notice.button.click()
    win.show_panel("hud")
    home.sync_state()
    assert home.state_label.text() == IDLE


def wait_for(qapp, done, seconds=5.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        pump(qapp)
        if done():
            return True
        time.sleep(0.01)
    return done()


def test_calendar_off_is_one_empty_state_with_a_turn_on_button(qapp, win):
    win.resize(1100, 720)
    win.show()
    win.show_panel("hud-calendar")
    page = win.hud_calendar_page
    page.refresh()
    assert wait_for(qapp, lambda: page.off_box.isVisible())
    assert page.off_label.text() == "The calendar is off."
    assert page.turn_on_button.text() == "Turn on"
    assert not page.brand.isVisible() and not page.brand_sub.isVisible()
    for hidden in (page.error_label, page.body_holder, page.search, page.add_event_button, page.refresh_button):
        assert not hidden.isVisible()
    assert win.store.merged()["calendar"]["enabled"] is False  # only the click turns it on

    page.turn_on_button.click()
    assert win.store.merged()["calendar"]["enabled"] is True
    assert win.store.merged()["calendar"].get("add_event") is False
    assert win.config_status.text() == "Saved."


def test_the_calendar_switch_is_in_settings_with_advanced_off(qapp, win):
    assert not win._advanced
    assert settings_split.field_is_basic("Calendar", "calendar.enabled")
    assert not settings_split.field_is_basic("Calendar", "calendar.backend")


def test_the_history_list_fills_the_page(qapp, win):
    win.resize(1100, 720)
    win.show()
    win.show_panel("history")
    pump(qapp)
    panel = win.panels["history"].findChild(HistoryPanel) or win.panels["history"]
    top, listing, button = panel.search.geometry(), panel.list.geometry(), panel.open_button.geometry()
    assert top.top() <= 20
    assert listing.top() - top.bottom() <= 12
    assert button.top() - listing.bottom() <= 12
    assert listing.height() > panel.height() * 0.6


def test_voice_shows_a_friendly_name_and_saves_the_id(qapp, win):
    row = win._settings_rows["voice_selection.tts.model"]
    combo = row.widget
    assert combo.currentText() == "Heart (American, female)"
    assert row.value() == "af_heart"
    combo.setCurrentIndex(combo.findData("bm_george"))
    assert combo.currentText() == "George (British, male)"
    assert win._collect_settings_changes()["voice_selection.tts.model"] == "bm_george"


def test_the_level_bar_runs_on_the_settings_page_and_stops_after(qapp, win, monkeypatch):
    meter = win.meter
    calls = []
    monkeypatch.setattr(type(meter), "running", property(lambda self: bool(calls) and calls[-1] == "start"))
    monkeypatch.setattr(meter, "start", lambda: calls.append("start"))
    monkeypatch.setattr(meter, "stop", lambda: calls.append("stop"))
    win._running = win._mic_enabled = win._mic_ready = True
    win.show_panel("settings")
    win._update_meter()
    assert calls == ["start"]
    win.show_panel("history")
    win._update_meter()
    assert calls == ["start", "stop"]


def test_a_failed_send_shows_plain_words_and_logs_no_secret(qapp, caplog):
    secret = "sk-proj-" + "A1b2C3d4" * 4
    with caplog.at_level("WARNING"):
        text = chat_dock.error_text(RuntimeError(f"Connection refused, api_key={secret}"))
    assert "RuntimeError" not in text and secret not in text and "Connection" not in text
    assert text == t("problem.key", "en")
    assert chat_dock.error_text(ValueError("boom")) == t("problem.other", "en")
    assert secret not in caplog.text and "boom" in caplog.text


@pytest.mark.parametrize("kind,title", [("timer", "Friday timer"), ("reminder", "Friday reminder")])
def test_banners_use_the_assistant_name(kind, title):
    reminder = Reminder(id=1, text="tea", fire_at=datetime.now().isoformat(), recurrence="once",
                        interval_s=None, status="pending", kind=kind)
    assert notification_text("tea", reminder, name="Friday")[0] == title
