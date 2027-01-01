"""The right-side chat dock (row 2497): send, append, cap, pin, rail, a11y.

All tests run against the offscreen Qt platform with a temporary HOME, so no
window appears and nothing reads the developer's settings. The dock is given
its sender, clock and pin store explicitly - the widget owns no store itself.
"""

import os
import re
from datetime import datetime
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("JARVIS_NO_QSETTINGS", "1")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent, Qt  # noqa: E402
from PySide6.QtGui import QFont  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QFrame, QLabel, QWidget  # noqa: E402

from jarvis.ui import a11y, chat_dock, design  # noqa: E402
from test_desktop_qt import pump, qapp  # noqa: E402,F401

UI = Path(__file__).resolve().parents[1] / "src" / "jarvis" / "ui"
HEX = re.compile(r"#[0-9a-fA-F]{3,8}\b")


@pytest.fixture(autouse=True)
def _temp_home(monkeypatch, tmp_path):
    """Nothing in this module may read the real ~/.jarvis (or any settings)."""
    monkeypatch.setenv("HOME", str(tmp_path))


def drain(app) -> None:
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


@pytest.fixture()
def make_dock(qapp):
    made = []

    def _make(**kwargs):
        dock = chat_dock.ChatDock(**kwargs)
        dock.resize(chat_dock.WIDTH, 480)
        made.append(dock)
        return dock

    yield _make
    for dock in made:
        dock.hide()
        dock.deleteLater()
    drain(qapp)


def show(dock, app):
    dock.show()
    assert pump(app, dock.isVisible)
    return dock


def bubbles(dock, name: str) -> list[QFrame]:
    return dock.findChildren(QFrame, name)


# -- chrome and the empty state ----------------------------------------------


def test_header_empty_hint_and_composer(qapp, make_dock):
    dock = show(make_dock(), qapp)
    assert dock.title.text() == "CHAT"
    assert chat_dock.HINT.startswith("Type or talk to")
    assert dock.empty_hint.text() == "Type or talk to AI assistant"
    assert dock.empty_hint.isHidden() is False
    assert dock.pin_button.isCheckable() is True
    assert dock.pin_button.toolTip() == "Unpin"  # the dock starts pinned/open
    assert dock.send_button.text() == "Send"
    assert dock.input.placeholderText() == "Message AI assistant"
    assert dock.styleSheet() == chat_dock.chat_dock_qss()


# -- sending ------------------------------------------------------------------


def test_enter_sends_once_and_whitespace_is_refused(qapp, make_dock):
    calls = []
    dock = show(make_dock(sender=calls.append), qapp)

    dock.input.setText("  hello JARVIS  ")
    QTest.keyClick(dock.input, Qt.Key.Key_Return)

    assert calls == ["hello JARVIS"]
    assert [message["text"] for message in dock.messages()] == ["hello JARVIS"]
    assert dock.messages()[0]["who"] == "user"
    assert dock.input.text() == ""
    assert dock.send_button.text() == "Send"

    for blank in ("   ", "", "\n\t "):
        dock.input.setText(blank)
        dock.input.returnPressed.emit()
        dock.send_button.click()
    assert calls == ["hello JARVIS"]
    assert len(dock.messages()) == 1


def test_a_missing_sender_still_records_the_user_message(qapp, make_dock):
    dock = show(make_dock(), qapp)
    dock.input.setText("anyone there?")
    dock.send_button.click()
    assert [message["who"] for message in dock.messages()] == ["user"]
    assert dock.input.text() == ""


def test_a_raising_sender_becomes_one_error_bubble(qapp, make_dock):
    def boom(_text):
        raise RuntimeError("llm offline")

    dock = show(make_dock(sender=boom), qapp)
    dock.input.setText("ping")
    dock.send_button.click()

    assert [message["who"] for message in dock.messages()] == ["user", "assistant"]
    last = dock.messages()[-1]
    assert last["error"] is True
    assert last["text"] == "I can't reach my brain. Check that it is running, then try again."
    assert "\n" not in last["text"]
    assert len(bubbles(dock, "chatDockError")) == 1
    assert dock.isVisible() is True

    def multiline(_text):
        raise ValueError("first line\nsecond line")

    dock.set_sender(multiline)
    dock.input.setText("again")
    dock.send_button.click()
    text = dock.messages()[-1]["text"]
    assert "\n" not in text and "second line" not in text  # the detail is logged, not shown
    assert len(chat_dock.error_text(RuntimeError("x" * 500))) <= 200


# -- row 2597: streaming into one bubble, stop, queue ----------------------


def test_stream_grows_one_assistant_bubble(qapp, make_dock):
    def sender(_text):
        dock.begin_stream()
        for chunk in ("Hello ", "there", "!"):
            dock.append_stream(chunk)
        dock.end_stream()
        return True

    dock = show(make_dock(sender=sender), qapp)
    dock.input.setText("hi")
    dock.send_button.click()
    drain(qapp)

    assert [message["who"] for message in dock.messages()] == ["user", "assistant"]
    assert dock.messages()[-1]["text"] == "Hello there!"
    # One bubble for the whole reply, not one per chunk.
    assert len(bubbles(dock, "chatDockAssistant")) == 1
    assert dock.busy_label.isVisible() is False


def test_busy_shows_thinking_and_stop_and_calls_the_stopper(qapp, make_dock):
    dock = show(make_dock(sender=lambda _text: True), qapp)
    dock.set_busy(True)
    assert dock.busy_label.isVisible() is True
    assert dock.busy_label.text().startswith("Thinking")
    assert dock.stop_button.isVisible() is True

    stopped = []
    dock.set_stopper(lambda: stopped.append("stop") or True)
    dock.stop_button.click()
    assert stopped == ["stop"]

    dock.set_busy(False)
    assert dock.busy_label.isVisible() is False
    assert dock.stop_button.isVisible() is False


def test_a_send_while_busy_is_queued_not_dropped(qapp, make_dock):
    calls = []
    dock = show(make_dock(sender=calls.append), qapp)
    dock.set_busy(True)

    dock.input.setText("first")
    dock.send_button.click()
    dock.input.setText("second")
    dock.send_button.click()

    # Busy: every draft is shown and queued (the window drains one per turn);
    # nothing is dropped.
    assert calls == []
    assert [m["text"] for m in dock.messages() if m["who"] == "user"] == ["first", "second"]
    assert dock.take_queued() == "first"

    dock.input.setText("third")
    dock.send_button.click()
    assert calls == []
    assert dock.take_queued() == "second"
    assert dock.take_queued() == "third"


def test_voice_states_and_notice(qapp, make_dock):
    dock = show(make_dock(sender=lambda _text: True), qapp)
    for state, label in (
        ("offline", "Offline"),
        ("mic_unavailable", "Mic unavailable"),
        ("interrupted", "Interrupted"),
    ):
        dock.set_voice_state(state)
        assert dock.voice_state() == state
        assert dock.voice_pill.text() == label

    dock.set_voice_notice("Microphone is not available")
    assert dock.notice.isVisible() is True
    assert "Microphone" in dock.notice.text()
    dock.set_voice_notice("")
    assert dock.notice.isVisible() is False


# -- appending ----------------------------------------------------------------


def test_append_both_roles_aligns_and_caps_messages(qapp, make_dock):
    fixed = datetime(2026, 1, 2, 9, 5)
    dock = show(make_dock(now=lambda: fixed), qapp)
    dock.append("hey", "user")
    dock.append("hello, I am JARVIS", "assistant")
    dock.append("ignored", "system")  # an unknown role is an assistant line
    dock.append("   ")  # empty text never becomes a bubble
    dock.append(None)

    messages = dock.messages()
    assert [message["who"] for message in messages] == ["user", "assistant", "assistant"]
    assert all(message["time"] == "09:05" for message in messages)
    assert all(message["error"] is False for message in messages)
    assert dock.empty_hint.isHidden() is True

    user_frame = bubbles(dock, "chatDockUser")[0]
    assistant_frame = bubbles(dock, "chatDockAssistant")[0]
    user_line = user_frame.parentWidget().layout()
    assistant_line = assistant_frame.parentWidget().layout()
    assert user_line.itemAt(0).spacerItem() is not None  # pushed right
    assert user_line.itemAt(1).widget() is user_frame
    assert assistant_line.itemAt(0).widget() is assistant_frame  # pushed left
    assert assistant_line.itemAt(1).spacerItem() is not None

    stamp = dock.findChildren(QLabel, "chatDockStamp")[0]
    assert stamp.text() == "09:05"
    assert stamp.font().fixedPitch() is True
    assert stamp.font().styleHint() == QFont.StyleHint.Monospace

    # messages() is a snapshot, not the live list
    snapshot = dock.messages()
    snapshot[0]["text"] = "tampered"
    assert dock.messages()[0]["text"] == "hey"


def test_the_list_caps_at_two_hundred_and_drops_the_oldest(qapp, make_dock):
    dock = show(make_dock(), qapp)
    for index in range(chat_dock.CAP + 5):
        dock.append(f"m {index}")
    drain(qapp)

    assert chat_dock.CAP == 200
    assert len(dock.messages()) == chat_dock.CAP
    assert dock.messages()[0]["text"] == "m 5"
    assert dock.messages()[-1]["text"] == f"m {chat_dock.CAP + 4}"
    assert len(bubbles(dock, "chatDockAssistant")) == chat_dock.CAP


def test_clear_drops_the_rows_and_restores_the_hint(qapp, make_dock):
    dock = show(make_dock(), qapp)
    dock.append("one")
    dock.append("two", "user")
    assert dock.empty_hint.isHidden() is True

    dock.clear()
    drain(qapp)
    assert dock.messages() == []
    assert bubbles(dock, "chatDockAssistant") == []
    assert bubbles(dock, "chatDockUser") == []
    assert dock.empty_hint.isHidden() is False
    assert dock.scroll.verticalScrollBar().value() == 0


# -- row 2515: restore one conversation into the dock ------------------------


def test_restore_replaces_every_bubble_from_the_previous_conversation(qapp, make_dock):
    dock = show(make_dock(), qapp)
    dock.append("stale turn")

    dock.restore([
        {"who": "user", "text": "first question", "source": "text"},
        {"who": "assistant", "text": "first answer"},
        {"role": "user", "text": "second question"},
        {"role": "assistant", "text": "spoken answer", "source": "voice"},
        "ignored: not a mapping",
    ])
    drain(qapp)

    assert [m["text"] for m in dock.messages()] == [
        "first question", "first answer", "second question", "spoken answer",
    ]
    assert [m["who"] for m in dock.messages()] == [
        "user", "assistant", "user", "assistant",
    ]
    assert [m["source"] for m in dock.messages()] == ["text", "text", "text", "voice"]
    assert "stale turn" not in [m["text"] for m in dock.messages()]
    assert len(bubbles(dock, "chatDockUser")) == 2
    assert len(bubbles(dock, "chatDockAssistant")) == 2
    assert dock.empty_hint.isHidden() is True


def test_restore_with_no_turns_restores_the_empty_state(qapp, make_dock):
    dock = show(make_dock(), qapp)
    dock.append("old turn")
    dock.restore([])
    drain(qapp)
    assert dock.messages() == []
    assert bubbles(dock, "chatDockAssistant") == []
    assert dock.empty_hint.isHidden() is False


def test_the_header_shows_the_conversation_title_as_a_tooltip(qapp, make_dock):
    dock = show(make_dock(), qapp)
    assert dock.title.toolTip() == ""

    dock.set_conversation_title("  Plan   the dentist visit ")
    assert dock.title.text() == "CHAT"  # the header itself never changes
    assert dock.title.toolTip() == "Plan the dentist visit"
    assert dock.title.accessibleName() == "Chat: Plan the dentist visit"

    dock.set_conversation_title("")
    assert dock.title.toolTip() == ""
    assert dock.title.accessibleName() == "Chat"


def test_new_messages_scroll_to_the_bottom(qapp, make_dock):
    dock = show(make_dock(), qapp)
    dock.resize(chat_dock.WIDTH, 360)
    for _ in range(30):
        dock.append("a message long enough to wrap over several lines " * 2)
    bar = dock.scroll.verticalScrollBar()
    assert pump(qapp, lambda: bar.maximum() > 0 and bar.value() == bar.maximum())
    assert bar.value() == bar.maximum()


# -- pin state ----------------------------------------------------------------


def test_pin_callback_and_persistence(qapp, make_dock):
    saved, seen = [], []
    dock = show(
        make_dock(
            get_pinned=lambda: False,
            set_pinned=saved.append,
            on_pin_changed=seen.append,
        ),
        qapp,
    )
    assert dock.is_pinned() is False
    assert dock.width() == chat_dock.RAIL_WIDTH
    assert dock.rail.isHidden() is False
    assert dock.expanded.isHidden() is True
    assert dock.pin_button.toolTip() == "Pin"

    dock.set_pinned(True)
    assert saved == [True] and seen == [True]
    assert dock.is_pinned() is True
    assert dock.pin_button.isChecked() is True
    assert dock.pin_button.toolTip() == "Unpin"
    assert dock.rail.isHidden() is True
    assert dock.expanded.isHidden() is False

    dock.set_pinned(True)  # idempotent: no second save or notification
    assert saved == [True] and seen == [True]

    dock.pin_button.click()  # the toggle itself unpins
    assert dock.is_pinned() is False
    assert saved == [True, False] and seen == [True, False]
    assert dock.pin_button.toolTip() == "Pin"
    assert dock.width() == chat_dock.RAIL_WIDTH


def test_a_broken_pin_store_never_crashes_the_dock(qapp, make_dock):
    def broken_getter():
        raise RuntimeError("settings unreadable")

    def broken_writer(_pinned):
        raise RuntimeError("settings read-only")

    def broken_listener(_pinned):
        raise RuntimeError("listener gone")

    dock = show(
        make_dock(get_pinned=broken_getter, set_pinned=broken_writer,
                  on_pin_changed=broken_listener),
        qapp,
    )
    assert dock.is_pinned() is True  # a broken store falls back to open
    dock.set_pinned(False)  # neither the writer nor the listener may raise
    assert dock.is_pinned() is False


def test_the_collapsed_rail_expands_on_click(qapp, make_dock):
    dock = show(make_dock(get_pinned=lambda: False), qapp)
    assert dock.expanded.isHidden() is True
    assert dock.rail.isHidden() is False

    dock.rail_button.click()
    drain(qapp)
    assert dock.is_pinned() is True
    assert dock.expanded.isHidden() is False
    assert dock.rail.isHidden() is True

    dock.collapse_button.click()
    drain(qapp)
    assert dock.is_pinned() is False
    assert dock.rail.isHidden() is False

    QTest.mouseClick(dock.rail, Qt.MouseButton.LeftButton)  # the rail itself opens
    drain(qapp)
    assert dock.is_pinned() is True


# -- voice control (row 2509) -------------------------------------------------


def test_mic_toggles_start_and_stop_exactly_once(qapp, make_dock):
    calls = []
    dock = show(make_dock(), qapp)
    assert dock.mic_button.isEnabled() is False  # no controller yet
    assert dock.mic_button.toolTip() == "Talk"

    dock.set_voice_controller(
        start=lambda: calls.append("start"), stop=lambda: calls.append("stop")
    )
    assert dock.mic_button.isEnabled() is True

    dock.mic_button.click()
    assert calls == ["start"]
    assert dock.mic_button.isChecked() is True
    assert dock.voice_state() == "listening"
    assert dock.voice_pill.text() == "Listening"
    assert dock.wave.isHidden() is False
    assert dock.wave.is_running() is True

    dock.mic_button.click()
    assert calls == ["start", "stop"]
    assert dock.mic_button.isChecked() is False
    assert dock.voice_state() == "idle"
    assert dock.voice_pill.text() == "Idle"
    assert dock.wave.isHidden() is True
    assert dock.wave.is_running() is False


def test_state_changes_never_fight_the_button_or_call_the_controller(qapp, make_dock):
    calls = []
    dock = show(make_dock(), qapp)
    dock.set_voice_controller(
        start=lambda: calls.append("start"), stop=lambda: calls.append("stop")
    )

    dock.set_voice_state("listening")  # the pipeline started, not the user
    assert dock.mic_button.isChecked() is True
    assert calls == []
    dock.set_voice_state("thinking")  # the button follows, but stop is not sent
    assert dock.mic_button.isChecked() is False
    assert dock.voice_pill.text() == "Thinking"
    assert calls == []
    dock.set_voice_state("speaking")
    assert dock.mic_button.isChecked() is False
    assert dock.voice_pill.text() == "Speaking"
    assert calls == []

    dock.set_voice_state("listening")
    dock.mic_button.click()  # a button that is listening stops, never starts
    assert calls == ["stop"]
    assert dock.voice_state() == "idle"


def test_voice_turns_are_tagged_with_a_mic_glyph_and_text_turns_are_not(qapp, make_dock):
    fixed = datetime(2026, 1, 2, 9, 5)
    dock = show(make_dock(now=lambda: fixed), qapp)
    dock.append("spoken question", "user", source="voice")
    dock.append("spoken answer", "assistant", source="voice")
    dock.append("typed question", "user")
    dock.append("typed answer", "assistant", source="text")
    drain(qapp)

    messages = dock.messages()
    assert [message["source"] for message in messages] == ["voice", "voice", "text", "text"]
    assert [message["who"] for message in messages] == ["user", "assistant", "user", "assistant"]
    assert all(message["time"] == "09:05" for message in messages)

    glyphs = dock.findChildren(QWidget, "chatDockVoiceGlyph")
    assert len(glyphs) == 2
    assert all(glyph.accessibleName() == "Voice turn" for glyph in glyphs)
    assert all(glyph.toolTip() == "Voice turn" for glyph in glyphs)
    assert all(glyph.parentWidget().property("source") == "voice" for glyph in glyphs)

    for frame in bubbles(dock, "chatDockUser") + bubbles(dock, "chatDockAssistant"):
        if frame.property("source") == "voice":
            assert len(frame.findChildren(QWidget, "chatDockVoiceGlyph")) == 1
            assert frame.findChildren(QLabel, "chatDockStamp")[0].font().fixedPitch() is True
        else:
            assert frame.findChildren(QWidget, "chatDockVoiceGlyph") == []

    # An unknown source is a normal typed bubble; the snapshot carries it.
    dock.append("odd", "assistant", source="telepathy")
    assert dock.messages()[-1]["source"] == "text"


def test_the_voice_pill_and_wave_follow_every_state(qapp, make_dock):
    dock = show(make_dock(), qapp)
    for state, label in (
        ("listening", "Listening"),
        ("thinking", "Thinking"),
        ("speaking", "Speaking"),
        ("idle", "Idle"),
        ("not-a-state", "Idle"),
    ):
        dock.set_voice_state(state)
        assert dock.voice_pill.text() == label
        assert dock.voice_pill.property("voice") == (
            state if state in chat_dock.VOICE_STATES else "idle"
        )
        assert dock.wave.isHidden() is (label != "Listening")


def test_the_wave_takes_the_live_level_while_listening(qapp, make_dock):
    dock = show(make_dock(), qapp)
    dock.set_voice_state("listening")
    dock.set_voice_level(0.42, -7.5)
    assert dock.wave.peak == pytest.approx(0.42)
    assert dock.wave.db == pytest.approx(-7.5)
    dock.set_voice_level(5.0)  # clamped to a real peak
    assert dock.wave.peak == 1.0

    dock.set_voice_state("speaking")
    assert dock.wave.isHidden() is True
    assert dock.wave.peak == 0.0


def test_a_dock_without_a_controller_has_a_disabled_mic(qapp, make_dock):
    dock = show(make_dock(), qapp)
    assert dock.mic_button.isEnabled() is False
    dock.mic_button.click()  # a disabled button is inert, never a crash
    assert dock.voice_state() == "idle"

    dock.set_voice_controller(start=lambda: None, stop=lambda: None)
    assert dock.mic_button.isEnabled() is True
    dock.set_voice_controller(None, None)
    assert dock.mic_button.isEnabled() is False
    assert dock.voice_state() == "idle"


# -- accessibility and palette ------------------------------------------------


def test_every_control_has_an_accessible_name(qapp, make_dock):
    dock = show(make_dock(), qapp)
    assert a11y.apply_names(dock) == []
    assert dock.accessibleName() == "Chat dock"
    assert dock.input.accessibleName() == "Message AI assistant"
    assert dock.send_button.accessibleName() == "Send"
    assert dock.pin_button.accessibleName() == "Unpin chat dock"
    assert dock.collapse_button.accessibleName() == "Collapse chat dock"
    assert dock.rail_button.accessibleName() == "Open chat dock"
    assert dock.scroll.accessibleName() == "Messages"
    # Row 2509: the voice row is named for a screen reader too.
    assert dock.mic_button.accessibleName() == "Talk"
    assert dock.mic_button.toolTip() == "Talk"
    assert dock.voice_pill.accessibleName() == "Voice state"
    assert dock.wave.accessibleName() == "Voice level"

    dock.set_pinned(False)
    assert a11y.apply_names(dock) == []
    assert dock.pin_button.accessibleName() == "Pin chat dock"


def test_no_colour_literal_and_the_sheet_comes_from_the_hud_palette():
    source = (UI / "chat_dock.py").read_text()
    offenders = [
        f"{number}: {line.strip()}"
        for number, line in enumerate(source.splitlines(), 1)
        if HEX.search(line)
    ]
    assert offenders == []

    dark = chat_dock.chat_dock_qss("dark")
    light = chat_dock.chat_dock_qss("light")
    assert design.HUD["cyan"] in dark and design.HUD["teal"] in dark
    assert design.HUD_LIGHT["cyan"] in light
    assert design.HUD_LIGHT["cyan"] not in dark
    assert dark.count("{") == dark.count("}") == light.count("{")
