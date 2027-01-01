"""Chat page: saved conversations and collapsed tool-trace cards (row 2351, 8b)."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QLabel  # noqa: E402

from test_desktop_qt import win, qapp, pump, _fake_keychain, _fresh_mic_session  # noqa: E402,F401


def _bubbles(win):
    return [lbl.text() for lbl in win.transcript_host.findChildren(QLabel)
            if lbl.objectName() == "bubbleText"]


CARDS = [{"name": "get_time", "args_summary": "tz=UTC", "result_summary": "12:00", "ok": True,
          "duration_ms": 12.0}]


def test_messages_are_saved_and_listed(qapp, win):
    win._append_chat("user", "remind me about the dentist")
    win._append_chat("assistant", "Done, I will remind you.", trace=CARDS)
    store = win.conversation_store()
    items = store.list()
    assert len(items) == 1 and items[0].message_count == 2
    assert items[0].title.startswith("remind me about the dentist")
    convo = store.open(items[0].id)
    assert convo.messages[1].trace and convo.messages[1].trace[0]["name"] == "get_time"
    win._append_chat("system", "not saved")
    assert store.list()[0].message_count == 2


def test_trace_card_is_collapsed_until_opened(qapp, win):
    from jarvis.ui.trace_card import TraceCard

    win.show()
    win.show_panel("chat")
    win._append_chat("assistant", "It is noon.", trace=CARDS)
    pump(qapp)
    card = win.transcript_host.findChildren(TraceCard)[0]
    assert "Used 1 tool" in card.toggle.text()
    assert not card.detail.isVisible()
    card.toggle.click()
    pump(qapp)
    assert card.detail.isVisible() and "get_time" in card.detail.text()
    assert card.toggle.accessibleName().startswith("Used 1 tool")


def test_history_panel_search_open_rename_delete(qapp, win):
    store = win.conversation_store()
    a = store.create(); store.append(a, "user", "plan the dentist visit"); store.append(a, "assistant", "ok")
    b = store.create(); store.append(b, "user", "weather in Pune"); store.append(b, "assistant", "sunny")
    win.show()
    win.show_panel("chat")
    win.history_button.click()
    pump(qapp)
    panel = win.history_panel
    assert panel.isVisible() and panel.list.count() == 2
    panel.search.setText("dentist")
    assert panel.list.count() == 1
    panel.list.setCurrentRow(0)
    panel.ask_title = lambda current: "Dentist plan"
    panel.rename_selected()
    got = store.open(a)
    assert got.title == "Dentist plan"
    panel.open_selected()
    pump(qapp)
    assert "plan the dentist visit" in _bubbles(win)
    assert win._conversation_id == a
    assert [m["role"] for m in win.history] == ["user", "assistant"]
    # delete the open one: the chat resets
    win.history_button.click()
    panel.search.setText("")
    panel.list.setCurrentRow(0)
    sel = panel.selected_id()
    panel.confirm_delete = lambda title: True
    panel.delete_selected()
    got = store.open(sel)
    assert got is None
    if sel == a:
        assert win._conversation_id is None


def test_new_chat_starts_a_fresh_conversation_with_the_greeting(qapp, win):
    win._append_chat("user", "first chat")
    first = win._conversation_id
    win._new_conversation()
    assert win._conversation_id is None and win.history == []
    win._append_chat("user", "second chat")
    assert win._conversation_id != first
    assert len(win.conversation_store().list()) == 2


def test_the_pipeline_tool_registry_is_wrapped_for_traces(qapp, win, monkeypatch):
    from jarvis.trace import TracedRegistry

    class Reg:
        def execute(self, name, arguments):
            return "ok"

        def names(self):
            return ["x"]

    class P:
        tool_registry = Reg()

    import jarvis.pipeline as pl

    monkeypatch.setenv("JARVIS_ALLOW_REAL_PIPELINE", "1")  # from_config is patched below
    monkeypatch.setattr(pl.VoicePipeline, "from_config", classmethod(lambda cls, *a, **k: P()))
    pipe = win._get_pipeline()
    assert isinstance(pipe.tool_registry, TracedRegistry)
    pipe.tool_registry.execute("x", {"a": 1})
    cards = win.trace.drain()
    assert cards and cards[0]["name"] == "x"


def test_a_title_containing_the_separator_is_kept_whole(qapp):
    """C1-11: the title lives in its own role, not parsed back out of the row text."""
    from types import SimpleNamespace

    from jarvis.ui.chat_history import HistoryPanel

    class Store:
        def list(self):
            return [SimpleNamespace(id=7, title="Plan A  ·  budget  ·  v2", message_count=3,
                                    preview="")]

    panel = HistoryPanel(Store())
    panel.list.setCurrentRow(0)
    assert panel.selected_id() == 7
    assert panel.selected_title() == "Plan A  ·  budget  ·  v2"


def test_a_broken_store_is_logged_once_not_swallowed_or_repeated(qapp, caplog):
    import logging

    from jarvis.ui import chat_history
    from jarvis.ui.chat_history import HistoryPanel

    class Broken:
        def list(self):
            raise OSError("db locked")

        def search(self, q):
            raise OSError("db locked")

    with caplog.at_level(logging.WARNING, logger=chat_history.log.name):
        panel = HistoryPanel(Broken())
        panel.reload()
        panel.reload()
    assert panel.list.count() == 0
    assert sum("history" in r.getMessage() for r in caplog.records) == 1
