"""A typed chat's memory copy is linked to the saved chat, so deleting the chat removes it (review M1).

The window's chat database (JARVIS_CONVERSATIONS_DB) differs from the memory service's configured one here.
"""

import os
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from test_desktop_qt import pump, qapp, win  # noqa: E402,F401
from test_review_memory import make_service, rows  # noqa: E402

from jarvis import agent_turn  # noqa: E402


def test_deleting_a_typed_chat_removes_its_memory_copy(qapp, win, tmp_path, monkeypatch):
    from jarvis.conversations import ConversationStore

    ConversationStore(tmp_path / "memory-side.db")  # the memory service's own, different database
    memory = make_service(tmp_path, conversations_db=tmp_path / "memory-side.db")
    pipe = SimpleNamespace(llm=None, llm_router=None, tool_registry=SimpleNamespace(confirm=None),
                           memory=memory, system_prompt="", close=lambda: None)
    monkeypatch.setattr(win, "_get_pipeline", lambda: pipe)
    monkeypatch.setattr(agent_turn, "run_text_turn", lambda **kw: "Noted")

    assert win._send_text("the zebra lives in Porto")
    assert pump(qapp, lambda: not win._chat_busy, timeout_s=10.0)
    assert memory.recall("zebra")

    win.conversation_store().delete(win._conversation_id)

    assert memory.recall("zebra") == []
    assert "zebra" not in rows(memory)
    win._pipeline = None
