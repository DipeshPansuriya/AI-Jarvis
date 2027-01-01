"""Long-chat summaries on the main desktop chat (the agent path): local model only, originals kept."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from jarvis import agent_turn
from jarvis.session_compression import SUMMARY_PREFIX
from test_desktop_qt import qapp, win  # noqa: F401

LONG = [
    {"role": role, "content": f"{role} {i}" + " x" * 3000}
    for i in range(25)
    for role in ("user", "assistant")
]


class FakeLlm:
    model = "local-model"

    def __init__(self, base_url):
        self.base_url = base_url
        self.calls = 0

    def complete(self, messages):
        self.calls += 1
        return SimpleNamespace(text="they talked about tea")


def run_turn(win, monkeypatch, llm, history):
    seen = {}
    pipeline = SimpleNamespace(llm=llm, llm_router=None, tool_registry=SimpleNamespace(confirm=None),
                               memory=None, system_prompt="")
    monkeypatch.setattr(win, "_get_pipeline", lambda: pipeline)
    monkeypatch.setattr(agent_turn, "run_text_turn", lambda **kw: seen.update(kw) or "ok")
    assert win._agent_turn("hi", history)["ok"]
    return seen["history"]


def test_a_local_model_summarizes_the_oldest_turns_and_the_originals_stay(qapp, win, monkeypatch):
    llm = FakeLlm("http://127.0.0.1:8000/v1")
    original = [dict(m) for m in LONG]
    sent = run_turn(win, monkeypatch, llm, original)
    assert llm.calls == 1
    assert sent[0].content.startswith(SUMMARY_PREFIX) and "tea" in sent[0].content
    assert len(sent) == 1 + 4 * 2
    assert sent[-1].content == LONG[-1]["content"]
    assert original == LONG


def test_a_cloud_model_is_never_asked_to_summarize(qapp, win, monkeypatch):
    llm = FakeLlm("https://api.example.com/v1")
    sent = run_turn(win, monkeypatch, llm, LONG)
    assert llm.calls == 0
    assert [m.content for m in sent] == [m["content"] for m in LONG]  # untouched, not even cut
