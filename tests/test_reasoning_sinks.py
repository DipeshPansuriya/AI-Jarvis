"""Row 2327: every reply sink filters reasoning, not just the LLM stage.

Covers the dashboard payload (shared by the Qt/Tk chat and the web
dashboard) which must not carry reasoning even if a client/proxy returns
it in content.
"""

from pathlib import Path

import pytest

from jarvis.dashboard_data import DashboardData
from jarvis.stages.base import LlmReply

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config" / "jarvis.yaml"


class _LlmWithReply:
    name = "stub-reasoning"

    def __init__(self, text: str) -> None:
        self.text = text

    def complete(self, messages, tools=None):
        return LlmReply(text=self.text, model="stub")

    def stream(self, messages):
        yield self.text


def _chat_with(monkeypatch, reply: str) -> dict:
    import jarvis.stages as stages

    monkeypatch.setattr(stages, "build_llm", lambda profile: _LlmWithReply(reply))
    return DashboardData(CONFIG_PATH).chat("hello")


def test_dashboard_chat_drops_reasoning_from_reply(monkeypatch):
    payload = _chat_with(
        monkeypatch, "<think>hidden chain of thought</think>The answer is 42."
    )
    assert payload["ok"] is True
    assert payload["data"]["reply"] == "The answer is 42."


def test_dashboard_chat_drops_reasoning_field_in_content(monkeypatch):
    # A client that puts reasoning in content (not a separate field) is
    # filtered by the stage/payload, never echoed to the UI.
    payload = _chat_with(
        monkeypatch,
        "Reasoning: I should check the calendar first. The meeting is at 3pm.",
    )
    assert payload["data"]["reply"] == "The meeting is at 3pm."


def test_dashboard_chat_keeps_normal_reply(monkeypatch):
    payload = _chat_with(monkeypatch, "Normal answer, no reasoning here.")
    assert payload["data"]["reply"] == "Normal answer, no reasoning here."


def test_dashboard_chat_reasoning_only_is_empty_not_leaked(monkeypatch):
    payload = _chat_with(monkeypatch, "<think>only reasoning</think>")
    assert payload["ok"] is True
    assert payload["data"]["reply"] == ""


@pytest.mark.parametrize(
    "reply,expected",
    [
        ("<reasoning>x</reasoning>Hi.", "Hi."),
        ("Hi.</think>", "Hi."),
        ("", ""),
        (None, ""),
    ],
)
def test_public_reply_text_sink_values(monkeypatch, reply, expected):
    from jarvis.stages.reasoning import public_reply_text

    assert public_reply_text(reply) == expected