"""N-1: a reply may only claim a reminder/schedule/memory write if the matching
tool ran OK in the same turn. Stub LLM claims without calling any tool."""

from jarvis.stages.base import ChatMessage, LlmReply, ToolCall
from jarvis.tools import (
    UNBACKED_CLAIM_FALLBACK,
    ToolRegistry,
    ToolSpec,
    action_honesty_line,
    claimed_action,
    run_tool_loop,
)

CLAIM = "Kal subah 9 baje meeting set kar deti hoon."


class StubLlm:
    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def complete(self, messages, tools=None):
        self.seen.append([m.content for m in messages])
        return self.replies.pop(0)


def _reg(result="reminder stored (id 1)"):
    reg = ToolRegistry()
    calls = []

    def add_reminder(text, fire_at):
        calls.append(text)
        return result

    reg.register(
        ToolSpec("add_reminder", "d", {"type": "object", "properties": {}}, add_reminder)
    )
    reg.register(
        ToolSpec("remember_fact", "d", {"type": "object", "properties": {}}, lambda fact: "remembered: x")
    )
    reg.calls = calls
    return reg


def test_claimed_action_detects_claims_not_questions():
    assert claimed_action(CLAIM) == "reminder"
    assert claimed_action("Done, I've set a reminder for 9 am.") == "reminder"
    assert claimed_action("Theek hai, main yaad rakhungi.") == "memory"
    assert claimed_action("I have saved that to my memory.") == "memory"
    assert claimed_action("रिमाइंडर सेट कर दूंगी।") == "reminder"
    assert claimed_action("Kya main reminder set kar dun?") is None
    assert claimed_action("Aapka meeting kal 9 baje hai.") is None
    assert claimed_action("It is sunny today.") is None


def test_claim_without_tool_gets_one_nudge_then_fallback():
    llm = StubLlm([LlmReply(text=CLAIM, model="m"), LlmReply(text=CLAIM, model="m")])
    reply, _ = run_tool_loop(llm, _reg(), [ChatMessage(role="user", content="remind me")])
    assert reply.text == UNBACKED_CLAIM_FALLBACK
    assert len(llm.seen) == 2  # one nudge round, no more
    assert any("add_reminder" in c for c in llm.seen[1])


def test_nudge_lets_the_model_actually_call_the_tool():
    reg = _reg()
    call = ToolCall(id="c1", name="add_reminder", arguments={"text": "meeting", "fire_at": "2026-12-17T09:00"})
    llm = StubLlm(
        [
            LlmReply(text=CLAIM, model="m"),
            LlmReply(text="", model="m", tool_calls=[call]),
            LlmReply(text=CLAIM, model="m"),
        ]
    )
    reply, _ = run_tool_loop(llm, reg, [ChatMessage(role="user", content="remind me")])
    assert reg.calls == ["meeting"]
    assert reply.text == CLAIM


def test_claim_after_tool_ran_is_untouched():
    reg = _reg()
    call = ToolCall(id="c1", name="add_reminder", arguments={"text": "m", "fire_at": "x"})
    llm = StubLlm([LlmReply(text="", model="m", tool_calls=[call]), LlmReply(text=CLAIM, model="m")])
    reply, _ = run_tool_loop(llm, reg, [ChatMessage(role="user", content="remind me")])
    assert reply.text == CLAIM and len(llm.seen) == 2


def test_failed_tool_does_not_back_a_claim():
    reg = _reg(result="error: fire_at is in the past")
    call = ToolCall(id="c1", name="add_reminder", arguments={"text": "m", "fire_at": "x"})
    llm = StubLlm(
        [
            LlmReply(text="", model="m", tool_calls=[call]),
            LlmReply(text=CLAIM, model="m"),
            LlmReply(text=CLAIM, model="m"),
        ]
    )
    reply, _ = run_tool_loop(llm, reg, [ChatMessage(role="user", content="remind me")])
    assert reply.text == UNBACKED_CLAIM_FALLBACK


def test_wrong_tool_does_not_back_claim():
    reg = _reg()
    call = ToolCall(id="c1", name="remember_fact", arguments={"fact": "x"})
    llm = StubLlm(
        [
            LlmReply(text="", model="m", tool_calls=[call]),
            LlmReply(text=CLAIM, model="m"),
            LlmReply(text=CLAIM, model="m"),
        ]
    )
    reply, _ = run_tool_loop(llm, reg, [ChatMessage(role="user", content="x")])
    assert reply.text == UNBACKED_CLAIM_FALLBACK


def test_honesty_line_mentions_tools():
    with_tools = action_honesty_line(True)
    assert "add_reminder" in with_tools and "remember_fact" in with_tools
    assert "cannot" in action_honesty_line(False).lower()
