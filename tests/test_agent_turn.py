"""Row 2597: one agent brain for typed chat (pure function, no Qt).

The text lane must run the same loop as the voice lane: model -> tool call ->
registry.execute (with the window's confirm dispatcher) -> model -> answer,
with memory recall in the prompt. These tests drive that with injected fakes.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from jarvis.agent_turn import TurnCancelled, run_text_turn
from jarvis.stages.base import ChatMessage, LlmReply, ToolCall
from jarvis.tools import ToolRegistry, ToolSpec


class ScriptedLlm:
    """Returns queued replies; records what the model was asked and with which tools."""

    name = "scripted"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []  # (messages, tools)

    def complete(self, messages, tools=None, **kwargs):  # noqa: A002 - mirror the llm API
        self.calls.append((list(messages), tools))
        if not self.replies:
            return LlmReply(text="no scripted reply", model="scripted")
        return self.replies.pop(0)


class ConfirmSpyRegistry(ToolRegistry):
    """A confirm-gated tool that asks ``registry.confirm`` at call time, like calendar."""

    def __init__(self, confirm):
        super().__init__()
        self.confirm = confirm
        self.confirmed = []
        self.executed = []

        def assign_team(team=None, **_kwargs):
            ok = bool(self.confirm("team_assign", f"assign to {team}"))
            self.confirmed.append((team, ok))
            if not ok:
                return "error: the user declined the confirmation"
            self.executed.append(team)
            return f"assigned to {team}"

        self.register(
            ToolSpec(
                name="team_assign",
                description="Assign a team task (needs confirmation).",
                parameters={"type": "object", "properties": {"team": {"type": "string"}}},
                handler=assign_team,
                read_only=False,
            )
        )


class FakeMemory:
    def __init__(self, facts, block="USER FACTS:\n- prefers short answers"):
        self.facts = list(facts)
        self.block = block
        self.recalls = []

    def prompt_block(self):
        return self.block

    def recall(self, query, k=5):
        self.recalls.append((query, k))
        return [SimpleNamespace(text=text) for text in self.facts[:k]]


def _reply(text="", **kwargs):
    return LlmReply(text=text, model="scripted", **kwargs)


def test_tool_call_runs_the_registry_and_renders_the_reply():
    confirmed = []
    registry = ConfirmSpyRegistry(lambda action, detail: confirmed.append((action, detail)) or True)
    llm = ScriptedLlm(
        [
            _reply(tool_calls=[ToolCall(id="c1", name="team_assign", arguments={"team": "backend"})]),
            _reply("Assigned the migration to backend."),
        ]
    )
    deltas = []
    reply = run_text_turn(
        llm=llm,
        registry=registry,
        user_text="assign the migration to backend",
        system_prompt="You are Jarvis.",
        delta=deltas.append,
    )
    assert reply == "Assigned the migration to backend."
    assert registry.executed == ["backend"]
    # The window's confirm dispatcher was asked before the write happened.
    assert confirmed == [("team_assign", "assign to backend")]
    # One bubble's worth of deltas, exactly the final text.
    assert "".join(deltas) == reply
    # The model was given the tool schema on the tool round (OpenAI shape).
    first_tools = llm.calls[0][1] or []
    names = [
        (item.get("function") or {}).get("name") or item.get("name")
        for item in first_tools
    ]
    assert "team_assign" in names
    # ...and the tool result came back before the final answer.
    second = llm.calls[1][0]
    assert any(m.role == "tool" and "assigned to backend" in m.content for m in second)


def test_confirm_declined_never_executes_the_tool():
    registry = ConfirmSpyRegistry(lambda action, detail: False)
    llm = ScriptedLlm(
        [
            _reply(tool_calls=[ToolCall(id="c1", name="team_assign", arguments={"team": "infra"})]),
            _reply("I could not assign that - it needs your OK."),
        ]
    )
    reply = run_text_turn(
        llm=llm, registry=registry, user_text="assign to infra", system_prompt="sys"
    )
    assert registry.executed == []
    assert registry.confirmed == [("infra", False)]
    assert "could not assign" in reply


def test_memory_recall_and_prompt_block_reach_the_model():
    memory = FakeMemory(["likes tea", "works on backend"], block="USER FACTS:\n- prefers short answers")
    llm = ScriptedLlm([_reply("Noted.")])
    run_text_turn(
        llm=llm,
        registry=None,
        user_text="what do I like?",
        system_prompt="You are Jarvis.",
        memory=memory,
    )
    system = llm.calls[0][0][0].content
    assert "USER FACTS" in system
    assert "prefers short answers" in system
    assert "likes tea" in system
    assert "works on backend" in system
    assert memory.recalls and memory.recalls[0][0] == "what do I like?"


def test_no_registry_runs_a_plain_turn_with_tools_off():
    llm = ScriptedLlm([_reply("Just words, no tools.")])
    deltas = []
    reply = run_text_turn(
        llm=llm, registry=None, user_text="hello", system_prompt="sys", delta=deltas.append
    )
    assert reply == "Just words, no tools."
    assert "".join(deltas) == reply
    assert llm.calls[0][1] == []  # no tools advertised
    assert all(m.role == "system" or m.role == "user" for m in llm.calls[0][0])


def test_cancel_raises_turn_cancelled_between_rounds():
    llm = ScriptedLlm(
        [
            _reply(tool_calls=[ToolCall(id="c1", name="team_assign", arguments={"team": "x"})]),
            _reply("done"),
        ]
    )
    registry = ConfirmSpyRegistry(lambda action, detail: True)
    checks = {"n": 0}

    def is_cancelled():
        checks["n"] += 1
        return checks["n"] >= 4  # stop before the second model call

    with pytest.raises(TurnCancelled):
        run_text_turn(
            llm=llm,
            registry=registry,
            user_text="assign",
            system_prompt="sys",
            is_cancelled=is_cancelled,
        )
    assert registry.executed == ["x"]  # the tool ran once before the stop was seen


def test_unbacked_memory_claim_is_not_spoken():
    from jarvis.tools import UNBACKED_CLAIM_FALLBACK

    llm = ScriptedLlm([_reply("Done - I've remembered that.")])
    reply = run_text_turn(
        llm=llm, registry=None, user_text="remember this", system_prompt="sys"
    )
    assert reply == UNBACKED_CLAIM_FALLBACK


def test_history_is_passed_as_prior_messages():
    llm = ScriptedLlm([_reply("Sure.")])
    run_text_turn(
        llm=llm,
        registry=None,
        user_text="and now?",
        system_prompt="sys",
        history=[ChatMessage(role="user", content="earlier"), ChatMessage(role="assistant", content="hi")],
    )
    roles = [m.role for m in llm.calls[0][0]]
    assert roles == ["system", "user", "assistant", "user"]

# -- review 2026-12-24, H7: stopped tool loops still end in an answer ------------


def _note_call(i):
    return _reply(tool_calls=[ToolCall(id=f"c{i}", name="note", arguments={})])


def _note_registry(ran):
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            name="note",
            description="Write a note.",
            parameters={"type": "object", "properties": {}},
            handler=lambda: ran.append(1) or "noted",
        )
    )
    return registry


def test_h7_iteration_cap_makes_one_final_call_without_tools():
    ran = []
    llm = ScriptedLlm([_note_call(1), _note_call(2), _reply("The note is written.")])
    reply = run_text_turn(llm=llm, registry=_note_registry(ran), user_text="note it", max_iterations=2)
    assert reply == "The note is written."
    assert len(llm.calls) == 3 and not llm.calls[-1][1]


def test_h7_repeated_call_stops_the_tools_and_answers():
    from jarvis.tool_guard import LoopGuard

    ran = []
    registry = _note_registry(ran)
    registry.loop_guard = LoopGuard.from_config(None)

    class Repeater(ScriptedLlm):
        def complete(self, messages, tools=None, **kwargs):  # noqa: A002
            self.calls.append((list(messages), tools))
            return _note_call(len(self.calls)) if tools else _reply("Noted once, stopping there.")

    llm = Repeater([])
    reply = run_text_turn(llm=llm, registry=registry, user_text="note it", max_iterations=10)
    assert reply == "Noted once, stopping there."
    assert len(ran) < 10 and not llm.calls[-1][1]


def test_h7_the_final_call_cannot_claim_a_write_that_never_ran():
    from jarvis.tools import UNBACKED_CLAIM_FALLBACK, claimed_action

    claim = "I've saved that to memory."
    assert claimed_action(claim) is not None
    llm = ScriptedLlm([_note_call(1), _reply(claim)])
    reply = run_text_turn(llm=llm, registry=_note_registry([]), user_text="x", max_iterations=1)
    assert reply == UNBACKED_CLAIM_FALLBACK


# -- review 2026-12-24, L2: the plain stream is live, stoppable and not silent ---


class StreamingLlm(ScriptedLlm):
    def __init__(self, chunks, replies=()):
        super().__init__(replies)
        self.chunks = chunks
        self.log = []

    def stream(self, messages):
        for chunk in self.chunks:
            if isinstance(chunk, Exception):
                raise chunk
            self.log.append(("model", chunk))
            yield chunk


def test_l2_each_sentence_reaches_the_screen_before_the_stream_ends():
    llm = StreamingLlm(["Hello there. ", "Second ", "sentence."])
    reply = run_text_turn(
        llm=llm, registry=None, user_text="hi", delta=lambda t: llm.log.append(("screen", t))
    )
    assert reply == "Hello there. Second sentence."
    assert llm.log.index(("screen", "Hello there. ")) < llm.log.index(("model", "Second "))


def test_l2_stop_ends_the_stream():
    llm = StreamingLlm(["One. ", "Two. ", "Three."])
    seen = []
    with pytest.raises(TurnCancelled):
        run_text_turn(
            llm=llm, registry=None, user_text="hi", delta=seen.append, is_cancelled=lambda: bool(seen)
        )
    assert seen == ["One. "] and ("model", "Three.") not in llm.log


def test_l2_a_stream_error_is_not_swallowed():
    from jarvis.agent_turn import AgentTurnError

    llm = StreamingLlm(["One. ", RuntimeError("connection reset")])
    with pytest.raises(AgentTurnError, match="connection reset"):
        run_text_turn(llm=llm, registry=None, user_text="hi")
    # Nothing shown yet: the buffered call still gets its chance.
    llm = StreamingLlm([RuntimeError("no streaming")], [_reply("Buffered answer.")])
    assert run_text_turn(llm=llm, registry=None, user_text="hi") == "Buffered answer."


def test_l2_a_streamed_unbacked_claim_is_not_shown():
    from jarvis.tools import UNBACKED_CLAIM_FALLBACK

    seen = []
    llm = StreamingLlm(["I've saved that ", "to memory."])
    reply = run_text_turn(llm=llm, registry=None, user_text="save it", delta=seen.append)
    assert reply == UNBACKED_CLAIM_FALLBACK and "".join(seen) == UNBACKED_CLAIM_FALLBACK
