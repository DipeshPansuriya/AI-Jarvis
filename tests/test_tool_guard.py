"""Row 2363 H1: tool-loop guard and rate limiter (crosscheck item 11).

No network, no audio: a scripted fake LLM and a counting tool.
"""

import pytest

from jarvis.stages.base import ChatMessage, LlmReply, ToolCall
from jarvis.tool_guard import LoopGuard, RateLimiter
from jarvis.tools import ToolRegistry, ToolSpec, build_tool_registry, run_tool_loop


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def _noop(name="ping", result="pong", counter=None):
    def handler(**kw):
        if counter is not None:
            counter.append(kw)
        return result

    return ToolSpec(name=name, description="d", parameters={"type": "object", "properties": {}}, handler=handler)


# ---------- LoopGuard ----------


def test_loop_guard_trips_on_nth_identical_call_and_result():
    tracker = LoopGuard(max_repeats=3).tracker()
    assert tracker.record("t", {"a": 1}, "r") is False
    assert tracker.record("t", {"a": 1}, "r") is False
    assert tracker.record("t", {"a": 1}, "r") is True


def test_loop_guard_argument_order_does_not_hide_a_loop():
    tracker = LoopGuard(max_repeats=2).tracker()
    tracker.record("t", {"a": 1, "b": 2}, "r")
    assert tracker.record("t", {"b": 2, "a": 1}, "r") is True


def test_loop_guard_changed_result_or_args_is_progress():
    tracker = LoopGuard(max_repeats=3).tracker()
    for i in range(10):
        assert tracker.record("t", {"a": 1}, f"r{i}") is False  # result differs each time
    for i in range(10):
        assert tracker.record("t", {"a": i}, "same") is False  # args differ each time


def test_loop_guard_trackers_are_per_turn():
    guard = LoopGuard(max_repeats=2)
    first = guard.tracker()
    first.record("t", {}, "r")
    assert guard.tracker().record("t", {}, "r") is False


def test_loop_guard_from_config_and_disable():
    assert LoopGuard.from_config(None).max_repeats == 3
    assert LoopGuard.from_config({"max_repeats": 5}).max_repeats == 5
    assert LoopGuard.from_config({"enabled": False}) is None
    assert LoopGuard.from_config({"max_repeats": "bad"}).max_repeats == 3
    assert LoopGuard.from_config({"max_repeats": 1}).max_repeats == 2  # floor: 1 would trip every call


class _RepeatLlm:
    name = "stub"

    def __init__(self):
        self.calls = 0
        self.last_msgs = None

    def complete(self, messages, tools=None):
        self.calls += 1
        self.last_msgs = list(messages)
        if tools is None:
            return LlmReply(text="stopped and answering", model="stub")
        return LlmReply(text="", model="stub", tool_calls=[ToolCall(id=f"c{self.calls}", name="ping", arguments={"q": 1})])


def test_run_tool_loop_stops_on_repeat_and_forces_final_answer():
    ran = []
    reg = ToolRegistry()
    reg.register(_noop(counter=ran))
    reg.loop_guard = LoopGuard(max_repeats=3)
    llm = _RepeatLlm()
    reply, iterations = run_tool_loop(llm, reg, [ChatMessage(role="user", content="go")], max_iterations=10)
    assert len(ran) == 3  # third identical call+result trips it; nothing runs after
    assert iterations == 3
    assert reply.text == "stopped and answering"
    assert llm.calls == 4  # 3 tool turns + 1 forced no-tools turn, well under max_iterations=10
    assert any("repeat" in (m.content or "").lower() for m in llm.last_msgs if m.role == "user")


def test_registry_without_guard_keeps_old_behaviour():
    ran = []
    reg = ToolRegistry()
    reg.register(_noop(counter=ran))
    reply, iterations = run_tool_loop(_RepeatLlm(), reg, [ChatMessage(role="user", content="go")], max_iterations=5)
    assert iterations == 5 and len(ran) == 5


# ---------- RateLimiter ----------


def test_rate_limiter_global_window_and_recovery():
    clock = Clock()
    rl = RateLimiter(global_per_window=3, window_s=60, clock=clock)
    assert [rl.check("a") for _ in range(3)] == [None, None, None]
    assert "global" in rl.check("b")
    clock.now += 61
    assert rl.check("b") is None


def test_rate_limiter_per_tool_limit_does_not_block_other_tools():
    clock = Clock()
    rl = RateLimiter(per_tool_per_window={"slow": 1}, window_s=60, clock=clock)
    assert rl.check("slow") is None
    msg = rl.check("slow")
    assert msg and "slow" in msg
    assert rl.check("fast") is None


def test_rate_limiter_denied_call_is_not_counted():
    clock = Clock()
    rl = RateLimiter(global_per_window=1, window_s=60, clock=clock)
    assert rl.check("a") is None
    for _ in range(5):
        assert rl.check("a") is not None
    clock.now += 61
    assert rl.check("a") is None  # one old hit expired; denied ones did not extend the window


def test_rate_limiter_from_config_defaults_generous_and_disable():
    assert RateLimiter.from_config({"enabled": False}) is None
    rl = RateLimiter.from_config(None)
    assert all(rl.check("x") is None for _ in range(20))
    rl = RateLimiter.from_config({"global_per_min": 2, "per_tool_per_min": {"file_write": 1}})
    assert rl.check("file_write") is None
    assert rl.check("file_write") is not None


def test_registry_execute_applies_rate_limit_as_error_string_without_running_tool():
    ran = []
    reg = ToolRegistry()
    reg.register(_noop(counter=ran))
    reg.rate_limiter = RateLimiter(global_per_window=2, window_s=60, clock=Clock())
    assert reg.execute("ping", {}) == "pong"
    assert reg.execute("ping", {}) == "pong"
    out = reg.execute("ping", {})
    assert out.startswith("error") and "rate limit" in out
    assert len(ran) == 2


def test_build_tool_registry_attaches_guard_and_limiter_from_config(tmp_path):
    cfg = {"sandbox_dir": str(tmp_path), "loop_guard": {"max_repeats": 4}, "rate_limit": {"global_per_min": 7}}
    reg = build_tool_registry(cfg, plugin_providers=())
    assert reg.loop_guard.max_repeats == 4
    assert reg.rate_limiter.global_per_window == 7
    off = build_tool_registry({"sandbox_dir": str(tmp_path), "loop_guard": {"enabled": False}, "rate_limit": {"enabled": False}}, plugin_providers=())
    assert off.loop_guard is None and off.rate_limiter is None
