"""Live end-to-end tool-call test on the Splash profile (ADR criterion 4).

Runs a REAL tool-call round trip against the live Splash server (default
profile): system prompt + "remember that X" -> Splash emits OpenAI-format
tool_calls -> the repo's own run_tool_loop executes remember_fact ->
final text comes back. Runs only with JARVIS_LIVE_LLM=1; skips when the Splash
server is absent.

Memory writes go to a tmp dir, never ~/.jarvis.
"""

import json
import urllib.request

import pytest

import model_guard
from jarvis.memory import build_memory_service
from jarvis.stages import build_llm
from jarvis.stages.base import ChatMessage
from jarvis.tools import ToolRegistry, build_memory_tools, run_tool_loop

SPLASH_BASE = "http://127.0.0.1:8000/v1"


def _splash_up() -> bool:
    if not model_guard.live():
        return False
    try:
        with model_guard.model_ports(), urllib.request.urlopen(SPLASH_BASE + "/models", timeout=3):
            return True
    except Exception:
        return False


@pytest.fixture(autouse=True)
def _live_ports():
    with model_guard.model_ports():
        yield


@pytest.mark.skipif(not _splash_up(), reason="needs JARVIS_LIVE_LLM=1 and Splash on port 8000")
def test_live_tool_call_round_trip_on_splash_profile(make_cfg, tmp_path):
    cfg = make_cfg()
    profile = cfg.llm_profile("splash")
    llm = build_llm(profile)
    model_guard.require_local(llm)

    memory = build_memory_service(cfg.memory_cfg())
    assert memory is not None
    reg = ToolRegistry()
    for spec in build_memory_tools(memory):
        reg.register(spec)

    system = (
        "You are Jarvis, a concise voice assistant. When the user asks you "
        "to remember something, you MUST call the remember_fact tool."
    )
    messages = [
        ChatMessage(role="system", content=system),
        ChatMessage(role="user", content="Remember that my car is parked in bay 4."),
    ]
    reply, iterations = run_tool_loop(llm, reg, messages, max_iterations=5)

    assert iterations >= 1, "Splash did not emit a tool call"
    assert reply.text.strip(), "no final text after the tool loop"
    memory_md = (tmp_path / "memory" / "MEMORY.md").read_text()
    assert "bay 4" in memory_md.lower(), "remember_fact did not land in MEMORY.md"
    # The fact must be recallable through the FTS5 backend too.
    hits = memory.recall("car bay", k=3)
    assert hits and "bay 4" in hits[0].text.lower()


@pytest.mark.skipif(not _splash_up(), reason="needs JARVIS_LIVE_LLM=1 and Splash on port 8000")
def test_live_plain_chat_still_works_with_tools_enabled(make_cfg):
    """Regression: with a tools schema attached, plain chat still returns text."""
    cfg = make_cfg()
    llm = build_llm(cfg.llm_profile("splash"))
    model_guard.require_local(llm)
    messages = [
        ChatMessage(role="system", content="You are Jarvis. Answer in one short sentence."),
        ChatMessage(role="user", content="Say hello in one short sentence."),
    ]
    reply, iterations = run_tool_loop(llm, ToolRegistry(), messages, max_iterations=5)
    assert reply.text.strip()
    assert iterations == 0  # no tool needed for a greeting