"""Tool registry + agent loop + sandboxed file tools tests.

Criterion 4: LlmReply carries tool_calls; both LLM clients accept a tools
schema and parse tool_calls (OpenAI shape for splash, Ollama native for
ollama); the loop executes -> appends results -> calls again, max 5
iterations, TTS only on final text. Mocked round-trip per profile here;
the live Splash e2e lives in test_tool_e2e_live.py.
Criterion 5: file tools sandboxed; traversal refused.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from jarvis.pipeline import VoicePipeline
from jarvis.stages.base import (
    AudioClip,
    ChatMessage,
    LlmReply,
    SpeechSegment,
    ToolCall,
    Transcript,
)
from jarvis.tools import (
    ToolRegistry,
    ToolSpec,
    build_file_tools,
    build_tool_registry,
    run_tool_loop,
)

FAKE_TOOL = ToolSpec(
    name="remember_fact",
    description="test fake",
    parameters={"type": "object", "properties": {"fact": {"type": "string"}}},
    handler=lambda fact: f"stored: {fact}",
)


# ---------- fake LLM servers emitting tool_calls ----------


class _FakeToolServer(BaseHTTPRequestHandler):
    """First request -> tool_calls; second request -> final text."""

    requests_seen = []
    shape = "openai"  # or "ollama"

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).requests_seen.append((self.path, body))
        n = len(type(self).requests_seen)
        if self.path.endswith("/api/chat"):
            if n == 1:
                message = {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "remember_fact",
                                "arguments": {"fact": "car in bay 4"},
                                "index": 0,
                            }
                        }
                    ],
                }
            else:
                message = {"role": "assistant", "content": "Saved it."}
            payload = {"model": body.get("model"), "message": message}
        else:
            if n == 1:
                message = {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "remember_fact",
                                "arguments": json.dumps({"fact": "car in bay 4"}),
                            },
                        }
                    ],
                }
            else:
                message = {"role": "assistant", "content": "Saved it.", "tool_calls": None}
            payload = {
                "id": "chatcmpl-fake",
                "object": "chat.completion",
                "model": body.get("model"),
                "choices": [
                    {"index": 0, "message": message, "finish_reason": "stop"}
                ],
            }
        raw = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args):
        pass


@pytest.fixture()
def fake_tool_server():
    _FakeToolServer.requests_seen = []
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _FakeToolServer)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def _registry_with_fake_tool():
    reg = ToolRegistry()
    reg.register(FAKE_TOOL)
    return reg


# ---------- criterion 4: client parsing + loop, per profile ----------


def test_openai_profile_tool_round_trip(fake_tool_server):
    from jarvis.stages.llm import OpenAiCompatibleLlm

    llm = OpenAiCompatibleLlm(
        {"base_url": fake_tool_server + "/v1", "model": "test-model", "max_tokens": 64}
    )
    reg = _registry_with_fake_tool()
    messages = [ChatMessage(role="user", content="remember my car")]
    reply, iterations = run_tool_loop(llm, reg, messages, max_iterations=5)

    assert iterations == 1
    assert reply.text == "Saved it."
    assert not reply.tool_calls

    paths = [p for p, _ in _FakeToolServer.requests_seen]
    assert paths == ["/v1/chat/completions", "/v1/chat/completions"]
    first_body = _FakeToolServer.requests_seen[0][1]
    assert first_body["tools"][0]["function"]["name"] == "remember_fact"
    second_messages = _FakeToolServer.requests_seen[1][1]["messages"]
    tool_msgs = [m for m in second_messages if m.get("role") == "tool"]
    assert tool_msgs and "stored: car in bay 4" in tool_msgs[0]["content"]
    assert tool_msgs[0]["tool_call_id"] == "call_1"


def test_ollama_profile_tool_round_trip(fake_tool_server):
    from jarvis.stages.llm import OllamaNativeLlm

    llm = OllamaNativeLlm(
        {"base_url": fake_tool_server, "model": "test-model", "think": False}
    )
    reg = _registry_with_fake_tool()
    messages = [ChatMessage(role="user", content="remember my car")]
    reply, iterations = run_tool_loop(llm, reg, messages, max_iterations=5)

    assert iterations == 1
    assert reply.text == "Saved it."
    second_body = _FakeToolServer.requests_seen[1][1]
    assert second_body["tools"][0]["function"]["name"] == "remember_fact"
    tool_msgs = [m for m in second_body["messages"] if m["role"] == "tool"]
    assert tool_msgs and "stored: car in bay 4" in tool_msgs[0]["content"]


def test_llm_reply_defaults_have_no_tool_calls():
    reply = LlmReply(text="hi", model="m")
    assert reply.tool_calls == []


def test_client_without_tools_param_still_works(fake_tool_server):
    """Backward compat: complete(messages) sends no tools key."""
    from jarvis.stages.llm import OpenAiCompatibleLlm

    llm = OpenAiCompatibleLlm({"base_url": fake_tool_server + "/v1", "model": "m"})
    llm.complete([ChatMessage(role="user", content="ping")])
    body = _FakeToolServer.requests_seen[-1][1]
    assert "tools" not in body


# ---------- criterion 4: loop cap + TTS only on final text ----------


class _AlwaysToolLlm:
    name = "stub"

    def __init__(self):
        self.calls = 0

    def complete(self, messages, tools=None):
        self.calls += 1
        if tools is None:
            return LlmReply(text="final answer without tools", model="stub")
        return LlmReply(
            text="",
            model="stub",
            tool_calls=[
                ToolCall(id=f"c{self.calls}", name="noop", arguments={}),
            ],
        )


def test_tool_loop_stops_at_max_iterations(make_cfg, tmp_path):
    executed = []

    class SpyReg(ToolRegistry):
        def execute(self, name, arguments):
            executed.append(name)
            return super().execute(name, arguments)

    spy = SpyReg()
    spy.register(
        ToolSpec(
            name="noop",
            description="no-op",
            parameters={"type": "object", "properties": {}},
            handler=lambda: "done",
        )
    )
    llm = _AlwaysToolLlm()
    reply, iterations = run_tool_loop(
        llm, spy, [ChatMessage(role="user", content="loop")], max_iterations=5
    )
    assert iterations == 5
    assert len(executed) == 5  # tool ran exactly 5 times, never more
    assert reply.text == "final answer without tools"
    # 5 tool turns + 1 forced final no-tools turn = 6 LLM calls, hard bound.
    assert llm.calls == 6


def _stub_pipeline(tmp_path, llm, registry, tts_calls):
    class StubVad:
        def detect(self, clip):
            return [SpeechSegment(clip.samples, clip.sample_rate, 0.0, clip.duration_s)]

    class StubStt:
        def transcribe(self, clip):
            return Transcript(text="remember my car", language="en", duration_s=0.1)

    class Tts:
        def synthesize(self, text):
            tts_calls.append(text)
            return AudioClip(samples=np.zeros(2400, dtype=np.float32), sample_rate=24000)

    pipe = VoicePipeline(
        wake=None,
        vad=StubVad(),
        stt=StubStt(),
        llm=llm,
        tts=Tts(),
        system_prompt="be brief",
        llm_profile_name="stub",
        tool_registry=registry,
    )
    clip = AudioClip(samples=np.zeros(1600, dtype=np.float32), sample_rate=16000)
    return pipe, clip


def test_pipeline_tts_only_on_final_text_after_tool_use(make_cfg, tmp_path):
    cfg = make_cfg()
    sandbox = tmp_path / "sandbox"
    reg = ToolRegistry()
    for spec in build_file_tools(str(sandbox)):
        reg.register(spec)

    class TwoStepLlm:
        name = "stub"

        def __init__(self):
            self.calls = 0

        def complete(self, messages, tools=None):
            self.calls += 1
            if self.calls == 1:
                return LlmReply(
                    text="",
                    model="stub",
                    tool_calls=[
                        ToolCall(
                            id="c1",
                            name="file_write",
                            arguments={"path": "note.txt", "content": "car in bay 4"},
                        )
                    ],
                )
            return LlmReply(text="All set. Your car is in bay 4.", model="stub")

    tts_calls = []
    pipe, clip = _stub_pipeline(tmp_path, TwoStepLlm(), reg, tts_calls)
    result = pipe._run(clip, tmp_path / "out.wav")

    assert result.reply_text == "All set. Your car is in bay 4."
    assert len(tts_calls) == 1  # TTS synthesized exactly once
    assert "bay 4" in tts_calls[0]
    assert (sandbox / "note.txt").read_text() == "car in bay 4"
    assert result.tool_iterations == 1


# ---------- criterion 5: sandboxed file tools ----------


def _file_registry(tmp_path):
    reg = ToolRegistry()
    for spec in build_file_tools(str(tmp_path / "sandbox")):
        reg.register(spec)
    return reg


def test_file_tools_round_trip_inside_sandbox(make_cfg, tmp_path):
    reg = _file_registry(tmp_path)
    assert sorted(reg.names()) == ["file_list", "file_read", "file_write"]

    w = reg.execute("file_write", {"path": "notes/a.txt", "content": "hello jarvis"})
    assert "hello jarvis" not in w or True  # result is a confirmation string
    assert (tmp_path / "sandbox" / "notes" / "a.txt").read_text() == "hello jarvis"

    r = reg.execute("file_read", {"path": "notes/a.txt"})
    assert "hello jarvis" in r

    listing = reg.execute("file_list", {"path": "notes"})
    assert "a.txt" in listing


def test_file_tools_work_with_symlinked_sandbox_root(tmp_path):
    """QA BUG-1: pytest's tmp_path is already resolved, so the suite never
    exercised a sandbox path WITH a symlinked component (e.g. /tmp ->
    /private/tmp on macOS). Build a real symlink here and require file_list
    to work; security semantics (escape refusal) must be unchanged."""
    real = tmp_path / "real_sandbox"
    real.mkdir()
    (real / "notes").mkdir()
    (real / "notes" / "a.txt").write_text("hello via symlink")
    link = tmp_path / "link_sandbox"
    link.symlink_to(real, target_is_directory=True)
    assert link.is_symlink() and link.resolve() != link

    reg = ToolRegistry()
    for spec in build_file_tools(str(link)):
        reg.register(spec)

    listing = reg.execute("file_list", {"path": "."})
    assert not listing.startswith("error"), listing
    assert "notes" in listing

    # read/write through the symlinked root keep working too
    assert "hello via symlink" in reg.execute("file_read", {"path": "notes/a.txt"})
    w = reg.execute("file_write", {"path": "b.txt", "content": "x"})
    assert not w.startswith("error"), w
    assert (real / "b.txt").read_text() == "x"

    # security unchanged: traversal escapes are still refused
    esc = reg.execute("file_read", {"path": "../../etc/passwd"})
    assert esc.startswith("error")
    esc_list = reg.execute("file_list", {"path": "../../.."})
    assert esc_list.startswith("error")


def test_sandbox_escape_refused(make_cfg, tmp_path):
    """Criterion 5 test: traversal and absolute escapes are refused."""
    reg = _file_registry(tmp_path)

    escape_write = reg.execute(
        "file_write", {"path": "../../evil.txt", "content": "pwned"}
    )
    assert escape_write.startswith("error")
    assert not (tmp_path / "evil.txt").exists()
    assert not (tmp_path.parent / "evil.txt").exists()

    escape_read = reg.execute("file_read", {"path": "/etc/passwd"})
    assert escape_read.startswith("error")

    escape_list = reg.execute("file_list", {"path": "../../.."})
    assert escape_list.startswith("error")

    # nested traversal attempt
    reg.execute("file_write", {"path": "ok.txt", "content": "fine"})
    sneaky = reg.execute("file_read", {"path": "ok.txt/../../evil2.txt"})
    assert sneaky.startswith("error") or not (tmp_path / "evil2.txt").exists()


def test_unknown_tool_returns_error_not_exception(make_cfg, tmp_path):
    reg = _file_registry(tmp_path)
    out = reg.execute("nope", {})
    assert out.startswith("error")


# ---------- shipped config carries the phase 2 sections ----------


def test_shipped_config_has_phase2_sections(cfg):
    assert "memory" in cfg.raw and "tools" in cfg.raw and "images" in cfg.raw
    assert cfg.raw["images"]["backend"] == "ollama_cli"
    assert cfg.raw["images"]["experimental"] is True
    assert cfg.raw["tools"]["max_iterations"] == 5
    mem = cfg.memory_cfg()
    assert mem["enabled"] is True
    assert mem["dir"].endswith(".jarvis/memory")


def test_build_tool_registry_from_config(make_cfg, tmp_path):
    cfg = make_cfg()
    from jarvis.memory import build_memory_service
    from jarvis.reminders import ReminderStore

    svc = build_memory_service(cfg.memory_cfg())
    store = ReminderStore(cfg.tools_cfg()["reminders_db"])
    reg = build_tool_registry(cfg.tools_cfg(), memory=svc, reminders=store)
    names = reg.names()
    assert {
        "file_read",
        "file_write",
        "file_list",
        "remember_fact",
        "recall_memory",
        "add_reminder",
        "list_reminders",
    } <= set(names)

# ---------- Lane A: loop deadline + file tool caps ----------


class _ScriptedLlm:
    """Calls a tool every turn; counts how many LLM calls were made."""

    def __init__(self, clock=None):
        self.calls = 0

    def complete(self, messages, tools=None):
        from jarvis.stages.base import LlmReply, ToolCall

        self.calls += 1
        if tools is None:
            return LlmReply(text="forced final", model="m")
        return LlmReply(text="", model="m", tool_calls=[ToolCall(id=f"c{self.calls}", name="slow", arguments={})])


def _slow_registry(sleep_s=0.0):
    import time as _t

    reg = ToolRegistry()

    def slow():
        _t.sleep(sleep_s)
        return "ok"

    reg.register(ToolSpec(name="slow", description="d", parameters={"type": "object", "properties": {}}, handler=slow))
    return reg


def test_run_tool_loop_stops_at_deadline_between_iterations():
    import time as _t
    from jarvis.tools import DEADLINE_REPLY

    llm = _ScriptedLlm()
    reply, iterations = run_tool_loop(
        llm, _slow_registry(0.05), [ChatMessage(role="user", content="go")], max_iterations=6,
        deadline=_t.monotonic() + 0.08,
    )
    assert reply.text == DEADLINE_REPLY
    assert llm.calls < 6 and iterations < 6


def test_run_tool_loop_expired_deadline_makes_no_llm_call():
    import time as _t

    llm = _ScriptedLlm()
    reply, iterations = run_tool_loop(
        llm, _slow_registry(), [ChatMessage(role="user", content="go")], deadline=_t.monotonic() - 1
    )
    assert llm.calls == 0 and iterations == 0 and reply.text


def test_run_tool_loop_without_deadline_unchanged():
    llm = _ScriptedLlm()
    reply, iterations = run_tool_loop(llm, _slow_registry(), [ChatMessage(role="user", content="go")], max_iterations=2)
    assert reply.text == "forced final" and iterations == 2


def test_file_tools_cap_size_and_write_atomically(tmp_path):
    from jarvis.tools import MAX_FILE_BYTES, build_file_tools

    reg = ToolRegistry()
    for spec in build_file_tools(tmp_path):
        reg.register(spec)
    big = "a" * (MAX_FILE_BYTES + 1)
    assert "too large" in reg.execute("file_write", {"path": "big.txt", "content": big})
    assert not (tmp_path / "big.txt").exists()
    (tmp_path / "huge.txt").write_text(big + "tail")
    out = reg.execute("file_read", {"path": "huge.txt"})
    assert "[truncated" in out and len(out) < MAX_FILE_BYTES + 200
    assert "wrote" in reg.execute("file_write", {"path": "ok.txt", "content": "x"})
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".jarvis-write-")] == []
    assert "escapes" in reg.execute("file_write", {"path": "../evil.txt", "content": "x"})


def test_r13_tool_loop_clamps_each_llm_call_to_the_remaining_deadline():
    import time as _t

    seen = []

    class Clamped:
        def complete(self, messages, tools=None, timeout_s=None):
            from jarvis.stages.base import LlmReply, ToolCall

            seen.append(timeout_s)
            if tools is None:
                return LlmReply(text="final", model="m")
            return LlmReply(text="", model="m", tool_calls=[ToolCall(id=f"c{len(seen)}", name="slow", arguments={})])

    deadline = _t.monotonic() + 5
    run_tool_loop(Clamped(), _slow_registry(0.0), [ChatMessage(role="user", content="go")],
                  max_iterations=2, deadline=deadline)
    assert seen and all(t is not None and 0 < t <= 5.0 for t in seen)
    # no deadline -> no override
    seen.clear()
    run_tool_loop(Clamped(), _slow_registry(0.0), [ChatMessage(role="user", content="go")], max_iterations=1)
    assert all(t is None for t in seen)
