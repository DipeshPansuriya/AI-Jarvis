"""LLM stage smoke: both HTTP clients against a local fake server.
Hermetic (no network); live-server proof lives in test_pipeline_e2e.py."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from jarvis.stages.base import ChatMessage
from jarvis.stages.llm import LlmError, OllamaNativeLlm, OpenAiCompatibleLlm

REQUESTS = []
_STREAM_FAIL = {"truncate": False, "ollama_error": False}  # test-controlled mid-stream failures
_OVERRIDES = {"complete": None, "stream": None}  # test-controlled replies


@pytest.fixture(autouse=True)
def _reset_llm_overrides():
    _OVERRIDES["complete"] = None
    _OVERRIDES["stream"] = None
    yield
    _OVERRIDES["complete"] = None
    _OVERRIDES["stream"] = None


def _default_events() -> list[dict]:
    return [{"content": c} for c in ["Hello, ", "how ", "are", " you?"]]


def _sse_events(chunks: list[str]):
    """OpenAI SSE: one data event per delta, [DONE] to terminate."""
    for c in chunks:
        yield "data: " + json.dumps({"choices": [{"delta": {"content": c}, "index": 0}]}) + "\n\n"
    yield "data: [DONE]\n\n"


def _ndjson_events(chunks: list[str], error: str | None = None):
    """Ollama native stream: one JSON object per line, done:true to end."""
    for c in chunks:
        yield json.dumps({"model": "test-model", "message": {"role": "assistant", "content": c}, "done": False}) + "\n"
    if error:
        yield json.dumps({"error": error}) + "\n"
    else:
        yield json.dumps({"model": "test-model", "message": {"role": "assistant", "content": ""}, "done": True}) + "\n"


class _FakeLlmServer(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        REQUESTS.append((self.path, body))
        if body.get("stream"):
            chunks = ["Hello, ", "how ", "are", " you?"]
            if _STREAM_FAIL["truncate"] and self.path.endswith("/chat/completions"):
                # 200 + one SSE event, then cut the connection mid-stream
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(("data: " + json.dumps({"choices": [{"delta": {"content": "First"}}]}) + "\n\n").encode())
                self.wfile.flush()
                self.close_connection = True
                self.connection.close()
                return
            if self.path.endswith("/api/chat"):
                if _STREAM_FAIL["ollama_error"]:
                    payload = "".join(_ndjson_events(["Hello, "], error="boom"))
                else:
                    events = _OVERRIDES["stream"] or _default_events()
                    lines = []
                    for i, event in enumerate(events):
                        message = {"role": "assistant", "content": event.get("content", "")}
                        message.update(event.get("fields", {}))
                        lines.append(
                            json.dumps(
                                {
                                    "model": "test-model",
                                    "message": message,
                                    "done": i == len(events) - 1,
                                }
                            )
                            + "\n"
                        )
                    payload = "".join(lines)
            else:
                events = _OVERRIDES["stream"] or _default_events()
                parts = []
                for event in events:
                    delta = {"content": event.get("content", "")}
                    delta.update(event.get("fields", {}))
                    parts.append(
                        "data: "
                        + json.dumps({"choices": [{"delta": delta, "index": 0}]})
                        + "\n\n"
                    )
                parts.append("data: [DONE]\n\n")
                payload = "".join(parts)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(payload.encode())
            self.wfile.flush()
            return
        if self.path.endswith("/api/chat"):  # ollama native shape
            message = _OVERRIDES["complete"] or {"role": "assistant", "content": "PONG"}
            payload = {"model": body.get("model"), "message": message}
        else:  # OpenAI chat completions shape (ollama /v1 and splash alike)
            message = _OVERRIDES["complete"] or {"role": "assistant", "content": "PONG"}
            payload = {
                "id": "chatcmpl-fake",
                "object": "chat.completion",
                "model": body.get("model"),
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
            }
        raw = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def fake_server():
    REQUESTS.clear()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _FakeLlmServer)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_openai_compatible_client(fake_server):
    llm = OpenAiCompatibleLlm({"base_url": fake_server + "/v1", "model": "test-model", "max_tokens": 64})
    reply = llm.complete([ChatMessage(role="user", content="ping")])
    assert reply.text == "PONG"
    assert reply.model == "test-model"
    path, body = REQUESTS[-1]
    assert path == "/v1/chat/completions"
    assert body["model"] == "test-model"
    assert body["messages"][-1] == {"role": "user", "content": "ping"}


def test_ollama_native_client(fake_server):
    llm = OllamaNativeLlm({"base_url": fake_server, "model": "test-model", "think": False, "num_predict": 32})
    reply = llm.complete([ChatMessage(role="user", content="ping")])
    assert reply.text == "PONG"
    path, body = REQUESTS[-1]
    assert path == "/api/chat"
    assert body["think"] is False
    assert body["stream"] is False


def test_unreachable_server_raises_llm_error():
    llm = OpenAiCompatibleLlm({"base_url": "http://127.0.0.1:1/v1", "model": "x", "timeout_s": 2})
    with pytest.raises(LlmError):
        llm.complete([ChatMessage(role="user", content="ping")])


def test_openai_compatible_stream_yields_delta_chunks(fake_server):
    """QA GAP-1: the OpenAI-compatible client streams SSE deltas when the
    request asks for it; complete() stays buffered."""
    llm = OpenAiCompatibleLlm({"base_url": fake_server + "/v1", "model": "test-model"})
    chunks = list(llm.stream([ChatMessage(role="user", content="ping")]))
    assert "".join(chunks) == "Hello, how are you?"
    path, body = REQUESTS[-1]
    assert path == "/v1/chat/completions"
    assert body["stream"] is True
    assert body["model"] == "test-model"


def test_ollama_native_stream_yields_delta_chunks(fake_server):
    """QA GAP-1: the Ollama native client streams NDJSON deltas."""
    llm = OllamaNativeLlm({"base_url": fake_server, "model": "test-model", "think": False})
    chunks = list(llm.stream([ChatMessage(role="user", content="ping")]))
    assert "".join(chunks) == "Hello, how are you?"
    path, body = REQUESTS[-1]
    assert path == "/api/chat"
    assert body["stream"] is True


def test_stream_truncation_raises_llm_error(fake_server):
    """QA GAP-1: an incomplete stream (connection cut mid-stream, no
    terminator) must raise LlmError, not silently look successful."""
    _STREAM_FAIL["truncate"] = True
    try:
        llm = OpenAiCompatibleLlm({"base_url": fake_server + "/v1", "model": "test-model"})
        with pytest.raises(LlmError):
            list(llm.stream([ChatMessage(role="user", content="ping")]))
    finally:
        _STREAM_FAIL["truncate"] = False


def test_ollama_stream_error_event_raises_llm_error(fake_server):
    """QA GAP-1: an error event mid-stream becomes LlmError."""
    _STREAM_FAIL["ollama_error"] = True
    try:
        llm = OllamaNativeLlm({"base_url": fake_server, "model": "test-model", "think": False})
        with pytest.raises(LlmError):
            list(llm.stream([ChatMessage(role="user", content="ping")]))
    finally:
        _STREAM_FAIL["ollama_error"] = False

# ---------- row 2327: reasoning/thinking never reaches the reply ----------


def test_openai_complete_drops_reasoning_field(fake_server):
    _OVERRIDES["complete"] = {
        "role": "assistant",
        "content": "The answer is 42.",
        "reasoning_content": "Let me think about the question step by step...",
    }
    llm = OpenAiCompatibleLlm({"base_url": fake_server + "/v1", "model": "test-model"})
    reply = llm.complete([ChatMessage(role="user", content="ping")])
    assert reply.text == "The answer is 42."


def test_openai_complete_drops_reasoning_block_in_content(fake_server):
    _OVERRIDES["complete"] = {
        "role": "assistant",
        "content": "<think>hidden chain of thought</think>The answer is 42.",
    }
    llm = OpenAiCompatibleLlm({"base_url": fake_server + "/v1", "model": "test-model"})
    reply = llm.complete([ChatMessage(role="user", content="ping")])
    assert reply.text == "The answer is 42."


def test_openai_complete_reasoning_only_is_empty(fake_server):
    _OVERRIDES["complete"] = {
        "role": "assistant",
        "content": "",
        "reasoning_content": "only thinking, no answer",
    }
    llm = OpenAiCompatibleLlm({"base_url": fake_server + "/v1", "model": "test-model"})
    reply = llm.complete([ChatMessage(role="user", content="ping")])
    assert reply.text == ""  # never falls back to the reasoning field


def test_openai_complete_keeps_tool_calls_with_reasoning(fake_server):
    _OVERRIDES["complete"] = {
        "role": "assistant",
        "content": "",
        "reasoning_content": "should call the tool",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "remember_fact", "arguments": '{"fact": "car in bay 4"}'},
            }
        ],
    }
    llm = OpenAiCompatibleLlm({"base_url": fake_server + "/v1", "model": "test-model"})
    reply = llm.complete([ChatMessage(role="user", content="remember my car")])
    assert [tc.name for tc in reply.tool_calls] == ["remember_fact"]
    assert reply.tool_calls[0].arguments == {"fact": "car in bay 4"}
    assert reply.text == ""


def test_openai_stream_skips_reasoning_fields_and_yields_only_content(fake_server):
    _OVERRIDES["stream"] = [
        {"content": "", "fields": {"reasoning_content": "let me think"}},
        {"content": "The ", "fields": {"reasoning_content": "still thinking"}},
        {"content": "answer", "fields": {"reasoning": "internal"}},
        {"content": " is 42."},
    ]
    llm = OpenAiCompatibleLlm({"base_url": fake_server + "/v1", "model": "test-model"})
    chunks = list(llm.stream([ChatMessage(role="user", content="ping")]))
    assert "".join(chunks) == "The answer is 42."
    assert all("thinking" not in c and "let me" not in c for c in chunks)


def test_openai_stream_reasoning_only_yields_nothing(fake_server):
    _OVERRIDES["stream"] = [
        {"content": "", "fields": {"reasoning": "hmm"}},
        {"content": "", "fields": {"reasoning_content": "still thinking"}},
    ]
    llm = OpenAiCompatibleLlm({"base_url": fake_server + "/v1", "model": "test-model"})
    assert list(llm.stream([ChatMessage(role="user", content="ping")])) == []


def test_openai_stream_filters_tags_split_across_deltas(fake_server):
    _OVERRIDES["stream"] = [
        {"content": "<thi"},
        {"content": "nk>hidden reasoning"},
        {"content": " more</think>"},
        {"content": "The answer"},
    ]
    llm = OpenAiCompatibleLlm({"base_url": fake_server + "/v1", "model": "test-model"})
    assert "".join(llm.stream([ChatMessage(role="user", content="ping")])) == "The answer"


def test_openai_stream_reasoning_block_then_answer(fake_server):
    _OVERRIDES["stream"] = [
        {"content": "<think>secret"},
        {"content": " reasoning</think>The answer is 42."},
    ]
    llm = OpenAiCompatibleLlm({"base_url": fake_server + "/v1", "model": "test-model"})
    assert "".join(llm.stream([ChatMessage(role="user", content="ping")])) == "The answer is 42."


def test_openai_sends_reasoning_effort_none_by_default(fake_server):
    llm = OpenAiCompatibleLlm({"base_url": fake_server + "/v1", "model": "test-model"})
    llm.complete([ChatMessage(role="user", content="ping")])
    _path, body = REQUESTS[-1]
    assert body["reasoning_effort"] == "none"


def test_openai_honours_explicit_reasoning_effort(fake_server):
    llm = OpenAiCompatibleLlm(
        {"base_url": fake_server + "/v1", "model": "test-model", "reasoning_effort": "high"}
    )
    llm.complete([ChatMessage(role="user", content="ping")])
    _path, body = REQUESTS[-1]
    assert body["reasoning_effort"] == "high"


def test_ollama_complete_drops_thinking_field(fake_server):
    _OVERRIDES["complete"] = {
        "role": "assistant",
        "content": "The answer is 42.",
        "thinking": "hidden chain of thought",
    }
    llm = OllamaNativeLlm({"base_url": fake_server, "model": "test-model", "think": False})
    reply = llm.complete([ChatMessage(role="user", content="ping")])
    assert reply.text == "The answer is 42."


def test_ollama_stream_skips_thinking_field_and_filters_tags(fake_server):
    _OVERRIDES["stream"] = [
        {"content": "", "fields": {"thinking": "hidden"}},
        {"content": "The ", "fields": {"thinking": "still hidden"}},
        {"content": "<think>secret"},
        {"content": " block</think>answer"},
    ]
    llm = OllamaNativeLlm({"base_url": fake_server, "model": "test-model", "think": False})
    assert "".join(llm.stream([ChatMessage(role="user", content="ping")])) == "The answer"


def test_ollama_stream_reasoning_only_yields_nothing(fake_server):
    _OVERRIDES["stream"] = [
        {"content": "", "fields": {"thinking": "hidden"}},
        {"content": "", "fields": {"reasoning": "hidden too"}},
    ]
    llm = OllamaNativeLlm({"base_url": fake_server, "model": "test-model", "think": False})
    assert list(llm.stream([ChatMessage(role="user", content="ping")])) == []


def test_ollama_think_defaults_false(fake_server):
    llm = OllamaNativeLlm({"base_url": fake_server, "model": "test-model"})
    llm.complete([ChatMessage(role="user", content="ping")])
    _path, body = REQUESTS[-1]
    assert body["think"] is False


# ---------------------------------------------------------------------------
# Lane A: auth header on non-stream calls, hostile stream lines, bounded errors
# ---------------------------------------------------------------------------


class _HeaderServer(BaseHTTPRequestHandler):
    seen: list = []

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        _HeaderServer.seen.append(self.headers.get("Authorization"))
        body = json.dumps({"choices": [{"message": {"role": "assistant", "content": "ok"}}], "model": "m"}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def test_complete_sends_api_key_header():
    _HeaderServer.seen = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _HeaderServer)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        llm = OpenAiCompatibleLlm(
            {"base_url": f"http://127.0.0.1:{server.server_port}/v1", "model": "m", "api_key": "k-test-123"}
        )
        llm.complete([ChatMessage(role="user", content="hi")])
        assert _HeaderServer.seen == ["Bearer k-test-123"]
    finally:
        server.shutdown()
        server.server_close()


class _FakeResp:
    def __init__(self, lines):
        self._lines = lines

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __iter__(self):
        return iter(self._lines)


@pytest.mark.parametrize("line", [b"data: null\n", b"data: 5\n", b"data: [1]\n"])
def test_openai_stream_non_dict_line_is_llm_error(monkeypatch, line):
    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: _FakeResp([line]))
    llm = OpenAiCompatibleLlm({"base_url": "http://x/v1", "model": "m"})
    with pytest.raises(LlmError):
        list(llm.stream([ChatMessage(role="user", content="hi")]))


@pytest.mark.parametrize("line", [b"null\n", b"7\n", b"[1]\n"])
def test_ollama_stream_non_dict_line_is_llm_error(monkeypatch, line):
    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: _FakeResp([line]))
    llm = OllamaNativeLlm({"base_url": "http://x", "model": "m", "think": False})
    with pytest.raises(LlmError):
        list(llm.stream([ChatMessage(role="user", content="hi")]))


def test_unexpected_shape_error_is_truncated(monkeypatch):
    from jarvis.stages import llm as llm_mod

    monkeypatch.setattr(llm_mod, "_post_json", lambda *a, **k: {"junk": "P" * 5000})
    with pytest.raises(LlmError) as err:
        OpenAiCompatibleLlm({"base_url": "http://x/v1", "model": "m"}).complete([ChatMessage(role="user", content="hi")])
    assert len(str(err.value)) < 400


# ---- Lane E (row 2357) R13: one call is clamped to the remaining deadline ----

@pytest.mark.parametrize("cls,cfg", [(OpenAiCompatibleLlm, {"model": "m"}), (OllamaNativeLlm, {"model": "m"})])
def test_r13_complete_timeout_override_caps_a_slow_server(cls, cfg):
    import time

    class Slow(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            time.sleep(3)

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Slow)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        llm = cls({**cfg, "base_url": f"http://127.0.0.1:{srv.server_port}", "timeout_s": 30})
        started = time.monotonic()
        with pytest.raises(LlmError):
            llm.complete([ChatMessage(role="user", content="hi")], timeout_s=0.3)
        assert time.monotonic() - started < 2.0
    finally:
        srv.shutdown()
        srv.server_close()
