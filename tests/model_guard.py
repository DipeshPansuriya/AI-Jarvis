"""No test talks to a real model server unless it is opted in.

An audit hook refuses every TCP connect to a model port (8000 Splash, 11434 Ollama) on this
machine and to any non-loopback address. The refusal is a ConnectionRefusedError, so code under
test behaves as if the server were off and nothing leaves the process. In the pipeline, LLM and
live tool tests (STRICT) the attempt also fails the test, even when the code swallows the error.

Live runs: JARVIS_LIVE_LLM=1, and only inside `model_ports()`. `require_local` refuses a cloud or
non-loopback model. Stubs on any other loopback port are never touched.

Not covered: connections made inside a subprocess.
"""

from __future__ import annotations

import contextlib
import ipaddress
import json
import os
import socket
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

MODEL_PORTS = {8000, 11434}
STRICT = ("test_pipeline", "test_llm", "test_tool_e2e_live")
VIOLATIONS: list[str] = []
_ports_open = 0


class ModelServerBlocked(ConnectionRefusedError):
    """A test tried to reach a real model server or a remote host."""


def live() -> bool:
    return os.environ.get("JARVIS_LIVE_LLM") == "1"


def _audit(event, args):
    if event != "socket.connect":
        return
    sock, address = args
    if sock.type == socket.SOCK_DGRAM or not isinstance(address, tuple):
        return  # datagram connect sends nothing; a str address is a unix socket
    host, port = str(address[0]), address[1]
    try:
        ip = ipaddress.ip_address(host.split("%")[0])
        loopback = ip.is_loopback or ip.is_unspecified
    except ValueError:
        loopback = host.lower() == "localhost"
    if loopback and (port not in MODEL_PORTS or _ports_open):
        return
    message = (f"test opened a connection to {host}:{port}; use a stub server on another port, "
               "or opt in with JARVIS_LIVE_LLM=1 (local model only)")
    VIOLATIONS.append(message)
    raise ModelServerBlocked(message)


sys.addaudithook(_audit)


@contextlib.contextmanager
def model_ports():
    """Open the loopback model ports for a live test. Does nothing unless opted in."""
    global _ports_open
    opened = int(live())
    _ports_open += opened
    try:
        yield
    finally:
        _ports_open -= opened


def require_local(llm) -> None:
    """Skip a live test rather than send its phrase to a cloud or remote model."""
    from jarvis.session_compression import local_llm_refusal

    reason = local_llm_refusal(llm)
    if reason:
        pytest.skip(f"live LLM run refused: {reason}")


def drain(start: int) -> list[str]:
    found = VIOLATIONS[start:]
    del VIOLATIONS[start:]
    return found


@pytest.fixture(autouse=True)
def _no_real_model_server(request):
    start = len(VIOLATIONS)
    yield
    found = drain(start)
    if found and request.path.name.startswith(STRICT):
        pytest.fail("\n".join(dict.fromkeys(found)), pytrace=False)


class _Handler(BaseHTTPRequestHandler):
    """Just enough of Ollama (/api/*, NDJSON) and OpenAI (/v1/*, SSE)."""

    def log_message(self, *args):
        pass

    def _send(self, body: str, content_type: str = "application/json"):
        data = body.encode()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        models = self.server.stub.models
        if self.path == "/api/tags":
            self._send(json.dumps({"models": [{"name": m} for m in models]}))
        elif self.path == "/v1/models":
            self._send(json.dumps({"data": [{"id": m} for m in models]}))
        else:
            self.send_error(404)

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        stub = self.server.stub
        stub.requests.append((self.path, payload))
        chunks, text = stub.chunks, "".join(stub.chunks)
        if self.path == "/api/chat" and payload.get("stream"):
            lines = [{"message": {"content": c}, "done": False} for c in chunks]
            lines.append({"message": {"content": ""}, "done": True})
            self._send("".join(json.dumps(line) + "\n" for line in lines), "application/x-ndjson")
        elif self.path == "/api/chat":
            self._send(json.dumps({"message": {"role": "assistant", "content": text}, "done": True}))
        elif self.path == "/v1/chat/completions" and payload.get("stream"):
            events = [json.dumps({"choices": [{"delta": {"content": c}}]}) for c in chunks]
            self._send("".join(f"data: {e}\n\n" for e in [*events, "[DONE]"]), "text/event-stream")
        elif self.path == "/v1/chat/completions":
            self._send(json.dumps({"choices": [{"message": {"role": "assistant", "content": text}}]}))
        else:
            self.send_error(404)


class StubModelServer:
    """A fake model server on a free loopback port, for the length of a `with` block."""

    chunks = ("It is ten o'clock. ", "Have a good day.")

    def __init__(self, models: tuple[str, ...] = ()):
        self.models = models
        self.requests: list[tuple[str, dict]] = []

    def __enter__(self):
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._server.stub = self
        self.port = self._server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        threading.Thread(target=self._server.serve_forever, args=(0.05,), daemon=True).start()
        return self

    def __exit__(self, *exc):
        self._server.shutdown()
        self._server.server_close()
