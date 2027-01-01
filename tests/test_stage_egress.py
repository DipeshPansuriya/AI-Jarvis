"""Row 2384 (W1 follow-up of W2): LLM, Sarvam and wake-model downloads record egress and scrub outbound text.

No network: urlopen is replaced everywhere.
"""

import io
import json
import urllib.request

import pytest

from jarvis import egress
from jarvis.stages.base import ChatMessage
from jarvis.stages.llm import LlmError, OllamaNativeLlm, OpenAiCompatibleLlm

SECRET = "sk-abcdefghijklmnopqrstuvwx"


@pytest.fixture(autouse=True)
def clean():
    egress.reset()
    egress.configure({})
    yield
    egress.reset()


class Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def patch(monkeypatch, body=b"{}", error=None):
    seen = []

    def fake(req, timeout=None):
        seen.append(req)
        if error:
            raise error
        return Resp(body)

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    return seen


OPENAI_OK = json.dumps({"choices": [{"message": {"content": "hi"}}], "model": "m"}).encode()
MSG = [ChatMessage(role="user", content=f"my key is {SECRET}")]


def test_local_llm_call_is_recorded_local_and_not_scrubbed(monkeypatch):
    seen = patch(monkeypatch, OPENAI_OK)
    OpenAiCompatibleLlm({"base_url": "http://127.0.0.1:8000/v1", "model": "m"}).complete(MSG)
    assert SECRET in seen[0].data.decode()  # loopback: the prompt is untouched
    s = egress.summary()
    assert s["local_only"] is True
    rec = s["last"][0]
    assert rec["kind"] == "llm" and rec["host"] == "127.0.0.1" and rec["ok"]
    assert rec["sent"] == len(seen[0].data) and rec["received"] == len(OPENAI_OK)


def test_remote_llm_call_is_scrubbed_and_recorded(monkeypatch):
    seen = patch(monkeypatch, OPENAI_OK)
    OpenAiCompatibleLlm({"base_url": "https://api.example.com/v1", "model": "m"}).complete(MSG)
    assert SECRET not in seen[0].data.decode()
    s = egress.summary()
    assert s["local_only"] is False and s["last"][0]["host"] == "api.example.com"
    assert SECRET not in json.dumps(s)


def test_failed_call_is_recorded_not_ok_and_still_raises(monkeypatch):
    patch(monkeypatch, error=OSError("down"))
    with pytest.raises(LlmError):
        OpenAiCompatibleLlm({"base_url": "https://api.example.com/v1", "model": "m"}).complete(MSG)
    assert egress.summary()["last"][0]["ok"] is False


def test_ollama_complete_remote_scrubbed(monkeypatch):
    seen = patch(monkeypatch, json.dumps({"message": {"content": "hi"}}).encode())
    OllamaNativeLlm({"base_url": "https://ollama.example.com", "model": "m"}).complete(MSG)
    assert SECRET not in seen[0].data.decode()
    assert egress.summary()["last"][0]["kind"] == "llm"


class StreamResp:
    def __init__(self, lines):
        self.lines = lines

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __iter__(self):
        return iter(self.lines)


def test_openai_stream_records_bytes_received_and_scrubs(monkeypatch):
    seen = []
    lines = [b'data: {"choices":[{"delta":{"content":"Hello"}}]}\n', b"data: [DONE]\n"]
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: seen.append(req) or StreamResp(lines))
    llm = OpenAiCompatibleLlm({"base_url": "https://api.example.com/v1", "model": "m"})
    assert "".join(llm.stream(MSG)) == "Hello"
    assert SECRET not in seen[0].data.decode()
    rec = egress.summary()["last"][0]
    assert rec["kind"] == "llm" and rec["received"] == sum(len(x) for x in lines) and rec["ok"]


def test_ollama_stream_early_close_still_records_once(monkeypatch):
    lines = [b'{"message":{"content":"Hello"}}\n', b'{"message":{"content":" there"},"done":true}\n']
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: StreamResp(lines))
    gen = OllamaNativeLlm({"base_url": "http://localhost:11434", "model": "m"}).stream(MSG)
    assert next(gen) == "Hello"
    gen.close()  # the user pressed Stop
    s = egress.summary()
    assert s["total_calls"] == 1 and s["last"][0]["host"] == "localhost"


def test_stream_failure_recorded_not_ok(monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: (_ for _ in ()).throw(OSError("x")))
    with pytest.raises(LlmError):
        list(OpenAiCompatibleLlm({"base_url": "https://api.example.com/v1", "model": "m"}).stream(MSG))
    assert egress.summary()["last"][0]["ok"] is False


# ---- Sarvam ----


def test_sarvam_tts_post_is_scrubbed_and_recorded_as_tts(monkeypatch):
    from jarvis.stages.sarvam import TTS_ENDPOINT, HttpTransport

    seen = patch(monkeypatch, b'{"audios": []}')
    HttpTransport().post_json(TTS_ENDPOINT, {"text": f"read {SECRET}"}, {})
    assert SECRET not in seen[0].data.decode()
    rec = egress.summary()["last"][0]
    assert rec["kind"] == "tts" and rec["host"] == "api.sarvam.ai" and rec["ok"]


def test_sarvam_stt_multipart_is_recorded_as_stt(monkeypatch):
    from jarvis.stages.sarvam import STT_ENDPOINT, HttpTransport

    patch(monkeypatch, b'{"transcript": "hi"}')
    HttpTransport().post_multipart(STT_ENDPOINT, {"model": "m"}, {"file": ("a.wav", b"RIFF", "audio/wav")}, {})
    rec = egress.summary()["last"][0]
    assert rec["kind"] == "stt" and rec["sent"] > 4


def test_sarvam_failure_recorded_and_raises(monkeypatch):
    from jarvis.stages.sarvam import TTS_ENDPOINT, HttpTransport, TransportError

    patch(monkeypatch, error=urllib.error.URLError("down"))
    with pytest.raises(TransportError):
        HttpTransport().post_json(TTS_ENDPOINT, {"text": "x"}, {})
    assert egress.summary()["last"][0]["ok"] is False


# ---- wake model download ----


def test_wake_model_fetch_is_recorded(monkeypatch):
    from jarvis.stages import wake_openwakeword as w

    patch(monkeypatch, b"x" * 10)
    assert w._fetch("https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/a.onnx", 5) == b"x" * 10
    rec = egress.summary()["last"][0]
    assert rec["kind"] == "stt" and rec["host"] == "github.com" and rec["received"] == 10 and rec["ok"]
    patch(monkeypatch, error=OSError("down"))
    with pytest.raises(OSError):
        w._fetch("https://github.com/x", 5)
    assert egress.summary()["last"][-1]["ok"] is False
