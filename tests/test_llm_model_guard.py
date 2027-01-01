"""The model-server guard (tests/model_guard.py): no test talks to a real model server by accident."""

import socket
import urllib.request

import pytest

import home_guard
import model_guard


@pytest.mark.parametrize("address", [
    ("127.0.0.1", 8000), ("127.0.0.1", 11434), ("::1", 11434), ("0.0.0.0", 8000), ("203.0.113.7", 443),
])
def test_guard_refuses_model_ports_and_remote_hosts(address):
    start = len(model_guard.VIOLATIONS)
    family = socket.AF_INET6 if ":" in address[0] else socket.AF_INET
    with socket.socket(family) as s, pytest.raises(model_guard.ModelServerBlocked, match="JARVIS_LIVE_LLM"):
        s.connect(address)
    assert len(model_guard.drain(start)) == 1


def test_guard_refuses_urllib_by_name():
    start = len(model_guard.VIOLATIONS)
    with pytest.raises(OSError, match="JARVIS_LIVE_LLM"):
        urllib.request.urlopen("http://localhost:11434/api/tags", timeout=1)
    assert model_guard.drain(start)


def test_guard_lets_a_stub_on_another_port_through():
    with model_guard.StubModelServer() as stub:
        assert stub.port not in model_guard.MODEL_PORTS
        with urllib.request.urlopen(stub.url + "/api/tags", timeout=2) as response:
            assert response.status == 200


def test_live_is_opt_in_only(monkeypatch):
    assert "JARVIS_LIVE_LLM" in home_guard.OPT_IN
    monkeypatch.delenv("JARVIS_LIVE_LLM", raising=False)
    assert model_guard.live() is False
    monkeypatch.setenv("JARVIS_LIVE_LLM", "1")
    assert model_guard.live() is True


def test_live_refuses_cloud_and_remote_models():
    class Llm:
        base_url, model = "http://127.0.0.1:11434", "deepseek-v4.1-flash:cloud"

    with pytest.raises(pytest.skip.Exception, match="cloud model"):
        model_guard.require_local(Llm())
    Llm.base_url, Llm.model = "https://api.example.com/v1", "m"
    with pytest.raises(pytest.skip.Exception, match="non-loopback"):
        model_guard.require_local(Llm())
    Llm.base_url = "http://127.0.0.1:8000/v1"
    model_guard.require_local(Llm())
