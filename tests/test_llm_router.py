"""Row 2598: the LLM router falls back when the primary is offline, logs once
per outage, and switches back automatically. All tests use a fake probe and a
fake clock - no network, no models."""

from __future__ import annotations

import pytest

from jarvis.stages.llm_router import LlmRouter


class _FakeLlm:
    def __init__(self, name: str):
        self.name = name


def _router(*, primary="splash", fallback="ollama", health=None, clock=None, notice=None):
    """health: mapping profile -> (ok, detail); default everything is up."""
    state = health if health is not None else {}
    calls: list[str] = []

    def probe(name: str):
        calls.append(name)
        return state.get(name, (True, "ok"))

    router = LlmRouter(
        build=lambda profile: _FakeLlm(profile.get("_name", "profile")),
        resolve=lambda name: {"_name": name, "base_url": "http://127.0.0.1:1"},
        primary=primary,
        fallback=fallback,
        probe=probe,
        clock=clock or (lambda: 0.0),
        notice=notice or (lambda _text: None),
        logger=lambda _message: None,
    )
    return router, calls


def test_falls_back_when_the_primary_is_down():
    notices: list[str] = []
    logs: list[str] = []
    router, calls = _router(
        health={"splash": (False, "connection refused"), "ollama": (True, "ok")},
        notice=notices.append,
    )
    router._log = logs.append

    llm, name = router.turn()

    assert name == "ollama"
    assert llm.name == "ollama"
    assert router.fallback_turns == 1
    assert len(notices) == 1 and notices[0].startswith("Local model offline. Using fallback ollama")
    assert any("splash offline" in line and "using fallback ollama" in line for line in logs)
    assert calls == ["splash", "ollama"]


def test_logs_notice_once_per_outage_not_once_per_turn():
    notices: list[str] = []
    logs: list[str] = []
    router, _ = _router(
        health={"splash": (False, "down"), "ollama": (True, "ok")},
        notice=notices.append,
    )
    router._log = logs.append

    for _ in range(100):
        router.turn()

    assert len(notices) == 1
    assert len([line for line in logs if "offline" in line]) == 1
    assert router.outages == 1


def test_switches_back_when_the_primary_answers_again():
    notices: list[str] = []
    now = [0.0]
    state = {"splash": (False, "down"), "ollama": (True, "ok")}
    router, _ = _router(health=state, notice=notices.append, clock=lambda: now[0])
    assert router.turn()[1] == "ollama"

    now[0] = 6.0  # past the degraded 5 s re-check window
    state["splash"] = (True, "ok")
    llm, name = router.turn()

    assert name == "splash"
    assert llm.name == "splash"
    assert router.recoveries == 1
    assert router.snapshot()["outage"] is None
    assert len(notices) == 1  # the notice stays on the outage, not repeated


def test_degraded_router_rechecks_the_primary_sooner_than_30s():
    now = [0.0]
    state = {"splash": (False, "down"), "ollama": (True, "ok")}
    router, calls = _router(health=state, clock=lambda: now[0])
    router.turn()
    assert calls.count("splash") == 1

    now[0] = 4.0  # still inside the 5 s degraded window: no re-probe
    router.turn()
    assert calls.count("splash") == 1

    now[0] = 6.0  # past it: one more check (still down, stays on the fallback)
    router.turn()
    assert calls.count("splash") == 2


def test_probe_result_is_cached_for_30_seconds():
    now = [0.0]
    router, calls = _router(clock=lambda: now[0])
    router.turn()
    assert calls == ["splash"]

    now[0] = 5.0  # inside the cache window
    router.turn()
    assert calls == ["splash"]  # no new probe

    now[0] = 31.0  # past the window
    router.turn()
    assert calls.count("splash") == 2


def test_no_fallback_stays_on_the_primary_and_logs_once():
    logs: list[str] = []
    router, _ = _router(
        primary="splash", fallback=None, health={"splash": (False, "down")}
    )
    router._log = logs.append

    llm, name = router.turn()

    assert name == "splash"
    assert llm.name == "splash"
    assert len([line for line in logs if "no fallback" in line]) == 1
    assert router.outages == 1


def test_probe_checks_the_profile_model_is_listed(monkeypatch):
    """A stale server answering /models with another model is not healthy."""
    from jarvis.stages import llm_router as router_module

    class _Response:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return b'{"data": [{"id": "some-other-model"}]}'

    monkeypatch.setattr(
        router_module.urllib.request, "urlopen", lambda *a, **k: _Response()
    )
    ok, detail = router_module._probe_models(
        {"base_url": "http://127.0.0.1:8000/v1", "model": "wanted-model"}, 1.5
    )
    assert ok is False
    assert "not listed" in detail


def test_probe_treats_a_404_listing_as_up(monkeypatch):
    """Ollama-style servers: a 404 on /models is not a dead endpoint."""
    import urllib.error

    from jarvis.stages import llm_router as router_module

    calls = {"n": 0}

    def fake_urlopen(request, timeout=None):
        calls["n"] += 1
        raise urllib.error.HTTPError(request.full_url, 404, "Not Found", None, None)

    monkeypatch.setattr(router_module.urllib.request, "urlopen", fake_urlopen)
    ok, detail = router_module._probe_models(
        {"base_url": "http://127.0.0.1:11434", "model": "m", "stage": "ollama_native"},
        1.5,
    )
    assert ok is True
    assert "assumed up" in detail
    assert calls["n"] == 2  # /api/tags then /models


def test_remote_endpoint_is_not_probed(monkeypatch):
    from jarvis.stages import llm_router as router_module

    def boom(*args, **kwargs):
        raise AssertionError("remote endpoint must not be probed")

    monkeypatch.setattr(router_module.urllib.request, "urlopen", boom)
    ok, detail = router_module._probe_models(
        {"base_url": "https://api.example.com/v1", "model": "m"}, 1.5
    )
    assert ok is True
    assert "not probed" in detail

# -- review 2026-12-24, H1: the notice names the model and says where text goes --


@pytest.mark.parametrize(
    ("model", "base_url", "cloud", "where"),
    [
        ("deepseek-v4.1-flash:cloud", "http://localhost:11434", True, "cloud service"),
        ("gpt-oss:120b-cloud", "http://127.0.0.1:11434", True, "cloud service"),
        ("big-model", "https://api.example.com/v1", True, "cloud service"),
        ("big-model", "http://172.217.3.4/v1", True, "cloud service"),
        ("qwen3.6:35b", "http://localhost:11434", False, "on this computer"),
        ("qwen3.6:35b", "http://192.168.1.20:11434", False, "on your network"),
    ],
)
def test_h1_the_fallback_notice_names_the_model_and_the_destination(model, base_url, cloud, where):
    notices: list[str] = []
    router = LlmRouter(
        build=lambda profile: _FakeLlm("x"),
        resolve=lambda name: {"model": model, "base_url": base_url},
        primary="splash",
        fallback="ollama",
        probe=lambda name: (name == "ollama", "x"),
        clock=lambda: 0.0,
        notice=notices.append,
    )
    assert router.turn()[1] == "ollama"  # the fallback itself keeps working
    (notice,) = notices
    assert model in notice and where in notice
    assert ("your text is sent to a cloud service" in notice) is cloud
