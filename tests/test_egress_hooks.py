"""Row 2385 W2 follow-up: research.py, media.py, settings.py record egress and scrub outbound text. No network."""

import io
import json
import urllib.request

import pytest

from jarvis import egress, media, research, settings

SECRET = "sk-abcdefghijklmnopqrstuvwx"


@pytest.fixture(autouse=True)
def clean():
    egress.reset()
    egress.configure({})
    yield
    egress.reset()


class Resp(io.BytesIO):
    headers = type("H", (), {"get_content_charset": lambda s: "utf-8", "get": lambda s, k, d="": d})()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def patch_urlopen(monkeypatch, body=b"<html></html>", error=None):
    seen = []

    def fake(req, timeout=None):
        seen.append(req)
        if error:
            raise error
        return Resp(body)

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    return seen


def test_research_fetch_url_records_a_web_call_host_only(monkeypatch):
    patch_urlopen(monkeypatch, b"<html><body>hi</body></html>")
    research._fetch_url("https://example.com/a/b?token=zzz", 5)
    rec = egress.summary()["last"][0]
    assert rec["kind"] == "web" and rec["host"] == "example.com" and rec["ok"] and rec["received"] > 0
    assert "zzz" not in json.dumps(egress.summary())


def test_research_fetch_failure_is_recorded_and_still_raises(monkeypatch):
    patch_urlopen(monkeypatch, error=OSError("down"))
    with pytest.raises(OSError):
        research._fetch_url("https://example.com/", 5)
    assert egress.summary()["last"][0]["ok"] is False


def test_search_query_is_scrubbed_before_it_leaves(monkeypatch):
    seen = patch_urlopen(monkeypatch, b"")
    research._duckduckgo_search(f"what is {SECRET}")
    assert SECRET not in seen[0].data.decode()
    rec = egress.summary()["last"][0]
    assert rec["host"] == "html.duckduckgo.com" and rec["sent"] > 0


def test_media_request_json_scrubs_the_prompt_and_records(monkeypatch):
    provider = media.FalMediaBackend.__new__(media.FalMediaBackend)
    provider.timeout_s = 5
    seen = []

    def opener(req, timeout=None):
        seen.append(req)
        return Resp(b'{"ok": true}')

    provider._opener = opener
    provider._request_json("https://queue.fal.run/x", "KEY", {"prompt": f"draw {SECRET}"})
    assert SECRET not in seen[0].data.decode()
    rec = egress.summary()["last"][0]
    assert rec["host"] == "queue.fal.run" and rec["kind"] == "web" and rec["ok"]


def test_media_download_is_recorded(monkeypatch):
    provider = media.FalMediaBackend.__new__(media.FalMediaBackend)
    provider.timeout_s = 5
    provider._opener = lambda url, timeout=None: Resp(b"PNGDATA")
    provider.inbox = None
    req = media.MediaRequest(prompt="x")
    import tempfile, pathlib

    with tempfile.TemporaryDirectory() as d:
        provider._download("https://v3.fal.media/f.png", req, pathlib.Path(d) / "o.png", "m")
    rec = egress.summary()["last"][0]
    assert rec["host"] == "v3.fal.media" and rec["received"] == 7


def test_settings_http_get_records_local_connection_tests_as_local(monkeypatch):
    patch_urlopen(monkeypatch, b'{"data": []}')
    ok, _ = settings.test_llm("http://127.0.0.1:8080/v1")
    assert ok
    rec = egress.summary()["last"][0]
    assert rec["kind"] == "llm" and rec["host"] == "127.0.0.1"
    assert egress.is_local_only() is True


def test_settings_http_get_failure_recorded(monkeypatch):
    patch_urlopen(monkeypatch, error=OSError("no"))
    ok, _ = settings.test_llm("https://api.example.com/v1")
    assert ok is False
    assert egress.summary()["last"][0]["ok"] is False and egress.is_local_only() is False
