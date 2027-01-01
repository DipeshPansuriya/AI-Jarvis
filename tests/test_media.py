"""Hosted media tests (ADR phase 3, WP6a). All HTTP is mocked.

Live fal is blocked (403 "User is locked. Reason: Exhausted balance"), so
nothing here touches fal.ai. A local HTTP server plays fal: sync image,
queued video, status/result, file download, and a 403 failure body.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from jarvis.media import (
    FalMediaBackend,
    FalPricing,
    MediaBackend,
    MediaError,
    MediaRequest,
    UsageLog,
    build_media_backend,
    build_media_tools,
)
from jarvis.tools import ToolRegistry

PNG = b"\x89PNG\r\n\x1a\n-fake-image"
MP4 = b"\x00\x00\x00\x18ftypmp42-fake-video"


def _media_cfg(tmp_path, base_url, *, video=False, image_cap=0.05, monthly=25.0):
    return {
        "enabled": True,
        "backend": "fal",
        "inbox_dir": str(tmp_path / "inbox"),
        "usage_log": str(tmp_path / "usage.jsonl"),
        "caps": {
            "per_request_usd": {"image": image_cap, "video": 1.50},
            "monthly_usd": monthly,
            "alert_fraction": 0.8,
        },
        "fal": {
            "api_key_env": "FAL_KEY",
            "timeout_s": 5,
            "video_timeout_s": 2,
            "poll_interval_s": 0.01,
            "image": {
                "endpoint": base_url + "/fal-ai/flux/schnell",
                "model": "fal-ai/flux/schnell",
                "output_format": "png",
                "default_size": {"width": 1024, "height": 1024},
                "pricing": {"mode": "per_megapixel", "usd_per_mp": 0.003},
            },
            "video": {
                "enabled": video,
                "endpoint": base_url + "/queue/fal-ai/wan",
                "model": "fal-ai/wan/v2.6/text-to-video",
                "default_seconds": 5,
                "default_size": {"width": 1280, "height": 720},
                "pricing": {
                    "mode": "per_second",
                    "tiers": [
                        {"max_height": 720, "usd_per_s": 0.10},
                        {"max_height": 1080, "usd_per_s": 0.15},
                    ],
                },
            },
        },
    }


@pytest.fixture()
def fal_server():
    state = {
        "requests": [],
        "status": "COMPLETED",
        "fail_status": None,
        "fail_body": "",
    }

    class Handler(BaseHTTPRequestHandler):
        def _json(self, body, code=200):
            raw = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _record(self, body=b""):
            state["requests"].append(
                {
                    "method": self.command,
                    "path": self.path,
                    "auth": self.headers.get("Authorization"),
                    "body": json.loads(body) if body else None,
                }
            )

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length) if length else b""
            self._record(body)
            if state["fail_status"]:
                raw = state["fail_body"].encode()
                self.send_response(state["fail_status"])
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if self.path == "/fal-ai/flux/schnell":
                self._json({"images": [{"url": _base() + "/files/out.png",
                                        "width": 1024, "height": 1024}]})
            elif self.path == "/queue/fal-ai/wan":
                self._json(
                    {
                        "request_id": "req-1",
                        "status_url": _base() + "/status/req-1",
                        "response_url": _base() + "/result/req-1",
                    }
                )
            else:
                self._json({"detail": "not found"}, 404)

        def do_GET(self):
            self._record()
            if self.path == "/status/req-1":
                self._json({"status": state["status"]})
            elif self.path == "/result/req-1":
                self._json({"video": {"url": _base() + "/files/out.mp4"}})
            elif self.path == "/files/out.png":
                self._bytes(PNG, "image/png")
            elif self.path == "/files/out.mp4":
                self._bytes(MP4, "video/mp4")
            else:
                self._json({"detail": "not found"}, 404)

        def _bytes(self, data, content_type):
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]

    def _base():
        return f"http://127.0.0.1:{port}"

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield _base(), state
    finally:
        server.shutdown()


# ---------- pricing (pure arithmetic, no HTTP) ----------


def test_fal_pricing_per_megapixel_rounds_up():
    pricing = FalPricing({"mode": "per_megapixel", "usd_per_mp": 0.003})
    one = pricing.estimate(MediaRequest("x"), "fal-ai/flux/schnell", 512, 512, 0)
    two = pricing.estimate(MediaRequest("x"), "fal-ai/flux/schnell", 1024, 1024, 0)
    wide = pricing.estimate(MediaRequest("x"), "fal-ai/flux/schnell", 1920, 1080, 0)
    assert one.usd == pytest.approx(0.003)
    assert two.usd == pytest.approx(0.006)
    assert wide.usd == pytest.approx(0.009)  # 2.07 MP -> 3 MP


def test_fal_pricing_per_second_tiers():
    pricing = FalPricing(
        {
            "mode": "per_second",
            "tiers": [
                {"max_height": 720, "usd_per_s": 0.10},
                {"max_height": 1080, "usd_per_s": 0.15},
            ],
        }
    )
    r720 = MediaRequest("x", kind="video", width=1280, height=720, seconds=5)
    r1080 = MediaRequest("x", kind="video", width=1920, height=1080, seconds=5)
    assert pricing.estimate(r720, "wan", 1280, 720, 5).usd == pytest.approx(0.50)
    assert pricing.estimate(r1080, "wan", 1920, 1080, 5).usd == pytest.approx(0.75)


def test_estimate_uses_defaults_and_video_is_gated(tmp_path, fal_server):
    base, _ = fal_server
    backend = FalMediaBackend(_media_cfg(tmp_path, base))
    assert isinstance(backend, MediaBackend)
    estimate = backend.estimate(MediaRequest("a fox"))
    assert estimate.usd == pytest.approx(0.006)
    with pytest.raises(MediaError, match="video generation is disabled"):
        backend.estimate(MediaRequest("a clip", kind="video"))


def test_video_estimate_when_enabled(tmp_path, fal_server):
    base, _ = fal_server
    backend = FalMediaBackend(_media_cfg(tmp_path, base, video=True))
    estimate = backend.estimate(MediaRequest("a clip", kind="video"))
    assert estimate.usd == pytest.approx(0.50)
    assert "720p tier" in estimate.basis
    assert backend.supports("video") is True


# ---------- caps ----------


def test_per_request_cap_refuses_before_any_http(tmp_path, fal_server, monkeypatch):
    base, state = fal_server
    monkeypatch.setenv("FAL_KEY", "test-key")
    backend = FalMediaBackend(_media_cfg(tmp_path, base, image_cap=0.001))
    with pytest.raises(MediaError, match="per-request cap"):
        backend.generate(MediaRequest("a fox"))
    assert state["requests"] == []
    assert backend.usage.entries() == []


def test_monthly_cap_refuses_before_any_http(tmp_path, fal_server, monkeypatch):
    base, state = fal_server
    monkeypatch.setenv("FAL_KEY", "test-key")
    cfg = _media_cfg(tmp_path, base, monthly=25.0)
    UsageLog(cfg["usage_log"]).record(
        provider="fal.ai", model="fal-ai/flux/schnell", kind="image",
        params={}, estimate_usd=24.995, actual_usd=24.995, status="ok",
    )
    backend = FalMediaBackend(cfg)
    with pytest.raises(MediaError, match="monthly media budget reached"):
        backend.generate(MediaRequest("a fox"))
    assert state["requests"] == []
    assert len(backend.usage.entries()) == 1  # only the pre-seeded row


def test_missing_key_is_a_clean_error_and_no_http(tmp_path, fal_server, monkeypatch):
    base, state = fal_server
    monkeypatch.delenv("FAL_KEY", raising=False)
    backend = FalMediaBackend(_media_cfg(tmp_path, base))
    with pytest.raises(MediaError, match="FAL_KEY is not set"):
        backend.generate(MediaRequest("a fox"))
    assert state["requests"] == []


# ---------- image path ----------


def test_generate_image_downloads_logs_and_reports_cost(tmp_path, fal_server, monkeypatch):
    base, state = fal_server
    monkeypatch.setenv("FAL_KEY", "test-key-123")
    backend = FalMediaBackend(_media_cfg(tmp_path, base))
    result = backend.generate(MediaRequest("A red fox on snow!"))

    assert result.path.exists() and result.path.read_bytes() == PNG
    assert result.path.suffix == ".png"
    assert result.path.parent == tmp_path / "inbox" / "fal"
    assert "a-red-fox-on-snow" in result.path.name
    assert result.actual_usd == pytest.approx(0.006)
    assert backend.remaining_usd() == pytest.approx(24.994)

    post = state["requests"][0]
    assert post["auth"] == "Key test-key-123"
    assert post["body"]["image_size"] == {"width": 1024, "height": 1024}
    assert post["body"]["prompt"] == "A red fox on snow!"

    rows = backend.usage.entries()
    assert len(rows) == 1
    assert rows[0]["kind"] == "image" and rows[0]["actual_usd"] == pytest.approx(0.006)
    assert "prompt" not in rows[0]["params"]  # prompts are not logged
    assert "test-key-123" not in (tmp_path / "usage.jsonl").read_text()


def test_budget_warning_and_then_hard_stop(tmp_path, fal_server, monkeypatch):
    base, state = fal_server
    monkeypatch.setenv("FAL_KEY", "test-key")
    backend = FalMediaBackend(_media_cfg(tmp_path, base, monthly=0.007))
    first = backend.generate(MediaRequest("one"))
    assert "budget warning" in first.budget_note or "budget now reached" in first.budget_note
    with pytest.raises(MediaError, match="monthly media budget reached"):
        backend.generate(MediaRequest("two"))
    assert len([r for r in state["requests"] if r["method"] == "POST"]) == 1


# ---------- failure path ----------


def test_403_locked_account_surfaces_clean_error_and_logs_zero(tmp_path, fal_server, monkeypatch):
    base, state = fal_server
    monkeypatch.setenv("FAL_KEY", "test-key")
    state["fail_status"] = 403
    state["fail_body"] = '{"detail":"User is locked. Reason: Exhausted balance"}'
    backend = FalMediaBackend(_media_cfg(tmp_path, base))
    with pytest.raises(MediaError) as err:
        backend.generate(MediaRequest("a fox"))
    assert "balance" in str(err.value)
    assert "test-key" not in str(err.value)
    rows = backend.usage.entries()
    assert len(rows) == 1 and rows[0]["status"] == "failed"
    assert rows[0]["actual_usd"] == 0
    assert backend.usage.month_total() == 0


# ---------- video path ----------


def test_generate_video_queue_flow(tmp_path, fal_server, monkeypatch):
    base, state = fal_server
    monkeypatch.setenv("FAL_KEY", "test-key")
    backend = FalMediaBackend(_media_cfg(tmp_path, base, video=True))
    result = backend.generate(MediaRequest("a slow wave", kind="video", seconds=5))

    assert result.path.exists() and result.path.read_bytes() == MP4
    assert result.path.suffix == ".mp4"
    assert result.actual_usd == pytest.approx(0.50)
    assert result.request_id == "req-1"
    paths = [r["path"] for r in state["requests"]]
    assert "/queue/fal-ai/wan" in paths
    assert "/status/req-1" in paths and "/result/req-1" in paths
    assert backend.usage.entries()[0]["kind"] == "video"


def test_video_timeout_is_clean_and_logged_failed(tmp_path, fal_server, monkeypatch):
    base, state = fal_server
    monkeypatch.setenv("FAL_KEY", "test-key")
    state["status"] = "IN_PROGRESS"
    cfg = _media_cfg(tmp_path, base, video=True)
    cfg["fal"]["video_timeout_s"] = 0.05
    backend = FalMediaBackend(cfg)
    with pytest.raises(MediaError, match="did not finish"):
        backend.generate(MediaRequest("a slow wave", kind="video"))
    rows = backend.usage.entries()
    assert len(rows) == 1 and rows[0]["status"] == "failed"
    assert list((tmp_path / "inbox").glob("*")) == []


# ---------- usage log ----------


def test_usage_log_tolerates_corrupt_lines(tmp_path):
    path = tmp_path / "usage.jsonl"
    path.write_text("{not json}\n" + json.dumps({"ts": "2026-12-01T10:00:00+05:30", "status": "ok",
                                                 "actual_usd": 1.5}) + "\n")
    log = UsageLog(path)
    assert len(log.entries()) == 1
    assert log.month_total(now=__import__("datetime").datetime(2026, 12, 15)) == pytest.approx(1.5)
    assert log.month_total(now=__import__("datetime").datetime(2027, 1, 1)) == 0


def test_usage_log_rounds_and_keeps_only_current_month(tmp_path):
    log = UsageLog(tmp_path / "u.jsonl")
    now = __import__("datetime").datetime.now().astimezone()
    log.record(provider="fal.ai", model="m", kind="image", params={},
               estimate_usd=0.006, actual_usd=0.006)
    log.record(provider="fal.ai", model="m", kind="image", params={},
               estimate_usd=0.5, actual_usd=0.0, status="failed")
    assert log.month_total(now) == pytest.approx(0.006)


# ---------- tools ----------


def test_generate_video_tool_and_budget_tool(tmp_path, fal_server, monkeypatch):
    base, _ = fal_server
    monkeypatch.setenv("FAL_KEY", "test-key")
    backend = FalMediaBackend(_media_cfg(tmp_path, base, video=True))
    reg = ToolRegistry()
    for spec in build_media_tools(backend):
        reg.register(spec)
    assert sorted(reg.names()) == ["generate_video", "media_budget"]

    out = reg.execute("generate_video", {"prompt": "a wave", "seconds": 5, "resolution": "720p"})
    assert "video saved to" in out and "estimated $0.5000" in out
    assert "$24.50 left this month" in out

    budget = reg.execute("media_budget", {})
    assert "$0.50 of $25.00" in budget
    assert "image <= $0.05" in budget and "video <= $1.50" in budget


def test_generate_video_tool_refuses_when_disabled(tmp_path, fal_server):
    base, _ = fal_server
    backend = FalMediaBackend(_media_cfg(tmp_path, base, video=False))
    reg = ToolRegistry()
    for spec in build_media_tools(backend):
        reg.register(spec)
    out = reg.execute("generate_video", {"prompt": "a wave"})
    assert out.startswith("error:") and "disabled" in out


def test_generate_video_tool_rejects_bad_resolution(tmp_path, fal_server):
    base, _ = fal_server
    backend = FalMediaBackend(_media_cfg(tmp_path, base, video=True))
    reg = ToolRegistry()
    for spec in build_media_tools(backend):
        reg.register(spec)
    out = reg.execute("generate_video", {"prompt": "x", "resolution": "4k"})
    assert out.startswith("error:") and "unsupported resolution" in out


def test_media_tools_register_in_the_main_registry(tmp_path, fal_server):
    from jarvis.tools import build_tool_registry

    base, _ = fal_server
    backend = FalMediaBackend(_media_cfg(tmp_path, base, video=True))
    reg = build_tool_registry({"sandbox_dir": "/tmp/jarvis-test"}, media=backend)
    assert {"generate_video", "media_budget"} <= set(reg.names())


# ---------- construction / config ----------


def test_media_disabled_returns_none():
    assert build_media_backend({"enabled": False}) is None


def test_unknown_backend_raises():
    with pytest.raises(MediaError, match="unknown media.backend"):
        build_media_backend({"enabled": True, "backend": "runway"})


def test_build_from_shipped_config_is_blocked_by_enabled_false(cfg):
    assert build_media_backend(cfg.media_cfg()) is None
    assert cfg.media_cfg()["caps"]["monthly_usd"] == 25.0
    assert cfg.media_cfg()["fal"]["video"]["enabled"] is False
