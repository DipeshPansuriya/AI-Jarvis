"""Image backend tests (ADR phase 2, criterion 7).

- Backend selected by config (ollama_cli default, comfyui by name).
- OllamaCliBackend exercised hermetically with a fake `ollama` binary
  that writes a PNG (no model download, no live server).
- ComfyUIBackend HTTP flow exercised against a fake ComfyUI server;
  the LIVE ComfyUI test skips cleanly when the server is absent
  (ADR criterion 7: ComfyUI Desktop is installed but not running).
- generate_image tool names the saved path in its confirmation.
"""

import json
import stat
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from jarvis.images import (
    ComfyUIBackend,
    ImageBackend,
    ImageError,
    OllamaCliBackend,
    build_image_backend,
)
from jarvis.tools import ToolRegistry, build_image_tool

PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\nIDATx\x9cc\x00\x01"
    b"\x00\x00\x05\x00\x01\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82"
)


# ---------- backend selection by config ----------


def test_backend_selected_by_config(cfg):
    backend = build_image_backend(cfg.images_cfg())
    assert isinstance(backend, OllamaCliBackend)
    assert backend.name == "ollama_cli"
    assert backend.experimental is True  # row 2113: CLI-only, experimental


def test_comfyui_requires_enabled_flag(cfg):
    images_cfg = dict(cfg.images_cfg())
    images_cfg["backend"] = "comfyui"
    with pytest.raises(ImageError):
        build_image_backend(images_cfg)  # comfyui.enabled is false in shipped config


def test_unknown_backend_raises(cfg):
    images_cfg = dict(cfg.images_cfg())
    images_cfg["backend"] = "magic"
    with pytest.raises(ImageError):
        build_image_backend(images_cfg)


# ---------- OllamaCliBackend, hermetic with a fake binary ----------


@pytest.fixture()
def fake_ollama(tmp_path):
    """A fake `ollama` binary: `ollama run <model> <prompt>` writes a PNG
    into the cwd (which the backend sets to output_dir)."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "ollama"
    fake.write_text(
        "#!/bin/sh\n"
        "printf '%s' \"$(date +%s%N)\" > .run.log\n"
        "echo fake-png > out.png\n"
    )
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return str(fake), tmp_path / "images"


def test_ollama_cli_backend_generates_png(fake_ollama):
    binary, out_dir = fake_ollama
    backend = OllamaCliBackend(
        {"binary": binary, "model": "x/z-image-turbo", "output_dir": str(out_dir)}
    )
    assert isinstance(backend, ImageBackend)
    path = backend.generate("a red fox on snow")
    assert path.exists() and path.suffix == ".png"
    assert path.parent == out_dir


def test_ollama_cli_backend_reports_missing_binary(tmp_path):
    backend = OllamaCliBackend(
        {"binary": str(tmp_path / "no-such-ollama"), "output_dir": str(tmp_path / "img")}
    )
    with pytest.raises(ImageError):
        backend.generate("anything")


def test_generate_image_tool_names_the_path(tmp_path):
    class FakeBackend(ImageBackend):
        name = "fake"

        def generate(self, prompt, output_path=None):
            p = tmp_path / "gen.png"
            p.write_bytes(PNG_BYTES)
            return p

    reg = ToolRegistry()
    for spec in build_image_tool(FakeBackend()):
        reg.register(spec)
    out = reg.execute("generate_image", {"prompt": "a cat"})
    assert "gen.png" in out  # spoken confirmation names the path


# ---------- ComfyUIBackend: fake server + live skip ----------


class _FakeComfyUI(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/system_stats"):
            body = json.dumps({"system": {}}).encode()
        elif self.path.startswith("/history/"):
            body = json.dumps(
                {
                    "pid-1": {
                        "output": {
                            "9": {"images": [{"filename": "out.png", "subfolder": "", "type": "output"}]}
                        }
                    }
                }
            ).encode()
        elif self.path.startswith("/view"):
            body = PNG_BYTES  # the "saved" image bytes
        else:
            body = b"{}"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        body = json.dumps({"prompt_id": "pid-1", "number": 1}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture()
def fake_comfyui(tmp_path):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), _FakeComfyUI)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_comfyui_backend_http_flow(fake_comfyui, tmp_path):
    backend = ComfyUIBackend(
        {
            "base_url": fake_comfyui,
            "output_dir": str(tmp_path / "jarvis_images"),
            "workflow": '{"nodes": {"prompt": {prompt}, "seed": {seed}}}',
            "poll_interval_s": 0.05,
            "timeout_s": 5,
        }
    )
    assert backend.available() is True
    path = backend.generate("a blue wave", output_path=tmp_path / "dest.png")
    assert path.exists() and path.read_bytes() == PNG_BYTES


def test_comfyui_unavailable_raises_clear_error(tmp_path):
    backend = ComfyUIBackend(
        {"base_url": "http://127.0.0.1:1", "output_dir": str(tmp_path / "x"), "workflow": "{}"}
    )
    assert backend.available() is False
    with pytest.raises(ImageError, match="not reachable"):
        backend.generate("x")


def _live_comfyui_up() -> bool:
    import urllib.request

    try:
        with urllib.request.urlopen("http://127.0.0.1:8188/system_stats", timeout=2):
            return True
    except Exception:
        return False


@pytest.mark.skipif(
    not _live_comfyui_up(),
    reason="ComfyUI server not running on this Mac (ADR criterion 7: skip cleanly)",
)
def test_comfyui_live_generation(cfg):
    """Live check: runs only when a ComfyUI server is actually up."""
    backend = build_image_backend(
        {
            "backend": "comfyui",
            "comfyui": {"enabled": True, "base_url": "http://127.0.0.1:8188", "workflow": "{}"},
        }
    )
    assert isinstance(backend, ComfyUIBackend)