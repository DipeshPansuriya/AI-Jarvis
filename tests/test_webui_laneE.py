"""Row 2357 lane E web UI hardening: N10, N11, N18, R28, R37, R11, BUG-12, NEW-07."""

import copy
import json
import re
import socket
import threading
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from jarvis import webui
from jarvis.config import JarvisConfig
from jarvis.stages.base import AudioClip
from jarvis.webui import JarvisApp, create_server

REPO = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO / "config" / "jarvis.yaml"


@pytest.fixture()
def server(tmp_path, monkeypatch):
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(tmp_path / "user.yaml"))
    raw = copy.deepcopy(JarvisConfig.load(CONFIG_PATH, user_config=False).raw)
    raw["schedules"] = {"enabled": True, "db_path": str(tmp_path / "s.db"),
                        "jobs": [{"name": "ui-job", "schedule": "every 5 minutes", "runner": "digest",
                                  "channels": ["console", "file"], "prompt": "digest"}]}
    path = tmp_path / "jarvis.yaml"
    path.write_text(yaml.safe_dump(raw))
    srv = create_server("127.0.0.1", 0, path)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        yield srv
    finally:
        srv.shutdown()
        srv.server_close()


def _base(srv):
    return f"http://127.0.0.1:{srv.server_port}"


def test_n10_every_response_forbids_framing_and_page_keeps_nonce(server):
    for path in ("/", "/api/status"):
        resp = urllib.request.urlopen(_base(server) + path, timeout=10)
        csp = resp.headers["Content-Security-Policy"]
        assert "frame-ancestors 'none'" in csp
        assert resp.headers["X-Frame-Options"] == "DENY"
    page_csp = urllib.request.urlopen(_base(server) + "/", timeout=10).headers["Content-Security-Policy"]
    assert re.search(r"nonce-[A-Za-z0-9_-]{10,}", page_csp)


def test_new07_json_responses_carry_no_empty_nonce(server):
    csp = urllib.request.urlopen(_base(server) + "/api/status", timeout=10).headers["Content-Security-Policy"]
    assert "nonce-'" not in csp and "'nonce-'" not in csp


def test_n11_post_that_never_reads_its_body_does_not_poison_the_connection(server):
    token = re.search(r'name="jarvis-token" content="([^"]+)"',
                      urllib.request.urlopen(_base(server) + "/", timeout=10).read().decode()).group(1)
    urllib.request.urlopen(_base(server) + "/api/platform/schedules", timeout=10).read()  # materializes ui-job
    body = b'{"junk": "' + b"x" * 60 + b'"}'
    first = (f"POST /api/platform/schedules/ui-job/enable HTTP/1.1\r\nHost: 127.0.0.1:{server.server_port}\r\n"
             f"Content-Type: application/json\r\nX-Jarvis-Token: {token}\r\nContent-Length: {len(body)}\r\n\r\n"
             ).encode() + body
    second = f"GET /api/status HTTP/1.1\r\nHost: 127.0.0.1:{server.server_port}\r\nConnection: close\r\n\r\n".encode()
    sock = socket.create_connection(("127.0.0.1", server.server_port), timeout=3)
    sock.sendall(first + second)
    data = b""
    try:
        while True:
            chunk = sock.recv(65536)
            if not chunk:
                break
            data += chunk
    except socket.timeout:
        pass  # no more data: stop reading
    sock.close()
    statuses = re.findall(rb"HTTP/1\.[01] (\d{3})", data)
    assert statuses[:2] == [b"200", b"200"], statuses


def test_r28_internal_errors_are_generic_to_the_client_and_logged(server, monkeypatch, capsys):
    app = server.app
    secret_path = "/Users/someone/very/private/path.db"

    def boom(*a, **k):
        raise RuntimeError(secret_path)

    monkeypatch.setattr(app, "_schedule_store", boom)
    out = app.platform_schedules()
    assert secret_path not in json.dumps(out) and out["error"]
    assert secret_path in capsys.readouterr().err
    monkeypatch.setattr(webui.skills.SkillCatalog, "load", boom)
    assert secret_path not in json.dumps(app.platform_skill("x"))
    assert secret_path not in json.dumps(app.platform_skills())
    monkeypatch.setattr(webui.presets_module, "list_presets", boom)
    assert secret_path not in json.dumps(app.platform_presets())
    monkeypatch.setattr(app, "_ui_scheduler", boom)
    assert secret_path not in json.dumps(app.platform_run_schedule("j", "run"))


def test_r37_no_duplicate_section_banners():
    src = Path(webui.__file__).read_text()
    assert src.count("# -- voice (browser push-to-talk)") == 1


def test_n18_tts_files_use_unique_names_and_one_shared_dir(tmp_path, monkeypatch):
    app = JarvisApp(tmp_path / "x.yaml")
    clip = AudioClip(samples=np.zeros(100, dtype=np.float32), sample_rate=16000)
    fake = SimpleNamespace(synthesize=lambda text: clip)
    monkeypatch.setattr("jarvis.stages.build_tts", lambda cfg: fake)
    s1, s2 = app._ui_speaker(None), app._ui_speaker(None)
    s1("same text"), s1("same text"), s2("same text")
    files = list(app._ui_tts_dir().glob("*.wav"))
    assert len(files) == 3 and all(re.fullmatch(r"[0-9a-f]{32}\.wav", f.name) for f in files)


def test_bug12_empty_wav_is_a_clean_400_not_502(tmp_path, monkeypatch):
    app = JarvisApp(tmp_path / "x.yaml")
    monkeypatch.setattr(app, "voice_cfg", lambda: {"enabled": True, "max_upload_bytes": 10**7})
    empty = AudioClip(samples=np.zeros(0, dtype=np.float32), sample_rate=16000)
    monkeypatch.setattr(app, "_convert_upload", lambda audio, vcfg: (empty, None, 200))
    monkeypatch.setattr(app, "stt_stage", lambda: pytest.fail("STT must not run on an empty clip"))
    out = app.voice(b"RIFFxxxx")
    assert out["ok"] is False and out["status"] == 400 and "empty" in out["error"]


@pytest.mark.parametrize("fmt,allowed", [("wav", True), ("mov,mp4,m4a,3gp,3g2,mj2", True), ("matroska,webm", True),
                                         ("ogg", True), ("mp3", True), ("hls", False), ("concat", False),
                                         ("sdp", False), ("image2", False), ("", False)])
def test_r11_format_is_probed_before_decode(tmp_path, monkeypatch, fmt, allowed):
    app = JarvisApp(tmp_path / "x.yaml")
    calls = []

    def fake_run(argv, **kw):
        calls.append(Path(argv[0]).name)
        if Path(argv[0]).name == "ffprobe":
            return SimpleNamespace(returncode=0, stdout=(fmt + "\n").encode(), stderr=b"")
        return SimpleNamespace(returncode=1, stdout=b"", stderr=b"stop here")

    monkeypatch.setattr(webui.subprocess, "run", fake_run)
    monkeypatch.setattr(webui.shutil, "which", lambda name: "/opt/x/ffprobe")
    vcfg = {"ffmpeg": "/opt/x/ffmpeg", "max_seconds": 30, "ffmpeg_timeout_s": 5}
    clip, error, status = app._convert_upload(b"\x00" * 200, vcfg)
    assert clip is None and status == 400
    assert ("ffmpeg" in calls) is allowed
    assert calls[0] == "ffprobe"


def test_bug15_ui_logs_the_signal_that_stops_it_and_exits_cleanly(tmp_path):
    """The UI used to vanish on SIGTERM/SIGHUP with the log ending at the last request."""
    import os
    import signal
    import subprocess
    import sys

    env = {**os.environ, "JARVIS_USER_CONFIG": str(tmp_path / "none.yaml"), "PYTHONUNBUFFERED": "1"}
    code = "import sys; from jarvis.webui import run_ui; sys.exit(run_ui('127.0.0.1', 0, %r))" % str(CONFIG_PATH)
    for sig, name in ((signal.SIGTERM, "SIGTERM"), (signal.SIGHUP, "SIGHUP")):
        proc = subprocess.Popen([sys.executable, "-X", "faulthandler", "-c", code], cwd=REPO, env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            for line in proc.stdout:
                if "Ctrl-C to stop" in line:
                    break
            proc.send_signal(sig)
            out, _ = proc.communicate(timeout=15)
        finally:
            if proc.poll() is None:
                proc.kill()
        assert proc.returncode == 0, (name, proc.returncode, out)
        assert f"received {name}" in out


def test_the_stop_handlers_are_in_place_before_the_ui_says_it_is_ready(monkeypatch, capsys):
    """The SIGHUP test above reads the ready line and signals at once: the handler must already be set."""
    from jarvis import webui

    before = []
    monkeypatch.setattr(webui, "_install_stop_handlers", lambda: before.append(capsys.readouterr().out))

    def stop_at_once(self, poll_interval=0.5):
        raise KeyboardInterrupt

    monkeypatch.setattr("http.server.ThreadingHTTPServer.serve_forever", stop_at_once)
    monkeypatch.setattr("socketserver.BaseServer.serve_forever", stop_at_once)
    assert webui.run_ui("127.0.0.1", 0, str(CONFIG_PATH)) == 0
    assert before and "Ctrl-C to stop" not in before[0]
    assert "Ctrl-C to stop" in capsys.readouterr().out
