"""Web dashboard tests (`jarvis ui`).

Covered here:

- the page itself: 200 HTML, full-width CSS markers, no centered column,
  one nav entry per panel;
- the JSON API: status, overview (real memory/reminder/media/browser data),
  memory search, reminders, calendar through the fake backend, media,
  browser audit + shots, config;
- redaction: a fake secret in the config never reaches the client, while
  non-secrets (`max_tokens`, `*_env` names) survive;
- voice: POST /api/voice happy path (stubbed STT/TTS, real ffmpeg) plus
  oversize / non-audio / bad-base64 / missing-ffmpeg / timeout / empty
  transcript rejections, secret scrubbing, and the audio route's traversal
  guard;
- the chat error path when the LLM endpoint is down: clean JSON, no
  traceback, actionable hint;
- loopback-only binding and the absence of write endpoints beyond chat/voice.
"""

import base64
import copy
import io
import json
import re
import socket
import threading
import urllib.error
import urllib.request
import wave
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import yaml

from jarvis.cli import main as cli_main
from jarvis.config import JarvisConfig
from jarvis.memory import Fts5MemoryBackend
from jarvis.redaction import REDACTED, needs_redaction, redact_obj, redact_text
from jarvis.reminders import ReminderStore
from jarvis.stages.base import AudioClip, Transcript
from jarvis.webui import (
    JarvisApp,
    create_server,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "config" / "jarvis.yaml"
FAKE_SECRET = "sk-tes...c123"
PANELS = ("overview", "chat", "memory", "reminders", "calendar", "media", "browser", "platform", "config")


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


_TOKEN_RE = re.compile(r'<meta name="jarvis-token" content="([^"]+)">')


def session_token(base: str) -> str:
    """The per-run POST token, read from the served page like the browser does."""
    with urllib.request.urlopen(base + "/", timeout=10) as response:
        return _TOKEN_RE.search(response.read().decode()).group(1)


def call(base: str, path: str, payload: dict | None = None, timeout: float = 15.0):
    """Minimal stdlib client: returns (status, body bytes, content-type)."""
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
        headers["X-Jarvis-Token"] = session_token(base)
    request = urllib.request.Request(
        base + path,
        data=data,
        headers=headers,
        method="POST" if payload is not None else "GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read(), response.headers.get("Content-Type", "")
    except urllib.error.HTTPError as exc:  # 4xx/5xx still carry a JSON body
        return exc.code, exc.read(), exc.headers.get("Content-Type", "")


@pytest.fixture()
def ui(tmp_path, monkeypatch):
    """A live server on an ephemeral port, backed by throwaway data files."""
    # Never read the developer's real ~/.jarvis/config.yaml override.
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(tmp_path / "no-user-config.yaml"))

    raw = copy.deepcopy(JarvisConfig.load(CONFIG_PATH, user_config=False).raw)
    dead_port = free_port()  # closed -> chat must fail cleanly
    raw["llm"]["profiles"]["splash"]["base_url"] = f"http://127.0.0.1:{dead_port}/v1"
    raw["llm"]["profiles"]["splash"]["timeout_s"] = 2
    raw["llm"]["profiles"]["splash"]["api_key"] = FAKE_SECRET
    raw["memory"] = {
        "enabled": True,
        "dir": str(tmp_path / "memory"),
        "db_path": str(tmp_path / "memory.db"),
        "index_paths": [],
    }
    raw["tools"]["reminders_db"] = str(tmp_path / "reminders.db")
    raw["media"]["usage_log"] = str(tmp_path / "usage.jsonl")
    raw["browser"]["audit_log"] = str(tmp_path / "browser" / "audit.jsonl")

    soon = (datetime.now().astimezone() + timedelta(hours=2)).isoformat()
    later = (datetime.now().astimezone() + timedelta(days=2)).isoformat()
    raw["calendar"] = {
        "enabled": False,
        "backend": "fake",
        "read_only": True,
        "apple": {"prompt_for_access": False, "calendars": [], "timeout_s": 10},
        "fake": {
            "fixtures": [
                {
                    "id": "fx-1",
                    "title": "Design review",
                    "start": soon,
                    "end": (datetime.now().astimezone() + timedelta(hours=3)).isoformat(),
                    "calendar": "Work",
                    "location": "Studio",
                },
                {
                    "id": "fx-2",
                    "title": "Dentist",
                    "start": later,
                    "end": (datetime.now().astimezone() + timedelta(days=2, hours=1)).isoformat(),
                    "calendar": "Personal",
                },
            ]
        },
    }

    config_path = tmp_path / "jarvis.yaml"
    config_path.write_text(yaml.safe_dump(raw, sort_keys=False))

    # Seed real data files the panels read from.
    memory = Fts5MemoryBackend(tmp_path / "memory.db")
    for text in (
        "The router admin page is at 192.168.1.1 and the password is in 1Password",
        "Dentist appointment every six months",
        "Prefers dark mode and full-width dashboards",
    ):
        memory.store(text, {"source": "MEMORY.md"})
    memory.close()

    reminders = ReminderStore(tmp_path / "reminders.db")
    reminders.add("Take out the trash", datetime.now() + timedelta(hours=1))
    reminders.add(
        "Stretch break",
        datetime.now() + timedelta(hours=2),
        recurrence="interval",
        interval_s=3600,
    )
    reminders.close()

    (tmp_path / "usage.jsonl").write_text(
        json.dumps(
            {
                "ts": datetime.now().astimezone().isoformat(timespec="seconds"),
                "provider": "fal.ai",
                "model": "fal-ai/flux/schnell",
                "kind": "image",
                "params": {"image_size": {"width": 1024, "height": 1024}},
                "estimate_usd": 0.003,
                "actual_usd": 0.003,
                "status": "ok",
                "path": str(tmp_path / "img.png"),
                "request_id": "req-1",
            }
        )
        + "\n"
    )

    audit_path = tmp_path / "browser" / "audit.jsonl"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(
        json.dumps(
            {
                "ts": datetime.now().astimezone().isoformat(timespec="seconds"),
                "url": "https://example.com/",
                "intent": "smoke: read-only public page",
                "action": "open",
                "result": "ok",
                "meta": {"chars": 917},
            }
        )
        + "\n"
    )

    app = JarvisApp(config_path, "127.0.0.1", 0)
    server = create_server("127.0.0.1", 0, config_path, app=app)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield {
            "base": f"http://127.0.0.1:{server.server_address[1]}",
            "port": server.server_address[1],
            "config_path": config_path,
            "tmp": tmp_path,
            "app": app,
        }
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


# ---------------------------------------------------------------------------
# the page
# ---------------------------------------------------------------------------


def test_index_is_full_width_html(ui):
    status, body, content_type = call(ui["base"], "/")
    html = body.decode()
    assert status == 200
    assert "text/html" in content_type
    assert len(html) > 8000  # a real page, not a stub

    # Full-bleed: the shell spans the viewport and nothing caps the column.
    assert "grid-template-columns:236px minmax(0,1fr)" in html
    assert "width:100%" in html
    assert "100vh" in html
    assert "max-width" not in html.lower()
    assert "margin:0 auto" not in html

    # The rail collapses to a top bar on narrow viewports.
    assert "@media (width < 900px)" in html
    assert "grid-template-columns:1fr" in html

    # One nav entry + one panel per section.
    for panel in PANELS:
        assert f'data-panel="{panel}"' in html
        assert f'id="panel-{panel}"' in html


def test_index_sends_security_headers(ui):
    request = urllib.request.Request(ui["base"] + "/")
    with urllib.request.urlopen(request, timeout=10) as response:
        assert response.headers["X-Content-Type-Options"] == "nosniff"
        assert response.headers["Cache-Control"] == "no-store"
        assert "default-src 'self'" in response.headers["Content-Security-Policy"]


# ---------------------------------------------------------------------------
# JSON API
# ---------------------------------------------------------------------------


def test_status_json(ui):
    status, body, content_type = call(ui["base"], "/api/status")
    assert status == 200
    assert "application/json" in content_type
    payload = json.loads(body)
    data = payload["data"]
    assert payload["ok"] is True
    assert data["service"] == "jarvis-webui"
    assert data["read_only"] is False  # chat/voice/preset/schedule writes exist
    assert set(data["stages"]) == {"wake", "vad", "stt", "tts"}
    assert data["llm"]["profile"] == "splash"
    assert data["llm"]["base_url"].startswith("http://127.0.0.1:")
    assert data["bind"] == f"127.0.0.1:{ui['port']}"


def test_overview_reads_real_data(ui):
    status, body, _ = call(ui["base"], "/api/overview")
    assert status == 200
    data = json.loads(body)["data"]

    assert data["memory"]["chunks"] == 3
    assert data["memory"]["error"] is None
    assert data["reminders"]["total"] == 2
    assert data["reminders"]["pending"] == 2
    assert data["media"]["count"] == 1
    assert data["media"]["used_usd"] == pytest.approx(0.003)
    assert data["media"]["remaining_usd"] == pytest.approx(24.997)
    assert data["browser"]["count"] == 1
    assert data["browser"]["last"]["action"] == "open"
    # Fake calendar fixtures: the overview window is today only.
    assert data["calendar"]["error"] is None
    assert data["calendar"]["count"] == 1
    assert data["calendar"]["today_count"] == 1


def test_memory_search_uses_the_fts5_path(ui):
    status, body, _ = call(ui["base"], "/api/memory?q=router")
    assert status == 200
    data = json.loads(body)["data"]
    assert data["chunks"] == 3
    assert data["hits"], "router must match the seeded fact"
    assert any("router" in hit["text"].lower() for hit in data["hits"])
    assert all(hit["source"] == "MEMORY.md" for hit in data["hits"])

    _, recent_body, _ = call(ui["base"], "/api/memory")
    recent = json.loads(recent_body)["data"]
    assert len(recent["hits"]) == 3
    assert recent["hits"][0]["id"] > recent["hits"][-1]["id"]  # newest first


def test_reminders_panel(ui):
    status, body, _ = call(ui["base"], "/api/reminders")
    assert status == 200
    data = json.loads(body)["data"]
    assert data["total"] == 2
    assert data["pending"] == 2
    assert data["error"] is None
    texts = {item["text"] for item in data["items"]}
    assert texts == {"Take out the trash", "Stretch break"}
    assert any(item["recurrence"] == "interval" for item in data["items"])


def test_calendar_panel_fake_backend(ui):
    status, body, _ = call(ui["base"], "/api/calendar?days=7")
    assert status == 200
    data = json.loads(body)["data"]
    assert data["enabled"] is False
    assert data["backend"] == "fake"
    assert data["note"]  # preview is labelled, never silent
    assert data["error"] is None
    assert data["count"] == 2
    assert {event["title"] for event in data["events"]} == {"Design review", "Dentist"}


def test_media_panel(ui):
    status, body, _ = call(ui["base"], "/api/media")
    assert status == 200
    data = json.loads(body)["data"]
    assert data["count"] == 1
    assert data["used_usd"] == pytest.approx(0.003)
    assert data["cap_usd"] == pytest.approx(25.0)
    entry = data["entries"][0]
    assert entry["provider"] == "fal.ai"
    assert entry["status"] == "ok"


def test_browser_panel_lists_audit_and_shots(ui):
    shots = ui["tmp"] / "browser" / "shots"
    shots.mkdir(parents=True, exist_ok=True)
    (shots / "example.com.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")
    (shots / "ignore.txt").write_text("not an image")

    status, body, _ = call(ui["base"], "/api/browser")
    assert status == 200
    data = json.loads(body)["data"]
    assert data["count"] == 1
    assert data["entries"][0]["url"] == "https://example.com/"
    assert [shot["name"] for shot in data["shots"]] == ["example.com.png"]

    status, image, content_type = call(ui["base"], "/shots/example.com.png")
    assert status == 200
    assert content_type == "image/png"
    assert image.startswith(b"\x89PNG")


def test_shot_route_rejects_traversal(ui):
    status, _, _ = call(ui["base"], "/shots/..%2Fjarvis.yaml")
    assert status == 404
    status, _, _ = call(ui["base"], "/shots/nope.png")
    assert status == 404
    status, _, _ = call(ui["base"], "/shots/ignore.txt")
    assert status == 404


# ---------------------------------------------------------------------------
# redaction
# ---------------------------------------------------------------------------


def test_config_view_never_leaks_the_secret(ui):
    status, body, _ = call(ui["base"], "/api/config")
    assert status == 200
    text = body.decode()
    assert FAKE_SECRET not in text
    assert REDACTED in text
    data = json.loads(body)["data"]
    assert data["redactions"] >= 1
    # Non-secrets must survive: a numeric limit and env-var NAMES.
    assert "max_tokens" in data["text"]
    assert "api_key_env: FAL_KEY" in data["text"]
    assert "password_env: JARVIS_EMAIL_PASSWORD" in data["text"]
    assert "system_prompt" in data["text"]


def test_config_view_strips_comments_and_redacts_key_shaped_values(ui):
    """J-29: the served config carries no maintainer comments, and a key-shaped value is redacted."""
    path = ui["config_path"]
    marker = "sk-comment-example-should-not-leak"
    path.write_text(
        "# base config maintained by Dipesh: internal note\n"
        f"# example token: {marker}\n" + path.read_text() + "\n# trailing note Dipesh\n"
    )
    status, body, _ = call(ui["base"], "/api/config")
    assert status == 200
    data = json.loads(body)["data"]
    text = data["text"]
    assert "Dipesh" not in text
    assert marker not in text
    assert not [line for line in text.splitlines() if line.lstrip().startswith("#")]
    assert data["redactions"] >= 1  # the fixture's api_key value
    # Non-secrets must still survive.
    assert "max_tokens" in text
    assert "api_key_env: FAL_KEY" in text


def test_redact_text_rules():
    text = (
        "llm:\n"
        "  api_key: sk-live-abcdef\n"
        "  max_tokens: 256\n"
        "  token: tk-123\n"
        "email:\n"
        "  password_env: JARVIS_EMAIL_PASSWORD\n"
        "media:\n"
        "  api_key_env: FAL_KEY\n"
        "  password: hunter2\n"
    )
    out, count = redact_text(text)
    assert "sk-live-abcdef" not in out
    assert "tk-123" not in out
    assert "hunter2" not in out
    assert "max_tokens: 256" in out
    assert "JARVIS_EMAIL_PASSWORD" in out
    assert "FAL_KEY" in out
    assert count == 3
    # A misconfigured *_env key (value is not an env NAME) is redacted too.
    broken, _ = redact_text("email:\n  password_env: hunter2\n")
    assert "hunter2" not in broken


def test_redact_text_scrubs_env_values():
    out, count = redact_text("note: pasted sk-env-very-secret here", ["sk-env-very-secret"])
    assert "sk-env-very-secret" not in out
    assert REDACTED in out
    assert count == 1


def test_redact_obj_keeps_env_names_and_limits():
    cleaned = redact_obj(
        {
            "api_key": "sk-x",
            "api_key_env": "FAL_KEY",
            "max_tokens": 256,
            "nested": {"password": "hunter2", "plain": "ok"},
        }
    )
    assert cleaned["api_key"] == REDACTED
    assert cleaned["nested"]["password"] == REDACTED
    assert cleaned["api_key_env"] == "FAL_KEY"
    assert cleaned["max_tokens"] == 256
    assert cleaned["nested"]["plain"] == "ok"


def test_needs_redaction_matrix():
    assert needs_redaction("api_key", "x")
    assert needs_redaction("token", "x")
    assert needs_redaction("password", "x")
    assert needs_redaction("client_secret", "x")
    assert not needs_redaction("max_tokens", 256)
    assert not needs_redaction("api_key_env", "FAL_KEY")
    assert not needs_redaction("password_env", "JARVIS_EMAIL_PASSWORD")
    assert needs_redaction("password_env", "hunter2")


# ---------------------------------------------------------------------------
# chat
# ---------------------------------------------------------------------------


def test_chat_endpoint_down_is_a_clean_error(ui):
    status, body, content_type = call(ui["base"], "/api/chat", {"message": "hello jarvis"})
    assert "application/json" in content_type
    assert status == 502
    text = body.decode()
    payload = json.loads(body)
    assert payload["ok"] is False
    assert payload["error"]
    assert payload["hint"]  # actionable, e.g. start Splash
    assert "Traceback" not in text
    assert "File \"" not in text


def test_chat_rejects_empty_and_oversized_messages(ui):
    status, body, _ = call(ui["base"], "/api/chat", {"message": "   "})
    assert status == 400
    assert json.loads(body)["ok"] is False

    status, body, _ = call(ui["base"], "/api/chat", {"message": "x" * 4001})
    assert status == 400
    assert "too long" in json.loads(body)["error"]


def test_chat_rejects_unknown_profile(ui):
    status, body, _ = call(
        ui["base"], "/api/chat", {"message": "hi", "profile": "nope"}
    )
    assert status == 400
    assert "unknown llm profile" in json.loads(body)["error"]


def test_chat_ignores_malformed_history(ui):
    status, body, _ = call(
        ui["base"],
        "/api/chat",
        {"message": "hi", "history": ["junk", {"role": "system", "content": "x"}, 7]},
    )
    # Still a clean upstream failure, not a 500 from bad history.
    assert status == 502
    assert json.loads(body)["ok"] is False


def test_bad_json_body_is_400(ui):
    request = urllib.request.Request(
        ui["base"] + "/api/chat",
        data=b"{not json",
        headers={"Content-Type": "application/json", "X-Jarvis-Token": session_token(ui["base"])},
        method="POST",
    )
    try:
        urllib.request.urlopen(request, timeout=10)
        raise AssertionError("expected HTTP 400")
    except urllib.error.HTTPError as exc:
        assert exc.code == 400
        assert b"invalid JSON" in exc.read()


# ---------------------------------------------------------------------------
# voice: browser push-to-talk (POST /api/voice)
# ---------------------------------------------------------------------------


class _FakeStt:
    name = "fake_stt"

    def __init__(self, text: str = "what is on my calendar"):
        self.text = text
        self.clips: list[AudioClip] = []

    def transcribe(self, clip: AudioClip) -> Transcript:
        self.clips.append(clip)
        return Transcript(text=self.text, language="en", duration_s=clip.duration_s)


class _FakeTts:
    name = "fake_tts"

    def __init__(self):
        self.texts: list[str] = []

    def synthesize(self, text: str) -> AudioClip:
        self.texts.append(text)
        return AudioClip(
            samples=np.zeros(1200, dtype=np.float32),
            sample_rate=24000,
            source="fake-tts",
        )


def _multipart_audio(
    data: bytes,
    *,
    field: str = "audio",
    filename: str = "speech.wav",
    content_type: str = "audio/wav",
) -> tuple[bytes, str]:
    boundary = "----jarvis-test-boundary"
    head = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode()
    return head + data + f"\r\n--{boundary}--\r\n".encode(), f"multipart/form-data; boundary={boundary}"


def post_raw(base: str, path: str, body: bytes, content_type: str, timeout: float = 60.0):
    request = urllib.request.Request(
        base + path,
        data=body,
        headers={"Content-Type": content_type, "X-Jarvis-Token": session_token(base)},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def _stub_chat(monkeypatch, ui, reply: str = "Nothing scheduled today."):
    def fake_chat(message, history=None, profile=None):
        return {
            "ok": True,
            "data": {"reply": reply, "model": "stub-model", "profile": "stub", "elapsed_ms": 2},
        }

    monkeypatch.setattr(ui["app"], "chat", fake_chat)


def test_voice_happy_path_transcribes_replies_and_serves_audio(ui, monkeypatch, hello_wav):
    stt, tts = _FakeStt(), _FakeTts()
    ui["app"]._stt_stage = stt
    ui["app"]._tts_stage = tts
    _stub_chat(monkeypatch, ui)

    body, content_type = _multipart_audio(hello_wav.read_bytes())
    status, raw = post_raw(ui["base"], "/api/voice", body, content_type)
    payload = json.loads(raw)
    assert status == 200, payload
    assert payload["ok"] is True
    data = payload["data"]
    assert data["transcript"] == "what is on my calendar"
    assert data["reply"] == "Nothing scheduled today."
    assert data["tts_error"] is None
    assert data["audio_url"].startswith("/api/voice/audio/")
    assert data["audio_url"].endswith(".wav")

    # ffmpeg normalised the browser wav to 16 kHz mono before STT.
    assert len(stt.clips) == 1
    assert stt.clips[0].sample_rate == 16000
    assert stt.clips[0].samples.ndim == 1

    # GET /api/voice/audio/<id> serves the synthesized reply wav.
    audio_status, audio_body, audio_type = call(ui["base"], data["audio_url"])
    assert audio_status == 200
    assert "audio/wav" in audio_type
    assert audio_body[:4] == b"RIFF"
    with wave.open(io.BytesIO(audio_body), "rb") as handle:
        assert handle.getnchannels() == 1
        assert handle.getframerate() == 24000
        assert handle.getnframes() > 0
    assert tts.texts == ["Nothing scheduled today."]


def test_voice_json_base64_upload(ui, monkeypatch, hello_wav):
    ui["app"]._stt_stage = _FakeStt("hello from base64")
    ui["app"]._tts_stage = _FakeTts()
    _stub_chat(monkeypatch, ui, "hi")
    body = json.dumps(
        {"audio_b64": base64.b64encode(hello_wav.read_bytes()).decode(), "mime": "audio/wav"}
    ).encode()
    status, raw = post_raw(ui["base"], "/api/voice", body, "application/json")
    assert status == 200
    data = json.loads(raw)["data"]
    assert data["transcript"] == "hello from base64"


def test_voice_rejects_non_audio_cleanly(ui):
    status, raw = post_raw(ui["base"], "/api/voice", b"just text", "text/plain")
    payload = json.loads(raw)
    assert status == 415
    assert payload["ok"] is False
    assert "unsupported content type" in payload["error"]
    assert "Traceback" not in raw.decode()


def test_voice_rejects_non_audio_multipart_part(ui):
    body, content_type = _multipart_audio(
        b"not audio", filename="notes.txt", content_type="text/plain"
    )
    status, raw = post_raw(ui["base"], "/api/voice", body, content_type)
    assert status == 415
    assert "unsupported audio type" in json.loads(raw)["error"]


def test_voice_rejects_oversize_upload(ui, monkeypatch):
    original = ui["app"].voice_cfg()
    monkeypatch.setattr(ui["app"], "voice_cfg", lambda: {**original, "max_upload_bytes": 1024})
    status, raw = post_raw(ui["base"], "/api/voice", b"\0" * 4096, "audio/wav")
    payload = json.loads(raw)
    assert status == 413
    assert "too large" in payload["error"]


def test_voice_rejects_bad_base64(ui):
    body = json.dumps({"audio_b64": "not base64!!", "mime": "audio/webm"}).encode()
    status, raw = post_raw(ui["base"], "/api/voice", body, "application/json")
    assert status == 400
    assert "base64" in json.loads(raw)["error"]


def test_voice_without_ffmpeg_is_a_clean_503(ui, monkeypatch, hello_wav):
    ui["app"]._stt_stage = _FakeStt()
    monkeypatch.setattr("jarvis.webui.shutil.which", lambda name: None)
    body, content_type = _multipart_audio(hello_wav.read_bytes())
    status, raw = post_raw(ui["base"], "/api/voice", body, content_type)
    payload = json.loads(raw)
    assert status == 503
    assert "ffmpeg" in payload["error"]


def test_voice_ffmpeg_timeout_is_a_clean_504(ui, monkeypatch, hello_wav):
    import subprocess

    ui["app"]._stt_stage = _FakeStt()

    def boom(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="ffmpeg", timeout=0.1)

    monkeypatch.setattr("jarvis.webui.subprocess.run", boom)
    body, content_type = _multipart_audio(hello_wav.read_bytes())
    status, raw = post_raw(ui["base"], "/api/voice", body, content_type)
    payload = json.loads(raw)
    assert status == 504
    assert "timed out" in payload["error"]


def test_voice_garbage_audio_is_a_clean_400(ui):
    body, content_type = _multipart_audio(b"\x00" * 512, filename="noise.wav")
    status, raw = post_raw(ui["base"], "/api/voice", body, content_type)
    payload = json.loads(raw)
    assert status == 400
    assert "could not decode" in payload["error"]
    assert "Traceback" not in raw.decode()


def test_voice_empty_transcript_is_422(ui, monkeypatch, hello_wav):
    ui["app"]._stt_stage = _FakeStt("   ")
    body, content_type = _multipart_audio(hello_wav.read_bytes())
    status, raw = post_raw(ui["base"], "/api/voice", body, content_type)
    payload = json.loads(raw)
    assert status == 422
    assert "no speech" in payload["error"]


def test_voice_scrubs_secret_env_values_from_transcript_and_reply(ui, monkeypatch, hello_wav):
    monkeypatch.setenv("JARVIS_EMAIL_PASSWORD", "hunter2-very-secret")
    ui["app"]._stt_stage = _FakeStt("the password is hunter2-very-secret")
    ui["app"]._tts_stage = _FakeTts()
    _stub_chat(monkeypatch, ui, "your password is hunter2-very-secret, noted")
    body, content_type = _multipart_audio(hello_wav.read_bytes())
    status, raw = post_raw(ui["base"], "/api/voice", body, content_type)
    assert status == 200
    data = json.loads(raw)["data"]
    assert "hunter2-very-secret" not in raw.decode()
    assert REDACTED in data["transcript"]
    assert REDACTED in data["reply"]


def test_voice_disabled_returns_403(ui, monkeypatch):
    original = ui["app"].voice_cfg()
    monkeypatch.setattr(ui["app"], "voice_cfg", lambda: {**original, "enabled": False})
    status, raw = post_raw(ui["base"], "/api/voice", b"x", "audio/wav")
    assert status == 403
    assert "disabled" in json.loads(raw)["error"]


def test_voice_audio_route_rejects_traversal_and_unknown_ids(ui):
    for path in (
        "/api/voice/audio/..%2F..%2Fetc%2Fpasswd",
        "/api/voice/audio/%2e%2e%2fjarvis.yaml",
        "/api/voice/audio/deadbeef.wav",
        "/api/voice/audio/" + "a" * 32 + "..wav",
    ):
        status, raw, _ = call(ui["base"], path)
        assert status == 404, path
        assert json.loads(raw)["ok"] is False


# ---------------------------------------------------------------------------
# surface: loopback only, read-only
# ---------------------------------------------------------------------------


def test_bind_is_loopback_only():
    with pytest.raises(ValueError, match="loopback"):
        create_server("0.0.0.0", 0, CONFIG_PATH)
    with pytest.raises(ValueError, match="loopback"):
        create_server("192.168.1.10", 0, CONFIG_PATH)


def test_no_write_endpoints_except_chat_and_voice(ui):
    status, body, _ = call(ui["base"], "/api/config", {"anything": 1})
    assert status == 405
    assert "no write endpoint" in json.loads(body)["error"]
    status, _, _ = call(ui["base"], "/api/whatever")
    assert status == 404


def test_index_has_push_to_talk_mic_wiring(ui):
    status, body, _ = call(ui["base"], "/")
    html = body.decode()
    assert status == 200
    assert 'id="chat-mic"' in html
    assert "getUserMedia" in html
    assert "MediaRecorder" in html
    assert '"/api/voice"' in html
    assert "new Audio(" in html
    assert 'id="voice-row"' in html


def test_cli_ui_subcommand_passes_host_and_port(monkeypatch):
    captured = {}

    def fake_run_ui(**kwargs):
        captured.update(kwargs)
        return 0

    monkeypatch.setattr("jarvis.webui.run_ui", fake_run_ui)
    assert cli_main(["ui", "--port", "29999"]) == 0
    assert captured["host"] == "127.0.0.1"
    assert captured["port"] == 29999
    assert captured["config_path"] == "config/jarvis.yaml"


def test_chat_endpoint_drops_reasoning(ui, monkeypatch):
    """Row 2327: the web chat payload never carries reasoning/thinking."""
    import jarvis.stages as stages
    from jarvis.stages.base import LlmReply

    class ReasoningLlm:
        name = "stub-reasoning"

        def complete(self, messages, tools=None):
            return LlmReply(
                text="<think>secret internal reasoning</think>Hello there.",
                model="stub",
            )

        def stream(self, messages):
            yield "<think>secret</think>Hello there."

    monkeypatch.setattr(stages, "build_llm", lambda profile: ReasoningLlm())
    status, body, _ = call(ui["base"], "/api/chat", {"message": "hello"})
    payload = json.loads(body)
    assert status == 200, payload
    assert payload["ok"] is True
    assert payload["data"]["reply"] == "Hello there."
    assert "secret" not in body.decode()


# ---------------------------------------------------------------------------
# Lane A hostile-value tests: CSRF / Origin / Host / Content-Type / path guard
# ---------------------------------------------------------------------------


def raw_post(base: str, path: str, body: bytes, headers: dict, timeout: float = 10.0):
    request = urllib.request.Request(base + path, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def test_post_without_token_is_refused(ui):
    status, body = raw_post(
        ui["base"], "/api/chat", b'{"message":"hi"}', {"Content-Type": "application/json"}
    )
    assert status == 403 and body["ok"] is False


def test_post_with_wrong_token_is_refused(ui):
    status, _ = raw_post(
        ui["base"],
        "/api/chat",
        b'{"message":"hi"}',
        {"Content-Type": "application/json", "X-Jarvis-Token": "guess"},
    )
    assert status == 403


def test_post_foreign_origin_and_host_are_refused(ui, tmp_path):
    token = session_token(ui["base"])
    victim = tmp_path / "victim.txt"
    victim.write_text("keep")
    body = json.dumps({"path": str(victim), "force": True}).encode()
    for extra in ({"Origin": "http://evil.example.com"}, {"Origin": "null"}, {"Host": "evil.example.com"}):
        headers = {"Content-Type": "text/plain", "X-Jarvis-Token": token, **extra}
        status, _ = raw_post(ui["base"], "/api/platform/presets/chat-simple/install", body, headers)
        assert status == 403, extra
    assert victim.read_text() == "keep"


def test_post_requires_json_content_type(ui):
    token = session_token(ui["base"])
    status, _ = raw_post(
        ui["base"], "/api/chat", b'{"message":"hi"}', {"Content-Type": "text/plain", "X-Jarvis-Token": token}
    )
    assert status == 415


def test_get_with_foreign_host_is_refused(ui):
    request = urllib.request.Request(ui["base"] + "/", headers={"Host": "evil.example.com"})
    with pytest.raises(urllib.error.HTTPError) as err:
        urllib.request.urlopen(request, timeout=10)
    assert err.value.code == 403


def test_preset_install_path_outside_config_dir_is_refused(ui, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    victim = tmp_path / "victim.txt"
    victim.write_text("keep")
    for hostile in (str(victim), "../../victim.txt", "/etc/hosts", "config/presets/../../victim.txt"):
        status, body, _ = call(
            ui["base"], "/api/platform/presets/chat-simple/install", {"path": hostile, "force": True}
        )
        assert status == 409, hostile
    assert victim.read_text() == "keep"


def test_status_does_not_claim_read_only(ui):
    status, body, _ = call(ui["base"], "/api/status")
    assert json.loads(body)["data"]["read_only"] is False


def test_chat_non_string_message_is_400_and_oversize_is_413(ui):
    status, _, _ = call(ui["base"], "/api/chat", {"message": 123})
    assert status == 400
    token = session_token(ui["base"])
    big = b'{"message":"' + b"a" * 1_500_000 + b'"}'
    # The server answers 413 and closes without reading the body, so the client
    # write may hit a broken pipe; read the early response either way.
    import http.client

    conn = http.client.HTTPConnection("127.0.0.1", ui["port"], timeout=10)
    conn.putrequest("POST", "/api/chat")
    conn.putheader("Content-Type", "application/json")
    conn.putheader("X-Jarvis-Token", token)
    conn.putheader("Content-Length", str(len(big)))
    conn.endheaders()
    try:
        conn.sock.sendall(big)
    except OSError:
        pass  # the server may close before the whole body is sent
    assert conn.getresponse().status == 413
    conn.close()


def test_unsupported_methods_are_json_405(ui):
    request = urllib.request.Request(ui["base"] + "/api/chat", method="OPTIONS")
    with pytest.raises(urllib.error.HTTPError) as err:
        urllib.request.urlopen(request, timeout=10)
    assert err.value.code == 405
    assert json.loads(err.value.read())["ok"] is False


def test_csp_has_no_unsafe_inline_script_and_uses_nonce(ui):
    with urllib.request.urlopen(ui["base"] + "/", timeout=10) as response:
        csp = response.headers["Content-Security-Policy"]
        html = response.read().decode()
    script_src = next(p for p in csp.split(";") if "script-src" in p)
    assert "unsafe-inline" not in script_src
    nonce = re.search(r"'nonce-([^']+)'", script_src).group(1)
    assert f'<script nonce="{nonce}">' in html


def test_playlist_upload_is_not_handed_to_ffmpeg(ui):
    status, raw = post_raw(ui["base"], "/api/voice", b"#EXTM3U\nfile:///etc/hosts\n", "audio/wav")
    assert status == 400


def test_voice_replies_are_pruned(ui):
    app = ui["app"]
    audio = app.audio_dir()
    for i in range(60):
        (audio / (f"{i:032x}.wav")).write_bytes(b"x")
    app._prune_audio_dir(keep=10)
    assert len(list(audio.glob("*.wav"))) == 10
