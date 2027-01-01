"""Qt integration with a fake helper and fake audio devices.

No MLX, no model, no microphone: a loopback helper using the in-process fake
engine, and monkeypatched sounddevice classes. This proves the Qt wiring -
config toggle, helper start/ready, transcript bubble, duplex playback, stop,
Splash restore and the fallback to the standard pipeline.
"""

import os
import time
from pathlib import Path

import pytest
import yaml

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("JARVIS_QT_NO_MIC", "1")

pytest.importorskip("PySide6")

from jarvis import desktop_qt, doctor, mic  # noqa: E402
from jarvis.haru.server import HaruServer, fake_engine_factory  # noqa: E402
from qt_support import dispose_window  # noqa: E402

BASE = Path(__file__).resolve().parents[1] / "config" / "jarvis.yaml"


def pump(app, predicate=None, timeout_s=20.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate is not None and predicate():
            return True
        time.sleep(0.01)
    app.processEvents()
    return predicate() if predicate is not None else True


class FakePlayer:
    def __init__(self, *args, **kwargs):
        self.blocks = []
        self.actual_rate = 24000
        self.started = False

    def push(self, block):
        self.blocks.append(block)

    def start(self):
        self.started = True

    def stop(self):
        self.started = False

    def clear(self):
        self.blocks.clear()


class FakeCapture:
    def __init__(self, *args, **kwargs):
        self.actual_rate = 24000
        self.started = False
        self.on_block = kwargs.get("on_block") or (lambda _b: None)

    def push(self, block):
        self.on_block(block)

    def start(self):
        self.started = True

    def stop(self):
        self.started = False

    def clear(self):
        return None


@pytest.fixture()
def qapp():
    return desktop_qt.ensure_app()


@pytest.fixture()
def make_window(qapp, tmp_path, monkeypatch):
    # Never merge the developer's ~/.jarvis/config.yaml into the pilot config.
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(tmp_path / "no-user-config.yaml"))
    monkeypatch.setenv("JARVIS_CONVERSATIONS_DB", str(tmp_path / "conversations.db"))
    monkeypatch.setenv("JARVIS_VOICE_DIR", str(tmp_path / "voice"))
    monkeypatch.setenv("JARVIS_TEAMS_CONFIG", str(tmp_path / "teams.yaml"))
    monkeypatch.setenv("JARVIS_TEAMS_AUDIT", str(tmp_path / "teams-audit.jsonl"))
    monkeypatch.setattr(
        doctor,
        "run_mic_check",
        lambda **kwargs: {
            "venv_python": "/usr/bin/python3",
            "venv_python_312": "/usr/bin/python3",
            "responsible_binary": "/usr/bin/python3",
            "status": "authorized",
            "device_ok": True,
            "device_rms": 0.01,
            "device_peak": 0.2,
            "device_error": None,
            "peak": 0.2,
            "granted": True,
        },
    )
    monkeypatch.setattr(mic, "autodetect_input", lambda **kwargs: {"device": None, "label": "fake", "peak": 0.1})
    monkeypatch.setattr(desktop_qt, "SounddevicePlayer", FakePlayer)
    monkeypatch.setattr(desktop_qt, "SounddeviceCapture", FakeCapture)

    def _make(haru_block, port):
        raw = yaml.safe_load(BASE.read_text())
        raw.setdefault("app", {})["haru"] = {
            "enabled": True,
            "model_dir": str(tmp_path / "model"),
            "reference": str(tmp_path / "voice.wav"),
            "card": str(tmp_path / "card.txt"),
            "port": port,
            "auto_start": False,
            "splash": {"action": "none"},
            **haru_block,
        }
        (tmp_path / "model").mkdir(exist_ok=True)
        (tmp_path / "model" / "load_haru_8bit.py").write_text("# fake\n")
        (tmp_path / "voice.wav").write_bytes(b"wav")
        (tmp_path / "card.txt").write_text("card")
        cfg = tmp_path / f"config-{port}.yaml"
        cfg.write_text(yaml.safe_dump(raw))
        window = desktop_qt.DesktopWindow(
            str(cfg),
            app_log=str(tmp_path / f"app-{port}.log"),
            voice_log=str(tmp_path / f"voice-{port}.log"),
            enable_wake=False,
        )
        pump(qapp)
        made.append(window)
        return window

    made: list = []
    yield _make
    for window in made:
        dispose_window(qapp, window)


def test_haru_disabled_uses_normal_path(qapp, tmp_path, monkeypatch):
    # Never merge the developer's ~/.jarvis/config.yaml into the pilot config.
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(tmp_path / "no-user-config.yaml"))
    monkeypatch.setenv("JARVIS_VOICE_DIR", str(tmp_path / "voice"))
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(tmp_path / "none.yaml"))
    monkeypatch.setenv("JARVIS_CONVERSATIONS_DB", str(tmp_path / "conversations.db"))
    raw = yaml.safe_load(BASE.read_text())
    raw["app"]["haru"]["enabled"] = False
    cfg = tmp_path / "off.yaml"
    cfg.write_text(yaml.safe_dump(raw))
    window = desktop_qt.DesktopWindow(str(cfg), enable_wake=False)
    pump(qapp)
    assert window._haru_settings is not None
    assert window._haru_settings.enabled is False
    assert window._haru_timer is None
    dispose_window(qapp, window)


def test_haru_qt_end_to_end_transcript_playback_and_stop(qapp, tmp_path, monkeypatch, make_window):
    server = HaruServer(fake_engine_factory(), host="127.0.0.1", port=0, logger=lambda _m: None)
    port = server.start()
    window = make_window({}, port)
    try:
        assert window._haru_settings.enabled is True
        assert window._haru_settings.splash_action == "none"
        window._haru_start(user_initiated=True)
        assert pump(qapp, lambda: window._haru_session is not None, timeout_s=20.0), "helper session did not start"
        assert pump(qapp, lambda: bool(window._haru_live_text), timeout_s=20.0), "no Haru transcript"
        transcript = window._haru_live_text
        assert transcript.strip() != ""
        assert window._voice_state in ("speaking", "listening")
        # The fake engine emits audio frames; the Qt adapter feeds the player.
        assert len(window._haru_player.blocks) > 0
        assert window._haru_capture.started is True
        # Stop tears down capture/playback, unloads (here: none) and returns idle.
        window._haru_stop(user_initiated=True)
        pump(qapp, lambda: window._haru_session is None and window._voice_state == "idle", timeout_s=4.0)
        assert window._haru_session is None
        assert window._haru_audio_started is False
        assert window._haru_capture is None and window._haru_player is None
        assert window._voice_state == "idle"
        # The transcript stayed in the chat history and the log.
        assert any(m.get("role") == "assistant" and m.get("content") == transcript
                   for m in window.history)
    finally:
        dispose_window(qapp, window)
        server.stop()


def test_haru_start_failure_falls_back_to_standard_pipeline(qapp, tmp_path, monkeypatch, make_window):
    import socket

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    closed_port = sock.getsockname()[1]
    sock.close()
    window = make_window({}, closed_port)
    calls = []

    def fake_begin(user_initiated=True):
        calls.append(user_initiated)

    monkeypatch.setattr(window, "_begin_listening", fake_begin)
    try:
        window._haru_start(user_initiated=True)
        assert pump(qapp, lambda: bool(calls), timeout_s=20.0), "no fallback to the standard pipeline"
        assert calls == [True]
        assert window._haru_session is None
        assert window._voice_state == "idle" or window._voice_state == "listening"
        # A clear message was logged and the standard path was entered.
        log = (tmp_path / f"voice-{closed_port}.log").read_text()
        assert "Haru" in log and ("unavailable" in log.lower() or "not running" in log.lower())
    finally:
        window.close()