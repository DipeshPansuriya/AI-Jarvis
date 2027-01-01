"""CLI trial with the fake engine (no model, no MLX): full protocol + wav I/O."""

import json
import wave
from pathlib import Path

import numpy as np

from jarvis.haru.cli import main


def _write_wav(path: Path, samples: np.ndarray, rate: int) -> None:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes((np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes())


def test_trial_fake_runs_protocol_and_writes_reply(tmp_path, capsys):
    rate = 16000
    t = np.arange(rate * 2) / rate
    user = tmp_path / "user.wav"
    _write_wav(user, 0.2 * np.sin(2 * np.pi * 220 * t), rate)
    out = tmp_path / "reply.wav"

    code = main([
        "trial", "--fake",
        "--user", str(user),
        "--out", str(out),
        "--tail-s", "1",
        "--max-first-audio-s", "10",
    ])
    payload = json.loads(capsys.readouterr().out)
    assert code == 0, payload
    assert payload["ok"] is True
    assert payload["received_frames"] >= 2
    assert payload["user_seconds"] == 2.0  # resampled 16k -> 24k, still 2 s
    assert payload["first_audio_after_ready_s"] is not None
    assert out.exists() and out.stat().st_size > 44
    with wave.open(str(out), "rb") as wav:
        assert wav.getframerate() == 24000
        assert wav.getnchannels() == 1
        assert wav.getnframes() > 0


def test_trial_fake_honours_step_threshold(tmp_path, capsys):
    user = tmp_path / "u.wav"
    _write_wav(user, np.zeros(24000, dtype=np.float32), 24000)
    code = main([
        "trial", "--fake", "--user", str(user), "--tail-s", "1",
        "--max-step-p95-ms", "1",  # the fake is 40 ms/frame, so this must fail
    ])
    payload = json.loads(capsys.readouterr().out)
    assert code == 1
    assert payload["ok"] is False
    assert payload["step_p95_ms"] > 1


def _write_stereo_wav(path: Path) -> None:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(24000)
        wav.writeframes(b"\x00\x00" * 48000)


def test_trial_rejects_a_stereo_user_wav_with_json_not_a_traceback(tmp_path, capsys):
    user = tmp_path / "stereo.wav"
    _write_stereo_wav(user)
    code = main(["trial", "--fake", "--user", str(user), "--tail-s", "1"])
    payload = json.loads(capsys.readouterr().out)
    assert code == 2
    assert payload["ok"] is False
    assert payload["code"] == "bad_user_wav"
    assert "stereo" in payload["message"].lower() or "channels" in payload["message"].lower()


def test_trial_fake_fails_when_the_engine_produces_no_audio(tmp_path, capsys, monkeypatch):
    from jarvis.haru.engine import FakeEngine, FirstFrame, Frame
    from jarvis.haru.server import fake_engine_factory  # noqa: F401  (patched name)

    class _SilentEngine(FakeEngine):
        def begin(self, card: str, reference):
            self.loaded = True
            self.started = True
            return FirstFrame(text="hello", audio=np.zeros(0, dtype=np.float32),
                             rms=0.0, peak=0.0)

        def feed(self, samples):
            return []

    def _factory():
        def _make():
            return _SilentEngine()
        return _make

    monkeypatch.setattr("jarvis.haru.server.fake_engine_factory", _factory)
    user = tmp_path / "u.wav"
    _write_wav(user, np.zeros(24000, dtype=np.float32), 24000)
    out = tmp_path / "reply.wav"
    code = main([
        "trial", "--fake", "--user", str(user), "--out", str(out), "--tail-s", "1",
    ])
    payload = json.loads(capsys.readouterr().out)
    assert code == 1
    assert payload["ok"] is False
    # The helper's empty frame is rejected by the protocol, so nothing is
    # written; a silent engine must never look like a pass.
    assert payload.get("out") is None
    assert not out.exists()
    assert any("0 samples" in str(payload.get("error", "")) for _ in [0])


def test_trial_ok_requires_audio_frames():
    from jarvis.haru.cli import _trial_ok

    assert _trial_ok([], 5, []) is False
    assert _trial_ok([], 5, [np.zeros(0, dtype=np.float32)]) is False
    assert _trial_ok([], 5, [np.zeros(10, dtype=np.float32)]) is True
    assert _trial_ok(["boom"], 5, [np.zeros(10, dtype=np.float32)]) is False
    assert _trial_ok([], 0, [np.zeros(10, dtype=np.float32)]) is False