"""Wake stage smoke: push-to-talk capture (file and mic modes).

Mic-mode tests inject a fake capture function, so they never touch a
live microphone, PortAudio, or the network. The wake-word slot is implemented
(openWakeWord, P1-2); see test_wake_openwakeword.py for the detection tests.
"""

import copy
import sys

import numpy as np
import pytest

from jarvis.config import JarvisConfig
from jarvis.stages import ModelUnavailableError, build_wake
from jarvis.stages.base import AudioClip
from jarvis.stages.wake import PushToTalkWake, WakeError


def test_push_to_talk_file_capture(cfg: JarvisConfig, hello_wav):
    wake = build_wake(cfg)
    assert isinstance(wake, PushToTalkWake)
    clip = wake.capture_utterance(source=str(hello_wav))
    assert clip.sample_rate == 16000
    assert clip.samples.dtype == np.float32
    assert len(clip.samples) > 1600  # more than 0.1 s of audio


def test_file_capture_without_source_raises(cfg: JarvisConfig):
    wake = PushToTalkWake(cfg.raw["wake"]["push_to_talk"])
    with pytest.raises(WakeError):
        wake.capture_utterance()


def test_wake_word_slot_no_longer_raises_not_implemented(cfg, tmp_path):
    """Enabling builds the openWakeWord stage; missing models are a clean
    ModelUnavailableError, not the old NotImplementedError stub."""
    raw = copy.deepcopy(cfg.raw)
    raw["wake"]["mode"] = "openwakeword"
    raw["pipeline"]["stages"]["wake"] = "openwakeword"
    raw["wake"]["wake_word"].update(
        {
            "enabled": True,
            "engine": "openwakeword",
            "models_dir": str(tmp_path / "missing-models"),
            "download": False,
            "fallback_to_push_to_talk": False,
        }
    )
    cfg2 = JarvisConfig.from_dict(raw, cfg.path)
    with pytest.raises(ModelUnavailableError, match="models not ready"):
        build_wake(cfg2)


# --- mic capture mode: injectable capture function, no live hardware ---


def _tone_capture(seen: list):
    """Deterministic fake capture: 0.5 s of 440 Hz tone. Records its calls."""

    def fake_capture(sample_rate: int, window_s: float):
        seen.append((sample_rate, window_s))
        n = int(sample_rate * 0.5)
        t = np.arange(n, dtype=np.float32) / sample_rate
        samples = (0.2 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
        return AudioClip(samples=samples, sample_rate=sample_rate, source="fake-mic")

    return fake_capture


def test_mic_capture_uses_injected_fn():
    """Mic mode calls the injected capture fn; sounddevice is never needed."""
    seen: list = []
    wake = PushToTalkWake(
        {"capture": "mic", "sample_rate": 16000, "max_seconds": 5},
        capture_fn=_tone_capture(seen),
    )
    clip = wake.capture_utterance()
    assert seen == [(16000, 5.0)]  # window comes from config max_seconds
    assert clip.source == "fake-mic"
    assert clip.sample_rate == 16000
    assert len(clip.samples) == 8000  # 0.5 s


def test_mic_capture_injected_fn_works_without_sounddevice(monkeypatch):
    """With an injected fn, mic capture must not import sounddevice.

    We block the import via sys.modules; the capture must still succeed.
    """
    monkeypatch.setitem(sys.modules, "sounddevice", None)  # forces ImportError
    seen: list = []
    wake = PushToTalkWake(
        {"capture": "mic", "sample_rate": 16000}, capture_fn=_tone_capture(seen)
    )
    clip = wake.capture_utterance()
    assert len(clip.samples) > 0


def test_mic_capture_default_fn_raises_without_sounddevice(monkeypatch):
    """Without injection, mic capture raises WakeError with install guidance."""
    monkeypatch.setitem(sys.modules, "sounddevice", None)  # forces ImportError
    wake = PushToTalkWake({"capture": "mic", "sample_rate": 16000})
    with pytest.raises(WakeError, match="sounddevice"):
        wake.capture_utterance()


def test_mic_capture_default_path_logic_with_fake_sounddevice(monkeypatch):
    """Exercise the DEFAULT (non-injected) capture code path with a fake
    sounddevice module, so the frame-indexing / AudioClip logic is proven
    correct without live hardware or a macOS microphone permission.

    This is the path a real `--mode mic` run takes once the OS grants mic
    access; here we only validate OUR logic, not the OS permission wall.
    """
    import types

    class _FakeStream:
        # Callback stream (R32: reads have a timeout): delivers 1 s of mono
        # float32 in (n, 1) blocks the moment the stream opens.
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def __enter__(self):
            cb = self.kwargs["callback"]
            for _ in range(10):
                data = np.linspace(-0.5, 0.5, 1600, dtype=np.float32).reshape(1600, 1)
                cb(data, 1600, None, None)
            return self

        def __exit__(self, *exc):
            return False

    fake_sd = types.ModuleType("sounddevice")
    made = {}

    def _input_stream(**kwargs):
        made["kwargs"] = kwargs
        return _FakeStream(**kwargs)

    fake_sd.InputStream = _input_stream
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sd)

    wake = PushToTalkWake({"capture": "mic", "sample_rate": 16000, "duration_s": 1})
    clip = wake.capture_utterance()

    # Config was translated into the right PortAudio stream params.
    assert made["kwargs"]["samplerate"] == 16000
    assert made["kwargs"]["channels"] == 1
    assert made["kwargs"]["dtype"] == "float32"
    # Exactly duration_s * sample_rate mono frames were captured.
    assert clip.sample_rate == 16000
    assert len(clip.samples) == 16000
    assert clip.samples.dtype == np.float32
    assert clip.source == "mic"


def test_mic_capture_duration_s_overrides_window():
    """duration_s (fixed-length recording) wins over max_seconds."""
    seen: list = []
    wake = PushToTalkWake(
        {"capture": "mic", "sample_rate": 16000, "max_seconds": 30, "duration_s": 3},
        capture_fn=_tone_capture(seen),
    )
    wake.capture_utterance()
    assert seen == [(16000, 3.0)]


def test_capture_mode_override_mic_beats_file_config():
    """Explicit mode='mic' forces mic capture even if config says file."""
    seen: list = []
    wake = PushToTalkWake(
        {"capture": "file", "sample_rate": 16000}, capture_fn=_tone_capture(seen)
    )
    clip = wake.capture_utterance(mode="mic")
    assert seen == [(16000, 30.0)]  # default max_seconds
    assert clip.source == "fake-mic"


def test_unknown_capture_mode_raises():
    wake = PushToTalkWake({"capture": "telepathy"})
    with pytest.raises(WakeError, match="telepathy"):
        wake.capture_utterance()


def test_cli_duration_override_applies_to_mic_mode_only(cfg: JarvisConfig):
    """--duration N in mic mode sets wake.push_to_talk.duration_s; file mode ignores it."""
    from jarvis.cli import _apply_duration_override

    mic_cfg = _apply_duration_override(cfg, "mic", 2.5)
    assert mic_cfg.raw["wake"]["push_to_talk"]["duration_s"] == 2.5

    # Original config is not mutated (deep-copied before override).
    assert "duration_s" not in cfg.raw["wake"]["push_to_talk"]

    file_cfg = _apply_duration_override(cfg, "file", 2.5)
    assert "duration_s" not in file_cfg.raw["wake"]["push_to_talk"]

    none_cfg = _apply_duration_override(cfg, "mic", None)
    assert "duration_s" not in none_cfg.raw["wake"]["push_to_talk"]


def test_cli_duration_override_targets_wake_word_when_enabled(cfg: JarvisConfig):
    """With wake word enabled, --duration N is the listen budget, not a PTT recording."""
    from jarvis.cli import _apply_duration_override

    raw = copy.deepcopy(cfg.raw)
    raw["wake"]["mode"] = "openwakeword"
    raw["pipeline"]["stages"]["wake"] = "openwakeword"
    raw["wake"]["wake_word"].update({"enabled": True, "engine": "openwakeword"})
    wake_cfg = JarvisConfig.from_dict(raw)

    overridden = _apply_duration_override(wake_cfg, "mic", 2.5)
    assert overridden.raw["wake"]["wake_word"]["max_listen_s"] == 2.5
    assert "duration_s" not in overridden.raw["wake"]["wake_word"]
    assert "duration_s" not in overridden.raw["wake"]["push_to_talk"]

    # Original config is not mutated (shipped default is 30).
    assert wake_cfg.raw["wake"]["wake_word"]["max_listen_s"] == 30

# ---------- Lane B: endpointing on the live mic path ----------


def test_endpointing_capture_stops_on_silence_and_skips_the_fixed_window(monkeypatch):
    from jarvis import mic
    from jarvis.stages.base import AudioClip

    calls = {}
    spoken = AudioClip(samples=np.full(8000, 0.3, dtype=np.float32), sample_rate=16000)

    def fake_capture(sample_rate, endpointer=None, **kw):
        calls["max_s"] = endpointer.max_s
        calls["silence_s"] = endpointer.silence_s
        return spoken, {"reason": "silence", "speech": True}

    monkeypatch.setitem(sys.modules, "sounddevice", type(sys)("sounddevice"))
    monkeypatch.setattr(mic, "capture_until_endpoint", fake_capture)
    monkeypatch.setattr(mic, "default_frame_vad", lambda *a, **k: (lambda f: 0.0))
    wake = PushToTalkWake({"capture": "mic", "sample_rate": 16000, "max_seconds": 20},
                          endpointing={"silence_s": 0.7})
    clip = wake.capture_utterance()
    assert clip is spoken
    assert calls == {"max_s": 20.0, "silence_s": 0.7}


def test_endpointing_no_speech_gives_a_short_silent_clip(monkeypatch):
    from jarvis import mic

    monkeypatch.setitem(sys.modules, "sounddevice", type(sys)("sounddevice"))
    monkeypatch.setattr(mic, "capture_until_endpoint",
                        lambda *a, **k: (None, {"reason": "no_speech", "speech": False}))
    monkeypatch.setattr(mic, "default_frame_vad", lambda *a, **k: (lambda f: 0.0))
    clip = PushToTalkWake({"capture": "mic", "sample_rate": 16000},
                          endpointing={}).capture_utterance()
    assert clip.duration_s == 0.5 and float(np.max(np.abs(clip.samples))) == 0.0


def test_endpointing_failure_falls_back_to_the_fixed_window(monkeypatch):
    from jarvis import mic

    def boom(*a, **k):
        raise RuntimeError("no stream")

    monkeypatch.setitem(sys.modules, "sounddevice", type(sys)("sounddevice"))
    monkeypatch.setattr(mic, "capture_until_endpoint", boom)
    monkeypatch.setattr(mic, "default_frame_vad", lambda *a, **k: (lambda f: 0.0))
    fixed = {}

    def fake_fixed(rate, window_s, device=None, fallbacks=None):
        fixed["window_s"] = window_s
        return "fixed-clip"

    monkeypatch.setattr(PushToTalkWake, "_default_mic_capture", staticmethod(fake_fixed))
    wake = PushToTalkWake({"capture": "mic", "sample_rate": 16000, "max_seconds": 12},
                          endpointing={})
    assert wake.capture_utterance() == "fixed-clip"
    assert fixed["window_s"] == 12.0


def test_endpointing_is_off_when_a_fixed_duration_is_configured(monkeypatch):
    wake = PushToTalkWake({"capture": "mic", "duration_s": 3}, endpointing={})
    assert wake._endpointing_on() is False
    assert PushToTalkWake({"capture": "mic"})._endpointing_on() is False
