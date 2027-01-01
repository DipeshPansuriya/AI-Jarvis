"""Mic device fallback chain: silent primary, missing device, loud primary.

No PortAudio and no hardware: `read_fn` is injected, so the whole chain runs
against a dict of fake devices. These are the three behaviours Dipesh asked
for ("iPhone mic ko fallback pe daalo") plus the session memory that keeps a
dead USB receiver from costing one window per turn.
"""

import numpy as np
import pytest

from jarvis import mic
from jarvis.stages.base import StageError

USB = "Wireless Microphone"
IPHONE = "My iPhone Microphone"
BUILTIN = "MacBook Pro Microphone"


class FakeDevices:
    """A fake reader: name -> peak (0.0 = all-zero stream, negative = quiet noise).

    Values are amplitudes, not signs: -0.0009 means "a quiet room" (real,
    fluctuating samples at 0.0009 peak) and 0.0 means "a dead stream".
    """

    def __init__(self, devices: dict):
        self.devices = devices
        self.calls: list[str] = []

    def read(self, device, frames, sample_rate):
        label = mic.device_label(device)
        self.calls.append(label)
        spec = self.devices.get(label)
        if spec is None:
            raise RuntimeError("PortAudioError: Invalid device")
        if isinstance(spec, Exception):
            raise spec
        if spec == 0:
            return np.zeros(frames, dtype=np.float32)
        phase = np.arange(frames, dtype=np.float32) * 0.31
        return (np.sign(np.sin(phase)) * float(abs(spec))).astype(np.float32)


@pytest.fixture(autouse=True)
def _fresh_session(monkeypatch):
    mic.reset_session()
    monkeypatch.setattr(mic, "PROBE_RETRY_DELAY_S", 0.0)  # no sleeps in tests
    yield
    mic.reset_session()


def test_silent_primary_falls_back_to_the_iphone_mic():
    fake = FakeDevices({USB: 0.0, IPHONE: 0.28})
    lines: list[str] = []

    clip, info = mic.capture_with_fallback(
        16000, 0.2, primary=USB, fallbacks=[IPHONE], read_fn=fake.read, logger=lines.append
    )

    assert fake.calls == [USB, IPHONE]
    assert info["device"] == IPHONE
    assert info["fallback_used"] is True
    assert info["peak"] == pytest.approx(0.28, abs=0.01)
    assert clip.samples.size == int(16000 * 0.2)
    assert any("dead" in line and USB in line for line in lines)
    assert any("fell back to" in line and IPHONE in line for line in lines)


def test_missing_device_moves_to_the_next_candidate():
    fake = FakeDevices({IPHONE: 0.2})  # USB is absent -> open raises

    _clip, info = mic.capture_with_fallback(
        16000, 0.1, primary=USB, fallbacks=[IPHONE], read_fn=fake.read
    )

    assert fake.calls == [USB, IPHONE]
    assert info["device"] == IPHONE
    assert info["fallback_used"] is True


def test_loud_primary_never_touches_the_fallback():
    fake = FakeDevices({USB: 0.3, IPHONE: 0.28})

    _clip, info = mic.capture_with_fallback(
        16000, 0.1, primary=USB, fallbacks=[IPHONE], read_fn=fake.read
    )

    assert fake.calls == [USB]
    assert info["fallback_used"] is False
    assert info["device"] == USB


def test_the_winning_device_is_remembered_for_the_session():
    fake = FakeDevices({USB: 0.0, IPHONE: 0.28})
    mic.capture_with_fallback(16000, 0.1, primary=USB, fallbacks=[IPHONE], read_fn=fake.read)
    assert mic.session_device() == IPHONE

    fake.calls.clear()
    _clip, info = mic.capture_with_fallback(
        16000, 0.1, primary=USB, fallbacks=[IPHONE], read_fn=fake.read
    )

    # The dead primary is not probed again: the remembered device goes first.
    assert fake.calls == [IPHONE]
    assert info["device"] == IPHONE
    assert mic.preferred_device(primary=USB) == IPHONE


def test_all_inputs_silent_returns_a_clip_instead_of_raising():
    fake = FakeDevices({USB: 0.0, IPHONE: 0.0})

    clip, info = mic.capture_with_fallback(
        16000, 0.1, primary=USB, fallbacks=[IPHONE], read_fn=fake.read
    )

    assert info.get("silent") is True
    assert info["device"] is None
    assert info["peak"] == 0.0
    assert clip.samples.size > 0


def test_no_openable_device_raises_one_clean_error():
    fake = FakeDevices({})

    with pytest.raises(StageError) as excinfo:
        mic.capture_with_fallback(16000, 0.1, primary=USB, fallbacks=[IPHONE], read_fn=fake.read)

    assert "no microphone could be opened" in str(excinfo.value)


def test_candidates_are_deduped_and_keep_the_primary_first():
    assert mic.device_candidates(None, ["A", "A", ""]) == [None, "A"]
    assert mic.device_candidates("A", ["B"]) == ["A", "B"]
    assert mic.device_candidates("A", "B, C") == ["A", "B", "C"]


def test_probe_device_measures_liveness_not_loudness():
    fake = FakeDevices({USB: 0.0, IPHONE: -0.0009, BUILTIN: 0.31})
    dead = mic.probe_device(USB, seconds=0.1, read_fn=fake.read)
    quiet = mic.probe_device(IPHONE, seconds=0.1, read_fn=fake.read)
    loud = mic.probe_device(BUILTIN, seconds=0.1, read_fn=fake.read)

    assert dead["ok"] is True and dead["hears_signal"] is False
    assert dead["level"] == "dead"
    # A quiet room is alive: this is the bug that reported granted=False.
    assert quiet["hears_signal"] is True and quiet["level"] == "quiet"
    assert loud["hears_signal"] is True and loud["level"] == "ok"
    assert loud["peak"] == pytest.approx(0.31, abs=0.01)


def test_a_quiet_room_is_never_treated_as_a_dead_device():
    fake = FakeDevices({USB: -0.0009, IPHONE: 0.28})

    clip, info = mic.capture_with_fallback(
        16000, 0.1, primary=USB, fallbacks=[IPHONE], read_fn=fake.read
    )

    assert fake.calls == [USB]              # no fallback on a quiet room
    assert info["fallback_used"] is False
    assert info["device"] == USB
    assert mic.level_label(info["peak"]) == "quiet"
    assert clip.samples.size > 0


def test_an_all_zero_stream_is_dead_and_falls_back():
    fake = FakeDevices({USB: 0.0, IPHONE: 0.28})

    clip, info = mic.capture_with_fallback(
        16000, 0.1, primary=USB, fallbacks=[IPHONE], read_fn=fake.read, logger=None
    )

    assert fake.calls == [USB, IPHONE]
    assert info["fallback_used"] is True
    assert info["device"] == IPHONE
    assert mic.level_label(info["peak"]) == "ok"


def test_probe_takes_the_max_of_three_windows():
    """Measured on this Mac: 0.81, 0.68, 0.001 back to back - take the max."""
    sequence = iter([0.0, 0.31, 0.0])

    class Seq:
        def __init__(self):
            self.calls = 0

        def read(self, device, frames, sample_rate):
            self.calls += 1
            value = next(sequence, 0.0)
            if value == 0:
                return np.zeros(frames, dtype=np.float32)
            phase = np.arange(frames, dtype=np.float32) * 0.31
            return (np.sign(np.sin(phase)) * value).astype(np.float32)

    fake = Seq()
    probe = mic.probe_device(BUILTIN, seconds=0.05, read_fn=fake.read,
                             windows=3, settle_s=0)

    assert fake.calls == 3
    assert [round(window, 2) for window in probe["windows"]] == [0.0, 0.31, 0.0]
    assert probe["hears_signal"] is True          # silent/loud/silent -> healthy
    assert probe["peak"] == pytest.approx(0.31, abs=0.01)


def test_probe_all_three_windows_zero_is_dead():
    fake = FakeDevices({USB: 0.0})
    probe = mic.probe_device(USB, seconds=0.05, read_fn=fake.read, windows=3, settle_s=0)

    assert probe["windows"] == [0.0, 0.0, 0.0]
    assert probe["hears_signal"] is False
    assert probe["level"] == "dead"


def _patch_devices(monkeypatch, names):
    monkeypatch.setattr(
        mic, "list_input_devices",
        lambda: [
            {
                "index": index,
                "name": name,
                "channels": 1,
                "default_samplerate": 48000,
                "is_default": index == 0,
            }
            for index, name in enumerate(names)
        ],
    )


def test_autodetect_skips_silence_and_never_promotes_a_fallback(monkeypatch):
    _patch_devices(monkeypatch, [USB, BUILTIN, IPHONE])
    fake = FakeDevices({"system default": 0.0, USB: 0.0, BUILTIN: 0.3, IPHONE: 0.28})

    result = mic.autodetect_input(exclude=[IPHONE], read_fn=fake.read, logger=lambda _l: None)

    assert result["device"] == BUILTIN
    assert result["fallback_only"] is False
    assert IPHONE not in {result["device"]}


def test_autodetect_reports_fallback_only_when_nothing_else_hears_you(monkeypatch):
    _patch_devices(monkeypatch, [USB, IPHONE])
    fake = FakeDevices({"system default": 0.0, USB: 0.0, IPHONE: 0.28})

    result = mic.autodetect_input(exclude=[IPHONE], read_fn=fake.read, logger=lambda _l: None)

    assert result["device"] is None  # primary stays "system default"
    assert result["fallback_only"] is True
    assert result["label"] == IPHONE
    assert result["peak"] == pytest.approx(0.28, abs=0.01)


def test_autodetect_with_no_signal_reports_an_error(monkeypatch):
    _patch_devices(monkeypatch, [USB])
    fake = FakeDevices({"system default": 0.0, USB: 0.0})

    result = mic.autodetect_input(exclude=[IPHONE], read_fn=fake.read, logger=lambda _l: None)

    assert result["device"] is None
    assert result["fallback_only"] is False
    assert "no input device produced signal" in (result["error"] or "")


def test_push_to_talk_reads_the_fallback_list_from_config():
    from jarvis.stages.wake import PushToTalkWake

    stage = PushToTalkWake({"capture": "mic", "device": USB, "device_fallback": [IPHONE]})
    assert stage.device == USB
    assert stage.device_fallback == [IPHONE]
