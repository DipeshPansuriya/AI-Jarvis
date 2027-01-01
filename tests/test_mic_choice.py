"""Row 2426: mic by name, silent-mic warning, software gain. Fakes only: no device is ever opened."""

import copy

import numpy as np
import pytest

from jarvis import doctor, mic
from jarvis.config import JarvisConfig
from jarvis.stages.base import AudioClip

DEVICES = [{"index": 0, "name": "MacBook Pro Microphone"}, {"index": 3, "name": "Wireless Microphone"}]


@pytest.fixture(autouse=True)
def _clean_mic_state():
    mic.reset_session()
    mic.set_gain(1.0)
    yield
    mic.reset_session()
    mic.set_gain(1.0)


def test_choose_input_keeps_a_present_name_or_index():
    assert mic.choose_input("wireless microphone", DEVICES) == ("wireless microphone", None)
    assert mic.choose_input(3, DEVICES) == (3, None)
    assert mic.choose_input("", DEVICES) == (None, None)


def test_choose_input_falls_back_to_default_and_names_the_missing_mic():
    assert mic.choose_input("USB Mic", DEVICES) == (None, "USB Mic")
    assert mic.choose_input(9, DEVICES) == (None, "9")


def test_choose_input_cannot_judge_without_a_device_list():
    assert mic.choose_input("USB Mic", []) == ("USB Mic", None)


def test_is_silent_needs_two_seconds_of_dead_signal():
    assert mic.is_silent(0.0, 2.0)
    assert not mic.is_silent(0.0, 1.5)
    assert not mic.is_silent(0.00087, 60.0)  # a quiet room is not silence (row 2598)


def test_silent_device_adds_up_short_windows_and_clears_on_signal():
    mic.note_signal("Wireless Microphone", 0.0, 1.0)
    assert mic.silent_device() is None
    mic.note_signal("Wireless Microphone", 0.0, 1.0)
    assert mic.silent_device() == "Wireless Microphone"
    mic.note_signal("Wireless Microphone", 0.001, 1.0)
    assert mic.silent_device() is None


def test_capture_chain_reports_a_silent_primary_even_when_the_fallback_hears():
    def read(device, frames, rate):
        return np.zeros(frames) if device == "Wireless Microphone" else np.full(frames, 0.2)

    mic.capture_with_fallback(16000, 2.0, primary="Wireless Microphone", read_fn=read)
    assert mic.silent_device() == "Wireless Microphone"


def test_capture_chain_stays_quiet_for_a_quiet_room():
    mic.capture_with_fallback(16000, 5.0, read_fn=lambda d, n, r: np.full(n, 0.0008))
    assert mic.silent_device() is None


def test_gain_defaults_to_no_change_and_clips():
    block = np.array([0.1, -0.6], dtype=np.float32)
    assert mic.apply_gain(block) is block
    mic.set_gain(4)
    assert mic.apply_gain(block).tolist() == pytest.approx([0.4, -1.0])


@pytest.mark.parametrize("bad", [None, "loud", -1, 0])
def test_bad_gain_means_no_change(bad):
    mic.set_gain(bad)
    assert mic.gain() == 1.0


def _cfg(cfg, device=""):
    raw = copy.deepcopy(cfg.raw)
    raw["wake"]["push_to_talk"]["device"] = device
    return JarvisConfig.from_dict(raw, cfg.path)


def _doctor_row(cfg, tmp_path, probe, status="authorized"):
    rows = doctor.run_full_check(
        cfg, mic=lambda: (status, "fake"), mic_signal=probe, http_get=lambda u, t: True,
        which=lambda n: n, disk_free_gb=lambda p: 50.0, hf_cache_dir=tmp_path, env={},
        key_in_keychain=lambda n: False,
    )
    return next((c for c in rows if c.name == "mic signal"), None)


def test_doctor_warns_and_names_a_silent_mic(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(mic, "list_input_devices", lambda: DEVICES)
    row = _doctor_row(_cfg(cfg, "Wireless Microphone"), tmp_path, lambda device: {"peak": 0.0})
    assert row.status == "warn" and "Wireless Microphone" in row.detail and "silent" in row.detail


def test_doctor_passes_a_mic_that_hears_a_quiet_room(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(mic, "list_input_devices", lambda: DEVICES)
    row = _doctor_row(_cfg(cfg), tmp_path, lambda device: {"peak": 0.0008})
    assert row.status == "pass"


def test_doctor_names_a_missing_mic_and_probes_the_default(cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(mic, "list_input_devices", lambda: DEVICES)
    seen = []
    row = _doctor_row(_cfg(cfg, "USB Mic"), tmp_path, lambda device: seen.append(device) or {"peak": 0.3})
    assert row.status == "warn" and "USB Mic" in row.detail and seen == [None]


def test_doctor_does_not_open_the_mic_without_access(cfg, tmp_path):
    seen = []
    assert _doctor_row(_cfg(cfg), tmp_path, seen.append, status="denied") is None
    assert seen == []


def test_endpoint_capture_uses_the_default_when_the_named_mic_cannot_open(monkeypatch):
    def blocks(device, sample_rate, stop_event=None):
        if device == "USB Mic":
            raise ValueError("No input device matching 'USB Mic'")
        yield np.full(512, 0.1, dtype=np.float32)

    monkeypatch.setattr(mic, "_live_blocks", blocks)
    clip, info = mic.capture_until_endpoint(16000, endpointer=mic.Endpointer(16000, prob_fn=lambda f: 1.0),
                                            device="USB Mic")
    assert info["errors"] and "USB Mic" in info["errors"][0]
