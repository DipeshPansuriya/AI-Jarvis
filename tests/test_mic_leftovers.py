"""`doctor mic` checks the configured microphone; a dead mic with faint noise is still warned about."""

from __future__ import annotations

from pathlib import Path

import pytest

from jarvis import cli, doctor, mic


@pytest.fixture(autouse=True)
def fresh_session():
    mic.reset_session()
    yield
    mic.reset_session()


def test_doctor_mic_probes_the_configured_microphone(tmp_path, monkeypatch, capsys):
    config = tmp_path / "jarvis.yaml"
    config.write_text(Path("config/jarvis.yaml").read_text())
    from jarvis.config import JarvisConfig

    raw = JarvisConfig.load(config).raw
    raw["wake"]["push_to_talk"].update(device="Desk Mic", device_fallback=["Spare Mic"])
    monkeypatch.setattr(JarvisConfig, "load", classmethod(lambda cls, path: cls.from_dict(raw, config)))
    seen = {}
    monkeypatch.setattr(doctor, "run_mic_check", lambda **kw: seen.update(kw) or {})
    monkeypatch.setattr(doctor, "format_report", lambda payload: [])
    cli.main(["doctor", "mic"])
    assert seen["device"] == "Desk Mic" and seen["device_fallback"] == ["Spare Mic"]


def test_faint_noise_that_lasts_is_warned_about():
    for _ in range(9):
        mic.note_signal("Desk Mic", 0.00003, 1.0)
    assert mic.silent_device() is None  # not as quickly as an all-zero stream
    mic.note_signal("Desk Mic", 0.00003, 1.0)
    assert mic.silent_device() == "Desk Mic"


@pytest.mark.parametrize("peak", [0.00087, 0.0008, 0.002])  # a quiet room and a quiet speaker, as measured
def test_a_quiet_but_working_mic_is_never_warned_about(peak):
    for _ in range(600):
        mic.note_signal("Desk Mic", peak, 1.0)
    assert mic.silent_device() is None
    assert not mic.is_faint(peak, 60.0)


def test_one_real_sound_clears_the_count():
    for _ in range(9):
        mic.note_signal("Desk Mic", 0.00003, 1.0)
    mic.note_signal("Desk Mic", 0.02, 1.0)
    mic.note_signal("Desk Mic", 0.00003, 1.0)
    assert mic.silent_device() is None
