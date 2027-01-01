"""The no-sound guard itself (tests/audio_guard.py): a test can never reach a speaker."""

import subprocess

import pytest

import audio_guard


def test_play_wav_is_a_silent_stub_in_every_module():
    from jarvis import native_common

    audio_guard.ATTEMPTS.clear()
    assert native_common.play_wav("/tmp/anything.wav") == (0, "stubbed: no sound in tests")
    assert audio_guard.ATTEMPTS == [("play_wav", "/tmp/anything.wav")]
    pytest.importorskip("PySide6")
    from jarvis import desktop_qt

    assert desktop_qt.play_wav("/tmp/x.wav")[0] == 0


def test_real_sounddevice_output_raises():
    sd = pytest.importorskip("sounddevice")
    for attr in ("OutputStream", "RawOutputStream", "play"):
        if hasattr(sd, attr):
            with pytest.raises(audio_guard.RealAudioAttempt):
                getattr(sd, attr)()


def test_afplay_on_a_real_file_raises_but_a_missing_file_is_harmless(tmp_path):
    wav = tmp_path / "a.wav"
    wav.write_bytes(b"RIFF")
    with pytest.raises(audio_guard.RealAudioAttempt):
        subprocess.Popen(["/usr/bin/afplay", str(wav)])
    # a missing file plays nothing: allowed (test_desktop checks that clean failure)
    proc = subprocess.Popen(["/usr/bin/afplay", str(tmp_path / "nope.wav")],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    proc.communicate(timeout=10)


def test_a_window_never_builds_the_real_pipeline_or_speaks_a_greeting():
    pytest.importorskip("PySide6")
    from jarvis import desktop_qt

    class Fake:
        _pipeline = None

    with pytest.raises(RuntimeError, match="no real voice pipeline"):
        desktop_qt.DesktopWindow._get_pipeline(Fake())
    assert desktop_qt.DesktopWindow._speak_greeting(Fake()) is None
