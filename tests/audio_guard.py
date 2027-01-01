"""No test may ever make a sound (or load a real TTS model in a background thread).

Dipesh heard a sound repeat at 14:32 while the Qt tests ran: a window shown for
more than 1.2 s speaks its greeting (real Kokoro synthesis on a worker thread,
then real `afplay`), and an unstubbed reply path does the same. This autouse
fixture (loaded from conftest through `pytest_plugins`) makes that impossible:

* `play_wav` (native_common and desktop_qt) records the call and plays nothing;
* real `sounddevice` output (OutputStream, RawOutputStream, play) raises;
* `subprocess.Popen(["afplay", <existing file>])` raises;
* the window greeting is a no-op and a window never builds the real voice
  pipeline unless the test installs its own (`win._pipeline = ...` or a patch).

Tests that need the real thing for a non-audio reason (for example `play_wav`
on a missing file) still work: only calls that would reach a speaker fail.
Mark a test `@pytest.mark.real_audio` to opt out (none should).
"""

from __future__ import annotations

import os
import subprocess

import pytest

from jarvis.native_common import play_wav as REAL_PLAY_WAV  # the real one, for identity checks

ATTEMPTS: list[tuple[str, str]] = []


class RealAudioAttempt(AssertionError):
    """A test tried to reach a real speaker."""


def _stub_play_wav(path, timeout_s: float = 0.0, proc_holder=None):
    ATTEMPTS.append(("play_wav", str(path)))
    return 0, "stubbed: no sound in tests"


def _refuse(name):
    def refuse(*args, **kwargs):
        raise RealAudioAttempt(f"{name} was called in a test: real audio output is not allowed")

    return refuse


def pytest_configure(config):
    config.addinivalue_line("markers", "real_audio: opt out of the no-sound guard (do not use)")


@pytest.fixture(autouse=True)
def _no_real_audio(request, monkeypatch):
    if request.node.get_closest_marker("real_audio"):
        yield
        return
    ATTEMPTS.clear()
    from jarvis import native_common

    monkeypatch.setattr(native_common, "play_wav", _stub_play_wav)
    try:
        from jarvis import desktop_qt

        monkeypatch.setattr(desktop_qt, "play_wav", _stub_play_wav)
        # No greeting synthesis, and no real voice pipeline, in any window test.
        monkeypatch.setattr(desktop_qt.DesktopWindow, "_speak_greeting", lambda self, force=False: None)
        real_get = desktop_qt.DesktopWindow._get_pipeline

        def guarded_get(self):
            if self._pipeline is None and os.environ.get("JARVIS_ALLOW_REAL_PIPELINE") != "1":
                raise RuntimeError("no real voice pipeline in tests (install a fake)")
            return real_get(self)

        monkeypatch.setattr(desktop_qt.DesktopWindow, "_get_pipeline", guarded_get)
    except ImportError:  # PySide6 not installed: nothing to guard in the UI
        pass
    try:
        import sounddevice as sd

        for attr in ("OutputStream", "RawOutputStream", "play"):
            if hasattr(sd, attr):
                monkeypatch.setattr(sd, attr, _refuse(f"sounddevice.{attr}"))
    except Exception:  # noqa: BLE001 - not installed / no PortAudio
        pass

    real_popen = subprocess.Popen

    class GuardedPopen(real_popen):  # type: ignore[misc, valid-type]
        def __init__(self, args, *a, **kw):
            argv = args if isinstance(args, (list, tuple)) else [args]
            if argv and os.path.basename(str(argv[0])) == "afplay":
                target = str(argv[-1]) if len(argv) > 1 else ""
                if target and os.path.exists(target):
                    raise RealAudioAttempt(f"afplay {target} was started in a test")
            super().__init__(args, *a, **kw)

    monkeypatch.setattr(subprocess, "Popen", GuardedPopen)
    yield
