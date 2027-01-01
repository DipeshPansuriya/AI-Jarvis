"""Native-app plumbing that is *not* tied to a window toolkit.

Both native surfaces -- the shipped Tk app (``desktop.py``) and the PySide6
app (``desktop_qt.py``) -- need the same four things outside the UI:

  * where spoken replies are written (``~/.jarvis/voice/reply.wav``, never the
    repo, which may sit behind a macOS TCC Desktop gate) and how they are
    played (``afplay``);
  * one microphone capture helper (record N seconds into an ``AudioClip``);
  * the continuous input-level meter (a second CoreAudio client that only
    paints a bar -- it never decides anything about permission);
  * the append-only lifecycle log the launchers point at ``out/app.log``.

They live here rather than in ``desktop.py`` so the Qt app can import them
without importing Tk. ``desktop.py`` re-exports every name below, so existing
callers and tests keep working unchanged.
"""

from __future__ import annotations

import os
import subprocess
from datetime import datetime
from pathlib import Path

from .settings import get_path

__all__ = [
    "VOICE_DIR_ENV",
    "AppLog",
    "LevelMeter",
    "has_override",
    "path_name",
    "play_wav",
    "record_clip",
    "reply_path",
    "stop_audio_streams",
    "voice_dir",
]

VOICE_DIR_ENV = "JARVIS_VOICE_DIR"


def voice_dir() -> Path:
    """Where spoken replies live. Never inside the repo (Desktop TCC)."""
    raw = os.environ.get(VOICE_DIR_ENV)
    base = Path(raw).expanduser() if raw else Path("~/.jarvis/voice").expanduser()
    base.mkdir(parents=True, exist_ok=True)
    return base


def reply_path() -> Path:
    return voice_dir() / "reply.wav"


def play_wav(path: str | Path, timeout_s: float = 120.0,
            proc_holder: list | None = None) -> tuple[int, str]:
    """Play a wav with afplay. Returns (exit code, stderr tail).

    `proc_holder` is an optional list the live Popen is appended to, so a UI
    Stop button can kill the afplay process mid-sentence instead of waiting
    for the file to finish. The handle is removed again as soon as playback
    ends, so a stale entry can never be killed later.
    """
    argv = ["/usr/bin/afplay", str(path)]
    try:
        proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except FileNotFoundError:
        return 127, "afplay not found"
    if proc_holder is not None:
        proc_holder.append(proc)
    try:
        _out, err = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        return 124, "afplay timed out"
    finally:
        if proc_holder is not None:
            try:
                proc_holder.remove(proc)
            except ValueError:
                pass  # already removed
    detail = (err or b"").decode("utf-8", "replace").strip()
    return int(proc.returncode), detail


def stop_audio_streams() -> None:
    """Stop PortAudio for this process: no cffi callback may outlive teardown.

    The quit crash (macOS 64A6AFCD) was a sounddevice callback firing while
    Python finalized modules. Closing our own streams is not enough on its own
    - `sd.stop()` also parks PortAudio's own thread first.
    """
    try:
        import sounddevice as sd
    except Exception:  # noqa: BLE001 - optional extra; nothing to stop
        return
    try:
        sd.stop()
    except Exception:  # noqa: BLE001 - a dead audio thread is the goal
        pass


def record_clip(seconds: float, sample_rate: int = 16000, device=None,
                fallbacks=None, logger=None):
    """Record `seconds` into an AudioClip, walking the mic fallback chain.

    A device that opens but records pure silence is treated as a failure, so a
    dead USB receiver cannot swallow the turn (see `jarvis.mic`).
    """
    from . import mic

    clip, _info = mic.capture_with_fallback(
        sample_rate,
        float(seconds),
        primary=device,
        fallbacks=fallbacks,
        logger=logger,
    )
    return clip


class AppLog:
    """Append-only lifecycle log; the launcher points it at out/app.log."""

    def __init__(self, path: str | Path | None):
        self.path = Path(path).expanduser() if path else None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, message: str) -> None:
        from .text_redact import scrub

        message = scrub(message)
        line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {message}"
        if self.path is None:
            print(line, flush=True)
            return
        try:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        except OSError:
            print(line, flush=True)


class LevelMeter:
    """Continuous 200 ms peak meter on the default input.

    Its own InputStream (CoreAudio serves multiple input clients), so the
    wake-word loop keeps its stream. Purely visual: it never decides anything
    about permission, it just shows the user what the mic hears.
    """

    def __init__(self, sample_rate: int = 16000, block_ms: int = 200, device=None):
        self.sample_rate = int(sample_rate)
        self.device = device
        self.blocksize = max(256, int(self.sample_rate * block_ms / 1000))
        self.peak = 0.0
        self.error: str | None = None
        self._stream = None

    @property
    def running(self) -> bool:
        return self._stream is not None

    def start(self) -> None:
        if self._stream is not None or self.error:
            return
        from . import mic

        try:
            import numpy as np
            import sounddevice as sd

            def callback(indata, frames, _time_info, _status) -> None:
                if not frames:
                    self.peak = 0.0
                    return
                block = np.nan_to_num(np.abs(indata), nan=0.0, posinf=0.0, neginf=0.0)
                self.peak = float(min(1.0, np.max(block) * mic.gain()))

            self._stream = sd.InputStream(
                samplerate=self.sample_rate, channels=1, dtype="float32",
                blocksize=self.blocksize, callback=callback, device=self.device,
            )
            self._stream.start()
        except Exception as exc:  # noqa: BLE001 - the bar is optional
            self.error = f"{type(exc).__name__}: {exc}"
            self._stream = None

    def stop(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:  # noqa: BLE001 - closing a dead stream is fine
                pass

    def level(self) -> tuple[float, float]:
        """(peak 0..1, dBFS) for the last block."""
        import math

        peak = max(0.0, min(1.0, float(self.peak)))
        db = 20.0 * math.log10(peak) if peak > 1e-6 else -120.0
        return peak, db


def has_override(override: dict, key: str) -> bool:
    """True when `key` is present in the override file (null counts)."""
    sentinel = object()
    return get_path(override, key, sentinel) is not sentinel


def path_name(path: Path) -> str:
    return str(path)
