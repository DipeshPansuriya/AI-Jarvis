"""Streaming audio player: sentence queue, gapless output, instant stop.

One persistent output stream stays open; synthesized sentences are queued as
they finish, so sentence 1 plays while sentence 2 is still being synthesized.
Stop does not kill a process: it empties the queue, and the very next audio
block (about 20 ms) is silence.

API (what the UI wires, Lane C1)::

    player = AudioPlayer(sample_rate=24000, echo_guard=guard, on_state=cb)
    player.start()                  # open the output stream (idempotent; enqueue does it too)
    pipeline.chunk_sink = player.enqueue   # pipeline pushes each synthesized sentence
    player.enqueue(clip)            # AudioClip, returns at once; resampled if the rate differs
    player.end_turn()               # no more chunks this turn; goes idle once drained
    player.play(clip)               # one-shot: enqueue + end_turn
    player.stop()                   # instant barge-in / Stop button / Esc
    player.wait(timeout=None)       # True when drained/idle, False on timeout
    player.state                    # "idle" | "playing"
    player.is_playing
    player.generation               # bumps on stop(); pass it to enqueue(generation=...)
                                    # from a worker so a late sentence of a stopped turn is dropped
    player.stats()                  # first_sound_s, stop_to_silence_s, underruns, max_gap_s, chunks
    player.close()

``on_state(state)`` fires on "playing" and "idle". It can be called from the
audio thread: keep it short (emit a Qt signal, do not touch widgets).
``echo_guard`` (see echo_guard.py) gets begin_speaking()/end_speaking() so the
mic ignores Jarvis's own voice. Flag: ``voice.stream_playback.enabled``; off
means the old one-wav ``afplay`` path.

``fill(frames)`` is the audio callback and is public so tests can drive the
player without a device.
"""

from __future__ import annotations

import threading
import time
from collections import deque

import numpy as np

__all__ = ["AudioPlayer", "AudioPlayerError", "NullBackend", "SoundDeviceBackend"]


class AudioPlayerError(RuntimeError):
    pass


class NullBackend:
    """No device. Used by tests; ``fill`` is called by hand."""

    def __init__(self):
        self.running = False

    def start(self, fill, sample_rate, block_frames):
        self.running = True

    def stop(self):
        self.running = False


class SoundDeviceBackend:
    """PortAudio output stream (sounddevice) pulling from ``fill``."""

    def __init__(self, device=None):
        self.device = device
        self._stream = None

    def start(self, fill, sample_rate, block_frames):
        try:
            import sounddevice as sd
        except ImportError as exc:  # pragma: no cover - extra not installed
            raise AudioPlayerError("sounddevice is not installed") from exc

        def callback(outdata, frames, _time_info, _status):
            outdata[:, 0] = fill(frames)

        self._stream = sd.OutputStream(
            samplerate=int(sample_rate), channels=1, dtype="float32",
            blocksize=int(block_frames), callback=callback, device=self.device,
        )
        self._stream.start()

    def stop(self):
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:  # noqa: BLE001 - closing a dead stream is fine
                pass


def _to_rate(samples: np.ndarray, src: int, dst: int) -> np.ndarray:
    if src == dst or samples.size == 0:
        return samples
    n = max(1, int(round(samples.size * dst / src)))
    x_old = np.linspace(0.0, 1.0, samples.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, n, endpoint=False)
    return np.interp(x_new, x_old, samples).astype(np.float32)


class AudioPlayer:
    def __init__(self, sample_rate: int = 24000, backend=None, echo_guard=None,
                 on_state=None, block_frames: int = 480, device=None, clock=time.monotonic):
        self.sample_rate = int(sample_rate)
        self.block_frames = int(block_frames)
        self.echo_guard = echo_guard
        self.on_state = on_state
        self._backend = backend if backend is not None else SoundDeviceBackend(device)
        self._clock = clock
        self._lock = threading.Lock()
        self._chunks: deque[np.ndarray] = deque()
        self._cur: np.ndarray | None = None
        self._pos = 0
        self._turn_open = False
        self._state = "idle"
        self._generation = 0
        self._started = False
        self._closed = False
        self._level = 0.0
        self._start_lock = threading.Lock()
        self._idle = threading.Event()
        self._idle.set()
        self._reset_stats()

    # -- state -----------------------------------------------------------

    @property
    def state(self) -> str:
        return self._state

    @property
    def is_playing(self) -> bool:
        return self._state == "playing"

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def output_level(self) -> float:
        """Peak of the most recent output block (0.0 when idle): what the mic could echo."""
        return self._level if self._state == "playing" else 0.0

    def stats(self) -> dict:
        return dict(self._stats)

    def _reset_stats(self) -> None:
        self._stats = {"first_sound_s": None, "stop_to_silence_s": None,
                       "underruns": 0, "max_gap_s": 0.0, "chunks": 0}
        self._enqueued_at: float | None = None
        self._played_any = False
        self._gap_since: float | None = None
        self._stopped_at: float | None = None

    # -- control ---------------------------------------------------------

    def start(self) -> None:
        if self._started or self._closed:
            return
        with self._start_lock:  # not self._lock: the backend callback (fill) takes that one
            if self._started or self._closed:
                return
            self._backend.start(self.fill, self.sample_rate, self.block_frames)
            self._started = True

    def begin_close(self) -> None:
        """First step of shutdown: refuse new audio now, stop the backend later.

        Sets the closed flag (under the start lock, so a racing ``start()``
        cannot open a stream after it) and bumps the generation, so a sink
        call from a worker that is still running is rejected.
        """
        with self._start_lock:
            self._closed = True
        self.stop()

    def close(self) -> None:
        self.begin_close()
        with self._start_lock:
            self._backend.stop()
            self._started = False

    def enqueue(self, clip, generation: int | None = None) -> bool:
        """Queue one synthesized chunk. False when it belongs to a stopped turn."""
        samples = np.nan_to_num(np.asarray(clip.samples, dtype=np.float32).reshape(-1),
                                nan=0.0, posinf=1.0, neginf=-1.0)
        samples = np.clip(_to_rate(samples, int(clip.sample_rate), self.sample_rate), -1.0, 1.0)
        if samples.size == 0:
            return True
        if self._closed or (generation is not None and generation != self._generation):
            return False  # stale or after close: never (re)open the audio stream
        self.start()
        notify = None
        with self._lock:
            if self._closed or (generation is not None and generation != self._generation):
                return False
            if self._state == "idle":
                self._reset_stats()
                self._enqueued_at = self._clock()
                self._state = "playing"
                self._idle.clear()
                notify = "playing"
            self._turn_open = True
            self._chunks.append(samples)
            self._stats["chunks"] += 1
        if notify:
            self._announce(notify)
        return True

    def end_turn(self) -> None:
        with self._lock:
            self._turn_open = False

    def play(self, clip) -> None:
        self.enqueue(clip)
        self.end_turn()

    def stop(self) -> None:
        """Instant stop: drop everything; the next block is silence."""
        notify = None
        with self._lock:
            self._generation += 1
            self._chunks.clear()
            self._cur = None
            self._pos = 0
            self._turn_open = False
            self._level = 0.0
            if self._state == "playing":
                self._state = "idle"
                self._idle.set()
                self._stopped_at = self._clock()
                notify = "idle"
        if notify:
            self._announce(notify)

    def wait(self, timeout: float | None = None) -> bool:
        return self._idle.wait(timeout)

    # -- audio callback --------------------------------------------------

    def fill(self, frames: int) -> np.ndarray:
        out = np.zeros(int(frames), dtype=np.float32)
        notify = None
        with self._lock:
            now = self._clock()
            if self._stopped_at is not None and self._stats["stop_to_silence_s"] is None:
                self._stats["stop_to_silence_s"] = now - self._stopped_at
            filled = 0
            while filled < frames:
                if self._cur is None:
                    if not self._chunks:
                        break
                    self._cur, self._pos = self._chunks.popleft(), 0
                take = min(frames - filled, self._cur.size - self._pos)
                out[filled:filled + take] = self._cur[self._pos:self._pos + take]
                filled += take
                self._pos += take
                if self._pos >= self._cur.size:
                    self._cur = None
            self._level = float(np.max(np.abs(out))) if out.size else 0.0
            if filled and not self._played_any:
                self._played_any = True
                if self._enqueued_at is not None:
                    self._stats["first_sound_s"] = now - self._enqueued_at
            if filled and self._gap_since is not None:
                self._stats["max_gap_s"] = max(self._stats["max_gap_s"], now - self._gap_since)
                self._gap_since = None
            if filled < frames and self._state == "playing":
                if self._turn_open:
                    if self._played_any and self._gap_since is None:
                        self._gap_since = now
                        self._stats["underruns"] += 1
                elif filled == 0:
                    self._state = "idle"
                    self._idle.set()
                    notify = "idle"
        if notify:
            self._announce(notify)
        return out

    # -- helpers ---------------------------------------------------------

    def _announce(self, state: str) -> None:
        guard = self.echo_guard
        if guard is not None:
            try:
                (guard.begin_speaking if state == "playing" else guard.end_speaking)()
            except Exception:  # noqa: BLE001 - a guard bug must not stop audio
                pass
        if self.on_state is not None:
            try:
                self.on_state(state)
            except Exception:  # noqa: BLE001
                pass
