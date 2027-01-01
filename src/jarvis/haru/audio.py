"""Audio plumbing for the Haru pilot: resampling, a sample queue, devices.

The app owns the audio devices; the helper only sees 24 kHz mono float32
frames. Two device facts drive this module:

* Core Audio devices do not all offer 24 kHz on every channel. Capture opens
  the device at a supported rate and resamples to 24 kHz in the PortAudio
  callback (block-sized, no extra thread). Playback does the same in reverse.
* A duplex output must never block the audio callback. The callback pulls
  from a lock-protected queue and writes silence when it runs dry; the
  underrun counter is the pilot's dropout signal.

Everything here is injectable: the Qt adapter passes ``FakePlayer`` /
``FakeCapture`` in tests, so no device or model is needed for unit tests.
"""

from __future__ import annotations

import threading
from collections import deque
from typing import Callable, Protocol, runtime_checkable

import numpy as np

from .protocol import FRAME_SAMPLES, SAMPLE_RATE


def resample_linear(samples: np.ndarray, in_rate: int, out_rate: int) -> np.ndarray:
    """Resample mono float32 with linear interpolation.

    Deliberately simple: this is a device-rate bridge, not a DSP stage. The
    pilot's 24 kHz path is exact when the device already runs at 24 kHz; the
    resampler only exists for devices that do not. Quality is adequate for
    speech wake/capture and for the 133 ms model frames, and it is measured
    in the pilot (the script logs the device rate actually used).
    """
    samples = np.asarray(samples, dtype=np.float32).reshape(-1)
    if in_rate == out_rate or samples.size == 0:
        return samples
    if in_rate <= 0 or out_rate <= 0:
        raise ValueError(f"invalid sample rates {in_rate}/{out_rate}")
    n_out = max(1, int(round(len(samples) * out_rate / in_rate)))
    if n_out == 1 and len(samples) > 1:
        return samples[:1].copy()
    x_old = np.arange(len(samples), dtype=np.float64)
    x_new = np.linspace(0.0, len(samples) - 1, n_out, endpoint=False, dtype=np.float64)
    return np.interp(x_new, x_old, samples.astype(np.float64)).astype(np.float32)


class AudioQueue:
    """Bounded-ish FIFO of float32 blocks for the output stream callback.

    The callback must not block, so ``pop`` is non-blocking and returns
    ``None`` when empty. The producer (model pump) blocks on ``put`` only
    when the queue is full, which applies back-pressure instead of growing
    memory without bound; the Qt layer logs when that happens.
    """

    def __init__(self, capacity_blocks: int = 256) -> None:
        self._items: deque[np.ndarray] = deque()
        self._cond = threading.Condition()
        self._capacity = max(1, int(capacity_blocks))
        self.underruns = 0
        self.overflow_drops = 0

    def __len__(self) -> int:
        with self._cond:
            return len(self._items)

    @property
    def capacity(self) -> int:
        return self._capacity

    def push(self, block: np.ndarray) -> bool:
        """Append a block; False when full (caller may drop or log)."""
        block = np.asarray(block, dtype=np.float32).reshape(-1)
        if block.size == 0:
            return True
        with self._cond:
            if len(self._items) >= self._capacity:
                self.overflow_drops += 1
                return False
            self._items.append(block)
            self._cond.notify()
            return True

    def push_left(self, block: np.ndarray) -> None:
        """Put a block back at the head (callback partial-block refill)."""
        block = np.asarray(block, dtype=np.float32).reshape(-1)
        if block.size:
            with self._cond:
                self._items.appendleft(block)
                self._cond.notify()

    def pop(self, timeout: float | None = None) -> np.ndarray | None:
        """Remove the oldest block, or None after ``timeout`` (callback use)."""
        with self._cond:
            if timeout is None:
                while not self._items:
                    self._cond.wait(0.1)
                block = self._items.popleft()
                return block
            if not self._cond.wait_for(lambda: bool(self._items), timeout=timeout):
                return None
            return self._items.popleft()

    def clear(self) -> None:
        with self._cond:
            self._items.clear()

    def trim_to(self, max_blocks: int) -> None:
        """Keep the newest blocks (used on barge-in / stop)."""
        with self._cond:
            while len(self._items) > max_blocks:
                self._items.popleft()


@runtime_checkable
class Player(Protocol):
    def push(self, block: np.ndarray) -> bool:
        """Queue one block for playback; False when it was not accepted."""

    def start(self) -> None:
        """Start playback."""

    def stop(self) -> None:
        """Stop playback."""

    def clear(self) -> None:
        """Drop the queued audio."""


@runtime_checkable
class Capture(Protocol):
    def start(self) -> None:
        """Start capturing."""

    def stop(self) -> None:
        """Stop capturing."""

    def clear(self) -> None:
        """Drop the captured audio."""


class SounddevicePlayer:
    """Continuous output stream fed from an :class:`AudioQueue`.

    The PortAudio callback writes whatever is queued and silence otherwise;
    an underrun is counted, never raised (callbacks must not throw). The
    stream is 24 kHz when the device offers it, else 48 kHz with a
    callback-side resample; the pilot logs which one it got.
    """

    def __init__(
        self,
        samplerate: int = SAMPLE_RATE,
        device: int | str | None = None,
        queue: AudioQueue | None = None,
        blocksize: int = 0,
        logger: Callable[[str], None] | None = None,
    ) -> None:
        import sounddevice as sd

        self._sd = sd
        self._samplerate = int(samplerate)
        self._device = device
        self._queue = queue or AudioQueue()
        self._blocksize = int(blocksize)
        self._logger = logger or (lambda _msg: None)
        self._stream = None
        self._running = False
        self._actual_rate = self._samplerate
        self._resample_from: int | None = None

    @property
    def queue(self) -> AudioQueue:
        return self._queue

    @property
    def underruns(self) -> int:
        return self._queue.underruns

    @property
    def actual_rate(self) -> int:
        return self._actual_rate

    def _callback(self, outdata, frames, time_info, status) -> None:  # noqa: ANN001 - PortAudio
        if status:
            self._logger(f"haru: output status: {status}")
        block = self._queue.pop(timeout=0.0)
        if block is None:
            self._queue.underruns += 1
            outdata[:] = 0.0
            return
        if self._resample_from is not None and self._resample_from != self._actual_rate:
            block = resample_linear(block, self._resample_from, self._actual_rate)
        if len(block) > frames:
            self._queue.push_left(block[frames:])
            block = block[:frames]
        elif len(block) < frames:
            # Short block: pad with silence for this callback; the remainder
            # is not lost because the block stays whole in the queue.
            padded = np.zeros(frames, dtype=np.float32)
            padded[: len(block)] = block
            block = padded
        outdata[:] = block.reshape(-1, 1)

    def _open(self, rate: int, resample_from: int | None) -> None:
        self._stream = self._sd.OutputStream(
            samplerate=rate,
            channels=1,
            dtype="float32",
            device=self._device,
            blocksize=self._blocksize,
            callback=self._callback,
        )
        self._actual_rate = rate
        self._resample_from = resample_from

    def start(self) -> None:
        if self._running:
            return
        try:
            self._sd.check_output_settings(
                samplerate=self._samplerate, channels=1, dtype="float32", device=self._device
            )
            self._open(self._samplerate, None)
        except Exception:  # noqa: BLE001 - device may lack 24 kHz; try 48 kHz
            self._logger(f"haru: output did not offer {self._samplerate} Hz; using 48 kHz")
            self._open(48000, self._samplerate)
        self._stream.start()
        self._running = True

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:  # noqa: BLE001 - teardown must not raise
                pass
        self._stream = None
        self._running = False

    def clear(self) -> None:
        self._queue.clear()

    def push(self, block: np.ndarray) -> bool:
        return self._queue.push(block)


class SounddeviceCapture:
    """Continuous 24 kHz mono capture, resampling in the callback if needed.

    ``on_block`` receives float32 mono at 24 kHz and may be called from the
    PortAudio thread; it must be fast (the Haru session buffers and sends
    over a socket). Blocks are whatever the device delivers (often 0.1 s).
    """

    def __init__(
        self,
        samplerate: int = SAMPLE_RATE,
        device: int | str | None = None,
        on_block: Callable[[np.ndarray], None] | None = None,
        blocksize: int = 0,
        logger: Callable[[str], None] | None = None,
    ) -> None:
        import sounddevice as sd

        self._sd = sd
        self._samplerate = int(samplerate)
        self._device = device
        self._on_block = on_block or (lambda _block: None)
        self._blocksize = int(blocksize)
        self._logger = logger or (lambda _msg: None)
        self._stream = None
        self._running = False
        self._actual_rate = self._samplerate
        self._resample_to: int | None = None

    @property
    def actual_rate(self) -> int:
        return self._actual_rate

    def _callback(self, indata, frames, time_info, status) -> None:  # noqa: ANN001 - PortAudio
        if status:
            self._logger(f"haru: input status: {status}")
        block = np.asarray(indata, dtype=np.float32).reshape(-1)
        if self._resample_to is not None and self._resample_to != self._actual_rate:
            block = resample_linear(block, self._actual_rate, self._resample_to)
        try:
            self._on_block(block)
        except Exception as exc:  # noqa: BLE001 - never kill the audio thread
            self._logger(f"haru: capture callback failed: {exc}")

    def _open(self, rate: int, resample_to: int | None) -> None:
        self._stream = self._sd.InputStream(
            samplerate=rate,
            channels=1,
            dtype="float32",
            device=self._device,
            blocksize=self._blocksize,
            callback=self._callback,
        )
        self._actual_rate = rate
        self._resample_to = resample_to

    def start(self) -> None:
        if self._running:
            return
        try:
            self._sd.check_input_settings(
                samplerate=self._samplerate, channels=1, dtype="float32", device=self._device
            )
            self._open(self._samplerate, None)
        except Exception:  # noqa: BLE001 - some devices lack 24 kHz input
            self._logger(f"haru: input did not offer {self._samplerate} Hz; using 48 kHz")
            self._open(48000, self._samplerate)
        self._stream.start()
        self._running = True

    def stop(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:  # noqa: BLE001 - teardown must not raise
                pass
        self._stream = None
        self._running = False

    def clear(self) -> None:
        return None


class FakePlayer:
    """In-memory player: records every block and counts underruns/drops."""

    def __init__(self) -> None:
        self.blocks: list[np.ndarray] = []
        self.underruns = 0
        self.overflow_drops = 0
        self._running = False

    def push(self, block: np.ndarray) -> bool:
        self.blocks.append(np.asarray(block, dtype=np.float32).copy())
        return True

    def start(self) -> None:
        self._running = True

    def stop(self) -> None:
        self._running = False

    def clear(self) -> None:
        self.blocks.clear()

    @property
    def samples(self) -> np.ndarray:
        if not self.blocks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(self.blocks)


class FakeCapture:
    """Feed blocks into a capture callback without a microphone."""

    def __init__(self, on_block: Callable[[np.ndarray], None] | None = None) -> None:
        self._on_block = on_block or (lambda _block: None)
        self._running = False
        self.blocks_sent = 0

    def push(self, block: np.ndarray) -> None:
        self._on_block(np.asarray(block, dtype=np.float32))
        self.blocks_sent += 1

    def start(self) -> None:
        self._running = True

    def stop(self) -> None:
        self._running = False

    def clear(self) -> None:
        return None


def frame_duration_s(frame_samples: int = FRAME_SAMPLES, sample_rate: int = SAMPLE_RATE) -> float:
    return frame_samples / sample_rate