"""Wav IO helpers. Audio crosses stage boundaries as AudioClip (float32, mono)."""

import wave
from pathlib import Path

import numpy as np

from .stages.base import AudioClip


def read_wav(path: str | Path, target_rate: int = 16000) -> AudioClip:
    """Read a PCM wav file into a float32 mono AudioClip, resampling if needed."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"wav not found: {p}")
    with wave.open(str(p), "rb") as w:
        n_ch = w.getnchannels()
        width = w.getsampwidth()
        rate = w.getframerate()
        raw = w.readframes(w.getnframes())

    if width == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"unsupported sample width: {width}")

    if n_ch > 1:
        data = data.reshape(-1, n_ch).mean(axis=1)

    if rate != target_rate:
        n_out = int(round(len(data) * target_rate / rate))
        data = np.interp(
            np.linspace(0, len(data) - 1, n_out),
            np.arange(len(data)),
            data,
        ).astype(np.float32)
        rate = target_rate

    return AudioClip(samples=data.astype(np.float32), sample_rate=rate, source=str(p))


def write_wav(path: str | Path, clip: AudioClip) -> Path:
    """Write an AudioClip as 16-bit mono PCM wav."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    samples = np.clip(clip.samples, -1.0, 1.0)
    pcm = (samples * 32767.0).astype("<i2")
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(clip.sample_rate)
        w.writeframes(pcm.tobytes())
    return p