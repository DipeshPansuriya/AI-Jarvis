"""Character voice presets: a small DSP chain on the TTS output (Lane V, row 2366).

Idea only (a "character" polish on a neutral TTS voice); own code, own numbers, nothing
copied from any other project. Uses numpy and scipy only (both already in the venv, BSD).

Chain, in order: high-pass, a few RBJ-cookbook EQ biquads, a feed-forward compressor, an
optional ring-mod "metal" depth, a few early-reflection taps ("room"), and a soft limiter.

Streaming: every stage carries its state (biquad `zi`, compressor envelope, ring-mod phase,
reflection history) between calls, so chunk joins cannot click: processing a signal in
random pieces gives the same samples as processing it whole (tested). No stage looks ahead,
so the preset adds no latency; the cost is measured in ms of CPU per second of audio.

Deliberately NOT done: pitch/formant shifting. It needs time-scale modification (latency and
artefacts) and nobody here can listen to verify it; EQ tilt gives a "deeper" or "brighter"
character without touching duration or intelligibility.

Hindi: a preset can be listed in `voice.preset_english_only`; it is then skipped for any
text that routes to the Hindi voice. The ASR round trip in docs decides that list.
"""

from __future__ import annotations

import math
import threading

import numpy as np
from scipy import signal

__all__ = [
    "PRESET_NAMES",
    "PRESET_SPECS",
    "PresetError",
    "PresetProcessor",
    "PresetTts",
    "wrap_tts_with_preset",
]

PRESET_NAMES = ("none", "calm", "crisp", "deep", "jarvis")


class PresetError(ValueError):
    pass


# eq: (kind, centre/corner Hz, gain dB, Q). reverb taps: (delay seconds, gain).
PRESET_SPECS: dict[str, dict] = {
    "calm": {
        "hp_hz": 70,
        "eq": [("low_shelf", 220, 1.5, 0.7), ("peak", 3500, -1.5, 0.9), ("high_shelf", 6500, -2.0, 0.7)],
        "comp": {"thr_db": -26.0, "ratio": 1.8, "makeup_db": 1.0},
        "ring_hz": None, "ring_depth": 0.0,
        "taps": [(0.028, 0.08), (0.041, 0.05)],
        "drive": 1.05,
    },
    "crisp": {
        "hp_hz": 90,
        "eq": [("peak", 3000, 3.0, 1.0), ("high_shelf", 7500, 2.0, 0.7), ("low_shelf", 200, -1.0, 0.7)],
        "comp": {"thr_db": -24.0, "ratio": 2.2, "makeup_db": 0.5},
        "ring_hz": None, "ring_depth": 0.0,
        "taps": [],
        "drive": 1.05,
    },
    "deep": {
        "hp_hz": 50,
        "eq": [("low_shelf", 180, 4.5, 0.7), ("peak", 2500, -2.0, 0.9), ("high_shelf", 5000, -3.0, 0.7)],
        "comp": {"thr_db": -24.0, "ratio": 2.0, "makeup_db": 0.0},
        "ring_hz": None, "ring_depth": 0.0,
        "taps": [(0.031, 0.05)],
        "drive": 1.05,
    },
    "jarvis": {
        "hp_hz": 80,
        "eq": [("peak", 2200, 2.5, 1.0), ("high_shelf", 6000, 1.5, 0.7), ("low_shelf", 160, 1.0, 0.7)],
        "comp": {"thr_db": -22.0, "ratio": 3.0, "makeup_db": 1.0},
        "ring_hz": 55.0, "ring_depth": 0.12,
        "taps": [(0.011, 0.10), (0.017, 0.07), (0.029, 0.04)],
        "drive": 1.4,
    },
}


def _biquad(kind: str, f0: float, gain_db: float, q: float, fs: int) -> np.ndarray:
    """RBJ audio-EQ-cookbook biquad as one SOS row (a0 normalised to 1)."""
    f0 = min(f0, 0.45 * fs)
    A = 10 ** (gain_db / 40.0)
    w0 = 2 * math.pi * f0 / fs
    cw, sw = math.cos(w0), math.sin(w0)
    alpha = sw / (2 * q)
    if kind == "peak":
        b = [1 + alpha * A, -2 * cw, 1 - alpha * A]
        a = [1 + alpha / A, -2 * cw, 1 - alpha / A]
    elif kind in ("low_shelf", "high_shelf"):
        sq = 2 * math.sqrt(A) * alpha
        if kind == "low_shelf":
            b = [A * ((A + 1) - (A - 1) * cw + sq), 2 * A * ((A - 1) - (A + 1) * cw),
                 A * ((A + 1) - (A - 1) * cw - sq)]
            a = [(A + 1) + (A - 1) * cw + sq, -2 * ((A - 1) + (A + 1) * cw), (A + 1) + (A - 1) * cw - sq]
        else:
            b = [A * ((A + 1) + (A - 1) * cw + sq), -2 * A * ((A - 1) + (A + 1) * cw),
                 A * ((A + 1) + (A - 1) * cw - sq)]
            a = [(A + 1) - (A - 1) * cw + sq, 2 * ((A - 1) - (A + 1) * cw), (A + 1) - (A - 1) * cw - sq]
    else:
        raise PresetError(f"unknown EQ kind {kind!r}")
    return np.array([b[0] / a[0], b[1] / a[0], b[2] / a[0], 1.0, a[1] / a[0], a[2] / a[0]])


class PresetProcessor:
    """Stateful per-stream processor. Call `.process(chunk)` for each synthesized clip."""

    def __init__(self, name: str, sample_rate: int = 24000):
        if name != "none" and name not in PRESET_SPECS:
            raise PresetError(f"unknown voice preset {name!r}; choose one of {', '.join(PRESET_NAMES)}")
        self.name = name
        self.sample_rate = int(sample_rate)
        self.spec = PRESET_SPECS.get(name, {})
        self._lock = threading.Lock()
        if name == "none":
            return
        fs = self.sample_rate
        rows = [signal.butter(2, self.spec["hp_hz"], "highpass", fs=fs, output="sos")]
        rows.append(np.array([_biquad(k, f, g, q, fs) for k, f, g, q in self.spec["eq"]]))
        self._sos = np.vstack(rows)
        self._zi = np.zeros((self._sos.shape[0], 2))
        comp = self.spec["comp"]
        self._thr, self._ratio, self._makeup = comp["thr_db"], comp["ratio"], comp["makeup_db"]
        a = 1.0 - math.exp(-1.0 / (0.008 * fs))  # 8 ms level detector
        self._env_b, self._env_a = [a], [1.0, -(1.0 - a)]
        self._env_zi = np.zeros(1)
        self._ring_phase = 0.0
        self._taps = [(int(round(d * fs)), g) for d, g in self.spec["taps"]]
        self._max_delay = max((d for d, _ in self._taps), default=0)
        self._hist = np.zeros(self._max_delay)
        self._drive = float(self.spec["drive"])

    def process(self, samples: np.ndarray) -> np.ndarray:
        if self.name == "none":
            return samples
        x = np.asarray(samples, dtype=np.float64).reshape(-1)
        if x.size == 0:
            return np.zeros(0, dtype=np.float32)
        x = np.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)  # one bad sample must not poison the state
        with self._lock:
            y, zi = signal.sosfilt(self._sos, x, zi=self._zi)
            self._zi = zi
            y = self._compress(y)
            y = self._ring(y)
            y = self._room(y)
            if not np.isfinite(y).all() or not np.isfinite(self._zi).all():
                self._reset_state()
                y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
        y = np.tanh(y * self._drive) / self._drive
        return y.astype(np.float32)

    def _reset_state(self) -> None:
        """Forget filter, level and echo history (called when the state went non-finite)."""
        self._zi = np.zeros_like(self._zi)
        self._env_zi = np.zeros_like(self._env_zi)
        self._ring_phase = 0.0
        self._hist = np.zeros_like(self._hist)

    def _compress(self, y: np.ndarray) -> np.ndarray:
        env, self._env_zi = signal.lfilter(self._env_b, self._env_a, np.abs(y), zi=self._env_zi)
        level_db = 20.0 * np.log10(env + 1e-9)
        over = np.maximum(level_db - self._thr, 0.0)
        gain_db = -over * (1.0 - 1.0 / self._ratio) + self._makeup
        return y * (10.0 ** (gain_db / 20.0))

    def _ring(self, y: np.ndarray) -> np.ndarray:
        depth, hz = self.spec["ring_depth"], self.spec["ring_hz"]
        if not depth or not hz:
            return y
        n = y.size
        step = 2 * math.pi * hz / self.sample_rate
        phase = self._ring_phase + step * np.arange(n)
        self._ring_phase = float((self._ring_phase + step * n) % (2 * math.pi))
        return y * ((1.0 - depth) + depth * np.sin(phase))

    def _room(self, y: np.ndarray) -> np.ndarray:
        if not self._taps:
            return y
        n, m = y.size, self._max_delay
        buf = np.concatenate([self._hist, y])
        out = y.copy()
        for delay, gain in self._taps:
            out += gain * buf[m - delay: m - delay + n]
        self._hist = buf[-m:] if buf.size >= m else np.concatenate([np.zeros(m - buf.size), buf])
        return out


_NON_LATIN = None


def _speaks_hindi(text: str) -> bool:
    """True when any sentence of `text` would go to the Hindi voice."""
    from .lang_route import detect_script, is_romanized_hindi
    from .sentence_segmenter import split_sentences

    for sentence in split_sentences(text or "", min_chars=0):
        if detect_script(sentence) in ("devanagari", "mixed") or is_romanized_hindi(sentence):
            return True
    return False


class PresetTts:
    """Wraps any TTS stage and applies a preset to every clip it returns."""

    def __init__(self, inner, processor: PresetProcessor, english_only: bool = False):
        self._inner = inner
        self.processor = processor
        self.english_only = bool(english_only)
        self._by_rate = {processor.sample_rate: processor}

    def __getattr__(self, item):  # name, is_loaded, warmup, sample_rate, ...
        return getattr(self._inner, item)

    def _processor_for(self, rate: int) -> PresetProcessor:
        proc = self._by_rate.get(rate)
        if proc is None:
            proc = self._by_rate[rate] = PresetProcessor(self.processor.name, rate)
        return proc

    def synthesize(self, text: str):
        clip = self._inner.synthesize(text)
        if self.processor.name == "none" or (self.english_only and _speaks_hindi(text)):
            return clip
        from .stages.base import AudioClip

        proc = self._processor_for(clip.sample_rate)
        return AudioClip(
            samples=proc.process(clip.samples),
            sample_rate=clip.sample_rate,
            source=f"{clip.source}+{self.processor.name}",
        )


def wrap_tts_with_preset(tts, raw: dict | None):
    """Wrap `tts` per `voice.preset` (none/absent = untouched). Unknown names raise PresetError."""
    voice = (raw or {}).get("voice") or {}
    name = str(voice.get("preset") or "none").strip().lower()
    if name == "none":
        return tts
    english_only = name in [str(n).lower() for n in (voice.get("preset_english_only") or [])]
    rate = int(getattr(tts, "sample_rate", 24000) or 24000)
    return PresetTts(tts, PresetProcessor(name, rate), english_only=english_only)
