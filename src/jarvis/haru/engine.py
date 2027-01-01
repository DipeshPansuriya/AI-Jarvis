"""The real Haru-4B engine (MLX), behind a small interface the server uses.

The helper must run with the spike environment (Python 3.12/3.13, MLX,
``haru_mlx``). This module imports MLX and ``haru_mlx`` lazily, so the rest of
the pilot - protocol, server, session, Qt adapter, tests - works without MLX
installed. That is what lets the unit suite run with mocks and what lets the
helper fail with a clear "install the helper environment" message instead of
an ImportError traceback in the Qt log.

Two loaders, both measured in the spike:

* ``eightbit`` - the community MLX 8-bit conversion (6.6 GB, Apache-2.0,
  upstream-equivalent to ``HaruModel.quantize(8)``). It ships
  ``load_haru_8bit.py`` next to ``model.safetensors``; this engine loads that
  file directly so the helper does not need a separate install step for the
  weights.
* ``official`` - the official bf16 checkpoint through ``haru_mlx.models``.
  The spike measured it as loadable (11 GB peak) but not viable under memory
  pressure on this M6; it is available for a better-connected machine.

Threading: one engine instance is owned by one helper thread (the connection
thread). MLX arrays are not shared across threads; the server never calls the
engine from two threads.
"""

from __future__ import annotations

import gc
import importlib.util
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .errors import HaruUnavailable
from .protocol import FRAME_SAMPLES, SAMPLE_RATE


@dataclass
class EngineConfig:
    model_dir: Path
    loader: str = "eightbit"          # eightbit | official
    quantize: int | None = 8          # only used by the official loader
    seed: int = 0
    speak_first: bool = False
    max_frames: int = 0               # 0 = the library default (60 minutes)
    haru_mlx_path: str | None = None  # repo/venv path exposing haru_mlx
    max_process_rss_mb: int = 9000    # helper-side guard before loading


@dataclass
class LoadInfo:
    load_ms: float
    rss_mb: float
    peak_mb: float
    model: str
    loader: str


@dataclass
class Frame:
    index: int
    text: str
    audio: np.ndarray
    step_ms: float
    done: bool = False


@dataclass
class FirstFrame:
    text: str
    audio: np.ndarray
    rms: float
    peak: float
    index: int = 0


def _rss_mb() -> float:
    """Current process RSS in MB (ps, not ru_maxrss: the guard needs current)."""
    try:
        out = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(os.getpid())], text=True, stderr=subprocess.DEVNULL
        )
        return int(out.strip()) / 1024.0
    except Exception:  # noqa: BLE001 - ps is a convenience, never fatal
        return 0.0


def _mx_peak_mb() -> float:
    try:
        import mlx.core as mx

        return float(mx.get_peak_memory()) / 1e6
    except Exception:  # noqa: BLE001 - MLX not loaded / not Metal
        return 0.0


class MlxHaruEngine:
    """One Haru model + one DuplexSession, driven from a single thread."""

    def __init__(
        self,
        model_dir: str | Path,
        loader: str = "eightbit",
        quantize: int | None = 8,
        seed: int = 0,
        speak_first: bool = False,
        max_frames: int = 0,
        haru_mlx_path: str | None = None,
        max_process_rss_mb: int = 9000,
    ) -> None:
        self.model_dir = Path(model_dir).expanduser()
        self.loader = loader
        self.quantize = quantize
        self.seed = seed
        self.speak_first = speak_first
        self.max_frames = max_frames
        self.haru_mlx_path = haru_mlx_path
        self.max_process_rss_mb = int(max_process_rss_mb)
        self._model: Any = None
        self._session: Any = None
        self._pending = np.zeros(0, dtype=np.float32)
        self._input_frames = 0
        self._step_seconds = 0.0
        self._last_step_ms = 0.0
        self._first: FirstFrame | None = None
        self._loaded = False
        self._barge_ins = 0

    # ------------------------------------------------------------------ load

    def _ensure_mlx_path(self) -> None:
        if self.haru_mlx_path and Path(self.haru_mlx_path).expanduser().is_dir():
            path = str(Path(self.haru_mlx_path).expanduser().resolve())
            if path not in sys.path:
                sys.path.insert(0, path)

    def _load_model(self) -> Any:
        self._ensure_mlx_path()
        if self.loader == "eightbit":
            loader_path = self.model_dir / "load_haru_8bit.py"
            if not loader_path.is_file():
                raise HaruUnavailable(
                    f"8-bit model directory has no load_haru_8bit.py: {self.model_dir}",
                    code="model_unavailable",
                )
            spec = importlib.util.spec_from_file_location("_haru_8bit_loader", loader_path)
            if spec is None or spec.loader is None:
                raise HaruUnavailable(f"could not load {loader_path}", code="model_unavailable")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            try:
                return module.load(str(self.model_dir))
            except Exception as exc:  # noqa: BLE001 - converted to a clear error
                raise HaruUnavailable(
                    f"could not load the 8-bit Haru model at {self.model_dir}: {exc}",
                    code="model_unavailable",
                ) from exc
        if self.loader != "official":
            raise HaruUnavailable(
                f"unknown loader {self.loader!r} (use 'eightbit' or 'official')",
                code="config_invalid",
            )
        try:
            from haru_mlx.models import load_model
        except Exception as exc:  # noqa: BLE001 - missing dependency
            raise HaruUnavailable(
                "haru_mlx is not importable; install the helper environment "
                "(pip install haru-speech-mlx) or set app.haru.haru_mlx_path",
                code="model_unavailable",
            ) from exc
        try:
            quantize = None if self.quantize in (None, 0) else int(self.quantize)
            return load_model(str(self.model_dir), quantize=quantize)
        except Exception as exc:  # noqa: BLE001
            raise HaruUnavailable(
                f"could not load the Haru model at {self.model_dir}: {exc}",
                code="model_unavailable",
            ) from exc

    def load(self, config: EngineConfig | None = None) -> LoadInfo:
        if config is not None:
            self.model_dir = Path(config.model_dir).expanduser()
            self.loader = config.loader
            self.quantize = config.quantize
            self.seed = config.seed
            self.speak_first = config.speak_first
            self.max_frames = config.max_frames
            self.haru_mlx_path = config.haru_mlx_path
            self.max_process_rss_mb = config.max_process_rss_mb
        started = time.perf_counter()
        rss = _rss_mb()
        if self.max_process_rss_mb and rss > self.max_process_rss_mb:
            raise HaruUnavailable(
                f"helper RSS {rss:.0f} MB is already over the "
                f"{self.max_process_rss_mb} MB guard before loading the model",
                code="resource_guard",
                retryable=False,
            )
        self._model = self._load_model()
        load_ms = (time.perf_counter() - started) * 1000.0
        self._loaded = True
        return LoadInfo(
            load_ms=load_ms,
            rss_mb=_rss_mb(),
            peak_mb=_mx_peak_mb(),
            model=str(self.model_dir),
            loader=self.loader,
        )

    # ---------------------------------------------------------------- start

    def begin(self, card: str, reference: str | Path) -> FirstFrame:
        """Build the DuplexSession, prefill (card + reference) and emit frame 0."""
        if not self._loaded:
            raise HaruUnavailable("engine is not loaded", code="internal_error")
        reference_path = Path(reference).expanduser()
        if reference_path.suffix.lower() not in {".wav", ".wave", ".flac", ".mp3", ".m4a", ".ogg", ".aiff", ".aif"}:
            raise HaruUnavailable("reference must be an audio file", code="config_invalid")
        if not reference_path.is_file():
            raise HaruUnavailable(f"reference clip not found: {reference_path}", code="config_invalid")
        try:
            from haru_mlx.audio import load_audio, prepare_reference
            from haru_mlx.frames import DuplexConfig
            from haru_mlx.session import DuplexSession
        except Exception as exc:  # noqa: BLE001 - missing haru_mlx
            raise HaruUnavailable(
                f"haru_mlx is not importable ({exc}); install the helper environment",
                code="model_unavailable",
            ) from exc
        voice = prepare_reference(load_audio(reference_path))
        cfg_kwargs: dict[str, Any] = {
            "seed": int(self.seed),
            "speak_first": bool(self.speak_first),
        }
        if self.max_frames and self.max_frames > 0:
            cfg_kwargs["max_frames"] = int(self.max_frames)
        session = DuplexSession(
            self._model,
            system_prompt=card,
            reference=voice,
            config=DuplexConfig(**cfg_kwargs),
        )
        self._session = session
        self._pending = np.zeros(0, dtype=np.float32)
        self._input_frames = 0
        self._step_seconds = 0.0
        self._last_step_ms = 0.0
        frame = session.start()
        audio = np.asarray(frame.audio, dtype=np.float32).reshape(-1)
        self._first = FirstFrame(
            text=str(frame.text or ""),
            audio=audio,
            rms=float(np.sqrt(np.mean(audio * audio))) if audio.size else 0.0,
            peak=float(np.max(np.abs(audio))) if audio.size else 0.0,
            index=int(frame.index),
        )
        return self._first

    # ---------------------------------------------------------------- feed

    def feed(self, samples: np.ndarray) -> list[Frame]:
        """Feed user audio (any length) and return every model frame completed.

        The model consumes one 3200-sample frame per ``step()``. The app sends
        133 ms chunks, so this normally returns exactly one frame; a larger
        chunk (offline trial) returns several in order. ``step_ms`` is the
        model's own measured compute for that frame (``Frame.seconds``).
        """
        if self._session is None:
            raise HaruUnavailable("session is not started", code="internal_error")
        samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        if samples.size:
            self._pending = (
                np.concatenate([self._pending, samples]) if self._pending.size else samples.copy()
            )
        out: list[Frame] = []
        while self._pending.size >= FRAME_SAMPLES:
            chunk = self._pending[:FRAME_SAMPLES]
            self._pending = self._pending[FRAME_SAMPLES:]
            started = time.perf_counter()
            # step(chunk) feeds this frame's codec and consumes it; feeding
            # without stepping would leave the codec empty on the next frame.
            frame = self._session.step(chunk)
            self._step_seconds += time.perf_counter() - started
            self._last_step_ms = (time.perf_counter() - started) * 1000.0
            self._input_frames += 1
            audio = np.asarray(frame.audio, dtype=np.float32).reshape(-1)
            out.append(
                Frame(
                    index=int(frame.index),
                    text=str(frame.text or ""),
                    audio=audio,
                    step_ms=self._last_step_ms,
                    done=bool(frame.done),
                )
            )
            if frame.done:
                break
        return out

    def barge_in(self) -> None:
        """Record a barge-in.

        Haru has no abort token: the app cuts playback immediately and keeps
        feeding user audio, so the model's next frame reacts to the new audio.
        Counting the event keeps the pilot log/metrics honest about overlap.
        """
        self._barge_ins += 1

    # ---------------------------------------------------------------- status

    def status(self) -> dict:
        return {
            "state": "running" if self._session is not None else "idle",
            "rss_mb": round(_rss_mb(), 1),
            "peak_mb": round(_mx_peak_mb(), 1),
            "frames": self._input_frames,
            "input_frames": self._input_frames,
            "step_seconds": round(self._step_seconds, 3),
            "last_step_ms": round(self._last_step_ms, 1),
            "barge_ins": self._barge_ins,
            "loaded": self._loaded,
        }

    def close(self) -> None:
        self._session = None
        self._model = None
        self._pending = np.zeros(0, dtype=np.float32)
        self._loaded = False
        gc.collect()
        try:
            import mlx.core as mx

            mx.clear_cache()
        except Exception:  # noqa: BLE001 - not fatal
            pass


class FakeEngine:
    """Deterministic engine for tests and for the helper's --fake mode.

    It emits a fixed text chunk and a small 3200-sample tone per input frame,
    records what it received, and never imports MLX. The point is to exercise
    the wire, framing, state machine and resource guard without a model.
    """

    def __init__(
        self,
        text: str = "This is a fake Haru reply.",
        tone: float = 0.05,
        step_ms: float = 40.0,
        fail_after: int | None = None,
        rss_mb: float = 500.0,
        peak_mb: float = 600.0,
    ) -> None:
        self.text = text
        self.tone = tone
        self.step_ms = step_ms
        self.fail_after = fail_after
        self.rss_mb = rss_mb
        self.peak_mb = peak_mb
        self.loaded = False
        self.started = False
        self.loader = "fake"
        self._first: FirstFrame | None = None
        self._input_frames = 0
        self._steps = 0
        self._barge_ins = 0
        self._closed = False

    def load(self, config: EngineConfig | None = None) -> LoadInfo:
        self.loaded = True
        return LoadInfo(0.0, self.rss_mb, self.peak_mb, "fake", "fake")

    def begin(self, card: str, reference: str | Path) -> FirstFrame:
        if not self.loaded:
            raise HaruUnavailable("fake engine used before load()", code="internal_error")
        self.started = True
        self._first = FirstFrame(text="hello from fake Haru", audio=self._tone_audio(), rms=self.tone, peak=self.tone, index=0)
        return self._first

    def _tone_audio(self, frames: int = 1) -> np.ndarray:
        t = np.arange(FRAME_SAMPLES * frames, dtype=np.float32) / SAMPLE_RATE
        return (self.tone * np.sin(2 * np.pi * 220 * t)).astype(np.float32)

    def feed(self, samples: np.ndarray) -> list[Frame]:
        if self.fail_after is not None and self._input_frames >= self.fail_after:
            raise HaruUnavailable("fake engine failure after N frames", code="internal_error")
        samples = np.asarray(samples, dtype=np.float32).reshape(-1)
        # Consume whole frames; any remainder stays pending like the real engine.
        n_frames = len(samples) // FRAME_SAMPLES
        out: list[Frame] = []
        for _ in range(n_frames):
            self._input_frames += 1
            self._steps += 1
            out.append(
                Frame(
                    index=self._input_frames,
                    text=self.text if self._input_frames == 1 else "",
                    audio=self._tone_audio(),
                    step_ms=self.step_ms,
                    done=False,
                )
            )
        return out

    def barge_in(self) -> None:
        self._barge_ins += 1

    def status(self) -> dict:
        return {
            "state": "running" if self.started else "idle",
            "rss_mb": self.rss_mb,
            "peak_mb": self.peak_mb,
            "frames": self._input_frames,
            "input_frames": self._input_frames,
            "step_seconds": round(self._steps * self.step_ms / 1000.0, 3),
            "last_step_ms": self.step_ms,
            "barge_ins": self._barge_ins,
            "loaded": self.loaded,
        }

    def close(self) -> None:
        self._closed = True
        self.started = False
        self.loaded = False