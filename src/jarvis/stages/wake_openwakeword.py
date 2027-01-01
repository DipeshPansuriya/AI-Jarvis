"""Wake stage: openWakeWord "hey jarvis" detection (P1-2, phase 2).

Implementation: openWakeWord (Apache-2.0 code) with its v0.5.1 pre-trained
`hey_jarvis_v0.1.tflite` plus the shared `embedding_model.tflite` and
`melspectrogram.tflite` assets. The three models total 3,701,740 bytes
(~3.70 MB) and are downloaded once to a local cache (default
~/.cache/jarvis/openwakeword, configurable) and verified by size + sha256
before use. They are never committed to this repo: the weights are
CC BY-NC-SA 4.0 (non-commercial, not OSI-approved) and are licensed for
local/personal use only - not for commercial, paid, or distributed builds.
See LICENSES.md.

openWakeWord 0.6.0's TFLite path imports `tflite_runtime.interpreter`, a
package that only ships Linux wheels. On macOS this module exposes the same
API from ai-edge-litert (LiteRT, Apache-2.0) under that name before
importing openWakeWord, so the stock inference code path runs unchanged.

Detection contract:
  * AudioClip in (file capture or mic windows), 16 kHz model rate.
  * 1280-sample (80 ms) frames; the model's internal feature state carries
    across frames, so a clip is scored sequentially, not frame-independent.
  * detect_wake(clip) returns a WakeEvent at the peak frame (and the end of
    the detected phrase) when the peak score reaches threshold, else None.
  * capture_utterance(source/mode) returns the captured clip and stores the
    event on self.last_event. The returned clip includes the wake phrase -
    trimming it is a UX refinement for a later phase; the event offsets are
    provided for callers that need them.

The repo's Silero VAD stage runs after this stage; openWakeWord's optional
VAD is not used here (vad_threshold stays 0).
"""

from __future__ import annotations

import hashlib
import math
import os
import sys
import time
import types
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import numpy as np

from .. import egress
from .base import AudioClip
from .wake import PushToTalkWake, WakeError

__all__ = [
    "DEFAULT_MODELS_DIR",
    "DependencyError",
    "ModelUnavailableError",
    "OpenWakeWordWake",
    "WakeEvent",
    "ensure_models",
]

# v0.5.1 release assets (https://github.com/dscripka/openWakeWord/releases/tag/v0.5.1).
# Sizes/sha256 verified from the GitHub release assets on 2026-12-14.
class _Asset(TypedDict):
    bytes: int
    sha256: str


MODEL_ASSETS: dict[str, _Asset] = {
    "hey_jarvis_v0.1.tflite": {
        "bytes": 1_278_912,
        "sha256": "14bff778604985e1b5c19f0f7bbe477a69cf281d8db34b232b3b972411f710e2",
    },
    "embedding_model.tflite": {
        "bytes": 1_330_312,
        "sha256": "c0aea21eb84a4ce90a08c870da41b7a7173b45269e6a3207c71d67c40f3a59d8",
    },
    "melspectrogram.tflite": {
        "bytes": 1_092_516,
        "sha256": "96fa0adccb6e8cf95cb14465409a1a2898ee4a96a85bb9ed3c7eb0e68bf163e8",
    },
}
DOWNLOAD_URL = (
    "https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/{name}"
)
DEFAULT_MODELS_DIR = Path("~/.cache/jarvis/openwakeword").expanduser()

MODEL_SAMPLE_RATE = 16000
FRAME = 1280  # 80 ms at 16 kHz - the model's native frame
FRAME_S = FRAME / MODEL_SAMPLE_RATE
DEFAULT_MODEL = "hey_jarvis_v0.1"


class ModelUnavailableError(WakeError):
    """Models are missing/corrupt or could not be downloaded (skip path)."""


class DependencyError(WakeError):
    """A required Python package for the wake-word runtime is not installed."""


@dataclass(frozen=True)
class WakeEvent:
    """A detected wake phrase.

    start_s / end_s are offsets in the input clip: start_s is the peak frame,
    end_s is the last frame still above the phrase-hold floor (or the peak if
    the score drops immediately). Both are 16 kHz frame multiples.
    """

    model: str
    score: float
    start_s: float
    end_s: float


def _fetch(url: str, timeout: float) -> bytes:
    request = urllib.request.Request(
        url, headers={"User-Agent": "jarvis-openwakeword/1.0"}
    )
    received, ok = 0, False
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = response.read()
            received, ok = len(data), True
            return data
    finally:
        egress.record_egress("stt", url, sent=0, received=received, purpose="wake model download", ok=ok)


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify(path: Path, name: str) -> None:
    """Raise ModelUnavailableError unless `path` matches the pinned asset."""
    meta = MODEL_ASSETS[name]
    expected_bytes = meta["bytes"]
    expected_sha = str(meta["sha256"])
    if not path.exists():
        raise ModelUnavailableError(
            f"openWakeWord model missing: {path} (expected {expected_bytes} bytes)"
        )
    actual_bytes = path.stat().st_size
    if actual_bytes != expected_bytes:
        raise ModelUnavailableError(
            f"openWakeWord model corrupt (size): {path} has {actual_bytes} bytes, "
            f"expected {expected_bytes}; re-download it (delete the file or set "
            "download: true)"
        )
    actual_sha = _digest(path)
    if actual_sha != expected_sha:
        raise ModelUnavailableError(
            f"openWakeWord model corrupt (sha256): {path} does not match the "
            f"pinned v0.5.1 checksum; delete it and re-download"
        )


def _download_asset(name: str, destination: Path, timeout_s: float) -> None:
    meta = MODEL_ASSETS[name]
    url = DOWNLOAD_URL.format(name=name)
    try:
        data = _fetch(url, timeout_s)
    except Exception as exc:
        raise ModelUnavailableError(
            f"could not download {name} from {url}: {exc}. "
            "Check the network connection, or fetch the v0.5.1 release asset manually "
            "into the models directory."
        ) from exc
    if len(data) != meta["bytes"]:
        raise ModelUnavailableError(
            f"downloaded {name} has size {len(data)} bytes, expected {meta['bytes']}; "
            "refusing to use a partial model"
        )
    if hashlib.sha256(data).hexdigest() != str(meta["sha256"]):
        raise ModelUnavailableError(
            f"downloaded {name} failed its sha256 checksum; refusing to use it"
        )
    temp = destination.with_name(destination.name + ".part")
    try:
        temp.write_bytes(data)
        os.replace(temp, destination)
    finally:
        if temp.exists():
            temp.unlink(missing_ok=True)


def ensure_models(
    models_dir: str | Path,
    download: bool = True,
    timeout_s: float = 60.0,
) -> Path:
    """Return the model directory, downloading missing assets when allowed.

    Raises ModelUnavailableError with an actionable message when models are
    absent and download is false, or when a download fails/verifies badly.
    Never raises a raw network/HTTP exception.
    """
    directory = Path(models_dir).expanduser()
    problems = []
    for name, meta in MODEL_ASSETS.items():
        path = directory / name
        if not path.exists():
            problems.append(f"{name}: missing")
        elif path.stat().st_size != meta["bytes"]:
            problems.append(
                f"{name}: size {path.stat().st_size} != {meta['bytes']} bytes"
            )
        elif _digest(path) != str(meta["sha256"]):
            problems.append(f"{name}: sha256 mismatch")
    if not problems:
        return directory
    if not download:
        raise ModelUnavailableError(
            f"openWakeWord models not ready in {directory} ({'; '.join(problems)}). "
            "Set wake.wake_word.download: true to fetch the v0.5.1 assets on "
            "first use, or install them manually from "
            "https://github.com/dscripka/openWakeWord/releases/tag/v0.5.1 "
            "(local/personal use only; the weights are CC BY-NC-SA 4.0)."
        )

    directory.mkdir(parents=True, exist_ok=True)
    for name in MODEL_ASSETS:
        path = directory / name
        if path.exists() and path.stat().st_size == MODEL_ASSETS[name]["bytes"] and _digest(path) == str(MODEL_ASSETS[name]["sha256"]):
            continue
        _download_asset(name, path, timeout_s)
    for name in MODEL_ASSETS:
        _verify(directory / name, name)
    return directory


def _install_tflite_runtime_shim() -> None:
    """Expose ai-edge-litert as openWakeWord's Linux-only `tflite_runtime`.

    openWakeWord 0.6.0 imports `tflite_runtime.interpreter`; that package has
    no macOS wheels. LiteRT (ai-edge-litert) is the same TFLite runtime API
    and is Apache-2.0. This is a compatibility shim, not a fork: the stock
    openWakeWord TFLite code path runs unchanged.
    """
    try:
        import tflite_runtime.interpreter  # noqa: F401
        return
    except ImportError:
        pass
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError as exc:
        raise DependencyError(
            "openWakeWord's TFLite path needs a TFLite runtime: install the "
            "wakeword extra (pip install -e '.[wakeword]'), which provides "
            "ai-edge-litert on macOS / tflite-runtime on Linux"
        ) from exc

    runtime = types.ModuleType("tflite_runtime")
    interpreter = types.ModuleType("tflite_runtime.interpreter")
    interpreter.Interpreter = Interpreter
    runtime.interpreter = interpreter
    sys.modules["tflite_runtime"] = runtime
    sys.modules["tflite_runtime.interpreter"] = interpreter


class OpenWakeWordWake(PushToTalkWake):
    """Wake stage using openWakeWord's `hey_jarvis_v0.1` model.

    cfg keys (all optional unless noted):
      model              wake model stem (default hey_jarvis_v0.1)
      threshold          peak score that counts as a wake (default 0.5)
      models_dir         model cache (default ~/.cache/jarvis/openwakeword)
      download           fetch missing assets on first use (default true)
      download_timeout_s per-file download timeout (default 60)
      window_s           mic detection window length (default 5.0)
      max_listen_s       give up after this long in mic mode (default 30)
      capture            mic|file (default mic; inherits PushToTalkWake plumbing)

    model: optional injected openwakeword.Model (tests); when omitted the
    stage loads/verifies the .tflite assets in __init__ so build-time errors
    are clean and immediate.
    """

    name = "openwakeword"

    def __init__(
        self,
        cfg: dict,
        model=None,
        capture_fn: Callable[[int, float], AudioClip] | None = None,
    ):
        # 0.4 (not 0.5): a quiet built-in mic peaks well below what the
        # original default needed; the Settings panel shows the live score.
        self.threshold = float(cfg.get("threshold", 0.4))
        self.model_name = str(cfg.get("model") or DEFAULT_MODEL)
        self.model_name = self.model_name.removesuffix(".tflite")
        self.models_dir = Path(cfg.get("models_dir") or DEFAULT_MODELS_DIR).expanduser()
        self.download = bool(cfg.get("download", True))
        self.download_timeout_s = float(cfg.get("download_timeout_s", 60.0))
        self.window_s = float(cfg.get("window_s", 5.0))
        self.max_listen_s = float(cfg.get("max_listen_s", 30.0))
        self.last_event: WakeEvent | None = None
        self.last_window_max: float = 0.0
        self._injected_model = model
        self._model = None

        # Reuse PushToTalkWake's mic capture (injectable capture_fn or the
        # default sounddevice/PortAudio path), in 16 kHz window_s chunks.
        super().__init__(
            {
                "capture": cfg.get("capture", "mic"),
                "sample_rate": MODEL_SAMPLE_RATE,
                "max_seconds": self.window_s,
                "duration_s": None,
                "device": cfg.get("device"),
                "device_fallback": cfg.get("device_fallback"),
            },
            capture_fn=capture_fn,
        )
        self._ensure_model()

    # -- model loading ---------------------------------------------------

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        if self._injected_model is not None:
            self._model = self._injected_model
            self.model_key = self.model_name
            return self._model

        ensure_models(
            self.models_dir,
            download=self.download,
            timeout_s=self.download_timeout_s,
        )
        _install_tflite_runtime_shim()
        try:
            from openwakeword import Model as OpenWakeWordModel
        except ImportError as exc:
            raise DependencyError(
                "openwakeword is not installed; install it with "
                "pip install -e '.[wakeword]'"
            ) from exc

        wake_path = self.models_dir / f"{self.model_name}.tflite"
        self.model_key = self.model_name
        self._model = OpenWakeWordModel(
            wakeword_models=[str(wake_path)],
            inference_framework="tflite",
            melspec_model_path=str(self.models_dir / "melspectrogram.tflite"),
            embedding_model_path=str(self.models_dir / "embedding_model.tflite"),
            ncpu=1,
        )
        return self._model

    # -- inference ---------------------------------------------------------

    def _resample(self, samples: np.ndarray, src_rate: int) -> np.ndarray:
        if src_rate == MODEL_SAMPLE_RATE:
            return samples
        try:
            from scipy.signal import resample_poly
        except ImportError as exc:  # pragma: no cover - scipy ships with the extra
            raise WakeError(
                "resampling to the 16 kHz model rate needs scipy "
                "(install the wakeword extra)"
            ) from exc
        gcd = math.gcd(MODEL_SAMPLE_RATE, src_rate)
        up = MODEL_SAMPLE_RATE // gcd
        down = src_rate // gcd
        return resample_poly(samples, up, down).astype(np.float32)

    def _to_pcm(self, clip: AudioClip) -> np.ndarray:
        samples = np.asarray(clip.samples, dtype=np.float32)
        if clip.sample_rate != MODEL_SAMPLE_RATE:
            samples = self._resample(samples, clip.sample_rate)
        # openWakeWord's TFLite graph expects int16 PCM (as in its own
        # predict_clip, which reads 16-bit WAVs).
        pcm = np.clip(samples, -1.0, 1.0)
        return (pcm * 32767.0).astype(np.int16)

    def _frame_scores(self, clip: AudioClip, reset: bool) -> list[float]:
        """Per-frame wake scores for a clip (80 ms frames at the model rate)."""
        model = self._ensure_model()
        if reset:
            model.reset()
        pcm = self._to_pcm(clip)
        if pcm.size < FRAME:
            return []
        scores: list[float] = []
        for start in range(0, pcm.size - FRAME + 1, FRAME):
            output = model.predict(pcm[start : start + FRAME])
            if self.model_key not in output:
                raise WakeError(
                    f"openWakeWord returned keys {sorted(output)}; "
                    f"expected {self.model_key!r} - check the model file"
                )
            scores.append(float(output[self.model_key]))
        return scores

    def max_score(self, clip: AudioClip) -> float:
        """Peak frame score for a clip, independent of the threshold.

        Used by the Settings panel's "Test wake word" button and by the mic
        loop's failure message, so tuning is evidence-based.
        """
        scores = self._frame_scores(clip, reset=True)
        return max(scores) if scores else 0.0

    def _detect(self, clip: AudioClip, reset: bool) -> WakeEvent | None:
        scores = self._frame_scores(clip, reset)
        self.last_window_max = max(scores) if scores else 0.0
        if not scores:
            return None

        best = int(np.argmax(scores))
        if scores[best] < self.threshold:
            return None

        # Phrase end: keep the last frame above a hold floor, stopping after
        # ~0.4 s below it so trailing speech doesn't stretch the event.
        hold = max(0.3, self.threshold * 0.5)
        end_idx = best
        quiet = 0
        max_frames = min(len(scores), best + int(3.0 / FRAME_S))
        for idx in range(best, max_frames):
            if scores[idx] >= hold:
                end_idx = idx
                quiet = 0
            else:
                quiet += 1
                if quiet >= 5:
                    break
        return WakeEvent(
            model=self.model_key,
            score=scores[best],
            start_s=best * FRAME_S,
            end_s=(end_idx + 1) * FRAME_S,
        )

    def detect_wake(self, clip: AudioClip, reset: bool = True) -> WakeEvent | None:
        """Return a WakeEvent if `clip` contains the wake word, else None.

        reset=True (default) scores the clip with clean model state; the mic
        loop passes reset=False so context carries across windows.
        """
        return self._detect(clip, reset=reset)

    # -- capture -----------------------------------------------------------

    def capture_utterance(self, source: str | None = None, mode: str | None = None) -> AudioClip:
        # A source path implies file capture when no mode is given (the default
        # here is mic, unlike push-to-talk's file default).
        capture = mode or ("file" if source else self.capture_mode)
        if capture == "file":
            return self._capture_wake_file(source)
        if capture == "mic":
            return self._capture_mic_wake()
        raise WakeError(f"unknown capture mode: {capture!r}")

    def _capture_wake_file(self, source: str | None) -> AudioClip:
        if not source:
            raise WakeError("file capture mode needs a source wav path")
        from ..io import read_wav

        clip = read_wav(source, target_rate=MODEL_SAMPLE_RATE)
        event = self.detect_wake(clip, reset=True)
        if event is None:
            raise WakeError(
                f"wake word {self.model_name!r} not detected in {source} "
                f"(threshold {self.threshold}); use push-to-talk or check the audio"
            )
        self.last_event = event
        return clip

    def _capture_mic_wake(self) -> AudioClip:
        from .base import CaptureAborted

        self._ensure_model().reset()
        started = time.monotonic()
        attempted_s = 0.0
        best_score = 0.0
        while True:
            if self._stop_requested():
                raise CaptureAborted("wake capture stopped")
            clip = self._capture_mic()  # inherited: window_s per call
            attempted_s += self.window_s
            event = self._detect(clip, reset=False)
            best_score = max(best_score, getattr(self, "last_window_max", 0.0))
            if event is not None:
                self.last_event = event
                return clip
            # Wall clock for real captures; attempted time so an injected
            # capture_fn (instant in tests) still honours the listen budget.
            if max(time.monotonic() - started, attempted_s) >= self.max_listen_s:
                raise WakeError(
                    f"no wake word {self.model_name!r} detected within "
                    f"{self.max_listen_s:.0f}s (max score {best_score:.2f}, "
                    f"threshold {self.threshold:.2f}); keep speaking the wake "
                    "word or lower wake.wake_word.threshold"
                )