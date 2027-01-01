"""TTS stage for Maya 2 Native (streaming, 12 Indic languages + English).

Contract: text in -> AudioClip out (24 kHz mono float32), same as Kokoro.
This stage also exposes stream_synthesize(), which yields AudioClip per engine
chunk (the reference engine emits int16 PCM at 80 ms frames), for a future
play-as-generated pipeline. The current pipeline calls synthesize() sentence
by sentence.

Maya 2 Native is 2.50B unique params (~5.0 GB BF16) plus the Mimi codec and
ECAPA speaker encoder, Apache-2.0. The reference engine (the `maya3` package
from the official GitHub repo) targets Linux + Python 3.10-3.12 + NVIDIA CUDA
12.8 and runs its hot steps on Triton CUDA kernels/CUDA graphs. There is no
CPU, MPS or MLX path in the reference engine: on this M6/32GB,
device="cuda" fails with "Torch not compiled with CUDA enabled" and
device="cpu" fails with "triton is not importable" after loading the 5 GB
checkpoint. With the shipped transformers 5.27.1 the engine fails earlier in
the backbone: `Qwen3RotaryEmbedding.compute_default_rope_parameters() takes 1
positional argument but 2 were given` (maya3 0.1.0 API mismatch). See
docs/research/maya-voice-eval.md.

Because of that, build_tts() wires this stage with a fallback (default
kokoro) and the adapter is lazy: construction never imports or loads the
engine. If loading/generating raises and a fallback was supplied, the fallback
handles the request and a RuntimeWarning is emitted once. Without a fallback
the error is raised with the CUDA/triton requirement spelled out.

Language/script: the engine needs an explicit lang code (hi/en/...) and does
not rely on script detection. Text is passed through unchanged; the bundled
normalizer (normalize=True) handles digits/currency/URLs. Do not transliterate
before this stage - Devanagari and Latin Hinglish are both valid inputs for
lang="hi". The engine fixes speed at 1.0; a non-1.0 speed is rejected rather
than silently ignored.
"""

from __future__ import annotations

import threading
import warnings
from typing import Any, Callable, Iterator

import numpy as np

from .base import AudioClip
from .tts import TtsError

DEFAULT_SAMPLE_RATE = 24000
DEFAULT_MODEL = "maya-research/maya2-native"


Factory = Callable[..., Any]


def _default_factory(model_id: str, *, max_seats: int = 1, device: str = "cuda"):
    try:
        from maya3 import Maya3TTS
    except ImportError as exc:
        raise TtsError(
            "the Maya 2 Native engine ('maya3') is not installed. It is not a "
            "PyPI package and has no macOS/CPU build: install the official "
            "engine on Linux + NVIDIA CUDA 12.8 "
            "(pip install 'maya3[server] @ "
            "git+https://github.com/MayaResearch/maya2-native') or keep "
            "tts=kokoro. See docs/voice-maya-evaluation.md."
        ) from exc
    return Maya3TTS.from_pretrained(model_id, max_seats=max_seats, device=device)


def _require_text(text: str) -> str:
    text = (text or "").strip()
    if not text:
        raise TtsError("nothing to synthesize (empty text)")
    return text


def _clip_from_chunk(chunk: Any, sample_rate: int, source: str) -> AudioClip | None:
    audio = np.asarray(chunk)
    if audio.size == 0:
        return None
    if audio.dtype == np.int16:
        audio = audio.astype(np.float32) / 32768.0
    else:
        audio = audio.astype(np.float32)
    return AudioClip(samples=audio.reshape(-1), sample_rate=sample_rate, source=source)


class Maya2Tts:
    """Maya 2 Native TTS stage.

    Config keys (under `maya.tts`): model, lang, voice, normalize, sample_rate,
    speed, max_seats, device. `fallback_to` is consumed by build_tts(), not
    this class. The engine is only imported/loaded on first synthesize() or
    stream_synthesize().
    """

    name = "maya2"

    def __init__(
        self,
        cfg: dict,
        *,
        fallback: Any = None,
        factory: Factory | None = None,
    ):
        self.model_id = cfg.get("model") or DEFAULT_MODEL
        self.lang = str(cfg.get("lang") or "hi")
        self.voice_raw = str(cfg.get("voice") or "Ahana")
        self.voice = None if self.voice_raw.lower() == "plain" else self.voice_raw
        self.normalize = bool(cfg.get("normalize", True))
        self.sample_rate = int(cfg.get("sample_rate", DEFAULT_SAMPLE_RATE))
        if self.sample_rate != DEFAULT_SAMPLE_RATE:
            raise TtsError(
                f"Maya 2 Native emits 24 kHz mono, got sample_rate={self.sample_rate}"
            )
        try:
            self.speed = float(cfg.get("speed", 1.0))
        except (TypeError, ValueError) as exc:
            raise TtsError("maya.tts.speed must be a number") from exc
        if self.speed != 1.0:
            raise TtsError(
                "the Maya 2 Native engine fixes speed at 1.0; "
                f"got {self.speed:g}. Use 1.0 or keep tts=kokoro."
            )
        self.max_seats = int(cfg.get("max_seats", 1))
        if self.max_seats < 1:
            raise TtsError("maya.tts.max_seats must be >= 1")
        self.device = str(cfg.get("device") or "cuda")
        self.fallback = fallback
        self._factory = factory or (
            lambda model_id: _default_factory(
                model_id, max_seats=self.max_seats, device=self.device
            )
        )
        self._engine: Any | None = None
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._fallback_warned = False

    @property
    def is_loaded(self) -> bool:
        return self._engine is not None

    def _load(self):
        with self._load_lock:
            if self._engine is not None:
                return self._engine
            try:
                engine = self._factory(self.model_id)
            except Exception as exc:
                raise TtsError(
                    f"could not load Maya 2 Native ({self.model_id}): {exc}. "
                    "The reference engine requires Linux + NVIDIA CUDA 12.8 and "
                    "Triton CUDA kernels; there is no CPU/MPS/MLX path. "
                    "See docs/voice-maya-evaluation.md."
                ) from exc
            self._engine = engine
            return engine

    def _warn_fallback(self, exc: BaseException) -> None:
        if self._fallback_warned:
            return
        self._fallback_warned = True
        warnings.warn(
            f"Maya 2 Native failed ({exc}); falling back to "
            f"{getattr(self.fallback, 'name', 'fallback')}",
            RuntimeWarning,
            stacklevel=3,
        )

    def _synthesize(self, text: str) -> AudioClip:
        engine = self._load()
        with self._infer_lock:
            audio = engine.generate(
                text,
                lang=self.lang,
                voice=self.voice,
                normalize=self.normalize,
            )
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if audio.size == 0:
            raise TtsError("Maya 2 Native produced no audio")
        return AudioClip(samples=audio, sample_rate=self.sample_rate, source="maya2")

    def synthesize(self, text: str) -> AudioClip:
        text = _require_text(text)
        try:
            return self._synthesize(text)
        except Exception as exc:
            if self.fallback is None:
                raise TtsError(f"Maya 2 Native failed: {exc}") from exc
            self._warn_fallback(exc)
            return self.fallback.synthesize(text)

    def stream_synthesize(self, text: str) -> Iterator[AudioClip]:
        text = _require_text(text)
        try:
            self._load()
        except Exception as exc:
            if self.fallback is None:
                raise TtsError(f"Maya 2 Native unavailable: {exc}") from exc
            self._warn_fallback(exc)
            yield self.fallback.synthesize(text)
            return

        started = 0
        with self._infer_lock:
            try:
                for chunk in self._engine.stream(
                    text,
                    lang=self.lang,
                    voice=self.voice,
                    normalize=self.normalize,
                ):
                    clip = _clip_from_chunk(chunk, self.sample_rate, "maya2-stream")
                    started += 1
                    if clip is not None:
                        yield clip
            except Exception as exc:
                if started == 0:
                    if self.fallback is None:
                        raise TtsError(f"Maya 2 Native stream failed: {exc}") from exc
                    self._warn_fallback(exc)
                    yield self.fallback.synthesize(text)
                    return
                raise TtsError(
                    f"Maya 2 Native stream failed after {started} chunks: {exc}"
                ) from exc