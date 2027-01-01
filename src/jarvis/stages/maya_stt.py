"""STT stage for Maya Transcribe (Hindi / Hinglish code-switching).

Contract: AudioClip in -> Transcript out, same as the faster-whisper stage.

Maya Transcribe is a Qwen3-ASR 0.6B fine-tune (782.4M params incl. the audio
encoder, 1.56 GB BF16, Apache-2.0) served through native Transformers. It
outputs either Devanagari ("style: native") or mixed Devanagari + Latin
English ("style: mixed"). The style is a request, not a detection: the adapter
always sends one and echoes it in Transcript.script so the LLM/TTS layer can
see which script produced the text.

Measured on this M6/32GB (Apple MPS, float32; ~4-6 s load, ~3 GB weights /
~5 GB peak RSS; bfloat16 ~1.5 GB weights / ~0.75 GB host RSS): 4-16 s clips
run at 0.15-0.41 RTF in mixed style and 0.16-0.41 in native on MPS and CPU;
bfloat16 is ~1.7x faster on 16 s. See
docs/research/maya-voice-eval.md for the full table and the exact transcripts.

The model caps input at 30 s per clip. Longer AudioClips are split at that
boundary and the pieces are joined with a space. This is a guard for
web/UI recordings, not a long-form transcript optimiser: upstream VAD/sentence
splitting is still preferred for anything longer than a turn.

Loading and inference are lazy, so building the stage never downloads or
loads weights. If loading or inference raises and build_stt() supplied a
fallback stage, the fallback handles that clip and a RuntimeWarning is emitted
once; without a fallback the error is raised as MayaTranscribeError.
"""

from __future__ import annotations

import threading
import warnings
from typing import Any, Callable

import numpy as np

from .base import AudioClip, StageError, Transcript

TARGET_RATE = 16000
DEFAULT_MAX_SECONDS = 30.0
DEFAULT_MAX_NEW_TOKENS = 512

#: Config language spellings -> the code reported in Transcript.language.
#: Bare codes stay bare (matching faster-whisper's "en"/"hi"); names are
#: normalized. Anything else is passed through rather than guessed.
_LANGUAGE_CODES = {
    "hindi": "hi",
    "hi": "hi",
    "hi-in": "hi-IN",
    "english": "en",
    "en": "en",
    "en-in": "en-IN",
}

#: The processor's own language argument prefers the English/Hindi names.
_PROCESSOR_LANGUAGE = {
    "en": "English",
    "hi": "Hindi",
    "en-in": "English",
    "hi-in": "Hindi",
}


def _language_code(value) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return _LANGUAGE_CODES.get(text.lower(), text)


def _processor_language(value) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return _PROCESSOR_LANGUAGE.get(text.lower(), text)


class SttError(StageError):
    """Base class for STT stage failures."""


class MayaTranscribeError(SttError):
    pass


Loader = Callable[[str, str, str], tuple[Any, Any, str, Any]]


def _resolve_device(device: str) -> str:
    if device != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _resolve_dtype(device: str, dtype: str):
    import torch

    if dtype != "auto":
        names = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        if dtype not in names:
            raise MayaTranscribeError(f"unsupported dtype {dtype!r}; use auto/float32/float16/bfloat16")
        return names[dtype]
    if device == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    # MPS and CPU: the checkpoint's own validation uses float32 on MPS.
    return torch.float32


def _default_loader(model_id: str, device: str, dtype: str):
    """Load the processor/model through Transformers (no remote code)."""
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    resolved_device = _resolve_device(device)
    resolved_dtype = _resolve_dtype(resolved_device, dtype)
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=False)
    model = AutoModelForMultimodalLM.from_pretrained(
        model_id, dtype=resolved_dtype, trust_remote_code=False
    ).to(resolved_device).eval()
    return processor, model, resolved_device, resolved_dtype


class MayaTranscribeStt:
    """Maya Transcribe STT stage (Hindi / Hinglish, selectable output script).

    Config keys (under `maya.stt`): model, style, language, max_seconds,
    device, dtype. `fallback_to` is consumed by build_stt(), not this class.
    """

    name = "maya_transcribe"

    def __init__(
        self,
        cfg: dict,
        *,
        fallback: Any = None,
        loader: Loader | None = None,
    ):
        self.model_id = cfg.get("model") or "maya-research/maya-transcribe"
        self.style = str(cfg.get("style") or "mixed").strip().lower()
        if self.style not in ("native", "mixed"):
            raise MayaTranscribeError(
                f"maya.stt.style must be 'native' or 'mixed', got {self.style!r}"
            )
        self.language = cfg.get("language") or "Hindi"
        try:
            self.max_seconds = float(cfg.get("max_seconds", DEFAULT_MAX_SECONDS))
        except (TypeError, ValueError) as exc:
            raise MayaTranscribeError("maya.stt.max_seconds must be a number") from exc
        if not 0 < self.max_seconds <= DEFAULT_MAX_SECONDS:
            raise MayaTranscribeError(
                f"maya.stt.max_seconds must be > 0 and <= {DEFAULT_MAX_SECONDS:g} "
                f"(the model's hard limit), got {self.max_seconds:g}"
            )
        self.device = str(cfg.get("device") or "auto")
        self.dtype = str(cfg.get("dtype") or "auto")
        try:
            self.max_new_tokens = int(cfg.get("max_new_tokens", DEFAULT_MAX_NEW_TOKENS))
        except (TypeError, ValueError) as exc:
            raise MayaTranscribeError("maya.stt.max_new_tokens must be an integer") from exc
        if not 1 <= self.max_new_tokens <= 4096:
            raise MayaTranscribeError("maya.stt.max_new_tokens must be between 1 and 4096")
        self.fallback = fallback
        self._loader = loader or _default_loader
        self._loaded: tuple[Any, Any, str, Any] | None = None
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._fallback_warned = False
        self._truncated_warned = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded is not None

    def warmup(self) -> None:
        """Load and run one short inference to absorb one-time compile/alloc.

        The first generation after loading can cost ~20 s on Apple MPS
        (measured once; ~3 s steady state for the same clip). The pipeline
        calls this from a daemon thread before the LLM so the next turn does
        not pay it. Errors propagate so the caller can fall back.
        """
        if self._loaded is not None:
            return  # already loaded (and warmed by a real transcribe, if any)
        self._load()
        n = int(1.0 * TARGET_RATE)
        t = np.arange(n, dtype=np.float32) / TARGET_RATE
        self._transcribe_chunk((0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32))

    def _load(self):
        with self._load_lock:
            if self._loaded is not None:
                return self._loaded
            try:
                loaded = self._loader(self.model_id, self.device, self.dtype)
            except Exception as exc:
                raise MayaTranscribeError(
                    f"could not load Maya Transcribe ({self.model_id}) on "
                    f"device={self.device} dtype={self.dtype}: {exc}"
                ) from exc
            self._loaded = loaded
            return loaded

    def _transcribe_chunk(self, audio: np.ndarray) -> str:
        processor, model, device, dtype = self._load()
        import torch

        inputs = processor.apply_transcription_request(
            audio=audio,
            prompt=f"style: {self.style}",
            language=_processor_language(self.language),
        ).to(model.device, model.dtype)
        with self._infer_lock, torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )
        generated = output[:, inputs["input_ids"].shape[1]:]
        if int(generated.shape[1]) >= self.max_new_tokens and not self._truncated_warned:
            self._truncated_warned = True
            warnings.warn(
                "Maya Transcribe reached max_new_tokens; the transcript may be incomplete",
                RuntimeWarning,
                stacklevel=2,
            )
        return processor.decode(
            generated, return_format="transcription_only"
        )[0]

    def _transcribe(self, clip: AudioClip) -> Transcript:
        if clip.samples.size == 0:
            return Transcript(text="", language=None, duration_s=clip.duration_s, script=self.style)
        if clip.sample_rate != TARGET_RATE:
            n_out = int(round(len(clip.samples) * TARGET_RATE / clip.sample_rate))
            audio = np.interp(
                np.linspace(0, len(clip.samples) - 1, n_out),
                np.arange(len(clip.samples)),
                clip.samples,
            ).astype(np.float32)
        else:
            audio = clip.samples

        max_samples = int(round(self.max_seconds * TARGET_RATE))
        pieces = [
            audio[start:start + max_samples]
            for start in range(0, len(audio), max_samples)
        ]
        texts = [self._transcribe_chunk(piece).strip() for piece in pieces]
        text = " ".join(t for t in texts if t).strip()
        return Transcript(
            text=text,
            language=_language_code(self.language),
            duration_s=clip.duration_s,
            script=self.style,
        )

    def transcribe(self, clip: AudioClip) -> Transcript:
        try:
            return self._transcribe(clip)
        except Exception as exc:
            if self.fallback is None:
                raise MayaTranscribeError(f"Maya Transcribe failed: {exc}") from exc
            if not self._fallback_warned:
                fallback_name = getattr(self.fallback, "name", "fallback")
                warnings.warn(
                    f"Maya Transcribe failed ({exc}); falling back to {fallback_name}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self._fallback_warned = True
            return self.fallback.transcribe(clip)