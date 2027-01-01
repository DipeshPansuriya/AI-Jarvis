"""STT stage.

Contract: AudioClip in -> Transcript out.
Implementation: faster-whisper (CTranslate2 runtime). The model size is
a config value (stt.faster_whisper.model), never a literal here.

Why faster-whisper over whisper.cpp: it installs as a plain pip wheel on
macOS arm64 (no cmake/build step, no system deps) and the CTranslate2
int8 runtime is fast on Apple Silicon; whisper.cpp would need a native
build for no MVP-stage gain.
"""

import numpy as np

from .base import AudioClip, StageError, Transcript

TARGET_RATE = 16000


class SttError(StageError):
    pass


class FasterWhisperStt:
    name = "faster_whisper"

    def __init__(self, cfg: dict):
        self.model_size = cfg.get("model")
        if not self.model_size:
            raise SttError("stt.faster_whisper.model is required (config, not code)")
        self.compute_type = cfg.get("compute_type", "int8")
        self.language = cfg.get("language")
        self.beam_size = int(cfg.get("beam_size", 1))
        self.initial_prompt = cfg.get("initial_prompt") or None
        # Lane V: code-mixed speech. Whisper's own auto-detect on a short Hinglish clip
        # often lands on Urdu/other; `language_candidates` limits it to e.g. [hi, en].
        cands = cfg.get("language_candidates")
        if cands is None:
            self.language_candidates = ()
        elif isinstance(cands, (list, tuple)) and all(isinstance(c, str) and c for c in cands):
            self.language_candidates = tuple(cands)
        else:
            raise SttError("stt.faster_whisper.language_candidates must be a list of language codes")
        self.candidate_min_prob = float(cfg.get("candidate_min_prob", 0.0))
        by_lang = cfg.get("initial_prompt_by_language")
        self.prompt_by_language = dict(by_lang) if isinstance(by_lang, dict) else {}
        self.vad_filter = bool(cfg.get("vad_filter", False))  # our own VAD stage already ran
        self.condition_on_previous_text = bool(cfg.get("condition_on_previous_text", True))
        nst = cfg.get("no_speech_threshold")
        self.no_speech_threshold = None if nst is None else float(nst)
        self._model = None

    def _load(self):
        if self._model is not None:
            return
        try:
            from faster_whisper import WhisperModel
        except ImportError as e:
            raise SttError("faster-whisper is not installed") from e
        self._model = WhisperModel(
            self.model_size, device="cpu", compute_type=self.compute_type
        )

    def _pick_language(self, audio) -> str | None:
        """Best of `language_candidates` by Whisper's own language probabilities.

        None (= plain auto-detect) when detection is unavailable or the best candidate
        is below `candidate_min_prob`.
        """
        if len(self.language_candidates) == 1:
            return self.language_candidates[0]
        try:
            _lang, _prob, probs = self._model.detect_language(audio)
        except Exception:  # noqa: BLE001 - detection is an aid; transcription still runs
            return None
        scored = [(p, lang) for lang, p in probs if lang in self.language_candidates]
        if not scored:
            return None
        prob, lang = max(scored)
        return lang if prob >= self.candidate_min_prob else None

    def transcribe(self, clip: AudioClip) -> Transcript:
        self._load()
        audio = clip.samples
        if clip.sample_rate != TARGET_RATE:
            n_out = int(round(len(audio) * TARGET_RATE / clip.sample_rate))
            audio = np.interp(
                np.linspace(0, len(audio) - 1, n_out), np.arange(len(audio)), audio
            ).astype(np.float32)
        # `language_candidates` (the user's listening choice) wins over `language`: i18n's
        # apply_language rewrites `language` from the app language at every config load
        # (en -> "en", hi_en -> None), which would otherwise silently cancel the candidates.
        language = self.language
        if self.language_candidates:
            language = self._pick_language(audio)
        prompt = self.prompt_by_language.get(language) or self.initial_prompt
        kwargs = {}
        if self.no_speech_threshold is not None:
            kwargs["no_speech_threshold"] = self.no_speech_threshold
        segments, info = self._model.transcribe(
            audio,
            language=language,
            beam_size=self.beam_size,
            initial_prompt=prompt,
            vad_filter=self.vad_filter,
            condition_on_previous_text=self.condition_on_previous_text,
            **kwargs,
        )
        text = "".join(seg.text for seg in segments).strip()
        return Transcript(
            text=text,
            language=getattr(info, "language", None),
            duration_s=clip.duration_s,
        )