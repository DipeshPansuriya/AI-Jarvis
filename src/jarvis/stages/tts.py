"""TTS stage.

Contract: text in -> AudioClip out (24 kHz mono float32).
Implementation: Kokoro (Apache-2.0 model; Piper is GPL-3.0 per the ADR
risk note, so Kokoro is preferred). Model repo, voice, lang and speed
are config values, never literals here.

Kokoro-82M fixes the output rate at 24 kHz and encodes a voice's language
family in its id (af_heart = American English, hm_saara = Hindi). The stage
therefore rejects a config that asks for another sample rate or a lang_code
that does not match the voice, instead of emitting audio labeled with the
wrong rate/language.
"""

import threading
import warnings

import numpy as np

from .base import AudioClip, StageError
from ..lang_route import RouteConfig, plan_utterance
from ..voice_models import kokoro_lang_for_voice

DEFAULT_SAMPLE_RATE = 24000


def _hindi_override_map(value) -> dict:
    """`routing.hindi_overrides` as a dict: a mapping or a list of `written=respelling`.

    The shipped config uses the list form because the /api/config redactor treats an
    unquoted `password:` mapping line as a credential and would hide the entry (J-37).
    """
    if isinstance(value, dict):
        return value
    out: dict[str, str] = {}
    if isinstance(value, (list, tuple)):
        for item in value:
            if not isinstance(item, str) or "=" not in item:
                continue
            written, _, respelling = item.partition("=")
            if written.strip() and respelling.strip():
                out[written.strip()] = respelling.strip()
    return out


class TtsError(StageError):
    pass


def crossfade(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    """Join `a` and `b` with an equal-power crossfade over `n` samples (clamped to the shorter piece)."""
    n = min(int(n), len(a), len(b))
    if n <= 0:
        return np.concatenate([a, b])
    theta = np.linspace(0.0, np.pi / 2, n, dtype=np.float32)
    mid = a[len(a) - n:] * np.cos(theta) + b[:n] * np.sin(theta)
    return np.concatenate([a[: len(a) - n], mid.astype(np.float32), b[n:]])


TRIM_REL_FLOOR = 0.005  # a sample counts as sound above 0.5 % of the clip's own peak (-46 dB)
TRIM_ABS_MIN = 1e-4  # ... but never below this: a clip quieter than that is treated as silence
TRIM_FADE_MS = 7  # fade at a cut edge, inside the quiet that is kept (so speech is never touched)


def _quiet_level(x: np.ndarray) -> float:
    """The clip's resting level (DC offset). Speech sits around it, so it is what "silence" means."""
    return float(np.median(x)) if len(x) else 0.0


def _loud_floor(a: np.ndarray, floor: float | None) -> float:
    if floor is not None:
        return float(floor)
    return max(TRIM_ABS_MIN, TRIM_REL_FLOOR * float(a.max()))


def trim_silence(x: np.ndarray, keep: int, end: bool, floor: float | None = None) -> np.ndarray:
    """Cut near-silent samples from the start or end of `x`, keeping `keep` samples of quiet.

    "Silent" is relative: below `TRIM_REL_FLOOR` of the clip's own peak, measured around its resting level
    (so a DC offset does not make everything look loud, and a soft "s" in a quiet clip is not cut). An
    explicit absolute `floor` still overrides the relative one.
    """
    if len(x) == 0:
        return x
    a = np.abs(x - _quiet_level(x))
    loud = np.flatnonzero(a > _loud_floor(a, floor))
    if loud.size == 0:
        return x
    if end:
        return x[: min(len(x), int(loud[-1]) + 1 + keep)]
    return x[max(0, int(loud[0]) - keep):]


def _fade_edges(x: np.ndarray, dc: float, n: int, start: bool, end: bool) -> np.ndarray:
    """Linear fade of `n` samples at the chosen edges, towards the resting level `dc` (no step, no click)."""
    n = min(int(n), len(x) // 2)
    if n <= 0 or not (start or end):
        return x
    y = x.astype(np.float32, copy=True)
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    if start:
        y[:n] = dc + (y[:n] - dc) * ramp
    if end:
        y[len(y) - n:] = dc + (y[len(y) - n:] - dc) * ramp[::-1]
    return y


def trim_clip_edges(clip: AudioClip, keep_ms: int = 40, floor: float | None = None,
                    fade_ms: float = TRIM_FADE_MS) -> AudioClip:
    """`clip` without the quiet at both ends, keeping `keep_ms` of it (row 2384, hardened row 2395).

    Kokoro and the other engines pad every sentence with 300-500 ms of near-silence on each
    side; played back to back that is a dead pause between sentences. Never adds audio; a clip
    that is silent all the way through is returned as it is. A cut edge gets a short fade (`fade_ms`,
    7 ms) that lies inside the kept quiet, so the speech itself is never touched and the cut cannot click.
    """
    keep = max(0, int(clip.sample_rate * keep_ms / 1000))
    samples = clip.samples
    head = trim_silence(samples, keep, end=False, floor=floor)
    x = trim_silence(head, keep, end=True, floor=floor)
    if len(x) == len(samples):
        return clip
    cut_start = len(head) < len(samples)
    cut_end = len(x) < len(head)
    fade = min(int(clip.sample_rate * fade_ms / 1000), keep)  # never longer than the quiet that was kept
    x = _fade_edges(x, _quiet_level(samples), fade, cut_start, cut_end)
    return AudioClip(samples=x, sample_rate=clip.sample_rate, source=clip.source)


class KokoroTts:
    name = "kokoro"

    def __init__(self, cfg: dict):
        self.model_repo = str(cfg.get("model_repo") or "")
        if not self.model_repo:
            raise TtsError("tts.kokoro.model_repo is required (config, not code)")
        self.voice = str(cfg.get("voice") or "").strip()
        if not self.voice:
            raise TtsError("tts.kokoro.voice is required (config, not code)")
        # Kokoro voices encode their language family in the prefix (af_heart is
        # American English, hm_saara is Hindi). KPipeline needs a lang_code that
        # matches the voice; a mismatch silently produces the wrong language.
        expected_lang = kokoro_lang_for_voice(self.voice)
        if expected_lang is None:
            raise TtsError(
                f"tts.kokoro.voice {self.voice!r} is not a Kokoro voice id "
                "(expected <lang>_<name> with a known language prefix, "
                "e.g. af_heart or hm_saara)"
            )
        # The voice name itself is validated by the model loader (custom repos
        # may ship different voices); the language prefix and lang_code are
        # checked here because a mismatch would silently change the language.
        self.lang_code = str(cfg.get("lang_code") or "").strip()
        if self.lang_code and self.lang_code != expected_lang:
            raise TtsError(
                f"tts.kokoro.lang_code {self.lang_code!r} does not match voice "
                f"{self.voice!r} (that voice needs lang_code {expected_lang!r}); "
                "fix one of them"
            )
        if not self.lang_code:
            self.lang_code = expected_lang
        try:
            self.speed = float(cfg.get("speed", 1.0))
        except (TypeError, ValueError) as exc:
            raise TtsError("tts.kokoro.speed must be a number") from exc
        if not np.isfinite(self.speed) or self.speed <= 0:
            raise TtsError("tts.kokoro.speed must be > 0")
        # Kokoro-82M always emits 24 kHz mono; a different configured rate would
        # mislabel the AudioClip (downstream stages assume 24 kHz).
        self.sample_rate = int(cfg.get("sample_rate") or DEFAULT_SAMPLE_RATE)
        if self.sample_rate != DEFAULT_SAMPLE_RATE:
            raise TtsError(
                f"Kokoro-82M emits 24 kHz mono, got sample_rate={self.sample_rate}"
            )
        self.routing: RouteConfig | None = None
        self.gap_ms = 100
        self.crossfade_ms = 30
        self.join_silence_ms = 80
        self._routing_cfg = self._parse_routing(cfg.get("routing"))
        self._extra_pipelines: dict = {}
        self._warned_hindi_fallback = False
        self._pipeline = None
        # Lazy model init is guarded so a startup warmup thread and the
        # first real synthesize() can race without loading twice.
        self._load_lock = threading.Lock()

    def _parse_routing(self, section) -> dict | None:
        """Lane V: `tts.kokoro.routing` (flag-gated). None = off (the old behaviour).

        On: each sentence goes to the English voice (the configured `voice`) or the
        Hindi voice (`routing.hindi_voice`), by script / romanized-Hindi detection.
        Needs an English primary voice; with a Hindi primary voice routing is moot
        and stays off.
        """
        if not isinstance(section, dict) or not section.get("enabled", False):
            return None
        hindi_voice = str(section.get("hindi_voice") or "hf_alpha").strip()
        if kokoro_lang_for_voice(hindi_voice) != "h":
            raise TtsError(
                f"tts.kokoro.routing.hindi_voice {hindi_voice!r} is not a Hindi Kokoro "
                "voice (expected hf_* or hm_*, e.g. hf_alpha)"
            )
        if kokoro_lang_for_voice(self.voice) not in ("a", "b"):
            return None
        try:
            self.gap_ms = max(0, int(section.get("gap_ms", 100)))
        except (TypeError, ValueError) as exc:
            raise TtsError("tts.kokoro.routing.gap_ms must be a whole number") from exc
        try:
            self.crossfade_ms = max(0, int(section.get("crossfade_ms", 30)))
            self.join_silence_ms = max(0, int(section.get("join_silence_ms", 80)))
        except (TypeError, ValueError) as exc:
            raise TtsError("tts.kokoro.routing.crossfade_ms must be a whole number") from exc
        overrides = section.get("hindi_overrides")
        self.routing = RouteConfig(
            english_voice=self.voice,
            hindi_voice=hindi_voice,
            romanized=bool(section.get("romanized", True)),
            normalize=bool(section.get("normalize", True)),
            run_level=bool(section.get("run_level", False)),
            date_order=str(section.get("date_order") or "auto").lower(),
            hindi_overrides=_hindi_override_map(overrides),
        )
        return dict(section)

    def _make_pipeline(self, lang_code: str):
        """A KPipeline for another language sharing the loaded KModel (no second model)."""
        from kokoro import KPipeline

        return KPipeline(
            lang_code=lang_code, repo_id=self.model_repo, model=self._pipeline.model
        )

    def _pipeline_for(self, lang_code: str):
        if lang_code == self.lang_code:
            return self._pipeline
        with self._load_lock:
            pipe = self._extra_pipelines.get(lang_code)
            if pipe is None:
                pipe = self._make_pipeline(lang_code)
                self._extra_pipelines[lang_code] = pipe
            return pipe

    def _load(self):
        with self._load_lock:
            if self._pipeline is not None:
                return
            try:
                import spacy
            except ImportError:
                spacy = None
            if spacy is not None and not spacy.util.is_package("en_core_web_sm"):
                # misaki would call spacy.cli.download() here and die with
                # SystemExit: 1; fail cleanly instead.
                raise TtsError(
                    "English TTS needs the spaCy model en_core_web_sm, which is not "
                    "installed. Run 'Install AI-OS.command' (it installs it) or check "
                    "INSTALL.md."
                )
            try:
                from kokoro import KPipeline
            except ImportError as e:
                raise TtsError("kokoro is not installed") from e
            self._pipeline = KPipeline(lang_code=self.lang_code, repo_id=self.model_repo)

    def _run(self, pipe, text: str, voice: str) -> list:
        chunks = []
        for _graphemes, _phonemes, audio in pipe(text, voice=voice, speed=self.speed):
            chunks.append(np.asarray(audio, dtype=np.float32).reshape(-1))
        return chunks

    def _run_route(self, route) -> tuple[list, str]:
        """Chunks and the voice that actually spoke (Hindi voice failure falls back to English)."""
        try:
            return self._run(self._pipeline_for(route.lang_code), route.text, route.voice), route.voice
        except Exception as exc:  # noqa: BLE001 - a missing Hindi voice must not kill the turn
            if route.lang_code == self.lang_code:
                raise
            if not self._warned_hindi_fallback:
                self._warned_hindi_fallback = True
                warnings.warn(
                    f"Hindi voice {route.voice!r} failed ({type(exc).__name__}: {exc}); "
                    "speaking this text with the English voice",
                    RuntimeWarning,
                    stacklevel=3,
                )
            return self._run(self._pipeline, route.text, self.voice), self.voice

    def _synthesize_routed(self, text: str) -> list:
        plan = plan_utterance(text, self.routing)
        if not plan:
            raise TtsError("nothing to synthesize (no speakable text)")
        rate = self.sample_rate
        gap = np.zeros(int(rate * self.gap_ms / 1000), dtype=np.float32)
        xf = int(rate * self.crossfade_ms / 1000)
        keep = int(rate * self.join_silence_ms / 1000)
        pieces: list = []
        prev_voice, prev_multi = None, False
        for route in plan:
            chunks, route_voice = self._run_route(route)
            audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
            if route.joined and pieces:
                pieces[-1] = crossfade(
                    trim_silence(pieces[-1], keep, end=True), trim_silence(audio, keep, end=False), xf)
            else:
                if prev_voice is not None and len(gap) and (
                        route_voice != prev_voice or route.multi or prev_multi):
                    pieces.append(gap)
                pieces.append(audio)
            prev_voice, prev_multi = route_voice, route.multi
        return pieces

    def spoken_text(self, text: str) -> str:
        """The text the voices will read (numbers, dates, transliteration applied)."""
        if self.routing is None or not (text or "").strip():
            return text
        return " ".join(r.text for r in plan_utterance(text, self.routing))

    @property
    def is_loaded(self) -> bool:
        return self._pipeline is not None

    def warmup(self) -> None:
        """Load the model off the critical path (idempotent).

        The pipeline calls this from a daemon thread before the LLM stage so
        the one-time Kokoro load overlaps with inference instead of adding to
        the first TTS stage. Safe to call concurrently with synthesize().
        """
        self._load()

    def synthesize(self, text: str) -> AudioClip:
        text = (text or "").strip()
        if not text:
            raise TtsError("nothing to synthesize (empty text)")
        self._load()
        if self.routing is not None:
            chunks = self._synthesize_routed(text)
        else:
            chunks = self._run(self._pipeline, text, self.voice)
        if not chunks:
            raise TtsError("TTS produced no audio")
        return AudioClip(
            samples=np.concatenate(chunks),
            sample_rate=self.sample_rate,
            source="kokoro",
        )