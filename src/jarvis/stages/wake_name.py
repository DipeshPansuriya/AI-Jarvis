"""Name-based wake: listen in short windows, transcribe, match the assistant name.

How it works (see docs/voice-selection.md for the measured trade-offs):

* The mic opens in short windows (``wake.name.window_s``). Each window is
  transcribed with the configured STT stage. If the transcript contains the
  assistant name (``app.name``, e.g. "Mira") - or the optional alternate
  phrase such as "hey jarvis" - the stage returns that window and the normal
  pipeline runs the turn.
* ``match_position: start`` requires the name to open the utterance (strict,
  few false accepts). ``any`` accepts a name said mid-sentence (more sensitive,
  more false accepts).
* ``sensitivity`` is the per-token fuzzy-match floor (0.2 loose .. 1.0 strict).
  It absorbs STT spelling/phonetic drift ("Mira"/"Myra") at the cost of
  unrelated similar words; 0.6 is the default.
* ``always_listen: true`` loops windows until a match or the budget
  (``max_windows`` windows) expires. ``false`` captures one window and
  requires the name at the start - the push-to-talk-gated mode where the mic
  is only open on demand.
* Latency: every window costs one extra STT pass before the pipeline's own
  STT pass runs on the returned window (the window is returned whole, so the
  wake phrase also reaches the LLM). With a small model this is roughly one
  extra Whisper pass per window; it is the price of text-level matching
  without an acoustic wake-word model.
* False accepts: "any" + low sensitivity + a short/common name (e.g. "Max")
  can wake on unrelated speech. Use "start" and >= 0.6 when that matters.
* The name is matched on tokens, so "Mira" does not fire inside "mirage".

Tests inject a fake capture and/or fake STT and never touch a mic or model.
"""

from __future__ import annotations

import difflib
import re
import unicodedata

from .base import AudioClip
from .wake import PushToTalkWake, WakeError

__all__ = ["NameWake", "WakeGateError"]


class WakeGateError(WakeError):
    """The captured audio did not contain the wake phrase (not an error in
    the sense of a crash: the caller should re-listen / ask for the name)."""


def _normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text or "")).lower()
    # Drop combining marks so accented transcripts compare like plain ASCII.
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _tokens(text: str) -> list[str]:
    return _normalize(text).split()


def _similarity(left: str, right: str) -> float:
    return difflib.SequenceMatcher(None, left, right).ratio()


def _token_matches(token: str, target: str, sensitivity: float) -> bool:
    if token == target:
        return True
    # "mirage" is not an STT variant of "Mira": a word that extends the name
    # by two or more letters is a different word, so refuse it instead of
    # fuzzy-matching the shared prefix. One-letter extensions ("mirah") are
    # treated as phonetic variants.
    if (
        len(token) > len(target)
        and token.startswith(target)
        and len(token) - len(target) >= 2
    ):
        return False
    # Short names need a near-exact token; a 3-letter name at 0.6 would match
    # too much ("max"/"mac"/"map").
    floor = max(sensitivity, 0.85) if len(target) <= 3 else sensitivity
    return _similarity(token, target) >= floor


def _phrase_matches(tokens: list[str], phrase: list[str], sensitivity: float) -> bool:
    """True if `phrase` appears as a token sequence (optionally fuzzy)."""
    if not phrase:
        return False
    length = len(phrase)
    if length > len(tokens):
        return False
    for start in range(0, len(tokens) - length + 1):
        window = tokens[start : start + length]
        if all(
            _token_matches(token, target, sensitivity)
            for token, target in zip(window, phrase)
        ):
            return True
    return False


class NameWake:
    """Wake stage that activates on the assistant name in a transcript."""

    name = "name"

    def __init__(
        self,
        cfg: dict,
        capture_fn=None,
        stt=None,
        stt_factory=None,
        sample_rate: int = 16000,
    ):
        self.window_s = float(cfg.get("window_s", 3.0))
        self.max_windows = int(cfg.get("max_windows", 20))
        self.always_listen = bool(cfg.get("always_listen", True))
        self.sensitivity = float(cfg.get("sensitivity", 0.6))
        self.match_position = str(cfg.get("match_position", "start"))
        self.alternate = str(cfg.get("alternate_wake_word") or "")
        self.name = str(cfg.get("name") or "Jarvis")
        self.capture_fn = capture_fn
        self.stt = stt
        self.stt_factory = stt_factory
        self.sample_rate = int(sample_rate)
        self.last_event: dict | None = None
        self.last_transcript = ""
        # Row 2598: the always-on loop's stop event and logger (see PushToTalkWake).
        self.stop_event = None
        self.log_fn = print

    # -- matching ---------------------------------------------------------

    def match(self, text: str) -> tuple[bool, str]:
        """Return (matched, human-readable reason) for a transcript."""
        tokens = _tokens(text)
        if not tokens:
            return False, "empty transcript"
        name_tokens = _tokens(self.name)
        alternate_tokens = _tokens(self.alternate)
        position = self.match_position if self.match_position in ("start", "any") else "start"

        def at_start(phrase: list[str]) -> bool:
            return len(tokens) >= len(phrase) and _phrase_matches(
                tokens[: len(phrase)], phrase, self.sensitivity
            )

        def anywhere(phrase: list[str]) -> bool:
            return _phrase_matches(tokens, phrase, self.sensitivity)

        for phrase, label in ((name_tokens, self.name), (alternate_tokens, self.alternate)):
            if not phrase:
                continue
            if position == "start":
                if at_start(phrase):
                    return True, f"{label!r} at the start"
            elif anywhere(phrase):
                return True, f"{label!r} in the transcript"
        return False, "no name/alternate phrase matched"

    def check_transcript(self, text: str) -> None:
        """Raise WakeGateError when `text` is not a wake utterance.

        Used by the push-to-talk-gated mode: the mic is open on demand, so the
        utterance must start with the name (or the alternate phrase).
        """
        ok, reason = self.match(text)
        if not ok:
            raise WakeGateError(
                f"name wake: {reason}. Say your name first, e.g. "
                f"\"{self.name}, ...\""
            )

    # -- capture -----------------------------------------------------------

    def _get_stt(self):
        if self.stt is not None:
            return self.stt
        if self.stt_factory is not None:
            self.stt = self.stt_factory()
            return self.stt
        raise WakeError(
            "name wake needs an STT stage (pipeline.stages.stt); none was supplied"
        )

    def _transcribe(self, clip: AudioClip) -> str:
        transcript = self._get_stt().transcribe(clip)
        self.last_transcript = transcript.text
        return transcript.text

    def _capture_window(self) -> AudioClip:
        from .base import CaptureAborted

        event = getattr(self, "stop_event", None)
        if event is not None and event.is_set():
            raise CaptureAborted("name wake capture stopped")
        if self.capture_fn is not None:
            clip = self.capture_fn(self.sample_rate, self.window_s)
            if not isinstance(clip, AudioClip):
                raise WakeError("capture_fn must return an AudioClip")
            return clip
        # Default live capture: same device fallback chain as push-to-talk.
        window = PushToTalkWake(
            {
                "capture": "mic",
                "sample_rate": self.sample_rate,
                "duration_s": self.window_s,
            }
        )
        window.stop_event = event
        window.log_fn = getattr(self, "log_fn", print)
        return window.capture_utterance(mode="mic")

    def _attempt(self) -> tuple[bool, str, AudioClip]:
        clip = self._capture_window()
        text = self._transcribe(clip)
        ok, reason = self.match(text)
        return ok, reason, clip

    def capture_utterance(self, source: str | None = None, mode: str | None = None) -> AudioClip:
        """Capture a wake utterance.

        file: transcribe the fixed wav and require a match (testable path).
        mic: one window when always_listen is false, otherwise up to
        max_windows windows until the name/alternate appears.
        """
        if self.stt is None and self.stt_factory is None:
            raise WakeError(
                "name wake needs an STT stage (pipeline.stages.stt); none was supplied"
            )
        if mode == "file" or (mode is None and source):
            from ..io import read_wav

            clip = read_wav(source, target_rate=self.sample_rate)
            text = self._transcribe(clip)
            ok, reason = self.match(text)
            if not ok:
                raise WakeGateError(
                    f"name wake: {reason} (transcript: {text!r}); "
                    f"say \"{self.name}\" first"
                )
            self.last_event = {
                "mode": "name",
                "matched": True,
                "reason": reason,
                "windows": 1,
                "transcript": text,
                "always_listen": self.always_listen,
            }
            return clip

        attempts = self.max_windows if self.always_listen else 1
        last_reason = "no attempt made"
        for index in range(attempts):
            ok, reason, _clip = self._attempt()
            if ok:
                self.last_event = {
                    "mode": "name",
                    "matched": True,
                    "reason": reason,
                    "windows": index + 1,
                    "transcript": self.last_transcript,
                    "always_listen": self.always_listen,
                }
                return _clip
            last_reason = reason
        raise WakeGateError(
            f"name wake: no match in {attempts} window(s) ({last_reason}); "
            f"say \"{self.name}\" first"
        )