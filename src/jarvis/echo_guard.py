"""Echo guard: hands-free must never transcribe Jarvis's own reply.

Two layers, both flag-controlled (``voice.echo_guard``):

1. Time gate. The player calls ``begin_speaking()`` / ``end_speaking()``.
   While speaking and for ``tail_s`` after, the mic is ignored:
   ``accept_frame(peak)`` returns "ignore", ``overlaps_speech(t0, t1)`` says
   whether a finished capture heard our own voice. The hands-free re-arm
   should wait for ``active`` to be False.
2. Text check. ``note_reply(text)`` remembers what was spoken;
   ``is_echo_text(transcript)`` is True when the transcript is (mostly) that
   reply. The pipeline refuses such a turn.

Voice barge-in (talk over Jarvis) is OFF by default: laptop speakers feed the
mic, so a loud-enough, sustained peak is needed (``barge_in_peak`` for
``barge_in_frames`` frames in a row) and ``accept_frame`` then returns
"barge_in". Only the tail is never a barge-in.

    voice:
      echo_guard: {enabled: true, tail_s: 0.8, barge_in: false,
                   barge_in_peak: 0.3, barge_in_frames: 4, text_match: 0.8}

Row 2510 adds ``BargeInMonitor``: a turn-level state machine that runs on
VAD-only frames while the player speaks. The first ``arm_after_s`` (150 ms)
of every reply measures what our own playback looks like at the mic (the
echo reference), and a later frame must be clearly louder than that measured
echo for ``min_speech_s`` (200 ms) before it counts. That is what keeps our
own voice from being the trigger. A trigger fires at most once per turn,
never twice within ``debounce_s``, and the monitor then keeps capturing until
the user stops talking so the fresh utterance can open the next turn.
"""

from __future__ import annotations

import re
import threading
import time
from collections import deque
from difflib import SequenceMatcher

__all__ = ["EchoGuard", "BargeInMonitor"]

# Barge-in timings and thresholds (row 2510). Every value is a constructor
# argument on BargeInMonitor; these are only the defaults.
BARGE_MIN_SPEECH_S = 0.2       # sustained speech before an interrupt (< this is a blip)
BARGE_DEBOUNCE_S = 0.3         # two triggers closer than this are one event
BARGE_ARM_AFTER_S = 0.15       # never interrupt the first 150 ms of our own playback
BARGE_ECHO_RATIO = 1.8         # the user must be this much louder than the measured echo
BARGE_ECHO_FLOOR = 0.05        # ...and at least this much above it
BARGE_SILENCE_S = 0.6          # trailing silence that closes the captured utterance
BARGE_MAX_UTTERANCE_S = 15.0   # hard cap on the captured utterance
BARGE_TAIL_KEEP_S = 0.25       # quiet kept at the end of the captured utterance
BARGE_FRAME_SAMPLES = 512      # 32 ms at 16 kHz (Silero v5 frame)

_WORD = re.compile(r"[a-z0-9ऀ-ॿ']+")
_DANDA = re.compile("[।॥]")

# Devanagari -> a coarse Latin consonant skeleton (aspirates fold to the plain stop, vowels vanish).
_DEVA = {
    "क": "k", "ख": "k", "ग": "g", "घ": "g", "ङ": "n", "च": "c", "छ": "c", "ज": "j", "झ": "j", "ञ": "n",
    "ट": "t", "ठ": "t", "ड": "d", "ढ": "d", "ण": "n", "त": "t", "थ": "t", "द": "d", "ध": "d", "न": "n",
    "प": "p", "फ": "f", "ब": "b", "भ": "b", "म": "m", "य": "y", "र": "r", "ल": "l", "व": "v", "श": "s",
    "ष": "s", "स": "s", "ह": "h", "ं": "n", "ँ": "n", "ड़": "d", "ढ़": "d", "ळ": "l",
    "ज़": "j", "फ़": "f", "क़": "k", "ख़": "k", "ग़": "g",
}
_LATIN_DIGRAPHS = (("ph", "f"), ("kh", "k"), ("gh", "g"), ("th", "t"), ("dh", "d"), ("bh", "b"),
                   ("sh", "s"), ("ch", "c"))
_LATIN_SINGLE = str.maketrans({"q": "k", "w": "v", "z": "j", "x": "s", "c": "k"})


def _words(text: str) -> list[str]:
    return _WORD.findall(_DANDA.sub(" ", (text or "").lower()))


def _skeleton(word: str) -> str:
    if any("ऀ" <= ch <= "ॿ" for ch in word):
        out = [_DEVA.get(ch, "") for ch in word]
    else:
        w = word
        for src, dst in _LATIN_DIGRAPHS:
            w = w.replace(src, "\0" + dst)  # protect the folded letter from the c->k map
        out = []
        for i, ch in enumerate(w):
            if ch == "\0":
                continue
            folded = ch if (i and w[i - 1] == "\0") else ch.translate(_LATIN_SINGLE)
            out.append(folded if folded in "bcdfghjklmnpqrstvxyz" else "")
    key = "".join(out)
    return "".join(ch for i, ch in enumerate(key) if i == 0 or ch != key[i - 1])


def _key(word: str) -> str:
    """Script-folded comparison key: "password" and "पासवर्ड" are the same word to the echo guard.

    Short Latin words stay as written (so "as" and "is" do not collide); Hindi words in Roman
    letters are looked up first so "hai" meets "है".
    """
    if word.isascii():
        if len(word) <= 3 and word not in _roman_lexicon():
            return word
        deva = _roman_lexicon().get(word)
        if deva:
            word = deva
    return _skeleton(word) or word


def _roman_lexicon() -> dict:
    from .lang_route import _HINDI  # lazy: lang_route pulls the segmenter and text_norm

    return _HINDI


class EchoGuard:
    def __init__(self, enabled: bool = True, tail_s: float = 0.8, barge_in: bool = False,
                 barge_in_peak: float = 0.3, barge_in_frames: int = 4,
                 text_match: float = 0.8, min_echo_words: int = 3, echo_window_s: float = 10.0,
                 clock=time.monotonic):
        self.enabled = bool(enabled)
        self.tail_s = float(tail_s)
        self.barge_in = bool(barge_in)
        self.barge_in_peak = float(barge_in_peak)
        self.barge_in_frames = max(1, int(barge_in_frames))
        self.text_match = float(text_match)
        self.min_echo_words = int(min_echo_words)
        self.echo_window_s = float(echo_window_s)
        self._noted_at = 0.0
        self._clock = clock
        self._lock = threading.Lock()
        self._speaking_since: float | None = None
        self._quiet_at = 0.0  # end of the tail of the last speech
        self._intervals: deque[tuple[float, float]] = deque(maxlen=32)
        self._loud = 0
        self._last_reply: list[str] = []
        self._last_spoken: list[str] = []

    @classmethod
    def from_config(cls, raw: dict | None) -> "EchoGuard":
        section = ((raw or {}).get("voice") or {}).get("echo_guard") or {}
        if not isinstance(section, dict):
            section = {}
        keys = ("enabled", "tail_s", "barge_in", "barge_in_peak", "barge_in_frames", "text_match", "echo_window_s")
        return cls(**{k: section[k] for k in keys if k in section})

    # -- player hooks ----------------------------------------------------

    def begin_speaking(self) -> None:
        with self._lock:
            if self._speaking_since is None:
                self._speaking_since = self._clock()
            self._loud = 0

    def end_speaking(self) -> None:
        with self._lock:
            if self._speaking_since is None:
                return
            now = self._clock()
            self._intervals.append((self._speaking_since, now + self.tail_s))
            self._quiet_at = now + self.tail_s
            self._speaking_since = None
            self._loud = 0

    # -- queries ---------------------------------------------------------

    @property
    def speaking(self) -> bool:
        return self.enabled and self._speaking_since is not None

    @property
    def speaking_since(self) -> float | None:
        """Clock time this playback began, or None (used by the barge-in arm window)."""
        return self._speaking_since if self.enabled else None

    @property
    def active(self) -> bool:
        """True while speaking or inside the tail: do not listen."""
        if not self.enabled:
            return False
        return self._speaking_since is not None or self._clock() < self._quiet_at

    def remaining_tail_s(self) -> float:
        if not self.enabled or self._speaking_since is not None:
            return 0.0
        return max(0.0, self._quiet_at - self._clock())

    def overlaps_speech(self, start: float, end: float) -> bool:
        """Did a capture covering [start, end] (same clock) hear our own voice?"""
        if not self.enabled:
            return False
        with self._lock:
            spans = list(self._intervals)
            if self._speaking_since is not None:
                spans.append((self._speaking_since, float("inf")))
        return any(start < s_end and end > s_start for s_start, s_end in spans)

    def accept_frame(self, peak: float) -> str:
        """'pass' | 'ignore' | 'barge_in' for one mic frame level."""
        if not self.enabled:
            return "pass"
        with self._lock:
            speaking = self._speaking_since is not None
            if not speaking:
                self._loud = 0
                return "ignore" if self._clock() < self._quiet_at else "pass"
            if not self.barge_in:
                return "ignore"
            if float(peak) >= self.barge_in_peak:
                self._loud += 1
                if self._loud >= self.barge_in_frames:
                    self._loud = 0
                    return "barge_in"
            else:
                self._loud = 0
            return "ignore"

    # -- text layer ------------------------------------------------------

    def note_reply(self, text: str, spoken: str | None = None) -> None:
        """Remember the reply as written and, when known, as spoken (numbers, dates, acronyms
        and romanized Hindi turned into words), because the transcript follows what was said."""
        with self._lock:
            self._last_reply = _words(text)
            self._last_spoken = _words(spoken) if spoken and spoken != text else []
            self._noted_at = self._clock()

    def is_echo_text(self, transcript: str) -> bool:
        if not self.enabled:
            return False
        said = _words(transcript)
        with self._lock:
            refs = [r for r in (list(self._last_reply), list(self._last_spoken)) if r]
            # Only the reply end + tail + a short window can echo; a user may repeat it later.
            fresh_until = max(self._quiet_at, self._noted_at) + self.echo_window_s
            speaking = self._speaking_since is not None
            expired = not speaking and self._clock() > fresh_until
        if expired:
            return False
        if len(said) < self.min_echo_words or not refs:
            return False
        said_keys = [_key(w) for w in said]
        for reply in refs:
            matcher = SequenceMatcher(None, said_keys, [_key(w) for w in reply], autojunk=False)
            matched = sum(block.size for block in matcher.get_matching_blocks())
            if matched / len(said) >= self.text_match:
                return True
        return False


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[middle])
    return float((ordered[middle - 1] + ordered[middle]) / 2.0)


class BargeInMonitor:
    """Row 2510: decide when speech over our own playback is a barge-in.

    Feed it VAD frames (float samples) while the player speaks; it returns:

    * ``"ignore"`` — nothing to do (quiet, a blip, the arm window, or capped);
    * ``"trigger"`` — once: the user has spoken over us long enough. The caller
      stops playback now and lets the monitor keep capturing;
    * ``"utterance_ready"`` — the user stopped talking; ``take()`` returns the
      captured clip so a new turn can start from it.

    The echo gate is the arm window: the first ``arm_after_s`` of each reply
    measures the peak our own output reaches at the mic (median of those
    frames). After that, a frame must be ``echo_ratio`` times that reference
    plus ``echo_floor``, and at least ``threshold_floor`` (the guard's
    ``barge_in_peak``), before it can count as the user. ``prob_fn`` is the
    VAD (Silero in production, a fake in tests); when absent, the peak gate is
    the VAD. The clock is injected, so every timing is testable without sleeps.
    """

    def __init__(self, guard: EchoGuard | None = None, clock=None, sample_rate: int = 16000,
                 playing=None, min_speech_s: float = BARGE_MIN_SPEECH_S,
                 debounce_s: float = BARGE_DEBOUNCE_S, arm_after_s: float = BARGE_ARM_AFTER_S,
                 max_per_turn: int = 1, silence_s: float = BARGE_SILENCE_S,
                 max_utterance_s: float = BARGE_MAX_UTTERANCE_S,
                 echo_ratio: float = BARGE_ECHO_RATIO, echo_floor: float = BARGE_ECHO_FLOOR,
                 min_prob: float = 0.5, threshold_floor: float | None = None,
                 tail_keep_s: float = BARGE_TAIL_KEEP_S,
                 frame_samples: int = BARGE_FRAME_SAMPLES, prob_fn=None):
        self.guard = guard
        self.sample_rate = int(sample_rate)
        self.frame_samples = max(1, int(frame_samples))
        self.frame_s = self.frame_samples / float(self.sample_rate)
        self.min_speech_s = max(0.0, float(min_speech_s))
        self.debounce_s = max(0.0, float(debounce_s))
        self.arm_after_s = max(0.0, float(arm_after_s))
        self.max_per_turn = max(1, int(max_per_turn))
        self.silence_s = max(0.0, float(silence_s))
        self.max_utterance_s = max(self.frame_s, float(max_utterance_s))
        self.echo_ratio = float(echo_ratio)
        self.echo_floor = float(echo_floor)
        self.min_prob = float(min_prob)
        self.tail_keep_s = max(0.0, float(tail_keep_s))
        self.threshold_floor = float(
            threshold_floor if threshold_floor is not None
            else getattr(guard, "barge_in_peak", 0.3)
        )
        self._clock = clock or getattr(guard, "_clock", time.monotonic)
        self._playing = playing  # () -> bool; None = the echo guard's `speaking`
        self._prob_fn = prob_fn
        self._prob_broken = False
        self._carry = None
        self._lock = threading.Lock()
        self.reset()

    # -- state -----------------------------------------------------------

    def reset(self) -> None:
        """Forget everything, including the debounce reference (new session)."""
        with self._lock:
            self.triggers = 0
            self._last_trigger = None
            self._play_since = None
            self._arm_peaks: list[float] = []
            self._echo_ref = 0.0
            self._run_frames: list = []
            self._run_s = 0.0
            self._capture = None
            self._capture_s = 0.0
            self._silence_s = 0.0
            self._pending = None
            self._carry = None

    def begin_turn(self) -> None:
        """A new reply started: one interrupt allowed again. The debounce spans turns."""
        with self._lock:
            self.triggers = 0
            self._play_since = None
            self._arm_peaks = []
            self._echo_ref = 0.0
            self._run_frames = []
            self._run_s = 0.0
            self._capture = None
            self._capture_s = 0.0
            self._silence_s = 0.0
            self._pending = None
            self._carry = None

    def set_prob_fn(self, fn) -> None:
        with self._lock:
            self._prob_fn = fn
            self._prob_broken = False

    @property
    def capturing(self) -> bool:
        return self._capture is not None

    @property
    def echo_ref(self) -> float:
        return self._echo_ref

    @property
    def threshold(self) -> float:
        """Current peak gate: our measured echo, raised by the absolute floor."""
        return max(self.threshold_floor, self._echo_ref * self.echo_ratio + self.echo_floor)

    def take(self):
        """The captured utterance (AudioClip) once ``utterance_ready`` fired, else None."""
        with self._lock:
            clip, self._pending = self._pending, None
        return clip

    # -- feeding ---------------------------------------------------------

    def feed(self, samples, now: float | None = None) -> str:
        """Feed one block of mic samples. Returns "ignore" | "trigger" | "utterance_ready"."""
        import numpy as np

        block = np.nan_to_num(np.asarray(samples, dtype=np.float32).reshape(-1),
                              nan=0.0, posinf=0.0, neginf=0.0)
        if block.size == 0:
            return "ignore"
        start = self._clock() if now is None else float(now)
        with self._lock:
            if self._carry is not None and self._carry.size:
                block = np.concatenate([self._carry, block])
            n = (block.size // self.frame_samples) * self.frame_samples
            self._carry = block[n:]
            for i in range(0, n, self.frame_samples):
                frame = block[i:i + self.frame_samples]
                event = self._frame(frame, start + (i // self.frame_samples) * self.frame_s)
                if event != "ignore":
                    return event
        return "ignore"

    def _frame(self, frame, now: float) -> str:
        import numpy as np

        peak = float(np.max(np.abs(frame))) if frame.size else 0.0
        prob = None
        if self._prob_fn is not None and not self._prob_broken:
            try:
                prob = float(self._prob_fn(frame))
            except Exception:  # noqa: BLE001 - a broken VAD must not stop the monitor
                self._prob_broken = True
                prob = None

        if self._capture is not None:
            return self._capture_frame(frame, peak, prob, now)

        if not self._is_playing():
            self._play_since = None
            self._run_frames = []
            self._run_s = 0.0
            return "ignore"

        if self._play_since is None:
            self._play_since = now
        elapsed = now - self._play_since
        if elapsed < self.arm_after_s:
            # Our own playback starts here; measure it, never interrupt it.
            self._arm_peaks.append(peak)
            self._echo_ref = _median(self._arm_peaks)
            return "ignore"

        if not self._is_speech(peak, prob):
            self._run_frames = []
            self._run_s = 0.0
            return "ignore"

        self._run_frames.append(frame)
        self._run_s += self.frame_s
        if self._run_s + 1e-9 < self.min_speech_s:
            return "ignore"
        if self.triggers >= self.max_per_turn:
            self._run_frames = []
            self._run_s = 0.0
            return "ignore"
        if self._last_trigger is not None and now - self._last_trigger < self.debounce_s:
            return "ignore"

        self.triggers += 1
        self._last_trigger = now
        self._capture = list(self._run_frames)
        self._capture_s = self._run_s
        self._silence_s = 0.0
        self._run_frames = []
        self._run_s = 0.0
        return "trigger"

    def _capture_frame(self, frame, peak: float, prob: float | None, now: float) -> str:
        capture = self._capture
        if capture is None:
            return "ignore"
        capture.append(frame)
        self._capture_s += self.frame_s
        if self._loud_enough(peak, prob):
            self._silence_s = 0.0
        else:
            self._silence_s += self.frame_s
        if self._silence_s >= self.silence_s or self._capture_s >= self.max_utterance_s:
            return self._finish_capture()
        return "ignore"

    def _finish_capture(self) -> str:
        import numpy as np

        from .stages.base import AudioClip

        frames = self._capture or []
        drop = int(round(max(0.0, self._silence_s - self.tail_keep_s) / self.frame_s))
        if drop:
            frames = frames[:max(1, len(frames) - drop)]
        samples = np.concatenate(frames) if frames else np.zeros(0, dtype=np.float32)
        self._pending = AudioClip(samples=samples, sample_rate=self.sample_rate, source="barge_in")
        self._capture = None
        self._capture_s = 0.0
        self._silence_s = 0.0
        self._play_since = None
        return "utterance_ready"

    # -- gates -----------------------------------------------------------

    def _is_playing(self) -> bool:
        if self._playing is not None:
            try:
                return bool(self._playing())
            except Exception:  # noqa: BLE001 - an unreadable probe means "not playing"
                return False
        return bool(self.guard is not None and self.guard.speaking)

    def _loud_enough(self, peak: float, prob: float | None) -> bool:
        if prob is not None and prob < self.min_prob:
            return False
        return peak + 1e-12 >= self.threshold

    def _is_speech(self, peak: float, prob: float | None) -> bool:
        if self.guard is not None and self.guard.enabled and not self.guard.speaking:
            return False  # playback ended between frames: no longer a barge-in
        return self._loud_enough(peak, prob)
