"""Voice-loop policy: quiet silence, hands-free backoff and mic recovery (row 2598).

Evidence from the installed app (Dec 19-22): the hands-free re-arm listened to
a quiet room ~17,700 times and logged every empty capture as an error plus a
traceback, and a stalled or missing input device either looped once a second
or switched barge-in off for good. These objects hold the policy so the window
only owns its timers and streams:

* ``SilenceGovernor`` - silence is not an error. It counts empty captures and
  false wakes, keeps the log to a first debug line, one mode change and a
  summary at most once a minute, and decides what hands-free does after
  ``streak_limit`` empty captures in a row: drop back to the wake word (when
  the wake loop can listen) or pause with exponential backoff, 1 s to 30 s.
  The next real utterance resets it.
* ``MicRecovery`` - a mic that failed to open or stalled is retried after
  1, 2, 5 then every 30 s; the device walk is the configured input, each
  ``device_fallback`` entry, then the system default; the device in use is
  logged once (again only when it changes), and a recovery is reported once so
  the caller can clear the notice and re-attach barge-in.
* ``Backoff`` - the delay schedule both use (the last entry repeats).

Pure Python: no Qt, no audio, injectable clock and logger, so every rule is a
plain unit test.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence

__all__ = [
    "Backoff",
    "HANDS_FREE_BACKOFF_CAP_S",
    "HANDS_FREE_BACKOFF_START_S",
    "MIC_RETRY_SCHEDULE_S",
    "MicRecovery",
    "QUIET_REASONS",
    "SUMMARY_INTERVAL_S",
    "SilenceGovernor",
    "is_mic_failure",
]

#: Mic reopen delays: 1 s, 2 s, 5 s, then every 30 s while the device is gone.
MIC_RETRY_SCHEDULE_S: tuple[float, ...] = (1.0, 2.0, 5.0, 30.0)
#: Hands-free pause after repeated silence when no wake loop can take over.
HANDS_FREE_BACKOFF_START_S = 1.0
HANDS_FREE_BACKOFF_CAP_S = 30.0
#: Empty captures in a row before hands-free stops re-arming at once.
EMPTY_STREAK_LIMIT = 2
#: The quiet summary line is written at most this often.
SUMMARY_INTERVAL_S = 60.0

#: Why a capture had nothing usable (all three are silence, never an error).
QUIET_REASONS: tuple[str, ...] = ("no_speech", "empty_transcript", "too_short")

Logger = Callable[[str], None]


def _noop(_message: str) -> None:
    return None


class Backoff:
    """Delays from a fixed schedule; the last entry repeats (it is the cap)."""

    def __init__(self, schedule: Sequence[float]):
        values = [max(0.0, float(item)) for item in schedule]
        if not values:
            raise ValueError("a backoff schedule needs at least one delay")
        self.schedule: tuple[float, ...] = tuple(values)
        self.attempts = 0

    @classmethod
    def exponential(cls, start: float = HANDS_FREE_BACKOFF_START_S,
                    cap: float = HANDS_FREE_BACKOFF_CAP_S, factor: float = 2.0) -> "Backoff":
        """start, start*factor, ... up to ``cap`` (1, 2, 4, 8, 16, 30 by default)."""
        start = max(0.001, float(start))
        cap = max(start, float(cap))
        factor = max(1.01, float(factor))
        delays: list[float] = []
        delay = start
        while delay < cap:
            delays.append(delay)
            delay *= factor
        delays.append(cap)
        return cls(delays)

    def peek(self) -> float:
        """The delay the next ``next()`` returns, without consuming it."""
        return self.schedule[min(self.attempts, len(self.schedule) - 1)]

    def next(self) -> float:
        delay = self.peek()
        self.attempts += 1
        return delay

    def reset(self) -> None:
        self.attempts = 0


def _seconds(value: float) -> str:
    return f"{value:.0f}s" if float(value) >= 1 else f"{value:.1f}s"


class SilenceGovernor:
    """Silence is not an error: count it, stay quiet, and stop the empty re-arm loop.

    ``note_empty`` is called once per capture that had nothing usable (VAD found
    no speech, an empty or too-short transcript). It returns what hands-free
    should do next: ``("rearm", 0.0)`` keep the normal loop, ``("wake", 0.0)``
    stop re-arming and leave listening to the wake word, or ``("backoff", s)``
    wait ``s`` seconds before the next automatic capture. ``note_utterance``
    (a real transcript arrived) puts the loop back to normal.

    Log budget, whatever the number of empty captures: one debug line for the
    first one, one line when the mode changes, and a summary at most once per
    ``summary_interval_s`` - so a quiet room can never flood the log again.
    """

    def __init__(
        self,
        logger: Logger | None = None,
        clock: Callable[[], float] = time.monotonic,
        streak_limit: int = EMPTY_STREAK_LIMIT,
        summary_interval_s: float = SUMMARY_INTERVAL_S,
        backoff: Backoff | None = None,
        wake_available: Callable[[], bool] | None = None,
    ):
        self._log = logger or _noop
        self._clock = clock
        self.streak_limit = max(1, int(streak_limit))
        self.summary_interval_s = max(0.0, float(summary_interval_s))
        self.backoff = backoff or Backoff.exponential()
        self._wake_available = wake_available
        self.empty_captures = 0
        self.false_wakes = 0
        self.consecutive_empty = 0
        self.mode = "active"  # active | wake | backoff
        self.next_delay_s = 0.0
        self.last_reason = ""
        self.log_lines = 0
        self._quiet_logged = False
        self._last_summary_at: float | None = None
        self._summary_counts = (0, 0)

    # -- events -----------------------------------------------------------

    def note_empty(self, reason: str = "no_speech", *, after_wake: bool = False) -> tuple[str, float]:
        """One capture had nothing usable. Returns (action, delay_s) for hands-free."""
        reason = reason if reason in QUIET_REASONS else "no_speech"
        self.empty_captures += 1
        self.consecutive_empty += 1
        self.last_reason = reason
        if after_wake:
            self.false_wakes += 1
        now = self._clock()
        if not self._quiet_logged:
            self._quiet_logged = True
            self._last_summary_at = now
            self._summary_counts = (self.empty_captures, self.false_wakes)
            what = "a wake with no speech after it" if after_wake else "nothing heard"
            self._write(f"voice: {what} ({reason.replace('_', ' ')}); quiet, no bubble")
        action, delay = "rearm", 0.0
        if self.consecutive_empty >= self.streak_limit:
            if self._wake_ok():
                action = "wake"
            else:
                action, delay = "backoff", self.backoff.next()
            if action != self.mode:
                self._write(self._mode_line(action, delay))
            self.mode = action
        self.next_delay_s = delay
        self.maybe_summary(now)
        return action, delay

    def note_utterance(self) -> bool:
        """A real utterance arrived: hands-free is normal again. True when it was paused."""
        paused = self.mode != "active"
        self.consecutive_empty = 0
        self.backoff.reset()
        self.next_delay_s = 0.0
        self._quiet_logged = False
        if paused:
            self.mode = "active"
            self._write("voice: speech heard again; hands-free re-arms normally")
        return paused

    def maybe_summary(self, now: float | None = None) -> str | None:
        """Write the quiet summary when a minute passed and something changed."""
        now = self._clock() if now is None else float(now)
        counts = (self.empty_captures, self.false_wakes)
        if self._last_summary_at is None or counts == self._summary_counts:
            return None
        if now - self._last_summary_at < self.summary_interval_s:
            return None
        new_empty = counts[0] - self._summary_counts[0]
        new_false = counts[1] - self._summary_counts[1]
        self._last_summary_at = now
        self._summary_counts = counts
        line = (
            f"voice: quiet summary - {new_empty} empty capture(s), {new_false} false wake(s) "
            f"in the last {_seconds(self.summary_interval_s)} "
            f"({self.empty_captures} / {self.false_wakes} since start); hands-free {self._mode_text()}"
        )
        self._write(line)
        return line

    # -- diagnostics ------------------------------------------------------

    def snapshot(self) -> dict:
        return {
            "empty_captures": self.empty_captures,
            "false_wakes": self.false_wakes,
            "consecutive_empty": self.consecutive_empty,
            "hands_free_mode": self.mode,
            "next_delay_s": self.next_delay_s,
            "last_reason": self.last_reason,
        }

    # -- helpers ----------------------------------------------------------

    def _wake_ok(self) -> bool:
        probe = self._wake_available
        if probe is None:
            return False
        try:
            return bool(probe())
        except Exception:  # noqa: BLE001 - an unreadable probe means "no wake loop"
            return False

    def _mode_text(self) -> str:
        if self.mode == "wake":
            return "paused (listening for the wake word)"
        if self.mode == "backoff":
            return f"backing off ({_seconds(self.next_delay_s)})"
        return "active"

    def _mode_line(self, action: str, delay: float) -> str:
        count = self.consecutive_empty
        if action == "wake":
            return (
                f"voice: {count} empty captures in a row; hands-free pauses and the wake word "
                "listens until you speak again"
            )
        return (
            f"voice: {count} empty captures in a row; hands-free backs off "
            f"({_seconds(delay)}, doubling to {_seconds(self.backoff.schedule[-1])})"
        )

    def _write(self, line: str) -> None:
        self.log_lines += 1
        try:
            self._log(line)
        except Exception:  # noqa: BLE001 - logging never breaks the voice loop
            pass


_MIC_FAILURE_MARKERS = (
    "no microphone could be opened",
    "device stalled",
    "mic read timed out",
    "no input device matching",
    "invalid device",
    "portaudio",
    "error opening inputstream",
    "error querying device",
    "device unavailable",
    "internal portaudio error",
    "mic stream was closed",
    "sounddevice",
)


def is_mic_failure(exc: BaseException | str) -> bool:
    """True when an error means "the input device is gone or stalled" (not "no wake word")."""
    text = str(exc) if isinstance(exc, str) else f"{type(exc).__name__}: {exc}"
    low = text.lower()
    return any(marker in low for marker in _MIC_FAILURE_MARKERS)


def _device_key(device) -> str:
    if device is None:
        return "<default>"
    return str(device).strip().lower()


class MicRecovery:
    """Reopen a failed microphone with backoff, walking the device chain.

    ``candidates(primary, fallbacks)`` is the order to try: the configured
    input, each ``device_fallback`` entry, then the system default (None).
    ``failed(reason)`` records one failed attempt and returns the delay before
    the next one (1, 2, 5, then 30 s); the outage is logged once, not per try.
    ``opened(device, label)`` records a working device: the device in use is
    logged once (and again only when it changes), and it returns True when this
    ends an outage so the caller can clear its notice and re-attach barge-in.
    """

    def __init__(
        self,
        logger: Logger | None = None,
        clock: Callable[[], float] = time.monotonic,
        schedule: Sequence[float] = MIC_RETRY_SCHEDULE_S,
    ):
        self._log = logger or _noop
        self._clock = clock
        self.backoff = Backoff(schedule)
        self.unavailable = False
        self.reason = ""
        self.failures = 0
        self.outages = 0
        self.recoveries = 0
        self.next_retry_s = 0.0
        self.since: float | None = None
        self._device_logged = False
        self._device_key: str | None = None

    @staticmethod
    def candidates(primary=None, fallbacks: Sequence | str | None = None,
                   include_default: bool = True) -> list:
        """Configured input, then each fallback, then the system default; no repeats."""
        from . import mic

        order: list = []
        seen: set[str] = set()

        def add(value) -> None:
            value = mic.normalize_device(value)
            key = _device_key(value)
            if key in seen:
                return
            seen.add(key)
            order.append(value)

        add(primary)
        for item in mic.fallback_list(fallbacks):
            add(item)
        if include_default:
            add(None)
        return order

    def failed(self, reason: str) -> float:
        """One failed open/read. Returns the delay before the next attempt."""
        reason = " ".join(str(reason or "unknown error").split())[:200]
        self.failures += 1
        first = not self.unavailable
        self.unavailable = True
        self.reason = reason
        delay = self.backoff.next()
        self.next_retry_s = delay
        if first:
            self.outages += 1
            self.since = self._clock()
            self._write(
                f"mic: unavailable ({reason}); retrying in {_seconds(delay)}, then "
                + ", ".join(_seconds(d) for d in self.backoff.schedule[1:])
                + " (repeats)"
            )
        return delay

    def opened(self, device=None, label: str | None = None) -> bool:
        """A capture opened (or read) on ``device``. True when this ends an outage."""
        from . import mic

        key = _device_key(mic.normalize_device(device))
        shown = label or mic.describe_device(device)
        recovered = self.unavailable
        if recovered:
            self.recoveries += 1
            self._write(
                f"mic: recovered on '{shown}' after {self.failures} failed attempt(s)"
            )
        elif not self._device_logged or key != self._device_key:
            self._write(f"mic: using '{shown}'")
        self._device_logged = True
        self._device_key = key
        self.unavailable = False
        self.reason = ""
        self.failures = 0
        self.next_retry_s = 0.0
        self.since = None
        self.backoff.reset()
        return recovered

    def notice(self) -> str:
        """One plain line for the dock: what happened and when the next try is."""
        reason = self.reason or "the microphone did not open"
        return (
            f"Microphone unavailable ({reason}). Retrying in {_seconds(self.next_retry_s)}; "
            "check the input device or tap the mic to try now."
        )

    def snapshot(self) -> dict:
        return {
            "mic_unavailable": self.unavailable,
            "mic_reason": self.reason,
            "mic_failures": self.failures,
            "mic_outages": self.outages,
            "mic_recoveries": self.recoveries,
            "mic_next_retry_s": self.next_retry_s,
        }

    def _write(self, line: str) -> None:
        try:
            self._log(line)
        except Exception:  # noqa: BLE001 - logging never breaks capture
            pass
