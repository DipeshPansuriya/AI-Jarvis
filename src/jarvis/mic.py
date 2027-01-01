"""Microphone device selection with a real fallback chain.

Health rule (measured on Dipesh's Mac, 2026-12-15): the default input is the
machine's own mic ("Wireless Microphone"). A *dead* input is one that returns
exactly 0.0 on every sample (a disconnected receiver, a blocked stream). A
quiet room is not dead: the same mic reads peak 0.00087 with 10,643 of 16,000
nonzero samples, which an earlier 0.01 "loud enough" test wrongly called
"silent" - and asked for a fallback on every quiet moment.

So capture never trusts one device and never mis-reads a quiet room:

  * try the configured primary (``wake.push_to_talk.device`` - empty means the
    system default, i.e. the machine's own mic);
  * if opening the stream fails *or* the captured window is all zeros
    (peak <= DEAD_STREAM_EPS), try each ``device_fallback`` entry in order
    (none by default: only the system default input is used; name your own
    spare mic in the config if you want a net);
  * a single quiet window is never a verdict: probes aggregate the max of
    several windows, and a turn can ask for extra windows before falling back;
  * remember the device that produced signal for the rest of the session, so a
    dead primary costs one window, not one window per turn;
  * never raise for a missing device - a wrong name in the config must not
    crash the app.

Endpointing (Lane B, flag ``voice.endpointing``): ``Endpointer`` consumes mic
blocks, runs Silero VAD on 32 ms frames (energy gate with an adaptive noise
floor when Silero is missing) and ends the turn after ``silence_s`` (default
0.6 s) of silence, with hysteresis, a short pre-roll, a no-speech timeout and
a hard cap. ``capture_until_endpoint`` is the live capture built on it. The
UI feeds the same Endpointer from its own stream (``feed(block) -> done``).

``read_window`` is injectable (``read_fn``) so tests drive the whole chain
without PortAudio or a microphone.
"""

from __future__ import annotations

import math
import queue
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - annotation only
    from .stages.base import AudioClip

__all__ = [
    "Endpointer",
    "EnergyFrameVad",
    "PersistentInput",
    "SileroFrameVad",
    "capture_until_endpoint",
    "default_frame_vad",
    "enable_persistent_stream",
    "DEAD_STREAM_EPS",
    "DEFAULT_FALLBACK_DEVICES",
    "PROBE_RETRY_DELAY_S",
    "PROBE_SECONDS",
    "PROBE_WINDOWS",
    "QUIET_PEAK",
    "apply_gain",
    "autodetect_input",
    "capture_window",
    "capture_with_fallback",
    "choose_input",
    "default_input_name",
    "describe_device",
    "device_candidates",
    "device_label",
    "fallback_list",
    "level_label",
    "list_input_devices",
    "normalize_device",
    "peak_of",
    "preferred_device",
    "probe_device",
    "remember_device",
    "reset_session",
    "resolve_name",
    "resolved_label",
    "session_device",
    "stream_alive",
]

# Stream health. A *dead* stream is exactly zero on every sample - a
# disconnected USB receiver or a blocked input returns 0.0 for the whole
# window. A quiet room is NOT dead: measured on this Mac 2026-12-15, the default
# "Wireless Microphone" in a quiet room returns peak 0.00087 with 10,643 of
# 16,000 samples nonzero and 1,153 distinct values. The old SILENCE_PEAK = 0.01
# loudness test called that "silent" and switched devices on every quiet moment.
DEAD_STREAM_EPS = 1e-6

# Human label only ("quiet room" vs "ok"). Never used to pick a device.
QUIET_PEAK = 0.01

# One probe window. Measured on this Mac 2026-12-15: 2 s recordings of the
# default "Wireless Microphone" read 0.8090 / 0.6750 / 0.0014 / 0.0038 - the
# mic works and fluctuates, and one 0.4 s window (0.0008) wrongly condemned it.
# So the health probe takes the MAX of several 0.7 s windows, never one window.
PROBE_SECONDS = 0.7
PROBE_WINDOWS = 3

# A silent window is not a verdict: wait this long, then listen again.
PROBE_RETRY_DELAY_S = 0.3

# No built-in fallback device: a personal device name must never ship in code
# (row 2350). The system default input is used unless the config lists spares.
DEFAULT_FALLBACK_DEVICES: tuple[str, ...] = ()

# Extra seconds a blocking read may take beyond the audio it asks for.
READ_SLACK_S = 3.0

# How often a capture with a stop event looks at it (row 2598): a wake window
# ends within this long after the app asks it to, instead of finishing a 5 s
# read and outliving the window's 1 s shutdown join.
STOP_POLL_S = 0.05

DEFAULT_LABEL = "system default"

# The device that worked last, for the rest of this process. Guarded by a lock:
# the UI thread and capture workers both touch it (R32).
_SESSION_DEVICE: object | None = None
_SESSION_LOCK = threading.Lock()

ReadFn = Callable[[object, int, int], object]


# ---------------------------------------------------------------------------
# device helpers
# ---------------------------------------------------------------------------


def normalize_device(value):
    """None / "" / "default" all mean "let PortAudio pick"; keep index 0."""
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if text == "" or text.lower() == "default":
            return None
        if text.isdigit():
            return int(text)
        return text
    return value


def device_label(device) -> str:
    name = normalize_device(device)
    if name is None:
        return DEFAULT_LABEL
    if isinstance(name, int):
        resolved = resolve_name(name)
        return resolved or f"device #{name}"
    return str(name)


def resolve_name(device) -> str | None:
    """Best-effort human name for a device (index or name); never raises."""
    if device is None:
        return None
    if isinstance(device, str) and not device.isdigit():
        return device
    try:
        import sounddevice as sd

        info = sd.query_devices(int(device))
        name = str(info.get("name", "")).strip()
        return name or None
    except Exception:  # noqa: BLE001 - a name is cosmetic
        return None


def default_input_name() -> str | None:
    """The real name behind "system default" (e.g. "Wireless Microphone")."""
    try:
        import sounddevice as sd

        index = sd.default.device[0]
    except Exception:  # noqa: BLE001 - no extra / no device
        return None
    if index is None or int(index) < 0:
        return None
    return resolve_name(int(index))


def resolved_label(device) -> str:
    """What to show the user: the device's own name, never the placeholder."""
    if normalize_device(device) is None:
        return default_input_name() or DEFAULT_LABEL
    return device_label(device)


def describe_device(device, fallback: bool = False) -> str:
    """"Wireless Microphone (system default)" / "… (fallback)".

    The status chip and the app log both use this, so "system default" never
    appears as if it were a device name.
    """
    name = resolved_label(device)
    if fallback:
        return f"{name} (fallback)"
    if normalize_device(device) is None:
        return f"{name} (system default)"
    return name


def list_input_devices() -> list[dict]:
    """Every input-capable device as {index, name, channels, default_samplerate}."""
    try:
        import sounddevice as sd
    except Exception:  # noqa: BLE001 - no extra installed
        return []
    try:
        devices = sd.query_devices()
    except Exception:  # noqa: BLE001 - PortAudio unhappy; the UI just shows none
        return []
    try:
        default_in = sd.default.device[0]
    except Exception:  # noqa: BLE001
        default_in = None
    found: list[dict] = []
    for index, info in enumerate(devices):
        try:
            channels = int(info.get("max_input_channels") or 0)
        except Exception:  # noqa: BLE001
            channels = 0
        if channels < 1:
            continue
        found.append(
            {
                "index": index,
                "name": str(info.get("name", "")).strip() or f"device #{index}",
                "channels": channels,
                "default_samplerate": info.get("default_samplerate"),
                "is_default": index == default_in,
            }
        )
    return found


def device_candidates(primary=None, fallbacks: Sequence | str | None = None) -> list:
    """Ordered, de-duplicated devices to try: session winner, primary, fallbacks."""
    order: list = []
    seen: set[str] = set()

    def add(value) -> None:
        key = repr(normalize_device(value))
        if key in seen:
            return
        seen.add(key)
        order.append(normalize_device(value))

    winner = session_device()
    if winner is not None:
        add(winner)
    add(primary)
    for item in _as_list(fallbacks):
        add(item)
    return order


def fallback_list(fallbacks: Sequence | str | None) -> list:
    """Normalize `device_fallback` (list, or a comma-separated string) to a list."""
    if fallbacks is None:
        return []
    if isinstance(fallbacks, str):
        return [part.strip() for part in fallbacks.split(",") if part.strip()]
    return [item for item in fallbacks if item not in (None, "")]


def _as_list(fallbacks: Sequence | str | None) -> list:
    return fallback_list(fallbacks)


# ---------------------------------------------------------------------------
# session memory
# ---------------------------------------------------------------------------


def choose_input(configured, devices=None) -> tuple[object, str | None]:
    """The device to open for the configured name: ``(device, missing_name)`` (row 2426).

    A name (or old-style index) that no input has gives ``(None, name)``: use the
    system default and say so. An empty device list means "cannot tell".
    """
    wanted = normalize_device(configured)
    if wanted is None:
        return None, None
    devices = list_input_devices() if devices is None else devices
    if not devices:
        return wanted, None
    if isinstance(wanted, int):
        found = any(entry.get("index") == wanted for entry in devices)
    else:
        found = any(str(wanted).lower() in str(entry.get("name", "")).lower() for entry in devices)
    return (wanted, None) if found else (None, str(wanted))


# ---------------------------------------------------------------------------
# "the mic is silent" (row 2426)
# ---------------------------------------------------------------------------

# A dead stream this long is worth a warning. A quiet room is not dead (row 2598).
SILENT_WARN_S = 2.0
_SILENT_NAME: str | None = None
_SILENT_S = 0.0
_HEARD = 0  # captures that brought real sound; only ever grows
# A dead or blocked mic can also leak faint noise instead of zeros. The ceiling is about a tenth of
# the quiet-room peak measured above (0.00087), and it must last much longer than all zeros.
# UNPROVEN on real dead hardware: it only warns, it never switches device.
FAINT_PEAK = 1e-4
FAINT_WARN_S = 10.0
_FAINT_NAME: str | None = None
_FAINT_S = 0.0


def is_silent(peak, seconds: float) -> bool:
    return float(seconds) >= SILENT_WARN_S and not stream_alive(peak)


def is_faint(peak, seconds: float) -> bool:
    """A whole capture of at least SILENT_WARN_S that never rose above FAINT_PEAK."""
    return float(seconds) >= SILENT_WARN_S and peak is not None and float(peak) <= FAINT_PEAK


def note_signal(label: str, peak, seconds: float) -> None:
    """Add up how long `label` has been all zeros; any signal clears it."""
    global _SILENT_NAME, _SILENT_S, _FAINT_NAME, _FAINT_S, _HEARD
    with _SESSION_LOCK:
        if peak is not None and float(peak) > FAINT_PEAK:
            _HEARD += 1
            _FAINT_NAME, _FAINT_S = None, 0.0
        else:
            if label != _FAINT_NAME:
                _FAINT_NAME, _FAINT_S = label, 0.0
            _FAINT_S += max(0.0, float(seconds))
        if stream_alive(peak):
            _SILENT_NAME, _SILENT_S = None, 0.0
            return
        if label != _SILENT_NAME:
            _SILENT_NAME, _SILENT_S = label, 0.0
        _SILENT_S += max(0.0, float(seconds))


def heard_count() -> int:
    """Compare two readings to learn whether sound arrived in between."""
    return _HEARD


def silent_device() -> str | None:
    """The mic that has been silent for ``SILENT_WARN_S`` or more, else None."""
    with _SESSION_LOCK:
        if _SILENT_S >= SILENT_WARN_S:
            return _SILENT_NAME
        return _FAINT_NAME if _FAINT_S >= FAINT_WARN_S else None


# ---------------------------------------------------------------------------
# software input gain (row 2426)
# ---------------------------------------------------------------------------

_GAIN = 1.0


def set_gain(value) -> None:
    """`wake.push_to_talk.gain`; 1.0 (and anything unusable) means no change."""
    global _GAIN
    try:
        gain_value = float(value)
    except (TypeError, ValueError):
        gain_value = 1.0
    _GAIN = min(10.0, gain_value) if gain_value > 0 else 1.0


def gain() -> float:
    return _GAIN


def apply_gain(block):
    """A float block times the gain, clipped to the legal range."""
    if _GAIN == 1.0:
        return block
    import numpy as np

    return np.clip(block * _GAIN, -1.0, 1.0).astype(np.float32, copy=False)


def session_device():
    with _SESSION_LOCK:
        return _SESSION_DEVICE


def remember_device(device) -> None:
    global _SESSION_DEVICE
    with _SESSION_LOCK:
        _SESSION_DEVICE = normalize_device(device)


def reset_session() -> None:
    global _SESSION_DEVICE, _SILENT_NAME, _SILENT_S, _FAINT_NAME, _FAINT_S
    with _SESSION_LOCK:
        _SESSION_DEVICE = None
        _SILENT_NAME, _SILENT_S = None, 0.0
        _FAINT_NAME, _FAINT_S = None, 0.0


def preferred_device(primary=None):
    """Where a *streaming* consumer (level meter, push-to-talk recorder) should open.

    Continuous streams cannot silently re-try mid-recording, so they start on
    the device the chain already proved good, else on the configured primary.
    """
    winner = session_device()
    if winner is not None:
        return winner
    return normalize_device(primary)


# ---------------------------------------------------------------------------
# one window from one device
# ---------------------------------------------------------------------------


def peak_of(samples) -> float:
    """Largest absolute sample, NaN-safe, clamped to 0..1."""
    import numpy as np

    array = np.asarray(samples, dtype=np.float32)
    if array.size == 0:
        return 0.0
    array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
    return float(min(1.0, max(0.0, float(np.max(np.abs(array))))))


def stream_alive(peak) -> bool:
    """True when the input is returning real samples (not a dead zero stream).

    A quiet room is alive; only an all-zero window is dead.
    """
    if peak is None:
        return False
    try:
        return float(peak) > DEAD_STREAM_EPS
    except (TypeError, ValueError):
        return False


def level_label(peak) -> str:
    """'dead' / 'quiet' / 'ok' - for logs and chips, never for choosing a device."""
    if not stream_alive(peak):
        return "dead"
    return "quiet" if float(peak) < QUIET_PEAK else "ok"


def _stopped(stop_event) -> bool:
    try:
        return stop_event is not None and bool(stop_event.is_set())
    except Exception:  # noqa: BLE001 - an unreadable event means "keep going"
        return False


def _abort_stream(stream) -> None:
    """Abort a live input stream from its own capture thread (the `with` then closes it)."""
    abort = getattr(stream, "abort", None)
    if callable(abort):
        try:
            abort()
        except Exception:  # noqa: BLE001 - an already-dead stream is the goal
            pass


def _read_default(device, frames: int, sample_rate: int, stop_event=None):
    """Read `frames` samples; never blocks forever (R32).

    Uses a callback queue so a stalled device raises a timeout instead of
    hanging the capture thread. With ``enable_persistent_stream`` the read
    comes from one long-lived stream (no audio lost between windows).
    ``stop_event`` (row 2598): when it is set the stream is aborted and closed
    here, on the capture thread, and ``CaptureAborted`` is raised within
    ``STOP_POLL_S`` - the quit path never waits for the window to finish.
    """
    from .stages.base import CaptureAborted, StageError

    timeout = int(frames) / max(1, int(sample_rate)) + READ_SLACK_S
    if _stopped(stop_event):
        raise CaptureAborted("mic capture stopped before it started")
    if _PERSIST_KEEPALIVE_S is not None:
        hub = _hub_for(device, int(sample_rate))
        if stop_event is None:
            return hub.read(int(frames), timeout)
        return hub.read(int(frames), timeout, stop_event=stop_event)
    import numpy as np
    import sounddevice as sd

    blocks: queue.Queue = queue.Queue()

    def callback(indata, _frames, _time_info, _status) -> None:
        blocks.put(apply_gain(np.array(indata[:, 0], dtype=np.float32, copy=True)))

    parts: list = []
    total = 0
    deadline = time.monotonic() + timeout
    with sd.InputStream(samplerate=int(sample_rate), channels=1, dtype="float32",
                        device=device, callback=callback) as stream:
        while total < int(frames):
            if _stopped(stop_event):
                _abort_stream(stream)
                raise CaptureAborted("mic capture stopped (stream aborted and closed)")
            left = deadline - time.monotonic()
            wait = left if stop_event is None else min(left, STOP_POLL_S)
            try:
                block = blocks.get(timeout=max(0.01, wait))
            except queue.Empty:
                if stop_event is not None and time.monotonic() < deadline:
                    continue  # only a poll slice ran out: look at the stop event again
                raise StageError(
                    f"mic read timed out after {timeout:.1f}s (device stalled)"
                ) from None
            parts.append(block)
            total += block.size
    return np.concatenate(parts)[: int(frames)]


def capture_window(
    sample_rate: int,
    window_s: float,
    device=None,
    read_fn: ReadFn | None = None,
    stop_event=None,
):
    """Record exactly `window_s` seconds from `device` into an AudioClip.

    ``stop_event`` reaches the default reader only (an injected ``read_fn``
    keeps its three-argument shape).
    """
    from .stages.base import AudioClip

    frames = max(1, int(int(sample_rate) * float(window_s)))
    if read_fn is None and stop_event is not None:
        samples = _read_default(normalize_device(device), frames, int(sample_rate),
                                stop_event=stop_event)
    else:
        reader = read_fn or _read_default
        samples = reader(normalize_device(device), frames, int(sample_rate))
    return AudioClip(samples=samples, sample_rate=int(sample_rate), source="mic")


# ---------------------------------------------------------------------------
# the chain
# ---------------------------------------------------------------------------


def capture_with_fallback(
    sample_rate: int,
    window_s: float,
    primary=None,
    fallbacks: Sequence | str | None = None,
    read_fn: ReadFn | None = None,
    logger: Callable[[str], None] | None = None,
    probe_windows: int = 1,
    stop_event=None,
    include_default: bool = True,
) -> tuple["AudioClip", dict]:
    """Capture one window, walking the fallback chain until a device has signal.

    `probe_windows` > 1 makes a silent primary window a *question* rather than a
    verdict: it listens up to that many extra windows and only falls back when
    none of them hears anything. A real turn passes 3 (this mic reads 0.81 then
    0.001 back to back); the continuous wake loop keeps 1, where a silent window
    just means nobody spoke.

    Returns ``(clip, info)``. ``info`` carries the winning device, its peak, the
    devices tried and whether a fallback was used. When no device produces
    signal the loudest clip captured is returned (never None) and
    ``info["device"]`` is None, so callers can say "every input was silent"
    instead of guessing. Only when *no* device can even be opened does this
    raise (``WakeError``), which is the "no microphone at all" case.

    Row 2598: the chain ends with the system default (``include_default``) when
    a named primary and every fallback fail, and ``stop_event`` aborts the
    capture at once (``CaptureAborted`` is never treated as a dead device).
    """
    from .stages.base import CaptureAborted, StageError

    log = logger or (lambda _message: None)
    candidates = device_candidates(primary, fallbacks)
    if not candidates:
        candidates = [None]
    if include_default and None not in candidates:
        candidates.append(None)

    tried: list[str] = []
    errors: list[str] = []
    best_clip = None
    best_peak = -1.0
    best_device = None
    requested = device_label(primary)
    used_fallback = False

    for position, device in enumerate(candidates):
        label = device_label(device)
        try:
            clip = capture_window(sample_rate, window_s, device=device, read_fn=read_fn,
                                  stop_event=stop_event)
        except CaptureAborted:
            raise
        except Exception as exc:  # noqa: BLE001 - a missing device is data, not a crash
            errors.append(f"{label}: {type(exc).__name__}: {exc}")
            tried.append(label)
            if position == 0:
                log(f"mic: primary '{label}' could not be opened "
                    f"({type(exc).__name__}: {exc}); trying fallbacks")
            else:
                log(f"mic: fallback '{label}' could not be opened "
                    f"({type(exc).__name__}: {exc}); trying next")
            continue

        peak = peak_of(getattr(clip, "samples", []))
        tried.append(label)
        if peak > best_peak:
            best_peak, best_clip, best_device = peak, clip, device
        if position == 0 and not stream_alive(peak) and probe_windows > 1:
            # All-zero on the first window is a question, not a verdict: listen
            # up to `probe_windows` more times and keep the loudest capture.
            for _extra in range(int(probe_windows) - 1):
                if PROBE_RETRY_DELAY_S > 0:
                    time.sleep(PROBE_RETRY_DELAY_S)
                try:
                    retry = capture_window(sample_rate, window_s, device=device,
                                           read_fn=read_fn, stop_event=stop_event)
                except CaptureAborted:
                    raise
                except Exception:  # noqa: BLE001 - the first clip still stands
                    break
                retry_peak = peak_of(getattr(retry, "samples", []))
                if retry_peak > peak:
                    clip, peak = retry, retry_peak
                if stream_alive(peak):
                    break
        if position == 0:
            note_signal(resolved_label(device), peak, window_s)
        if stream_alive(peak):
            if position > 0:
                used_fallback = True
                log(f"mic: primary '{requested}' dead (all zeros), fell back to "
                    f"'{label}' (peak {peak:.2f})")
            remember_device(device)
            return clip, {
                "device": resolve_name(device) or (None if device is None else str(device)),
                "device_value": normalize_device(device),
                "label": label,
                "peak": peak,
                "fallback_used": used_fallback,
                "tried": tried,
                "errors": errors,
            }
        if position == 0:
            log(f"mic: primary '{label}' dead (all zeros, peak {peak:.4f}); trying fallbacks")
        else:
            log(f"mic: fallback '{label}' dead (all zeros, peak {peak:.4f}); trying next")

    if best_clip is None:
        detail = "; ".join(errors) or "no input device available"
        raise StageError(f"no microphone could be opened ({detail})")

    # Every device returned all zeros: hand back the loudest attempt so the
    # caller can show the measured peak and keep the loop alive.
    log(f"mic: every input returned an all-zero stream (best peak "
        f"{max(0.0, best_peak):.4f}); check the device or the python3.12 mic permission")
    return best_clip, {
        "device": None,
        "device_value": normalize_device(best_device),
        "label": describe_device(best_device),
        "peak": max(0.0, best_peak),
        "fallback_used": len(tried) > 1,
        "tried": tried,
        "errors": errors,
        "level": level_label(max(0.0, best_peak)),
        "silent": True,
    }


# ---------------------------------------------------------------------------
# probing + startup auto-detect
# ---------------------------------------------------------------------------


def probe_device(
    device,
    seconds: float = PROBE_SECONDS,
    sample_rate: int = 16000,
    read_fn: ReadFn | None = None,
    windows: int = PROBE_WINDOWS,
    settle_s: float | None = None,
) -> dict:
    """Measure one device over `windows` windows and report the MAX peak.

    A single quiet window is never a verdict: this mic reads 0.81, 0.68 and
    0.001 back to back, so one 0.4 s sample has already marked a working mic
    "bad" at launch. `hears_signal` is true if ANY window heard something.
    """
    if settle_s is None:
        settle_s = PROBE_RETRY_DELAY_S
    label = device_label(device)
    peaks: list[float] = []
    rms_values: list[float] = []
    errors: list[str] = []
    for index in range(max(1, int(windows))):
        try:
            clip = capture_window(sample_rate, seconds, device=device, read_fn=read_fn)
        except Exception as exc:  # noqa: BLE001 - a dead device is a result
            errors.append(f"{type(exc).__name__}: {exc}")
            break
        import numpy as np

        samples = np.nan_to_num(np.asarray(clip.samples, dtype=np.float32),
                                nan=0.0, posinf=0.0, neginf=0.0)
        peaks.append(peak_of(samples))
        rms_values.append(float(np.sqrt(np.mean(samples**2))) if samples.size else 0.0)
        if peaks[-1] > DEAD_STREAM_EPS:
            continue  # keep sampling: the max is what counts
        if index + 1 < max(1, int(windows)) and settle_s > 0:
            time.sleep(float(settle_s))  # retry once after a beat, not a verdict

    if not peaks:
        return {
            "ok": False,
            "device": label,
            "device_value": normalize_device(device),
            "rms": None,
            "peak": None,
            "windows": [],
            "error": errors[-1] if errors else "no probe window captured",
        }
    peak = max(peaks)
    return {
        "ok": True,
        "device": label,
        "device_value": normalize_device(device),
        "rms": max(rms_values),
        "peak": peak,
        "windows": peaks,
        "error": None,
        "level": level_label(peak),
        "hears_signal": stream_alive(peak),
    }


def autodetect_input(
    sample_rate: int = 16000,
    probe_seconds: float = PROBE_SECONDS,
    exclude: Iterable | None = None,
    read_fn: ReadFn | None = None,
    logger: Callable[[str], None] | None = None,
) -> dict:
    """Find an input device that actually hears something, at startup.

    The default input is the machine's own microphone (``device: ""``). The
    Continuity mic ("My iPhone Microphone") is only the fallback net, never
    the primary. Every candidate is probed; devices named in `exclude` (the
    configured fallbacks) are measured but never *chosen* as the primary.
    Returns {"device", "label", "peak", "fallback_only", "probes", "error"}.
    """
    log = logger or (lambda _message: None)
    excluded = {str(item).strip().lower() for item in (exclude or []) if str(item).strip()}
    try:
        devices = list_input_devices()
    except Exception as exc:  # noqa: BLE001 - probing is advisory
        return {"device": None, "label": None, "peak": None, "fallback_only": False,
                "probes": [], "error": f"{type(exc).__name__}: {exc}"}

    probes: list[dict] = [
        probe_device(None, probe_seconds, sample_rate, read_fn, windows=PROBE_WINDOWS)
    ]
    probes[0]["label"] = describe_device(None)
    for entry in devices:
        if entry["is_default"]:
            continue
        # One window per alternative: only the default input (the machine's own
        # mic) needs the full 3-window verdict.
        probe = probe_device(entry["name"], probe_seconds, sample_rate, read_fn,
                             windows=1)
        probe["index"] = entry["index"]
        probes.append(probe)
        log(
            f"mic probe: '{entry['name']}' peak "
            f"{(probe.get('peak') or 0.0):.4f}"
            + (f" ({probe['error']})" if probe.get("error") else "")
        )

    for probe in probes:
        label = str(probe.get("device") or "")
        if not probe.get("hears_signal"):
            continue
        if str(probe.get("device_value")).lower() in excluded:
            log(f"mic: '{label}' hears you but is a configured fallback; leaving it as the net")
            continue
        log(
            f"mic: auto-selected input '{label}' "
            f"(max peak {float(probe.get('peak') or 0.0):.2f} over "
            f"{len(probe.get('windows') or [])} window(s))"
        )
        return {
            "device": probe.get("device_value"),
            "label": label,
            "peak": probe.get("peak"),
            "fallback_only": False,
            "probes": probes,
            "error": None,
        }

    fallback_probe = next(
        (probe for probe in probes
         if probe.get("hears_signal")
         and str(probe.get("device_value")).lower() in excluded),
        None,
    )
    if fallback_probe is not None:
        log(f"mic: no primary input hears you; the fallback '{fallback_probe['device']}' does")
        return {
            # Never promoted to primary: the fallback stays the safety net the
            # capture chain reaches for, not the configured device.
            "device": None,
            "label": str(fallback_probe["device"]),
            "peak": fallback_probe.get("peak"),
            "fallback_only": True,
            "probes": probes,
            "error": None,
        }

    loudest = max(probes, key=lambda item: item.get("peak") or 0.0, default=None)
    log("mic: no input device produced signal during auto-detect")
    return {
        "device": None,
        "label": (loudest or {}).get("device"),
        "peak": (loudest or {}).get("peak"),
        "fallback_only": False,
        "probes": probes,
        "error": "no input device produced signal",
    }


# ---------------------------------------------------------------------------
# persistent input stream (R32, opt-in): no audio dropped between wake windows
# ---------------------------------------------------------------------------

_PERSIST_KEEPALIVE_S: float | None = None
_HUBS: dict = {}
_HUBS_LOCK = threading.Lock()


class PersistentInput:
    """One long-lived input stream feeding a bounded queue; reads are contiguous.

    The stream closes after ``keepalive_s`` without a read (mic indicator off)
    and reopens on the next read. Audio older than ``max_backlog_s`` is dropped.
    """

    def __init__(self, sample_rate: int, device, keepalive_s: float = 60.0,
                 max_backlog_s: float = 10.0):
        self.sample_rate = int(sample_rate)
        self.device = device
        self.keepalive_s = float(keepalive_s)
        self.max_backlog = int(self.sample_rate * float(max_backlog_s))
        self._cond = threading.Condition()
        self._blocks: deque = deque()
        self._buffered = 0
        self._stream = None
        self._timer: threading.Timer | None = None
        self._start_lock = threading.Lock()

    def start(self) -> None:
        with self._start_lock:  # double-checked: two callers must never open two streams
            with self._cond:
                if self._stream is not None:
                    return
            self._open_stream()

    def _open_stream(self) -> None:
        import numpy as np
        import sounddevice as sd

        def callback(indata, _frames, _time_info, _status) -> None:
            block = apply_gain(np.array(indata[:, 0], dtype=np.float32, copy=True))
            with self._cond:
                self._blocks.append(block)
                self._buffered += block.size
                while self._buffered > self.max_backlog and self._blocks:
                    self._buffered -= self._blocks.popleft().size
                self._cond.notify_all()

        stream = sd.InputStream(samplerate=self.sample_rate, channels=1, dtype="float32",
                                device=self.device, callback=callback)
        stream.start()
        with self._cond:
            self._stream = stream

    def read(self, frames: int, timeout: float, stop_event=None):
        import numpy as np

        from .stages.base import CaptureAborted, StageError

        self.start()
        self._rearm()
        try:
            return self._take(frames, timeout, stop_event, np, CaptureAborted, StageError)
        except TimeoutError as exc:
            self.close()  # a stalled or unplugged device: the next read opens it again
            raise StageError(str(exc)) from None

    def _take(self, frames, timeout, stop_event, np, CaptureAborted, StageError):
        deadline = time.monotonic() + float(timeout)
        with self._cond:
            while self._buffered < frames:
                if self._stream is None:
                    raise StageError("mic stream was closed while reading")
                if _stopped(stop_event):
                    raise CaptureAborted("mic capture stopped (shared stream left open)")
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError(f"mic read timed out after {timeout:.1f}s (device stalled)")
                self._cond.wait(left if stop_event is None else min(left, STOP_POLL_S))
            parts, got = [], 0
            while got < frames:
                block = self._blocks.popleft()
                need = frames - got
                if block.size > need:
                    self._blocks.appendleft(block[need:])
                    block = block[:need]
                parts.append(block)
                got += block.size
            self._buffered -= frames
        return np.concatenate(parts)

    def _rearm(self) -> None:
        with self._cond:
            if self._timer is not None:
                self._timer.cancel()
            self._timer = threading.Timer(self.keepalive_s, self.close)
            self._timer.daemon = True
            self._timer.start()

    def close(self) -> None:
        with self._cond:
            stream, self._stream = self._stream, None
            timer, self._timer = self._timer, None
            self._blocks.clear()
            self._buffered = 0
        if timer is not None:
            timer.cancel()
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:  # noqa: BLE001 - closing a dead stream is fine
                pass


def enable_persistent_stream(keepalive_s: float | None = 60.0) -> None:
    """Route ``capture_window`` through one long-lived stream (None = off)."""
    global _PERSIST_KEEPALIVE_S
    _PERSIST_KEEPALIVE_S = None if keepalive_s is None else float(keepalive_s)
    if keepalive_s is None:
        with _HUBS_LOCK:
            hubs = list(_HUBS.values())
            _HUBS.clear()
        for hub in hubs:
            hub.close()


def _hub_for(device, sample_rate: int) -> PersistentInput:
    key = (repr(device), int(sample_rate))
    with _HUBS_LOCK:
        hub = _HUBS.get(key)
        if hub is None:
            hub = _HUBS[key] = PersistentInput(sample_rate, device,
                                               keepalive_s=_PERSIST_KEEPALIVE_S or 60.0)
        return hub


# ---------------------------------------------------------------------------
# streaming endpointing (Silero VAD on 32 ms frames)
# ---------------------------------------------------------------------------

FRAME_SAMPLES = 512  # Silero v5 frame at 16 kHz = 32 ms

_SILERO_LOCK = threading.Lock()  # guards loading only


class SileroFrameVad:
    """Per-frame speech probability from the Silero VAD already installed."""

    def __init__(self, sample_rate: int = 16000):
        if int(sample_rate) != 16000:
            raise ValueError("streaming Silero VAD needs 16 kHz audio")
        from silero_vad import load_silero_vad

        # One model per instance: the LSTM state is per audio stream, so two Endpointers
        # sharing one model would corrupt each other. Re-loading is ~10 ms once cached on disk.
        with _SILERO_LOCK:
            loaded = load_silero_vad()
        self._model = loaded[0] if isinstance(loaded, tuple) else loaded
        self._lock = threading.Lock()
        self.sample_rate = 16000

    def reset(self) -> None:
        with self._lock:
            self._model.reset_states()

    def __call__(self, frame) -> float:
        import numpy as np
        import torch

        tensor = torch.from_numpy(np.ascontiguousarray(frame, dtype=np.float32))
        with self._lock:
            return float(self._model(tensor, self.sample_rate).item())


class EnergyFrameVad:
    """Loudness gate with an adaptive noise floor (fallback when Silero is missing).

    The gate sits at 3x the tracked noise floor (min 0.008), so a fan or a hiss
    that never changes is not speech, and a soft voice in a quiet room is.
    prob 0.5 = at the gate; hysteresis comes from the Endpointer's two thresholds.
    """

    def __init__(self, min_gate: float = 0.008, factor: float = 3.0):
        self.min_gate = float(min_gate)
        self.factor = float(factor)
        self.floor: float | None = None

    def reset(self) -> None:
        self.floor = None

    def __call__(self, frame) -> float:
        import numpy as np

        arr = np.nan_to_num(np.asarray(frame, dtype=np.float32))
        rms = float(np.sqrt(np.mean(arr**2))) if arr.size else 0.0
        if self.floor is None:
            self.floor = max(rms, 1e-4)
        gate = max(self.floor * self.factor, self.min_gate)
        prob = min(1.0, 0.5 * rms / gate)
        if prob < 0.35:  # quiet frame: track the room
            self.floor += (rms - self.floor) * 0.05
        return prob


def default_frame_vad(sample_rate: int = 16000, logger: Callable[[str], None] | None = None):
    try:
        return SileroFrameVad(sample_rate)
    except Exception as exc:  # noqa: BLE001 - missing extra / odd rate: use the energy gate
        if logger:
            logger(f"endpointing: Silero unavailable ({type(exc).__name__}); using energy gate")
        return EnergyFrameVad()


class Endpointer:
    """Decide when the user has finished speaking, frame by frame.

    ``feed(samples)`` takes any block size and returns True once done.
    ``reason`` is "silence" | "no_speech" | "max" | "source_ended"; ``clip()``
    returns the audio (pre-roll + speech + a short tail) or None without speech.
    """

    def __init__(self, sample_rate: int = 16000, silence_s: float = 0.6,
                 min_speech_s: float = 0.15, pre_roll_s: float = 0.3,
                 tail_keep_s: float = 0.25, threshold: float = 0.5,
                 neg_threshold: float | None = None, max_s: float = 30.0,
                 no_speech_s: float = 8.0, prob_fn=None,
                 logger: Callable[[str], None] | None = None):
        self.sample_rate = int(sample_rate)
        self.frame_samples = FRAME_SAMPLES
        self.frame_s = self.frame_samples / self.sample_rate
        self.silence_s = float(silence_s)
        self.threshold = float(threshold)
        self.neg_threshold = (max(0.05, self.threshold - 0.15)
                              if neg_threshold is None else float(neg_threshold))
        self.max_s = float(max_s)
        self.no_speech_s = float(no_speech_s)
        self.tail_keep = int(math.ceil(float(tail_keep_s) / self.frame_s))
        self._need = max(1, int(math.ceil(float(min_speech_s) / self.frame_s)))
        self._pre_n = max(0, int(math.ceil(float(pre_roll_s) / self.frame_s)))
        self._prob_fn = prob_fn if prob_fn is not None else default_frame_vad(sample_rate, logger)
        self.reset()

    @classmethod
    def from_config(cls, raw: dict | None, sample_rate: int = 16000, prob_fn=None,
                    logger=None) -> "Endpointer":
        """Build from ``voice.endpointing`` (silence_s, min_speech_s, pre_roll_s, threshold, ...)."""
        section = ((raw or {}).get("voice") or {}).get("endpointing") or {}
        if not isinstance(section, dict):
            section = {}
        keys = ("silence_s", "min_speech_s", "pre_roll_s", "tail_keep_s", "threshold",
                "neg_threshold", "max_s", "no_speech_s")
        return cls(sample_rate, prob_fn=prob_fn, logger=logger,
                   **{k: section[k] for k in keys if k in section})

    def reset(self) -> None:
        reset = getattr(self._prob_fn, "reset", None)
        if callable(reset):
            reset()
        self._carry = None
        self._pre: deque = deque(maxlen=self._pre_n or 1)
        self._run: list = []
        self._kept: list = []
        self._frames = 0
        self._silence = 0
        self.speech_started = False
        self.done = False
        self.reason: str | None = None
        self.last_prob = 0.0

    # -- state ------------------------------------------------------------

    @property
    def elapsed_s(self) -> float:
        return self._frames * self.frame_s

    @property
    def quiet_for_s(self) -> float:
        return self._silence * self.frame_s if self.speech_started else 0.0

    def finish(self, reason: str) -> None:
        if not self.done:
            self.done, self.reason = True, reason

    # -- feeding ----------------------------------------------------------

    def feed(self, samples) -> bool:
        import numpy as np

        if self.done:
            return True
        block = np.nan_to_num(np.asarray(samples, dtype=np.float32).reshape(-1))
        if self._carry is not None and self._carry.size:
            block = np.concatenate([self._carry, block])
        n = (block.size // self.frame_samples) * self.frame_samples
        self._carry = block[n:]
        for i in range(0, n, self.frame_samples):
            self._frame(block[i:i + self.frame_samples])
            if self.done:
                break
        return self.done

    def _frame(self, frame) -> None:
        self._frames += 1
        prob = float(self._prob_fn(frame))
        self.last_prob = prob
        if not self.speech_started:
            if prob >= self.threshold:
                self._run.append(frame)
                if len(self._run) >= self._need:
                    self._kept = list(self._pre) + self._run if self._pre_n else list(self._run)
                    self._run = []
                    self.speech_started = True
                    self._silence = 0
            else:
                if self._run and self._pre_n:
                    self._pre.extend(self._run)
                self._run = []
                if self._pre_n:
                    self._pre.append(frame)
        else:
            self._kept.append(frame)
            if prob >= self.neg_threshold:
                self._silence = 0
            else:
                self._silence += 1
                if self._silence * self.frame_s >= self.silence_s:
                    self.finish("silence")
                    return
        if self.speech_started:
            if self.elapsed_s >= self.max_s:
                self.finish("max")
        elif self.elapsed_s >= min(self.no_speech_s, self.max_s):
            self.finish("no_speech")

    def clip(self):
        """AudioClip of what was said (None when no speech was heard)."""
        import numpy as np

        from .stages.base import AudioClip

        if not self.speech_started or not self._kept:
            return None
        frames = self._kept
        drop = max(0, self._silence - self.tail_keep)
        if drop:
            frames = frames[: len(frames) - drop]
        return AudioClip(samples=np.concatenate(frames), sample_rate=self.sample_rate,
                         source="mic")


class EarlyStt:
    """Start STT inside the end-of-speech pause (row 2384, flag ``voice.early_stt``).

    The Endpointer ends a turn after ``silence_s`` (0.6 s) of quiet. Transcribing only then puts the
    whole STT time after that pause. Here, once the quiet has lasted ``trigger_s`` (0.3 s) the audio
    heard so far is transcribed on a background thread; if nothing more is said the endpoint arrives
    with the identical audio and ``take(clip)`` hands back the finished text, so STT overlaps the last
    ``silence_s - trigger_s`` of the pause (measured: 0.30 s saved). If the speaker continues, the
    snapshot is discarded and the normal path runs: a wrong transcript is never used (the audio must be
    sample-identical). ``max_runs`` caps the wasted work per turn.

    One model, one STT at a time (row 2395): every snapshot holds ``stt_lock`` while it transcribes. The
    lock is the pipeline's own ``stt_lock`` (taken from ``transcribe.__self__``), which the normal STT also
    holds, so a snapshot and the normal STT never run on the model together. A discarded snapshot is
    cancelled: if it is still waiting for the lock it never starts. ``take`` waits at most
    ``take_timeout_s`` (3 s, about the STT p95); past that the snapshot is given up and the caller runs the
    normal STT.

        ep = Endpointer.from_config(raw)
        early = EarlyStt.from_config(raw, ep, pipe.transcribe_clip)   # None when the flag is off
        done = (early or ep).feed(block)          # per mic block
        text = early.take(ep.clip()) if early else None
        pipe.run_clip(clip, path, transcript=text)   # text None = transcribe as usual
    """

    DEFAULT_TAKE_TIMEOUT_S = 3.0

    def __init__(self, endpointer: "Endpointer", transcribe, trigger_s: float = 0.3, max_runs: int = 2,
                 stt_lock=None, take_timeout_s: float = DEFAULT_TAKE_TIMEOUT_S):
        self.ep = endpointer
        self._transcribe = transcribe  # AudioClip -> str
        owner_lock = getattr(getattr(transcribe, "__self__", None), "stt_lock", None)
        #: shared with the normal STT when `transcribe` is a pipeline method; a private lock otherwise
        self.stt_lock = stt_lock if stt_lock is not None else (owner_lock or threading.RLock())
        self.take_timeout_s = max(0.1, float(take_timeout_s))
        self.timed_out = 0
        self.trigger_s = max(0.05, min(float(trigger_s), self.ep.silence_s - 0.1))
        self.max_runs = max(1, int(max_runs))
        self._snap = None
        self.reset()

    @classmethod
    def from_config(cls, raw: dict | None, endpointer: "Endpointer", transcribe) -> "EarlyStt | None":
        section = ((raw or {}).get("voice") or {}).get("early_stt")
        if not isinstance(section, dict) or not section.get("enabled", False):
            return None
        try:
            trigger, runs = float(section.get("trigger_s", 0.3)), int(section.get("max_runs", 2))
        except (TypeError, ValueError):
            trigger, runs = 0.3, 2
        try:
            take_timeout = float(section.get("take_timeout_s", cls.DEFAULT_TAKE_TIMEOUT_S))
        except (TypeError, ValueError):
            take_timeout = cls.DEFAULT_TAKE_TIMEOUT_S
        return cls(endpointer, transcribe, trigger_s=trigger, max_runs=runs, take_timeout_s=take_timeout)

    def _discard(self) -> None:
        """Forget the current snapshot and tell its thread not to start (or not to be used)."""
        snap = self._snap
        self._snap = None
        if snap is not None:
            snap["cancel"].set()

    def reset(self) -> None:
        self.ep.reset()
        self._discard()
        self._snap: dict | None = None
        self._runs = 0
        self.stats = {"started": 0, "used": 0, "discarded": 0}

    def feed(self, samples) -> bool:
        done = self.ep.feed(samples)
        self._poll()
        return done

    def _poll(self) -> None:
        ep = self.ep
        if not ep.speech_started:
            return
        quiet = ep.quiet_for_s
        snap = self._snap
        if snap is not None and quiet < snap["quiet"]:
            self._discard()  # speech resumed: that transcript is for audio that is not final
            self.stats["discarded"] += 1
        if self._snap is None and not ep.done and quiet >= self.trigger_s and self._runs < self.max_runs:
            clip = ep.clip()
            if clip is None:
                return
            self._runs += 1
            self.stats["started"] += 1
            snap = {"clip": clip, "quiet": quiet, "text": None, "cancel": threading.Event()}

            def work(snap=snap) -> None:
                try:
                    with self.stt_lock:  # one STT at a time on the shared model
                        if snap["cancel"].is_set():  # discarded while waiting: never start
                            return
                        text = self._transcribe(snap["clip"])
                    snap["text"] = None if snap["cancel"].is_set() else text
                except Exception:  # noqa: BLE001 - the normal STT path takes over
                    snap["text"] = None

            snap["thread"] = threading.Thread(target=work, name="early-stt", daemon=True)
            self._snap = snap
            snap["thread"].start()

    def take(self, clip, timeout_s: float = DEFAULT_TAKE_TIMEOUT_S) -> str | None:
        """The early transcript when `clip` is exactly the audio it was made from, else None.

        Waits at most `timeout_s` (default 3 s, about the STT p95). When the snapshot is still running
        then, it is given up for good (its late text is never served) and None means "run normal STT".
        """
        import numpy as np

        snap = self._snap
        if snap is None or clip is None:
            return None
        if not np.array_equal(clip.samples, snap["clip"].samples):
            return None
        snap["thread"].join(timeout_s)
        if snap["thread"].is_alive():
            snap["cancel"].set()
            self._snap = None
            self.timed_out += 1
            return None
        text = snap["text"]
        if not isinstance(text, str) or not text.strip():
            return None
        self.stats["used"] += 1
        return text


def _live_blocks(device, sample_rate: int, stop_event=None):
    """Generator of mic blocks from a callback stream; closes the stream on exit.

    ``stop_event`` (row 2598): when set, the stream is aborted and closed on
    this thread and ``CaptureAborted`` ends the generator within ``STOP_POLL_S``.
    """
    import numpy as np
    import sounddevice as sd

    from .stages.base import CaptureAborted, StageError

    blocks: queue.Queue = queue.Queue()

    def callback(indata, _frames, _time_info, _status) -> None:
        blocks.put(apply_gain(np.array(indata[:, 0], dtype=np.float32, copy=True)))

    if _stopped(stop_event):
        raise CaptureAborted("mic capture stopped before it started")
    with sd.InputStream(samplerate=int(sample_rate), channels=1, dtype="float32",
                        blocksize=FRAME_SAMPLES, device=device, callback=callback) as stream:
        while True:
            if stop_event is None:
                try:
                    yield blocks.get(timeout=READ_SLACK_S)
                except queue.Empty:
                    raise StageError(
                        f"mic read timed out after {READ_SLACK_S:.1f}s (device stalled)"
                    ) from None
                continue
            deadline = time.monotonic() + READ_SLACK_S
            while True:
                if _stopped(stop_event):
                    _abort_stream(stream)
                    raise CaptureAborted("mic capture stopped (stream aborted and closed)")
                try:
                    block = blocks.get(timeout=STOP_POLL_S)
                    break
                except queue.Empty:
                    if time.monotonic() >= deadline:
                        raise StageError(
                            f"mic read timed out after {READ_SLACK_S:.1f}s (device stalled)"
                        ) from None
            yield block


def capture_until_endpoint(
    sample_rate: int = 16000,
    endpointer: Endpointer | None = None,
    device=None,
    fallbacks: Sequence | str | None = None,
    block_source=None,
    logger: Callable[[str], None] | None = None,
    stop_event=None,
) -> tuple["AudioClip | None", dict]:
    """Record one utterance and stop when the user stops talking.

    Walks the same device chain as ``capture_with_fallback`` (system default
    first). ``block_source`` (iterable of float blocks) replaces the live
    stream in tests. Returns ``(clip_or_None, info)``; ``info`` has reason,
    speech, device, peak, elapsed_s. ``stop_event`` aborts the live stream
    (``CaptureAborted``), never a reason to try the next device.
    """
    from .stages.base import CaptureAborted, StageError

    log = logger or (lambda _message: None)
    ep = endpointer or Endpointer(sample_rate, logger=logger)
    candidates = [None] if block_source is not None else (
        device_candidates(device, fallbacks) or [None])
    if None not in candidates:
        candidates.append(None)  # as in capture_with_fallback (row 2598)
    errors: list[str] = []
    peak = 0.0
    used = None
    for position, candidate in enumerate(candidates):
        ep.reset()
        peak = 0.0
        if block_source is not None:
            source = block_source
        elif stop_event is not None:
            source = _live_blocks(normalize_device(candidate), int(sample_rate),
                                  stop_event=stop_event)
        else:
            source = _live_blocks(normalize_device(candidate), int(sample_rate))
        iterator = iter(source)
        try:
            for block in iterator:
                peak = max(peak, peak_of(block))
                if ep.feed(block):
                    break
            else:
                ep.finish("source_ended")
        except CaptureAborted:
            raise
        except Exception as exc:  # noqa: BLE001 - a missing device is data, not a crash
            errors.append(f"{device_label(candidate)}: {type(exc).__name__}: {exc}")
            log(f"mic: '{device_label(candidate)}' failed during capture ({exc}); trying next")
            ep.reset()
            continue
        finally:
            closer = getattr(iterator, "close", None)
            if callable(closer):
                closer()
        used = candidate
        if position == 0 and block_source is None:
            note_signal(resolved_label(candidate), peak, ep.elapsed_s)
        if ep.speech_started or stream_alive(peak) or position == len(candidates) - 1:
            break
        log(f"mic: '{device_label(candidate)}' dead (all zeros); trying next")
    else:
        if not ep.done:
            raise StageError("no microphone could be opened (" + "; ".join(errors) + ")")
    if not ep.done:
        raise StageError("no microphone could be opened (" + "; ".join(errors) + ")")
    if ep.speech_started and block_source is None:
        remember_device(used)
    return ep.clip(), {
        "reason": ep.reason,
        "speech": ep.speech_started,
        "device": resolve_name(used) or (None if used is None else str(used)),
        "peak": peak,
        "elapsed_s": ep.elapsed_s,
        "errors": errors,
    }
