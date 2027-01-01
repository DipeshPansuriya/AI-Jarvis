"""Wake stage.

Day-1 implementation: push-to-talk. Two capture modes:
  file - read a fixed wav (fully testable, no mic hardware needed)
  mic  - record N seconds from the default microphone, then the normal
         STT -> LLM -> TTS flow continues unchanged.

Mic capture is INJECTABLE: pass `capture_fn=(sample_rate, window_s) ->
AudioClip` to the constructor. Tests inject a fake and never touch a
live mic. Without injection the default capture uses `sounddevice`
(MIT, license-checked) plus a system PortAudio install; see README
"Microphone mode" for the manual test steps.

The real wake-word slot (openWakeWord etc.) is kept in config and is a
later phase per the ADR; enabling it raises NotImplementedError.
"""

from pathlib import Path

from .base import AudioClip, StageError


class WakeError(StageError):
    pass


class PushToTalkWake:
    """Wake stage: push-to-talk. Audio in: a trigger (file path or key). Audio out: AudioClip.

    capture_fn: optional callable (sample_rate: int, window_s: float) -> AudioClip.
    Inject a deterministic fake in tests; the default records from the
    system microphone via sounddevice.
    """

    name = "push_to_talk"

    def __init__(self, cfg: dict, capture_fn=None, endpointing: dict | None = None):
        # `voice.endpointing` (dict) turns on Silero-VAD endpointing for live mic
        # capture: the recording ends ~0.6 s after you stop talking instead of
        # running for the whole max_seconds window. None = the old fixed window.
        self.endpointing = endpointing if isinstance(endpointing, dict) else None
        self.capture_mode = cfg.get("capture", "file")
        self.sample_rate = int(cfg.get("sample_rate", 16000))
        self.max_seconds = float(cfg.get("max_seconds", 30))
        # Optional fixed-length recording ("record N seconds"); wins over
        # max_seconds when set. Kept in config, never hardcoded.
        self.duration_s = cfg.get("duration_s")
        # Optional input device (sounddevice name or index). None = system
        # default; a laptop's default is often Bluetooth headphones whose mic
        # is silent while they sit on the desk.
        self.device = cfg.get("device")
        # Devices to try when the primary is missing or deaf (measured silence,
        # not an error - see jarvis.mic). The USB wireless receiver on this Mac
        # opens fine and returns 0.0000, so "no error" is not "hearing you".
        self.device_fallback = cfg.get("device_fallback")
        self.capture_fn = capture_fn
        # Row 2598: the always-on loop hands its stop event here so a quit (or
        # a stopped loop) aborts the live window at once, and its own logger so
        # per-window chatter does not go to stdout. None/print = the CLI path.
        self.stop_event = None
        self.log_fn = print

    def _stop_requested(self) -> bool:
        event = getattr(self, "stop_event", None)
        try:
            return event is not None and bool(event.is_set())
        except Exception:  # noqa: BLE001 - an unreadable event means "keep going"
            return False

    def _say(self, message: str) -> None:
        log = getattr(self, "log_fn", print)
        if log is None:
            return
        try:
            log(message)
        except Exception:  # noqa: BLE001 - chatter never breaks a capture
            pass

    def capture_utterance(self, source: str | None = None, mode: str | None = None) -> AudioClip:
        """Capture one utterance. `mode` ('file'|'mic') overrides the config default."""
        capture = mode or self.capture_mode
        if capture == "file":
            return self._capture_file(source)
        if capture == "mic":
            return self._capture_mic()
        raise WakeError(f"unknown capture mode: {capture!r}")

    def _capture_file(self, source: str | None) -> AudioClip:
        if not source:
            raise WakeError("file capture mode needs a source wav path")
        from ..io import read_wav

        return read_wav(source, target_rate=self.sample_rate)

    def _capture_window_s(self) -> float:
        """Recording length: duration_s if configured, else max_seconds."""
        if self.duration_s:
            return float(self.duration_s)
        return self.max_seconds

    def _capture_mic(self) -> AudioClip:
        from .base import CaptureAborted

        window_s = self._capture_window_s()
        if self._stop_requested():
            raise CaptureAborted("wake capture stopped")
        if self.capture_fn is not None:
            # Injectable path: tests (and any future capture backend) supply
            # their own capture; sounddevice is never imported here.
            clip = self.capture_fn(self.sample_rate, window_s)
            if not isinstance(clip, AudioClip):
                raise WakeError("capture_fn must return an AudioClip")
            return clip
        if self._endpointing_on():
            clip = self._endpoint_capture()
            if clip is not None:
                return clip
        extra = {}
        if self.stop_event is not None:
            extra["stop_event"] = self.stop_event
        if self.log_fn is not print:
            extra["logger"] = self.log_fn
        return self._default_mic_capture(self.sample_rate, window_s, self.device,
                                         self.device_fallback, **extra)

    def _endpointing_on(self) -> bool:
        return (
            self.endpointing is not None
            and bool(self.endpointing.get("enabled", True))
            and not self.duration_s
            and self.sample_rate == 16000
        )

    def _endpoint_capture(self) -> AudioClip | None:
        """Record until the speaker stops. None = fall back to the fixed window."""
        import numpy as np

        from .. import mic
        from .base import CaptureAborted

        try:
            import sounddevice  # noqa: F401 - presence check for a clean message
        except ImportError as e:
            raise WakeError(
                "mic capture needs the optional sounddevice extra and a system "
                "PortAudio install (brew install portaudio). Use --mode file "
                "or capture: file in config."
            ) from e
        say = self.log_fn if self.log_fn is not None else (lambda _m: None)
        extra = {} if self.stop_event is None else {"stop_event": self.stop_event}
        try:
            ep = mic.Endpointer.from_config(
                {"voice": {"endpointing": {**self.endpointing, "max_s": self.max_seconds}}},
                self.sample_rate, logger=say,
            )
            self._say("Listening (stops when you stop talking)...")
            clip, info = mic.capture_until_endpoint(
                self.sample_rate, endpointer=ep, device=self.device,
                fallbacks=self.device_fallback, logger=say, **extra,
            )
        except CaptureAborted:
            raise
        except Exception as exc:  # noqa: BLE001 - never lose the turn: use the fixed window
            if self._stop_requested():
                raise CaptureAborted("wake capture stopped") from None
            self._say(f"mic: endpointing failed ({type(exc).__name__}: {exc}); recording a fixed window")
            return None
        if clip is None:
            # Nobody spoke: a short silent clip makes the pipeline say "no speech".
            return AudioClip(samples=np.zeros(self.sample_rate // 2, dtype=np.float32),
                             sample_rate=self.sample_rate, source="mic")
        return clip

    @staticmethod
    def _default_mic_capture(sample_rate: int, window_s: float, device=None,
                             fallbacks=None, logger=print, stop_event=None) -> AudioClip:
        """Live capture with the fallback chain from `jarvis.mic`.

        Tries `device` (None = system default), then each fallback name, then
        the system default; a device that opens but records pure silence counts
        as a failure. The winner is remembered for the rest of the process, and
        the device actually used is reported once (again only when it changes).
        ``stop_event`` aborts the window (row 2598).
        """
        from .. import mic

        try:
            import sounddevice  # noqa: F401 - presence check for a clean message
        except ImportError as e:
            raise WakeError(
                "mic capture needs the optional sounddevice extra and a system "
                "PortAudio install (brew install portaudio). Use --mode file "
                "or capture: file in config."
            ) from e

        say = logger if logger is not None else (lambda _m: None)
        if logger is print:
            say(f"Recording {window_s:.1f}s from the microphone...")
        clip, info = mic.capture_with_fallback(
            sample_rate,
            window_s,
            primary=device,
            fallbacks=fallbacks if fallbacks is not None else list(mic.DEFAULT_FALLBACK_DEVICES),
            logger=say,
            stop_event=stop_event,
        )
        _report_device_once(info, say)
        return clip


_LAST_REPORTED_DEVICE: list = []


def _report_device_once(info: dict, say) -> None:
    """Say which input a capture used - once, and again only when it changes."""
    if not isinstance(info, dict) or info.get("silent") or not info.get("fallback_used"):
        if isinstance(info, dict) and not info.get("silent"):
            _LAST_REPORTED_DEVICE[:] = [info.get("label")]
        return
    label = info.get("label") or info.get("device")
    if _LAST_REPORTED_DEVICE == [label]:
        return
    _LAST_REPORTED_DEVICE[:] = [label]
    try:
        say(f"mic: captured from '{label}' (peak {float(info.get('peak') or 0.0):.2f})")
    except Exception:  # noqa: BLE001 - a report never breaks a capture
        pass