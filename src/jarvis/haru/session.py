"""Session state machine: app capture -> helper -> app playback, duplex.

This is the piece the Qt adapter and the trial script share, so the state
rules and metrics are testable without Qt, a device or a model.

States
------
IDLE       no session (or cleanly stopped)
STARTING   start sent, helper is loading/prefilling; no capture yet
LISTENING  capture is open and user audio is flowing; the model may also be
           speaking (that is the point of duplex)
SPEAKING   the assistant has audio/text recently (hysteresis); barge-in cuts
           playback and returns to LISTENING without ending the session
ERROR      helper failed/unavailable/resource guard; app must fall back

The app keeps the session open between turns (the model is always listening
after the first PTT), which is what makes overlap natural: no per-turn STT/
TTS and no forced turn-taking. The app ends the session on Stop, an idle
timeout (long silence / app close), or an error.

Input back-pressure
------------------
``push_audio`` only appends to a buffer; ``pump`` sends whole 133 ms frames
while the number of frames in flight is below ``max_outstanding_frames``.
That bounds input latency even if the helper stalls, and drops the oldest
input (counted) if the buffer grows past ``max_input_seconds`` - dropping a
few hundred ms of user audio is better than unbounded latency or memory.

Output
------
``on_audio`` is called from ``pump`` (the GUI thread in the app), never from
the reader thread; the player owns the device callback and its queue.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

import numpy as np

from .client import HaruClient
from .errors import HaruCrashed, HaruError, HaruResourceGuard
from .protocol import FRAME_SAMPLES, SAMPLE_RATE, parse_frame


class HaruState(str, Enum):
    IDLE = "idle"
    STARTING = "starting"
    LISTENING = "listening"
    SPEAKING = "speaking"
    ERROR = "error"


@dataclass
class Metrics:
    state: str = "idle"
    started_at: float | None = None
    ready_at: float | None = None
    first_audio_at: float | None = None
    first_text_at: float | None = None
    sent_frames: int = 0
    received_frames: int = 0
    dropped_frames: int = 0
    barge_ins: int = 0
    outstanding: int = 0
    last_step_ms: float = 0.0
    rss_mb: float = 0.0
    peak_mb: float = 0.0
    last_error: str = ""

    @property
    def elapsed_s(self) -> float:
        if self.started_at is None:
            return 0.0
        return time.monotonic() - self.started_at

    @property
    def first_audio_s(self) -> float | None:
        if self.first_audio_at is None or self.started_at is None:
            return None
        return round(self.first_audio_at - self.started_at, 3)

    @property
    def first_text_s(self) -> float | None:
        if self.first_text_at is None or self.started_at is None:
            return None
        return round(self.first_text_at - self.started_at, 3)

    @property
    def first_audio_after_ready_s(self) -> float | None:
        """First audible audio after the helper reported ready (excludes load)."""
        if self.first_audio_at is None or self.ready_at is None:
            return None
        return round(self.first_audio_at - self.ready_at, 3)

    def as_dict(self) -> dict:
        return {
            "state": self.state,
            "elapsed_s": round(self.elapsed_s, 3),
            "first_audio_s": self.first_audio_s,
            "first_audio_after_ready_s": self.first_audio_after_ready_s,
            "first_text_s": self.first_text_s,
            "sent_frames": self.sent_frames,
            "received_frames": self.received_frames,
            "dropped_frames": self.dropped_frames,
            "barge_ins": self.barge_ins,
            "outstanding": self.outstanding,
            "last_step_ms": round(self.last_step_ms, 1),
            "rss_mb": round(self.rss_mb, 1),
            "peak_mb": round(self.peak_mb, 1),
            "last_error": self.last_error,
        }


class HaruSession:
    def __init__(
        self,
        client: HaruClient,
        *,
        on_text: Callable[[str], None] | None = None,
        on_audio: Callable[[np.ndarray], None] | None = None,
        on_state: Callable[[HaruState], None] | None = None,
        on_error: Callable[[str, str], None] | None = None,
        on_frame: Callable[[dict], None] | None = None,
        frame_samples: int = FRAME_SAMPLES,
        sample_rate: int = SAMPLE_RATE,
        speech_hysteresis_s: float = 1.2,
        max_outstanding_frames: int = 12,
        max_input_seconds: float = 10.0,
        max_process_rss_mb: int = 9000,
        logger: Callable[[str], None] | None = None,
    ) -> None:
        self.client = client
        self.on_text = on_text or (lambda _text: None)
        self.on_audio = on_audio or (lambda _audio: None)
        self.on_state = on_state or (lambda _state: None)
        self.on_error = on_error or (lambda _code, _message: None)
        self.on_frame = on_frame
        self.frame_samples = int(frame_samples)
        self.sample_rate = int(sample_rate)
        self.speech_hysteresis_s = float(speech_hysteresis_s)
        self.max_outstanding_frames = max(1, int(max_outstanding_frames))
        self.max_input_samples = max(self.frame_samples, int(float(max_input_seconds) * self.sample_rate))
        self.max_process_rss_mb = int(max_process_rss_mb)
        self._log = logger or (lambda _message: None)
        self._lock = threading.Lock()
        self._input = np.zeros(0, dtype=np.float32)
        self._state = HaruState.IDLE
        self._metrics = Metrics()
        self._sent_seq = 0
        self._outstanding = 0
        self._last_speech_at: float | None = None
        self._error_reported = False
        self._stopped = False
        self._closed = False

    # ---------------------------------------------------------------- public

    @property
    def state(self) -> HaruState:
        return self._state

    @property
    def metrics(self) -> Metrics:
        return self._metrics

    def begin(self, card: str, reference: str, *, timeout_s: float = 120.0) -> None:
        """Send the start request; returns immediately (model load is async).

        The app shows STARTING and starts no capture until LISTENING. If the
        send fails (helper already gone) this reports an error and moves to
        ERROR; the caller falls back.
        """
        if self._state is not HaruState.IDLE:
            raise HaruError(f"cannot start from {self._state.value}", code="state_error")
        try:
            self.client.send_start(card, reference)
        except HaruError as exc:
            self._fail(exc.code, str(exc))
            raise
        self._metrics = Metrics(state=HaruState.STARTING.value, started_at=time.monotonic())
        self._state = HaruState.STARTING
        self._error_reported = False
        self._stopped = False
        self._log("haru: start sent (loading model/prefill)")
        # No callback here: begin() may run on a worker thread, and Qt
        # widgets must only be touched from the GUI thread. The app shows
        # STARTING itself; pump() delivers the real LISTENING transition.

    def push_audio(self, samples: np.ndarray) -> bool:
        """Buffer capture audio (any length); called from the audio thread."""
        if self._state in (HaruState.IDLE, HaruState.ERROR):
            return False
        block = np.asarray(samples, dtype=np.float32).reshape(-1)
        if block.size == 0:
            return True
        with self._lock:
            if self._input.size:
                self._input = np.concatenate([self._input, block])
            else:
                self._input = block.copy()
            while self._input.size > self.max_input_samples:
                # Drop whole frames from the oldest end.
                drop = self._input.size - self.max_input_samples
                drop -= drop % self.frame_samples
                if drop <= 0:
                    break
                self._input = self._input[drop:]
                self._metrics.dropped_frames += drop // self.frame_samples
                self._log(f"haru: input buffer full, dropped {drop // self.frame_samples} oldest frame(s)")
            if self._state is HaruState.STARTING:
                # Audio during model load is not sent yet; keep it bounded so
                # a slow load cannot grow the buffer without limit.
                if self._input.size > self.max_input_samples:
                    self._input = self._input[-self.max_input_samples:]
        return True

    def pump(self, timeout_s: float = 0.05) -> HaruState:
        """Send queued input (if under the in-flight cap) and drain helper events.

        Call this repeatedly from a timer (app) or loop (trial). Callbacks run
        on the caller's thread; in the app that is the GUI thread.
        """
        if self._state in (HaruState.IDLE, HaruState.ERROR):
            return self._state
        self._drain_input()
        deadline = time.monotonic() + float(timeout_s)
        while True:
            try:
                message = self.client.next_event(timeout_s=max(0.0, deadline - time.monotonic()))
            except HaruError as exc:
                self._fail(exc.code, str(exc))
                return self._state
            if message is None:
                break
            self._handle(message)
            if self._state is HaruState.ERROR:
                break
        self._update_state()
        return self._state

    def barge_in(self, reason: str = "user") -> None:
        """Cut playback and tell the helper to keep listening (does not stop it)."""
        if self._state not in (HaruState.SPEAKING, HaruState.LISTENING):
            return
        self._metrics.barge_ins += 1
        self._last_speech_at = None
        self._state = HaruState.LISTENING
        self.on_state(HaruState.LISTENING)
        try:
            self.client.barge_in(reason)
        except HaruError as exc:
            self._fail(exc.code, str(exc))

    def stop(self, timeout_s: float = 3.0) -> bool:
        """Ask the helper to unload and close; returns True if it acked."""
        if self._state is HaruState.IDLE and self._closed:
            return True
        self._state = HaruState.IDLE
        acked = False
        try:
            acked = bool(self.client.stop(timeout_s=timeout_s))
        except HaruError as exc:
            self._log(f"haru: stop failed: {exc}")
            acked = False
        finally:
            self._closed = True
            try:
                self.client.close()
            except Exception:  # noqa: BLE001 - teardown must not raise
                pass
            self._metrics.state = HaruState.IDLE.value
            self.on_state(HaruState.IDLE)
        return acked

    def wait(self, timeout_s: float = 1.0) -> bool:
        """Convenience for scripts/tests: pump until IDLE/ERROR or timeout."""
        deadline = time.monotonic() + float(timeout_s)
        while time.monotonic() < deadline:
            self.pump(timeout_s=0.05)
            if self._state in (HaruState.IDLE, HaruState.ERROR):
                return True
        return self._state in (HaruState.IDLE, HaruState.ERROR)

    # ---------------------------------------------------------------- internals

    def _drain_input(self) -> None:
        with self._lock:
            if self._state not in (HaruState.LISTENING, HaruState.SPEAKING):
                # Duplex: keep sending the user while the assistant speaks.
                return
            while self._outstanding < self.max_outstanding_frames and self._input.size >= self.frame_samples:
                chunk = self._input[: self.frame_samples]
                self._input = self._input[self.frame_samples:]
                self._sent_seq += 1
                self._metrics.sent_frames += 1
                self._metrics.outstanding = self._outstanding + 1
                try:
                    self.client.send_audio(chunk, seq=self._sent_seq)
                except HaruError as exc:
                    self._metrics.outstanding = self._outstanding
                    self._fail(exc.code, str(exc))
                    return
                self._outstanding += 1

    def _handle(self, message: dict) -> None:
        kind = message.get("type")
        if kind in ("hello", "loading"):
            return
        if kind == "ready":
            self._metrics.ready_at = time.monotonic()
            self._metrics.rss_mb = float(message.get("rss_mb") or 0.0)
            self._metrics.peak_mb = float(message.get("peak_mb") or 0.0)
            self._metrics.state = HaruState.LISTENING.value
            self._state = HaruState.LISTENING
            self.on_state(HaruState.LISTENING)
            return
        if kind == "frame":
            try:
                frame = parse_frame(message, frame_samples=self.frame_samples)
            except Exception as exc:  # noqa: BLE001 - a corrupt frame must not wedge the loop
                self._fail("protocol_error", f"bad frame from helper: {exc}")
                return
            self._metrics.received_frames += 1
            self._outstanding = max(0, self._outstanding - 1)
            self._metrics.outstanding = self._outstanding
            self._metrics.last_step_ms = float(frame["step_ms"])
            self._metrics.rss_mb = float(message.get("rss_mb") or self._metrics.rss_mb)
            self._metrics.peak_mb = float(message.get("peak_mb") or self._metrics.peak_mb)
            if self.max_process_rss_mb > 0:
                worst = max(self._metrics.rss_mb, self._metrics.peak_mb)
                if worst > self.max_process_rss_mb:
                    self._fail(
                        "resource_guard",
                        f"helper memory {worst:.0f} MB exceeds the "
                        f"{self.max_process_rss_mb} MB guard",
                    )
                    return
            audio = np.frombuffer(frame["audio_raw"], dtype="<f4").astype(np.float32)
            text = str(frame.get("text") or "")
            if self.on_frame is not None:
                try:
                    self.on_frame(frame)
                except Exception as exc:  # noqa: BLE001 - a callback must not wedge the pump
                    self._log(f"haru: on_frame failed: {exc}")
            now = time.monotonic()
            if text:
                self._metrics.first_text_at = self._metrics.first_text_at or now
                self._last_speech_at = now
                self.on_text(text)
            if frame.get("done"):
                self._fail("internal_error", "helper reported the frame cap reached")
                return
            # First audible audio (not the prefill silence), measured from
            # the moment start was sent.
            if audio.size and float(np.max(np.abs(audio))) > 0.005 and self._metrics.first_audio_at is None:
                self._metrics.first_audio_at = now
            if audio.size and float(np.max(np.abs(audio))) > 0.005:
                self._last_speech_at = now
                self.on_audio(audio)
            if self._state is HaruState.LISTENING and self._last_speech_at is not None:
                if now - self._last_speech_at < self.speech_hysteresis_s:
                    self._state = HaruState.SPEAKING
            return
        if kind == "barge_in_ack":
            return
        if kind == "status":
            self._metrics.rss_mb = float(message.get("rss_mb") or self._metrics.rss_mb)
            self._metrics.peak_mb = float(message.get("peak_mb") or self._metrics.peak_mb)
            return
        if kind == "stopped":
            self._state = HaruState.IDLE
            self.on_state(HaruState.IDLE)
            return
        if kind == "error":
            self._fail(str(message.get("code") or "haru_error"), str(message.get("message") or "Haru error"))
            return
        # Unknown message types are ignored (forward compatibility), but the
        # helper's own errors are always fatal to this session.

    def _update_state(self) -> None:
        if self._state is HaruState.ERROR or self._last_speech_at is None:
            return
        gap = time.monotonic() - self._last_speech_at
        if self._state is HaruState.LISTENING and gap < self.speech_hysteresis_s:
            self._state = HaruState.SPEAKING
        elif self._state is HaruState.SPEAKING and gap >= self.speech_hysteresis_s:
            self._state = HaruState.LISTENING
            self.on_state(HaruState.LISTENING)

    def _fail(self, code: str, message: str) -> None:
        if self._error_reported:
            self._state = HaruState.ERROR
            return
        self._error_reported = True
        self._state = HaruState.ERROR
        self._metrics.last_error = message
        self._metrics.state = HaruState.ERROR.value
        self._log(f"haru: error: {code}: {message}")
        try:
            self.on_error(code, message)
        except Exception:  # noqa: BLE001 - a broken callback must not loop
            self._log("haru: on_error callback raised")