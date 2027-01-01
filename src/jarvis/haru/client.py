"""Client side of the harud protocol (runs in the Qt app / trial script).

One connection, one reader thread, a queue of decoded messages. Requests
(``start``, ``status``, ``stop``) send a line and wait for a correlating
response; audio and barge-in are fire-and-forget because the duplex loop is
streaming. A dead helper surfaces as :class:`HaruCrashed` on the next read,
never as a silent hang: the reader thread closes the queue with an error
message when the peer exits.
"""

from __future__ import annotations

import base64
import queue
import socket
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

from .errors import HaruCrashed, HaruUnavailable
from .protocol import (
    PROTOCOL,
    SAMPLE_RATE,
    decode_line,
    encode_message,
)


class HaruClient:
    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 47721,
        timeout_s: float = 5.0,
        start_timeout_s: float = 120.0,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.timeout_s = float(timeout_s)
        self.start_timeout_s = float(start_timeout_s)
        self._sock: socket.socket | None = None
        self._reader: threading.Thread | None = None
        self._write_lock = threading.Lock()
        self._events: queue.Queue  # type: ignore[name-defined]  # imported below
        self._seq = 0
        self._ready: dict[str, Any] | None = None
        self._closed = False
        self.hello: dict[str, Any] = {}

    # ---------------------------------------------------------------- connect

    def connect(self, timeout_s: float | None = None) -> dict[str, Any]:
        """Open the socket, exchange hellos, and return the helper hello.

        Raises HaruUnavailable with an actionable message when nothing is
        listening (the normal case before the first start).
        """
        timeout = float(timeout_s if timeout_s is not None else self.timeout_s)
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        try:
            sock.connect((self.host, self.port))
        except OSError as exc:
            sock.close()
            raise HaruUnavailable(
                f"harud is not listening on {self.host}:{self.port} ({exc}). "
                "Start it with `scripts/haru-pilot.sh start` or set app.haru.auto_start: true "
                "and give the helper environment a minute to load.",
                code="haru_unavailable",
            ) from exc
        self._sock = sock
        self._events = queue.Queue()
        self._reader = threading.Thread(target=self._read_loop, name="haru-client-read", daemon=True)
        self._reader.start()
        self._write({"type": "hello", "protocol": PROTOCOL, "app": "ai-os-qt", "version": 1})
        hello = self._wait_for({"hello"}, timeout_s=timeout)
        if not isinstance(hello, dict):
            raise HaruUnavailable("harud sent an invalid hello", code="protocol_error")
        self.hello = hello
        return hello

    # ---------------------------------------------------------------- requests

    def start(
        self,
        card: str | Path,
        reference: str | Path,
        *,
        sample_rate: int = SAMPLE_RATE,
        frame_samples: int = 3200,
        seed: int = 0,
        speak_first: bool = False,
        max_frames: int = 0,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        """Ask the helper to load the model and prefill; wait for ``ready``.

        The helper may take seconds (cold 8-bit load ~3-9 s). The app calls
        this from a worker thread and shows "Loading Haru" meanwhile.
        """
        self.send_start(
            card,
            reference,
            sample_rate=sample_rate,
            frame_samples=frame_samples,
            seed=seed,
            speak_first=speak_first,
            max_frames=max_frames,
        )
        deadline = time.monotonic() + float(timeout_s if timeout_s is not None else self.start_timeout_s)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise HaruUnavailable(
                    f"harud did not become ready within {float(timeout_s if timeout_s is not None else self.start_timeout_s):.0f}s",
                    code="timeout",
                )
            message = self._events.get(timeout=min(remaining, 1.0))
            kind = message.get("type")
            if kind == "ready":
                self._ready = message
                return message
            if kind == "loading":
                continue
            if kind == "error":
                raise self._error_from(message)
            if kind == "frame":
                # A prefill frame before ready is not expected; keep it for
                # the session rather than dropping it.
                self._events.put(message)
                continue
            if kind == "hello":
                continue

    def send_audio(self, samples: np.ndarray | bytes, *, seq: int | None = None) -> int:
        """Send one 3200-sample (or arbitrary-length) float32 block."""
        if isinstance(samples, (bytes, bytearray, memoryview)):
            raw = bytes(samples)
        else:
            raw = np.asarray(samples, dtype=np.float32).reshape(-1).astype("<f4", copy=False).tobytes()
        if seq is None:
            self._seq += 1
            seq = self._seq
        else:
            self._seq = max(self._seq, int(seq))
        payload = {
            "type": "audio",
            "protocol": PROTOCOL,
            "seq": int(seq),
            "sample_rate": SAMPLE_RATE,
            "samples_b64": base64.b64encode(raw).decode("ascii"),
        }
        with self._write_lock:
            if self._sock is None:
                raise HaruCrashed("helper connection is closed", code="haru_crashed")
            try:
                self._sock.sendall(encode_message(payload))
            except OSError as exc:
                raise HaruCrashed(f"could not send audio to harud: {exc}", code="haru_crashed") from exc
        return int(seq)

    def send_start(
        self,
        card: str | Path,
        reference: str | Path,
        *,
        sample_rate: int = SAMPLE_RATE,
        frame_samples: int = 3200,
        seed: int = 0,
        speak_first: bool = False,
        max_frames: int = 0,
    ) -> None:
        """Send a start request without waiting for ready (non-blocking)."""
        self._write({
            "type": "start",
            "protocol": PROTOCOL,
            "card": str(card),
            "reference": str(reference),
            "sample_rate": int(sample_rate),
            "frame_samples": int(frame_samples),
            "seed": int(seed),
            "speak_first": bool(speak_first),
            "max_frames": int(max_frames),
        })

    def barge_in(self, reason: str = "user") -> None:
        self._write({"type": "barge_in", "protocol": PROTOCOL, "reason": str(reason)})

    def stop(self, timeout_s: float = 3.0) -> dict[str, Any] | None:
        """Ask the helper to unload the model; returns the ``stopped`` message."""
        if self._sock is None:
            return None
        self._write({"type": "stop", "protocol": PROTOCOL})
        deadline = time.monotonic() + float(timeout_s)
        while time.monotonic() < deadline:
            try:
                message = self._events.get(timeout=max(0.01, deadline - time.monotonic()))
            except queue.Empty:
                break
            if message.get("type") in ("stopped", "error"):
                if message.get("type") == "error":
                    # A stop failure is not fatal to the app; the socket is
                    # going away either way.
                    self._close()
                    return message
                return message
        return None

    def status(self, timeout_s: float = 3.0) -> dict[str, Any] | None:
        if self._sock is None:
            return None
        self._write({"type": "status", "protocol": PROTOCOL})
        deadline = time.monotonic() + float(timeout_s)
        while time.monotonic() < deadline:
            try:
                message = self._events.get(timeout=max(0.01, deadline - time.monotonic()))
            except queue.Empty:
                break
            if message.get("type") == "status":
                return message
            if message.get("type") == "error":
                return None
            # Frames/status chatter: keep it out of the app's event stream.
            continue
        return None

    def shutdown(self) -> None:
        if self._sock is not None:
            try:
                self._write({"type": "shutdown", "protocol": PROTOCOL})
            except Exception:  # noqa: BLE001 - the process is going away anyway
                pass
        self._close()

    # ---------------------------------------------------------------- events

    def next_event(self, timeout_s: float | None = None) -> dict[str, Any] | None:
        """Next decoded message, or None on timeout. Ends with HaruCrashed if
        the helper died while the app was waiting for something else."""
        if self._sock is None:
            raise HaruCrashed("helper connection is closed", code="haru_crashed")
        try:
            message = self._events.get(timeout=None if timeout_s is None else float(timeout_s))
        except queue.Empty:
            return None
        if message is None:
            raise HaruCrashed("harud exited or closed the connection", code="haru_crashed")
        return message

    def close(self) -> None:
        self._close()

    # ---------------------------------------------------------------- internals

    def _write(self, message: dict[str, Any]) -> None:
        with self._write_lock:
            if self._sock is None:
                raise HaruCrashed("helper connection is closed", code="haru_crashed")
            try:
                self._sock.sendall(encode_message(message))
            except OSError as exc:
                raise HaruCrashed(f"could not talk to harud: {exc}", code="haru_crashed") from exc

    def _wait_for(self, kinds: set[str], timeout_s: float) -> dict[str, Any]:
        deadline = time.monotonic() + float(timeout_s)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise HaruUnavailable(
                    f"timed out waiting for {sorted(kinds)} from harud",
                    code="timeout",
                )
            message = self._events.get(timeout=min(remaining, 1.0))
            if message is None:
                raise HaruCrashed("harud exited during handshake", code="haru_crashed")
            if message.get("type") in kinds:
                return message
            if message.get("type") == "error":
                raise self._error_from(message)

    def _read_loop(self) -> None:
        assert self._sock is not None
        try:
            self._sock.settimeout(None)
            buffer = b""
            while True:
                chunk = self._sock.recv(65536)
                if not chunk:
                    break
                buffer += chunk
                while b"\n" in buffer:
                    line, buffer = buffer.split(b"\n", 1)
                    if not line.strip():
                        continue
                    try:
                        message = decode_line(line)
                    except Exception as exc:  # noqa: BLE001 - surface as a protocol error
                        self._events.put(
                            {"type": "error", "protocol": PROTOCOL, "code": "protocol_error",
                             "message": f"bad helper message: {exc}"}
                        )
                        return
                    self._events.put(message)
        except OSError as exc:
            self._events.put(
                {"type": "error", "protocol": PROTOCOL, "code": "haru_crashed",
                 "message": f"harud connection lost: {exc}"}
            )
        finally:
            self._events.put(None)

    def _error_from(self, message: dict[str, Any]) -> Exception:
        code = str(message.get("code") or "haru_error")
        text = str(message.get("message") or code)
        if code == "resource_guard":
            from .errors import HaruResourceGuard

            return HaruResourceGuard(text, code=code)
        if code in ("haru_crashed", "protocol_error", "timeout"):
            cls = HaruCrashed if code == "haru_crashed" else HaruUnavailable
            return cls(text, code=code, retryable=(code != "haru_crashed"))
        from .errors import HaruSessionError

        return HaruSessionError(text, code=code)

    def _close(self) -> None:
        self._closed = True
        if self._reader is not None and self._reader.is_alive():
            self._reader.join(timeout=1.0)
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass  # already closed or broken; nothing to release
            self._sock = None
        self._events.put(None)