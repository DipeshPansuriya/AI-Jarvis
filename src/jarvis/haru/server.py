"""harud server: one helper thread per connection, one model at a time.

The helper is deliberately single-model and single-session: the pilot runs
one character/voice at a time, and MLX sessions are not safe to share. A
second client while a session is active gets a ``busy`` error instead of
silently sharing weights. The Qt app owns one client; the manual trial uses
its own helper or stops the app first.

Frames are emitted only after the engine produces them; the server never
buffers model audio on behalf of a slow UI (the app's output queue does that,
and reports underruns).
"""

from __future__ import annotations

import base64
import socket
import threading
import time
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np

from .engine import FakeEngine, MlxHaruEngine
from .errors import HaruError
from .protocol import (
    FRAME_SAMPLES,
    PROTOCOL,
    SAMPLE_RATE,
    decode_line,
    encode_message,
)
from .settings import HaruSettings


class EngineFactory(Protocol):
    def __call__(self) -> Any:
        """Build an engine."""


def _log_line(logger, message: str) -> None:
    logger(f"harud: {message}")


LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
REFERENCE_SUFFIXES = frozenset({".wav", ".wave", ".flac", ".mp3", ".m4a", ".ogg", ".aiff", ".aif"})
DEFAULT_IDLE_TIMEOUT_S = 300.0
MAX_LINE_BYTES = 1_000_000  # one audio frame is ~17 KB base64; this is generous
MAX_CONNECTIONS = 8


def check_reference(reference: str, reference_root: str | Path | None) -> str | None:
    """Return an error message when a socket client's reference path is unsafe."""
    path = Path(reference).expanduser()
    if path.suffix.lower() not in REFERENCE_SUFFIXES:
        return f"reference must be an audio file ({', '.join(sorted(REFERENCE_SUFFIXES))})"
    if reference_root is not None:
        root = Path(reference_root).expanduser().resolve()
        resolved = (path if path.is_absolute() else root / path).resolve()
        if resolved != root and root not in resolved.parents:
            return f"reference must be inside {root}"
    return None


class HaruServer:
    def __init__(
        self,
        engine_factory: EngineFactory,
        host: str = "127.0.0.1",
        port: int = 47721,
        logger: Callable[[str], None] | None = None,
        reference_root: str | Path | None = None,
        idle_timeout_s: float = DEFAULT_IDLE_TIMEOUT_S,
        max_connections: int = MAX_CONNECTIONS,
    ) -> None:
        if host not in LOOPBACK_HOSTS:
            raise ValueError(f"harud binds loopback only; refusing host {host!r}")
        self._reference_root = reference_root
        self._idle_timeout_s = float(idle_timeout_s)
        self._max_connections = int(max_connections)
        self._connections = 0
        self._conn_lock = threading.Lock()
        self._factory = engine_factory
        self._host = host
        self._port_requested = int(port)
        self._logger = logger or (lambda message: print(message, file=__import__("sys").stderr, flush=True))
        self._server_sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._active = False
        self._active_lock = threading.Lock()
        self._engine: Any = None
        self._engine_lock = threading.Lock()
        self._frames = 0
        self._started_at = 0.0

    # ---------------------------------------------------------------- lifecycle

    def start(self) -> int:
        """Bind, start the accept loop and return the bound port (0 = ephemeral)."""
        if self._thread is not None and self._thread.is_alive():
            return self.port
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self._host, self._port_requested))
        sock.listen(8)
        sock.settimeout(0.5)
        self._server_sock = sock
        self._port = sock.getsockname()[1]
        self._thread = threading.Thread(target=self._accept_loop, name="harud-accept", daemon=True)
        self._thread.start()
        return self.port

    @property
    def port(self) -> int:
        return int(getattr(self, "_port", self._port_requested))

    def stop(self) -> None:
        self._stop.set()
        if self._server_sock is not None:
            try:
                self._server_sock.close()
            except OSError:
                pass  # already closed or broken; nothing to release
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        with self._engine_lock:
            engine, self._engine = self._engine, None
        if engine is not None:
            try:
                engine.close()
            except Exception:  # noqa: BLE001 - shutdown must not raise
                pass

    def serve_forever(self) -> None:
        """Blocking variant for ``harud`` CLI (start() not called)."""
        self.start()
        while not self._stop.is_set():
            time.sleep(0.2)

    # ---------------------------------------------------------------- internals

    def _accept_loop(self) -> None:
        assert self._server_sock is not None
        while not self._stop.is_set():
            try:
                conn, _addr = self._server_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                if self._stop.is_set():
                    break
                continue
            with self._conn_lock:
                if self._connections >= self._max_connections:
                    over_limit = True
                else:
                    over_limit = False
                    self._connections += 1
            if over_limit:
                conn.close()
                continue
            thread = threading.Thread(target=self._handle_conn_counted, args=(conn,), name="harud-conn", daemon=True)
            thread.start()

    def _handle_conn_counted(self, conn: socket.socket) -> None:
        try:
            self._handle_conn(conn)
        finally:
            with self._conn_lock:
                self._connections -= 1

    def _handle_conn(self, conn: socket.socket) -> None:
        if not self._acquire_active():
            try:
                conn.settimeout(5.0)
                conn.sendall(encode_message({
                    "type": "error",
                    "protocol": PROTOCOL,
                    "code": "busy",
                    "message": "harud already has a session; stop it before starting another",
                    "retryable": True,
                }))
            except OSError:
                pass  # the second client left before reading the refusal
            conn.close()
            return
        try:
            self._serve_connection(conn)
        except Exception as exc:  # noqa: BLE001 - a helper bug must not kill the accept loop
            self._logger(f"connection failed: {type(exc).__name__}: {exc}")
        finally:
            self._release_active()

    def _acquire_active(self) -> bool:
        with self._active_lock:
            if self._active:
                return False
            self._active = True
            return True

    def _release_active(self) -> None:
        with self._active_lock:
            self._active = False

    def _log(self, logger, message: str) -> None:  # noqa: ARG002 - signature kept for symmetry
        _log_line(self._logger, message)

    def _serve_connection(self, conn: socket.socket) -> None:
        conn.settimeout(self._idle_timeout_s)  # a stalled client cannot hold the session
        stream = conn.makefile("rwb")
        self._write(stream, {
            "type": "hello",
            "protocol": PROTOCOL,
            "helper": "harud",
            "version": 1,
            "sample_rate": SAMPLE_RATE,
            "frame_samples": FRAME_SAMPLES,
            "audio": "float32-le-mono-base64",
        })
        engine = None
        try:
            while True:
                raw = stream.readline(MAX_LINE_BYTES + 1)
                if not raw:
                    break
                if len(raw) > MAX_LINE_BYTES and not raw.endswith(b"\n"):
                    self._write(stream, {"type": "error", "protocol": PROTOCOL,
                                        "code": "protocol_error",
                                        "message": "message too long", "retryable": False})
                    break
                if not raw.strip():
                    continue
                try:
                    message = decode_line(raw)
                except Exception as exc:  # noqa: BLE001 - bad client line
                    self._write(stream, {"type": "error", "protocol": PROTOCOL,
                                        "code": "protocol_error", "message": str(exc),
                                        "retryable": False})
                    break
                kind = message.get("type")
                if kind == "hello":
                    # The client's hello is answered by the hello already
                    # sent on accept; ignore the duplicate.
                    continue
                if kind == "shutdown":
                    self._write(stream, {"type": "stopped", "protocol": PROTOCOL})
                    break
                if kind == "stop":
                    if engine is not None:
                        try:
                            engine.close()
                        except Exception:  # noqa: BLE001 - best effort
                            pass
                        engine = None
                    self._write(stream, {"type": "stopped", "protocol": PROTOCOL})
                    break
                if kind == "start":
                    engine = self._start_session(stream, message)
                    if engine is None:
                        break
                    continue
                if kind == "audio":
                    if engine is None:
                        self._write(stream, {"type": "error", "protocol": PROTOCOL,
                                            "code": "protocol_error",
                                            "message": "audio before start", "retryable": False})
                        break
                    self._on_audio(stream, engine, message)
                    continue
                if kind == "barge_in":
                    if engine is None:
                        self._write(stream, {"type": "error", "protocol": PROTOCOL,
                                            "code": "protocol_error",
                                            "message": "barge_in before start", "retryable": False})
                        break
                    engine.barge_in()
                    self._write(stream, {"type": "barge_in_ack", "protocol": PROTOCOL})
                    continue
                if kind == "status":
                    payload = engine.status() if engine is not None else {"state": "idle"}
                    self._write(stream, {"type": "status", "protocol": PROTOCOL, **payload})
                    continue
                self._write(stream, {"type": "error", "protocol": PROTOCOL,
                                    "code": "protocol_error",
                                    "message": f"unknown message type {kind!r}",
                                    "retryable": False})
        except (OSError, ValueError) as exc:
            self._logger(f"connection ended: {exc}")
        finally:
            if engine is not None:
                try:
                    engine.close()
                except Exception:  # noqa: BLE001 - best effort
                    pass
            try:
                stream.close()
            except Exception:  # noqa: BLE001 - best effort
                pass
            try:
                conn.close()
            except OSError:
                pass  # already closed or broken; nothing to release

    def _start_session(self, stream, message: dict) -> Any:
        card = str(message.get("card") or "")
        reference = str(message.get("reference") or "")
        try:
            sample_rate = int(message.get("sample_rate") or SAMPLE_RATE)
            frame_samples = int(message.get("frame_samples") or FRAME_SAMPLES)
        except (TypeError, ValueError):
            self._write(stream, {"type": "error", "protocol": PROTOCOL,
                                "code": "config_invalid",
                                "message": "sample_rate and frame_samples must be integers",
                                "retryable": False})
            return None
        if sample_rate != SAMPLE_RATE or frame_samples != FRAME_SAMPLES:
            self._write(stream, {"type": "error", "protocol": PROTOCOL,
                                "code": "config_invalid",
                                "message": f"Haru requires {SAMPLE_RATE} Hz / {FRAME_SAMPLES} samples, "
                                f"got {sample_rate}/{frame_samples}",
                                "retryable": False})
            return None
        if not card.strip():
            self._write(stream, {"type": "error", "protocol": PROTOCOL,
                                "code": "config_invalid", "message": "empty character card",
                                "retryable": False})
            return None
        if not reference:
            self._write(stream, {"type": "error", "protocol": PROTOCOL,
                                "code": "config_invalid", "message": "empty reference clip",
                                "retryable": False})
            return None
        bad_reference = check_reference(reference, self._reference_root)
        if bad_reference:
            self._write(stream, {"type": "error", "protocol": PROTOCOL,
                                "code": "config_invalid", "message": bad_reference,
                                "retryable": False})
            return None
        self._write(stream, {"type": "loading", "protocol": PROTOCOL, "stage": "load"})
        engine = None
        try:
            engine = self._factory()
            load = engine.load()
            self._write(stream, {"type": "loading", "protocol": PROTOCOL, "stage": "prefill"})
            first = engine.begin(card, reference)
            self._frames = 0
            self._started_at = time.monotonic()
            ready = {
                "type": "ready",
                "protocol": PROTOCOL,
                "load_ms": round(float(load.load_ms), 1),
                "rss_mb": round(float(load.rss_mb), 1),
                "peak_mb": round(float(load.peak_mb), 1),
                "model": str(getattr(engine, "model_dir", "")),
                "loader": str(getattr(engine, "loader", "")),
                "first_text": str(first.text or ""),
                "first_audio_b64": base64.b64encode(
                    np.asarray(first.audio, dtype=np.float32).tobytes()
                ).decode("ascii"),
                "first_rms": float(first.rms),
                "first_peak": float(first.peak),
                "first_index": int(first.index),
            }
            self._write(stream, ready)
            # The prefill frame is a normal frame; the app plays it after ready.
            self._write_frame(stream, engine, first.audio, first.text, seq=0,
                              index=first.index, step_ms=0.0, done=False, rss_mb=ready["rss_mb"],
                              peak_mb=ready["peak_mb"], first=True)
            return engine
        except HaruError as exc:
            self._write(stream, {"type": "error", "protocol": PROTOCOL, "code": exc.code,
                                "message": str(exc), "retryable": bool(exc.retryable)})
            if engine is not None:
                try:
                    engine.close()
                except Exception:  # noqa: BLE001 - best effort
                    pass
            return None
        except Exception as exc:  # noqa: BLE001 - convert model crashes to a clean error
            self._write(stream, {"type": "error", "protocol": PROTOCOL,
                                "code": "model_unavailable",
                                "message": f"Haru failed to start: {type(exc).__name__}: {exc}",
                                "retryable": True})
            if engine is not None:
                try:
                    engine.close()
                except Exception:  # noqa: BLE001 - best effort
                    pass
            return None

    def _on_audio(self, stream, engine, message: dict) -> None:
        try:
            import base64

            raw = base64.b64decode(str(message.get("samples_b64") or ""), validate=True)
            if len(raw) % 4 != 0:
                raise ValueError("audio payload is not a multiple of 4 bytes")
            samples = np.frombuffer(raw, dtype="<f4").astype(np.float32).reshape(-1)
            if samples.size == 0:
                return
            if samples.size > SAMPLE_RATE * 2:  # 2 s per message; the app sends 133 ms
                raise ValueError("audio message longer than 2 s")
            frames = engine.feed(samples)
        except Exception as exc:  # noqa: BLE001 - bad audio is a client error
            self._write(stream, {"type": "error", "protocol": PROTOCOL,
                                "code": "protocol_error",
                                "message": f"bad audio: {exc}", "retryable": False})
            return
        status = engine.status()
        for frame in frames:
            self._frames += 1
            self._write_frame(stream, engine, frame.audio, frame.text, seq=int(message.get("seq", -1)),
                              index=frame.index, step_ms=frame.step_ms, done=frame.done,
                              rss_mb=status.get("rss_mb"), peak_mb=status.get("peak_mb"))

    def _write_frame(self, stream, engine, audio, text, *, seq, index, step_ms, done,
                     rss_mb, peak_mb, first: bool = False) -> None:
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        rms = float(np.sqrt(np.mean(audio * audio))) if audio.size else 0.0
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        message = {
            "type": "frame",
            "protocol": PROTOCOL,
            "seq": int(seq),
            "index": int(index),
            "text": str(text or ""),
            "audio_b64": base64.b64encode(audio.astype("<f4", copy=False).tobytes()).decode("ascii"),
            "rms": round(rms, 6),
            "peak": round(peak, 6),
            "step_ms": round(float(step_ms), 1),
            "done": bool(done),
            "rss_mb": round(float(rss_mb or 0.0), 1),
            "peak_mb": round(float(peak_mb or 0.0), 1),
        }
        if first:
            message["first"] = True
        self._write(stream, message)

    def _write(self, stream, message: dict) -> None:
        stream.write(encode_message(message))
        stream.flush()


def make_engine_factory(settings: HaruSettings) -> EngineFactory:
    """Build the factory used by the CLI / app (real MLX engine)."""
    model_dir = settings.model_path
    if not model_dir.is_dir():
        raise FileNotFoundError(f"model directory not found: {model_dir}")

    def factory() -> MlxHaruEngine:
        return MlxHaruEngine(
            model_dir=model_dir,
            loader=settings.loader,
            quantize=settings.quantize,
            seed=settings.seed,
            speak_first=settings.speak_first,
            max_frames=settings.max_frames,
            haru_mlx_path=settings.haru_mlx_path or None,
            max_process_rss_mb=settings.max_process_rss_mb,
        )

    return factory


def fake_engine_factory() -> EngineFactory:
    """Factory for tests/manual runs without MLX or a model."""

    def factory() -> FakeEngine:
        return FakeEngine()

    return factory