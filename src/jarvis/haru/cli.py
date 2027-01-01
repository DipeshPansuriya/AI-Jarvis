"""``harud`` command line: serve, preflight, offline trial, fetch, doctor.

The helper is intentionally a standalone process:

    python -m jarvis.haru serve --model ... --reference ... --card ...

    python -m jarvis.haru preflight --model ...        # load only, print RSS/peak
    python -m jarvis.haru trial --user clip.wav --out reply.wav
    python -m jarvis.haru fetch --dest ~/.cache/haru/Haru-4B-mlx-8bit
    python -m jarvis.haru doctor --model ...

``trial`` runs the real protocol end-to-end against an in-process helper
(on an ephemeral loopback port) with a WAV as the user turn. It writes the
model audio to a WAV and prints frame/step/RTF/first-audio metrics. It is
offline: it measures the helper's compute and the wire, not device clock or
Bluetooth latency. The live pilot measures those in the Qt app.
"""

from __future__ import annotations

import argparse
import json
import signal
import statistics
import sys
import time
import wave
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .client import HaruClient
from .engine import MlxHaruEngine
from .errors import HaruError
from .protocol import FRAME_SAMPLES, SAMPLE_RATE
from .server import HaruServer, make_engine_factory
from .settings import HaruSettings, fetch_model, settings_from_config
from .session import HaruSession, HaruState


def _settings(args: argparse.Namespace) -> HaruSettings:
    return HaruSettings(
        enabled=True,
        model_dir=args.model,
        reference=args.reference,
        card=args.card,
        host=args.host,
        port=args.port,
        loader=args.loader,
        quantize=args.quantize,
        seed=args.seed,
        speak_first=bool(args.speak_first),
        max_frames=args.max_frames,
        haru_mlx_path=args.haru_mlx_path,
        max_process_rss_mb=args.max_rss_mb,
    )


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", default="", help="Haru checkpoint directory")
    parser.add_argument("--reference", default="", help="3-180 s mono voice reference wav")
    parser.add_argument("--card", default="", help="character card txt")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=47721)
    parser.add_argument("--loader", choices=("eightbit", "official"), default="eightbit")
    parser.add_argument("--quantize", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--speak-first", action="store_true")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--haru-mlx-path", default="")
    parser.add_argument("--max-rss-mb", type=int, default=9000)


def _log(message: str) -> None:
    print(f"harud {time.strftime('%H:%M:%S')}: {message}", file=sys.stderr, flush=True)


def cmd_serve(args: argparse.Namespace) -> int:
    settings = _settings(args)
    if args.fake:
        from .server import fake_engine_factory

        factory = fake_engine_factory()
        _log("fake engine mode (no model)")
        server = HaruServer(factory, host=settings.host, port=settings.port, logger=_log)
        port = server.start()
        _log(f"listening on {settings.host}:{port} (fake engine)")
        print(json.dumps({"type": "listening", "host": settings.host, "port": port,
                         "fake": True}), flush=True)
        stop = {"flag": False}

        def _handle(_signum, _frame) -> None:
            stop["flag"] = True

        signal.signal(signal.SIGINT, _handle)
        signal.signal(signal.SIGTERM, _handle)
        try:
            while not stop["flag"]:
                time.sleep(0.2)
        finally:
            server.stop()
        return 0
    problems = settings.problems()
    if problems:
        print("harud: " + "; ".join(problems), file=sys.stderr)
        return 2
    if not settings.card_path.is_file():
        print(f"harud: card not found: {settings.card_path}", file=sys.stderr)
        return 2
    if not settings.reference_path.is_file():
        print(f"harud: reference not found: {settings.reference_path}", file=sys.stderr)
        return 2
    factory = make_engine_factory(settings)
    server = HaruServer(
        factory,
        host=settings.host,
        port=settings.port,
        logger=_log,
        reference_root=settings.reference_path.parent,
    )
    port = server.start()
    _log(f"listening on {settings.host}:{port} (model={settings.model_path}, loader={settings.loader})")
    print(json.dumps({"type": "listening", "host": settings.host, "port": port,
                     "model": str(settings.model_path), "loader": settings.loader}), flush=True)

    stop = {"flag": False}

    def _handle(_signum, _frame) -> None:
        stop["flag"] = True

    signal.signal(signal.SIGINT, _handle)
    signal.signal(signal.SIGTERM, _handle)
    try:
        while not stop["flag"]:
            time.sleep(0.2)
    finally:
        server.stop()
        _log("stopped")
    return 0


def cmd_preflight(args: argparse.Namespace) -> int:
    settings = _settings(args)
    problems = settings.problems()
    if problems:
        print(json.dumps({"ok": False, "problems": problems}))
        return 2
    engine = MlxHaruEngine(
        model_dir=settings.model_path,
        loader=settings.loader,
        quantize=settings.quantize,
        seed=settings.seed,
        speak_first=settings.speak_first,
        max_frames=settings.max_frames,
        haru_mlx_path=settings.haru_mlx_path or None,
        max_process_rss_mb=settings.max_process_rss_mb,
    )
    try:
        info = engine.load()
    except HaruError as exc:
        print(json.dumps({"ok": False, "code": exc.code, "message": str(exc)}))
        return 1
    finally:
        engine.close()
    print(json.dumps({
        "ok": True,
        "load_ms": round(info.load_ms, 1),
        "rss_mb": round(info.rss_mb, 1),
        "peak_mb": round(info.peak_mb, 1),
        "model": str(settings.model_path),
        "loader": settings.loader,
    }))
    return 0


def _read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    """Read a mono 16/32-bit PCM (or float32) wav into (float32, sample_rate)."""
    with wave.open(str(path), "rb") as wav:
        channels = wav.getnchannels()
        width = wav.getsampwidth()
        rate = wav.getframerate()
        frames = wav.getnframes()
        raw = wav.readframes(frames)
    if channels != 1:
        raise ValueError(f"{path}: expected mono, got {channels} channel(s)")
    if width == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        # Python's wave cannot tell int32 from float32; prefer soundfile when
        # present, otherwise assume int32.
        try:
            import soundfile as sf

            data, _ = sf.read(str(path), dtype="float32", always_2d=False)
            return np.asarray(data, dtype=np.float32).reshape(-1), rate
        except Exception:  # noqa: BLE001 - fall back to int32
            data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif width == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 3:
        try:
            import soundfile as sf

            data, _ = sf.read(str(path), dtype="float32", always_2d=False)
            return np.asarray(data, dtype=np.float32).reshape(-1), rate
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"{path}: 24-bit wav needs soundfile: {exc}") from exc
    else:
        raise ValueError(f"{path}: unsupported sample width {width}")
    return np.asarray(data, dtype=np.float32).reshape(-1), rate


def _write_wav(path: str | Path, samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> None:
    samples = np.asarray(samples, dtype=np.float32)
    samples = np.clip(samples, -1.0, 1.0)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes((samples * 32767.0).astype("<i2").tobytes())


def _trial_ok(errors: list[str], received_frames: int, audio_blocks: list[np.ndarray]) -> bool:
    """A voice trial is ok only if the helper sent frames *and* model audio.

    Frames alone are not enough: a silent/broken helper would otherwise report
    ok=true and we would write a 0-frame wav to --out.
    """
    if errors or received_frames <= 0:
        return False
    return bool(audio_blocks) and sum(len(block) for block in audio_blocks) > 0


def cmd_trial(args: argparse.Namespace) -> int:
    """Run a real helper/client/session exchange with a WAV user turn."""
    card = args.card
    reference = args.reference
    if args.fake:
        from .server import fake_engine_factory

        factory = fake_engine_factory()
        settings = None
        card = "fake card"
        reference = "fake-reference.wav"
    else:
        settings = _settings(args)
        problems = settings.problems()
        if problems:
            print("harud trial: " + "; ".join(problems), file=sys.stderr)
            return 2
        factory = make_engine_factory(settings)
    try:
        user, user_rate = _read_wav(args.user)
    except (ValueError, EOFError, OSError) as exc:
        # A bad/missing/stereo user wav is a CLI usage error, not a traceback:
        # the trial's output is JSON so the app/script can branch on it.
        print(json.dumps({"ok": False, "code": "bad_user_wav", "message": str(exc)}))
        return 2
    if user_rate != SAMPLE_RATE:
        from .audio import resample_linear

        user = resample_linear(user, user_rate, SAMPLE_RATE)
    if user.size == 0:
        print("harud trial: empty user audio", file=sys.stderr)
        return 2
    server = HaruServer(factory, host="127.0.0.1", port=0, logger=_log)
    port = server.start()
    texts: list[str] = []
    audio_blocks: list[np.ndarray] = []
    steps: list[float] = []
    states: list[str] = []
    errors: list[str] = []

    def on_text(text: str) -> None:
        if text:
            texts.append(text)

    def on_audio(audio: np.ndarray) -> None:
        audio_blocks.append(np.asarray(audio, dtype=np.float32))

    client = HaruClient(port=port, timeout_s=5.0, start_timeout_s=max(30.0, args.timeout))
    try:
        client.connect()
        session = HaruSession(
            client,
            on_text=on_text,
            on_audio=on_audio,
            on_state=lambda state: states.append(state.value),
            on_error=lambda code, message: errors.append(f"{code}: {message}"),
            on_frame=lambda frame: steps.append(float(frame.get("step_ms") or 0.0)),
            max_outstanding_frames=100000,
            max_input_seconds=3600,
            max_process_rss_mb=args.max_rss_mb,
        )
        session.begin(card, reference)
        # Wait for LISTENING (ready) before feeding; the model is one frame
        # ahead, so the first input frame starts after prefill.
        deadline = time.monotonic() + args.timeout
        while session.state is HaruState.STARTING and time.monotonic() < deadline:
            session.pump(timeout_s=0.05)
        if session.state not in (HaruState.LISTENING, HaruState.SPEAKING):
            print(json.dumps({"ok": False, "state": session.state.value,
                             "error": session.metrics.last_error}))
            return 1
        started = time.monotonic()
        step = max(0.001, float(args.feed_interval_s))
        for offset in range(0, len(user), FRAME_SAMPLES):
            chunk = user[offset:offset + FRAME_SAMPLES]
            if chunk.size < FRAME_SAMPLES:
                chunk = np.pad(chunk, (0, FRAME_SAMPLES - chunk.size))
            session.push_audio(chunk)
            if args.barge_in_at_s > 0 and time.monotonic() - started >= args.barge_in_at_s:
                session.barge_in("trial")
            session.pump(timeout_s=0.02)
            if args.feed_interval_s > 0:
                time.sleep(min(step, 0.02))
        # Drain until the model is idle/error or the trial cap; the helper
        # keeps going while there is no input, so cap by wall time.
        drain_deadline = time.monotonic() + max(2.0, args.tail_s)
        while time.monotonic() < drain_deadline:
            session.pump(timeout_s=0.05)
            if session.state is HaruState.ERROR:
                break
        metrics = session.metrics.as_dict()
        metrics.update({
            "user_seconds": round(len(user) / SAMPLE_RATE, 3),
            "output_seconds": round(sum(len(b) for b in audio_blocks) / SAMPLE_RATE, 3),
            "text": "".join(texts)[:2000],
            "step_p50_ms": round(statistics.median(steps), 1) if steps else None,
            "step_p95_ms": (
                round(sorted(steps)[min(len(steps) - 1, int(len(steps) * 0.95))], 1) if steps else None
            ),
            "rtf": round((sum(steps) / 1000.0) / max(1e-6, len(user) / SAMPLE_RATE), 3) if steps else None,
        })
        if args.out:
            if audio_blocks:
                try:
                    _write_wav(args.out, np.concatenate(audio_blocks))
                    metrics["out"] = str(args.out)
                except OSError as exc:
                    errors.append(f"could not write {args.out}: {exc}")
            else:
                # Nothing usable to write; ok=false below reports it.
                metrics["out"] = None
        if not audio_blocks or sum(len(block) for block in audio_blocks) == 0:
            # Defense in depth: the protocol rejects 0-sample frames, but an
            # older/foreign helper could still drop audio silently.
            errors.append("the helper produced no audio frames")
        ok = _trial_ok(errors, session.metrics.received_frames, audio_blocks)
        if errors:
            metrics["errors"] = errors
        # Accept the post-ready number for the <3 s criterion; the
        # pre-ready number is reported separately so a cold load is visible.
        after_ready = metrics.get("first_audio_after_ready_s")
        first_audio = after_ready if after_ready is not None else metrics.get("first_audio_s")
        if args.max_first_audio_s and first_audio is not None:
            ok = ok and first_audio <= args.max_first_audio_s
        if args.max_step_p95_ms and metrics["step_p95_ms"] is not None:
            ok = ok and metrics["step_p95_ms"] <= args.max_step_p95_ms
        print(json.dumps({"ok": bool(ok), "state": session.state.value, **metrics}))
        return 0 if ok else 1
    except HaruError as exc:
        print(json.dumps({"ok": False, "code": exc.code, "message": str(exc)}))
        return 1
    finally:
        try:
            session.stop()
        except Exception:  # noqa: BLE001 - trial teardown
            pass
        server.stop()
        client.close()


def cmd_fetch(args: argparse.Namespace) -> int:
    try:
        path = fetch_model(repo_id=args.repo, destination=args.dest, token=args.token)
    except HaruError as exc:
        print(f"harud fetch: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"ok": True, "path": str(path)}))
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    checks: dict[str, Any] = {}
    if args.model:
        model = Path(args.model)
        checks["model_dir"] = model.is_dir()
        if model.is_dir():
            checks["has_config_json"] = (model / "config.json").is_file()
            checks["has_safetensors"] = any(model.glob("*.safetensors"))
            checks["has_8bit_loader"] = (model / "load_haru_8bit.py").is_file()
    checks["python"] = sys.executable
    try:
        import mlx.core as mx  # noqa: F401

        checks["mlx"] = True
    except Exception:  # noqa: BLE001
        checks["mlx"] = False
    try:
        import haru_mlx  # noqa: F401

        checks["haru_mlx"] = True
    except Exception:  # noqa: BLE001
        checks["haru_mlx"] = False
    if args.port:
        from .splash import _port_open

        checks["helper_port_open"] = _port_open(int(args.port))
    print(json.dumps({"ok": all(bool(v) for k, v in checks.items() if k != "python"), **checks}, indent=2))
    return 0 if all(bool(v) for k, v in checks.items() if k != "python") else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="harud", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="run the helper socket server")
    _add_common(serve)
    serve.add_argument("--fake", action="store_true", help="use the in-process fake engine (no model)")
    serve.set_defaults(func=cmd_serve)

    pre = sub.add_parser("preflight", help="load the model and print memory")
    _add_common(pre)
    pre.set_defaults(func=cmd_preflight)

    trial = sub.add_parser("trial", help="offline protocol/audio trial with a wav user turn")
    _add_common(trial)
    trial.add_argument("--user", required=True, help="user wav to feed (not the reference)")
    trial.add_argument("--out", default="", help="write the model audio here")
    trial.add_argument("--timeout", type=float, default=120.0)
    trial.add_argument("--tail-s", type=float, default=8.0)
    trial.add_argument("--feed-interval-s", type=float, default=0.0,
                       help="sleep between input frames (0 = as fast as possible)")
    trial.add_argument("--barge-in-at-s", type=float, default=0.0)
    trial.add_argument("--fake", action="store_true", help="use the in-process fake engine (no model)")
    trial.add_argument("--max-first-audio-s", type=float, default=0.0,
                       help="fail if first audio is later than this (0 = no limit)")
    trial.add_argument("--max-step-p95-ms", type=float, default=0.0)
    trial.set_defaults(func=cmd_trial)

    fetch = sub.add_parser("fetch", help="download the 8-bit MLX conversion")
    fetch.add_argument("--repo", default="nano16/Haru-4B-mlx-8bit")
    fetch.add_argument("--dest", default="")
    fetch.add_argument("--token", default=None)
    fetch.set_defaults(func=cmd_fetch)

    doctor = sub.add_parser("doctor", help="check model/deps/port")
    doctor.add_argument("--model", default="")
    doctor.add_argument("--port", type=int, default=0)
    doctor.set_defaults(func=cmd_doctor)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())