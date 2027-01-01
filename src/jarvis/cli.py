"""Jarvis CLI.

  jarvis stages                          list registered stages per slot
  jarvis run --config ... [--profile P] [--mode file|mic]
             [--input in.wav] [--output out/reply.wav] [--duration N]
  jarvis doctor [--config F] [--json]   full preflight table (mic, models, LLM, ffmpeg, disk, keys)
  jarvis doctor mic [--request] [--json]
             microphone permission: TCC state, responsible binary, device probe
  jarvis desktop [--config ...] [--voice-log out/voice.log]
             native Tkinter app: chat, mic, wake word, editable settings
  jarvis ui [--config ...] [--host 127.0.0.1] [--port 28700]
             optional web dashboard (dev tool; the app does not use it)
  jarvis email setup [--config ...] [--host H] [--port N] [--username U]
             [--password-env NAME] [--check-only] [--yes]
  jarvis teams [options] <command>       manage AI-agent teams / run team tasks
             (list|create|show|add-member|remove-member|set-role|run-task; see
             `jarvis teams help`)
  jarvis audit verify [PATH ...]          check the hash chain of the audit logs
             (default: system + teams; reports the first broken line)
  jarvis skills|presets|init|schedule|eval   platform commands (see cli_platform.py)
  jarvis mcp list|test                       MCP client servers (see cli_mcp.py; default OFF)
  jarvis tasks list|add|done|snooze|delete|export   your to-do list (see cli_tasks.py)
  jarvis phone pair|devices|revoke           phone dashboard pairing (see cli_phone.py; default OFF)

Failure contract (QA BUG-2): stage errors (any StageError subclass),
config errors and bad input wavs print a clean one-line "error: ..."
message and exit 1. Raw tracebacks never reach the user.
"""

import argparse
import copy
import json
import os
import subprocess
import sys
import time
import wave
from pathlib import Path

from . import cli_audit, cli_heard, cli_learning, cli_mcp, cli_phone, cli_tasks, cli_platform, cli_secrets, cli_service, cli_update, email_setup, teams_cli
from . import cli_system  # row 2401 K5
from .config import ConfigError, JarvisConfig
from .pipeline import VoicePipeline
from .stages import REGISTRIES
from .stages.base import StageError


def _cmd_stages(_args) -> int:
    for stage in ("wake", "vad", "stt", "llm", "tts"):
        names = ", ".join(sorted(REGISTRIES[stage]))
        print(f"{stage}: {names}")
    return 0


def _apply_duration_override(cfg: JarvisConfig, mode: str, duration_s: float | None) -> JarvisConfig:
    """Mic mode: --duration N overrides the mic listen window.

        Push-to-talk: wake.push_to_talk.duration_s (records exactly N seconds).
        Wake-word mode: wake.wake_word.max_listen_s (how long to listen for the
        wake word). Other modes: untouched."""
    if mode != "mic" or duration_s is None:
        return cfg
    raw = copy.deepcopy(cfg.raw)
    if raw.get("wake", {}).get("wake_word", {}).get("enabled"):
        raw.setdefault("wake", {}).setdefault("wake_word", {})["max_listen_s"] = float(duration_s)
    else:
        raw.setdefault("wake", {}).setdefault("push_to_talk", {})["duration_s"] = float(duration_s)
    return JarvisConfig.from_dict(raw, cfg.path)


def _cmd_run(args) -> int:
    cfg = JarvisConfig.load(args.config)
    cfg = _apply_duration_override(cfg, args.mode, args.duration)
    profile_name = args.profile or cfg.raw["llm"].get("active_profile")
    pipe = VoicePipeline.from_config(cfg, llm_profile=profile_name)

    out = Path(args.output) if args.output else Path("out/reply.wav")
    if args.mode == "mic":
        result = pipe.run_mic(out)
    else:
        if not args.input:
            print("error: --mode file needs --input in.wav", file=sys.stderr)
            return 2
        result = pipe.run_file(args.input, out)

    print(f"transcript: {result.transcript_text}")
    print(f"reply ({result.llm_profile}): {result.reply_text}")
    print(f"audio: {result.output_path}")
    return 0


def _cmd_ui(args) -> int:
    # Imported here so `jarvis stages` / `jarvis run` never pay for the
    # web stack, and so a broken UI module cannot break the voice CLI.
    from .webui import run_ui

    return run_ui(host=args.host, port=args.port, config_path=args.config)


def _configured_mic(config_path) -> dict:
    """The microphone and fallbacks from the config; a broken config still checks the default one."""
    from . import mic

    try:
        ptt = JarvisConfig.load(config_path).raw.get("wake", {}).get("push_to_talk", {})
    except Exception as exc:  # noqa: BLE001 - this command is for when things are broken
        print(f"warning: config not read ({type(exc).__name__}); checking the default microphone",
              file=sys.stderr)
        return {}
    return {"device": mic.normalize_device(ptt.get("device")), "device_fallback": ptt.get("device_fallback")}


def _cmd_doctor(args) -> int:
    from . import doctor

    if getattr(args, "doctor_cmd", None) == "mic":
        payload = doctor.run_mic_check(request=args.request, timeout_s=args.timeout,
                                       **_configured_mic(getattr(args, "config", "config/jarvis.yaml")))
        if args.json:
            print(doctor.dumps(payload))
        else:
            for line in doctor.format_report(payload):
                print(line)
        return 0
    cfg = JarvisConfig.load(args.config)
    checks = doctor.run_full_check(cfg, mic_signal=doctor.mic_signal_probe)
    if args.json:
        print(doctor.dumps(doctor.checks_payload(checks)))
    else:
        for line in doctor.format_table(checks):
            print(line)
    return doctor.overall_exit_code(checks)


def _cmd_desktop(args) -> int:
    """Native window: Qt when PySide6 imports, else the Tk implementation."""
    ui = getattr(args, "ui", "auto") or "auto"
    forwarded = [
        "--config", args.config,
        *(["--voice-log", args.voice_log] if args.voice_log else []),
        *(["--app-log", args.app_log] if args.app_log else []),
        *(["--no-wake"] if args.no_wake else []),
    ]

    if ui in ("auto", "qt"):
        try:
            from . import desktop_qt  # imported here: never a cost for other commands

            ok, reason = desktop_qt.qt_available()
        except Exception as exc:  # noqa: BLE001 - a broken wheel is a fallback, not a crash
            ok, reason = False, f"{type(exc).__name__}: {exc}"
        if ok:
            qt_argv = forwarded + (["--tray"] if getattr(args, "tray", False) else [])
            return desktop_qt.main(qt_argv)
        if ui == "qt":
            print(
                f"error: the Qt desktop needs PySide6, which is not usable here ({reason}). "
                "Install it with: uv pip install PySide6  (or run with --ui tk).",
                file=sys.stderr,
            )
            return 1
        # The fallback is deliberate and logged: a missing wheel must not make
        # `jarvis desktop` fail when Tk is available.
        print(f"jarvis desktop: PySide6 unavailable ({reason}); using the Tk UI", file=sys.stderr)
        try:
            from .native_common import AppLog

            AppLog(args.app_log).write(
                f"desktop: PySide6 unavailable ({reason}); fell back to the Tk UI"
            )
        except Exception:  # noqa: BLE001 - logging must never block the fallback
            pass

    from .desktop import main as tk_main

    return tk_main(forwarded)


def _cmd_email(args) -> int:
    if args.email_cmd == "setup":
        if args.check_only:
            return email_setup.run_check(config_path=args.config)
        return email_setup.run_setup(
            config_path=args.config,
            write_path=args.write,
            host=args.host,
            port=args.port,
            username=args.username,
            password_env=args.password_env,
            mailbox=args.mailbox,
            check=not args.no_check,
            assume_yes=args.yes,
        )
    print(f"error: unknown email command {args.email_cmd!r}", file=sys.stderr)
    return 2


def _cmd_research(args) -> int:
    from . import research

    sources: list[str] = []
    roots: list[str] = []
    for item in args.source or ["local"]:
        if item.startswith("local:"):
            sources.append("local")
            roots.append(item.split(":", 1)[1])
        elif item == "web":
            sources.append("web")
        else:
            # A bare local path is accepted for convenience.
            sources.append("local")
            roots.append(item)
    if not sources:
        sources = ["local"]
    result = research.run_research(
        args.question,
        sources=tuple(dict.fromkeys(sources)),
        local_roots=roots or args.local_root,
        max_docs=args.max_docs,
        max_claims=args.max_claims,
    )
    if args.out:
        Path(args.out).expanduser().write_text(result.render_markdown(), encoding="utf-8")
    if args.json:
        print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(result.render_markdown())
    if result.status == "blocked":
        print("error: blocked — no usable evidence; see source errors above", file=sys.stderr)
        return 2
    if result.status == "partial":
        print("warning: partial — some claims are unverified; see findings", file=sys.stderr)
    return 0


def _cmd_agents(args) -> int:
    from .agents import BackgroundAgentManager, EchoRunner

    if args.agents_cmd == "run":
        manager = BackgroundAgentManager(args.db, auto_resume=False)
        try:
            task_id = manager.submit(
                args.prompt, name=args.name, steps=args.steps, start=False
            )
        finally:
            manager.close()
        # Detached worker: the queueing process exits, the task keeps
        # running and checkpoints to the same SQLite file.
        log_path = Path(str(args.db) + ".worker.log")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        repo_src = str(Path(__file__).resolve().parents[1] / "src")
        env["PYTHONPATH"] = repo_src + os.pathsep + env.get("PYTHONPATH", "")
        with log_path.open("ab") as log_file:
            subprocess.Popen(  # noqa: S603 - fixed argv, db/prompt from user
                [
                    sys.executable,
                    "-m",
                    "jarvis.cli",
                    "agents",
                    "worker",
                    task_id,
                    "--db",
                    args.db,
                ],
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
                env=env,
            )
        print(task_id)
        return 0

    manager = BackgroundAgentManager(args.db, EchoRunner())
    try:
        if args.agents_cmd == "list":
            rows = manager.list_tasks(limit=args.limit)
            if not rows:
                print("no tasks")
                return 0
            for row in rows:
                print(
                    f"{row['id']}  {row['status']:<10} {row['completed_steps']}/{row['total_steps']}"
                    f"  {row['name']}"
                    + (f"  — {row['error']}" if row.get("error") else "")
                )
            return 0
        if args.agents_cmd == "status":
            status = manager.status(args.task_id)
            if status is None:
                print(f"error: unknown task {args.task_id}", file=sys.stderr)
                return 1
            print(json.dumps(status, indent=2, default=str))
            return 0
        if args.agents_cmd == "cancel":
            cancelled = manager.cancel(args.task_id)
            print("cancelled" if cancelled else "not running (already finished or unknown)")
            return 0 if cancelled else 1
        if args.agents_cmd == "resume":
            manager.resume(args.task_id)
            print(f"resumed {args.task_id}")
            return 0
        if args.agents_cmd == "worker":
            # Detached supervisor: stay alive until the task reaches a terminal
            # state so checkpoints/threads are not cut off by interpreter exit.
            manager.resume(args.task_id)
            deadline = time.monotonic() + 3600
            while time.monotonic() < deadline:
                status = manager.status(args.task_id)
                if status and status["status"] in ("completed", "failed", "cancelled"):
                    print(json.dumps(status, indent=2, default=str))
                    return 0 if status["status"] == "completed" else 1
                time.sleep(0.2)
            print(f"error: timed out waiting for {args.task_id}", file=sys.stderr)
            return 1
        print("error: unknown agents command", file=sys.stderr)
        return 2
    finally:
        manager.close()


def _cmd_files(args) -> int:
    from .file_intelligence import (
        DocumentError,
        answer_question,
        extract_facts,
        read_document,
        summarize_document,
    )

    try:
        document = read_document(args.path)
    except DocumentError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.files_cmd == "summarize":
        summary = summarize_document(document, None, max_sentences=args.sentences)
        print(summary.text)
        print("\nKey points:")
        for point in summary.key_points:
            print(f"- {point}")
        print(f"\nmethod: {summary.method} · pages: {document.page_count} · chars: {document.char_count}")
        return 0
    if args.files_cmd == "qa":
        answer = answer_question(document, " ".join(args.question), None)
        print(f"Q: {answer.question}")
        print(f"A: {answer.answer}")
        print(f"method: {answer.method} · confidence: {answer.confidence:.2f}")
        if answer.note:
            print(f"note: {answer.note}")
        for item in answer.evidence:
            print(f"- [{item.chunk_id}] score {item.score:.3f}: {item.text[:300]}")
        return 0
    if args.files_cmd == "facts":
        facts = extract_facts(document, limit=args.limit)
        if not facts:
            print("no numeric/date/definition facts found")
            return 0
        for fact in facts:
            print(f"[{fact.reason}] {fact.text}")
        return 0
    print("error: unknown files command", file=sys.stderr)
    return 2


def _cmd_clipboard(args) -> int:
    from dataclasses import asdict

    from .clipboard import (
        ClipboardError,
        ClipboardOffer,
        offer_clipboard,
        read_clipboard,
        transform_clipboard,
    )

    try:
        if args.text == "-":
            text = sys.stdin.read()
            source_chars = len(text)
        elif args.text:
            text = Path(args.text).expanduser().read_text(encoding="utf-8", errors="replace")
            source_chars = len(text)
        else:
            clipboard = read_clipboard(max_chars=args.max_chars)
            text = clipboard.text
            source_chars = clipboard.char_count
        if not args.action:
            if args.text or args.text == "-":
                offer = ClipboardOffer(
                    char_count=source_chars,
                    line_count=len(text.splitlines()),
                    preview=text[:300],
                    truncated=len(text) > args.max_chars,
                )
            else:
                offer = offer_clipboard(max_chars=args.max_chars)
            print(
                f"clipboard: {offer.char_count} chars, {offer.line_count} lines"
                f"{' (truncated)' if offer.truncated else ''}\n"
                f"preview: {offer.preview!r}\n"
                f"actions: {', '.join(offer.actions)}"
            )
            if args.json:
                print(asdict(offer))
            return 0
        result = transform_clipboard(
            text,
            args.action,
            target_language=args.target,
        )
        if args.json:
            print(json.dumps(asdict(result), indent=2, ensure_ascii=False))
        else:
            print(result.output)
            print(f"method: {result.method}")
        return 0
    except ClipboardError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _cmd_screen(args) -> int:
    from .screen import (
        ScreenError,
        answer_from_ocr,
        answer_from_screen,
        capture_ocr,
        capture_screen,
        ocr_image,
    )

    try:
        if args.screen_cmd == "capture":
            capture = capture_screen(args.path, region=args.region)
            print(capture.path)
            return 0
        if args.screen_cmd == "ocr":
            text = ocr_image(args.path) if args.path else capture_ocr(region=args.region).ocr
            print(text)
            return 0
        if args.screen_cmd == "qa":
            question = " ".join(args.question)
            answer = (
                answer_from_ocr(question, ocr_image(args.path), source=args.path or "image")
                if args.path
                else answer_from_screen(question)
            )
            print(f"Q: {answer.question}")
            print(f"A: {answer.answer}")
            print(f"method: {answer.method} · confidence: {answer.confidence:.2f} · "
                  f"OCR chars: {answer.ocr_chars}")
            if answer.note:
                print(f"note: {answer.note}")
            for item in answer.evidence:
                print(f"- {item.line[:400]}")
            return 0 if answer.method != "none" else 2
        print("error: unknown screen command", file=sys.stderr)
        return 2
    except ScreenError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _cmd_control(args) -> int:
    from .desktop_control import DesktopController

    controller = DesktopController()

    def emit(result) -> int:
        print(json.dumps(result.as_dict(), indent=2))
        if result.ok:
            return 0
        return 2 if result.cancelled else 1

    try:
        if args.control_cmd == "windows":
            return emit(controller.list_windows())
        if args.control_cmd == "volume-get":
            return emit(controller.volume_get())
        if args.control_cmd == "volume-set":
            return emit(controller.volume_set(args.level))
        if args.control_cmd == "brightness-get":
            return emit(controller.brightness_get())
        if args.control_cmd == "brightness-set":
            return emit(controller.brightness_set(args.level))
        if args.control_cmd == "wifi":
            if args.on is None:
                return emit(controller.wifi_status())
            return emit(controller.wifi_power(bool(args.on), confirmed=bool(args.yes)))
        if args.control_cmd == "power":
            return emit(controller.power_status())
        if args.control_cmd == "sleep":
            return emit(controller.sleep(confirmed=bool(args.yes)))
        if args.control_cmd == "close-window":
            return emit(controller.close_window(args.app, args.title, confirmed=bool(args.yes)))
        if args.control_cmd == "hotkey":
            return emit(
                controller.send_hotkey(
                    args.combo, app=args.app or None, confirmed=bool(args.yes)
                )
            )
        print("error: unknown control command", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - CLI should not traceback
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


def _cmd_memory(args) -> int:
    """``jarvis memory reindex|export|stats`` (row 2599)."""
    import json

    from .config import JarvisConfig
    from .memory import Fts5MemoryBackend, build_memory_service

    cfg = JarvisConfig.load(getattr(args, "config", "config/jarvis.yaml"))
    memory_cfg = cfg.memory_cfg()
    service = build_memory_service(memory_cfg)
    if service is None:
        print("error: memory is disabled in this config", flush=True)
        return 1
    # the subcommand lives on memory_cmd (the `memory` subparser), not cmd
    cmd = getattr(args, "memory_cmd", None) or args.cmd
    if cmd == "reindex":
        result = service.backfill(
            getattr(args, "conversations", None) or memory_cfg.get("conversations_db"),
            limit=getattr(args, "limit", None),
            force=bool(getattr(args, "force", False)),
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    if cmd == "stats":
        facts = len(service.facts_store.list()) if service.facts_store is not None else 0
        turns = len(service.existing_turn_keys())
        chunks = 0
        if isinstance(service.backend, Fts5MemoryBackend):
            chunks = int(
                service.backend.conn.execute("SELECT COUNT(*) FROM memory_fts").fetchone()[0]
            )
        print(
            json.dumps(
                {
                    "facts": facts,
                    "turns_indexed": turns,
                    "chunks": chunks,
                    "memory_dir": str(service.files.dir),
                    "db_path": str(getattr(service.backend, "db_path", "")),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    # export
    target = service.export_facts_daily(getattr(args, "day", None))
    if target is None:
        print("no facts to export for that day")
    else:
        print(f"exported: {target}")
    return 0


def main(argv: list[str] | None = None) -> int:
    if (rc := cli_update.intercept(argv)) is not None: return rc  # noqa: E701  row 2400: --version, `update ...`
    parser = argparse.ArgumentParser(prog="jarvis", description="Jarvis MVP voice loop")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("stages", help="list registered stage implementations")

    doc = sub.add_parser("doctor", help="preflight checks: mic, models, LLM server, ffmpeg, disk, keys")
    doc.add_argument("--config", default="config/jarvis.yaml")
    doc.add_argument("--json", action="store_true", help="machine-readable output")
    doc_sub = doc.add_subparsers(dest="doctor_cmd", required=False)
    doc_mic = doc_sub.add_parser("mic", help="microphone TCC state + responsible binary")
    doc_mic.add_argument("--request", action="store_true",
                         help="ask macOS once (shows the system prompt if undecided)")
    doc_mic.add_argument("--timeout", type=float, default=60.0,
                         help="seconds to wait for an answer to the system prompt")
    doc_mic.add_argument("--json", action="store_true", help="machine-readable output")

    desktop = sub.add_parser("desktop", help="native desktop app (Qt when available, else Tk)")
    desktop.add_argument("--config", default="config/jarvis.yaml")
    desktop.add_argument("--voice-log", default=None, help="append voice-loop lines here")
    desktop.add_argument("--app-log", default=None, help="append app lifecycle lines here")
    desktop.add_argument("--no-wake", action="store_true", help="do not run the wake-word thread")
    desktop.add_argument(
        "--tray",
        action="store_true",
        help="show the menu-bar tray (mute, state, Stop, quit); off by default, "
             "no login item is installed",
    )
    desktop.add_argument(
        "--ui",
        choices=["auto", "qt", "tk"],
        default="auto",
        help="auto = PySide6 when it imports, else Tk (default); qt/tk force one",
    )

    ui = sub.add_parser("ui", help="optional web dashboard (loopback only, dev tool)")
    ui.add_argument("--config", default="config/jarvis.yaml")
    ui.add_argument(
        "--host",
        default="127.0.0.1",
        help="bind address (loopback only; default 127.0.0.1)",
    )
    ui.add_argument("--port", type=int, default=28700, help="port (default 28700)")

    email = sub.add_parser("email", help="read-only IMAP email setup")
    email_sub = email.add_subparsers(dest="email_cmd", required=True)
    email_setup_parser = email_sub.add_parser(
        "setup",
        help="write non-secret IMAP settings, then check the connection (readonly)",
    )
    email_setup_parser.add_argument("--config", default="config/jarvis.yaml")
    email_setup_parser.add_argument(
        "--write",
        default=None,
        help="where to write the non-secret email settings (default: "
        "$JARVIS_USER_CONFIG or ~/.jarvis/config.yaml)",
    )
    email_setup_parser.add_argument("--host", default=None, help="IMAP host, e.g. imap.gmail.com")
    email_setup_parser.add_argument("--port", type=int, default=None, help="IMAP port (default 993)")
    email_setup_parser.add_argument("--username", default=None, help="full email address")
    email_setup_parser.add_argument(
        "--password-env",
        default=None,
        help="NAME of the env var holding the app password (never the password)",
    )
    email_setup_parser.add_argument("--mailbox", default=None, help="mailbox (default INBOX)")
    email_setup_parser.add_argument(
        "--check-only",
        action="store_true",
        help="skip prompts/writes; only run the read-only connection check",
    )
    email_setup_parser.add_argument(
        "--no-check", action="store_true", help="write settings but skip the connection check"
    )
    email_setup_parser.add_argument(
        "--yes",
        action="store_true",
        help="non-interactive: use the flags/defaults without prompting",
    )

    teams_cli.register(sub)
    cli_platform.register(sub)
    cli_service.register(sub)
    cli_heard.register(sub)
    cli_mcp.register(sub)
    cli_secrets.register(sub)
    cli_phone.register(sub)
    cli_system.register(sub)  # row 2401 K5: jarvis system info|apps|top|run-template|audit|status
    cli_audit.register(sub)  # P3-03: jarvis audit verify (hash-chained logs)
    cli_learning.register(sub)  # P3-14: jarvis learn suggestions|routines (C-OJ-08, C-FF-10)
    cli_tasks.register(sub)

    research = sub.add_parser("research", help="run the 5-stage cited research pipeline")
    research.add_argument("question")
    research.add_argument(
        "--source",
        action="append",
        default=[],
        metavar="local:PATH|web",
        help="source (repeatable); bare paths are local",
    )
    research.add_argument("--local-root", action="append", default=[], help="local docs root (repeatable)")
    research.add_argument("--json", action="store_true", help="machine-readable report")
    research.add_argument("--out", default=None, help="write markdown here")
    research.add_argument("--max-docs", type=int, default=6)
    research.add_argument("--max-claims", type=int, default=5)

    agents = sub.add_parser("agents", help="background tasks with checkpoints/resume")
    agents_sub = agents.add_subparsers(dest="agents_cmd", required=True)
    agents_run = agents_sub.add_parser("run", help="queue a task and print its id")
    agents_run.add_argument("prompt")
    agents_run.add_argument("--name", default=None)
    agents_run.add_argument("--steps", type=int, default=3)
    agents_run.add_argument("--db", default="~/.jarvis/agents.db")
    agents_list = agents_sub.add_parser("list", help="list tasks")
    agents_list.add_argument("--db", default="~/.jarvis/agents.db")
    agents_list.add_argument("--limit", type=int, default=50)
    agents_status = agents_sub.add_parser("status", help="show one task/checkpoint")
    agents_status.add_argument("task_id")
    agents_status.add_argument("--db", default="~/.jarvis/agents.db")
    agents_cancel = agents_sub.add_parser("cancel", help="ask a task to stop at a step boundary")
    agents_cancel.add_argument("task_id")
    agents_cancel.add_argument("--db", default="~/.jarvis/agents.db")
    agents_resume = agents_sub.add_parser("resume", help="resume a failed/stale task")
    agents_resume.add_argument("task_id")
    agents_resume.add_argument("--db", default="~/.jarvis/agents.db")
    agents_worker = agents_sub.add_parser("worker", help=argparse.SUPPRESS)
    agents_worker.add_argument("task_id")
    agents_worker.add_argument("--db", default="~/.jarvis/agents.db")

    files = sub.add_parser("files", help="read/summarize/QA local documents")
    files_sub = files.add_subparsers(dest="files_cmd", required=True)
    files_sum = files_sub.add_parser("summarize", help="extractive or LLM-free summary")
    files_sum.add_argument("path")
    files_sum.add_argument("--sentences", type=int, default=5)
    files_qa = files_sub.add_parser("qa", help="answer a question about a document")
    files_qa.add_argument("path")
    files_qa.add_argument("question", nargs="+")
    files_facts = files_sub.add_parser("facts", help="extract numeric/date/definition sentences")
    files_facts.add_argument("path")
    files_facts.add_argument("--limit", type=int, default=20)

    clipboard = sub.add_parser("clipboard", help="read the macOS clipboard and transform it")
    clipboard.add_argument("--action", choices=["summarize", "translate", "explain", "correct"])
    clipboard.add_argument("--target", default=None, help="target language for translate")
    clipboard.add_argument("--text", default=None, help="text file or '-' for stdin (default: clipboard)")
    clipboard.add_argument("--json", action="store_true")
    clipboard.add_argument("--max-chars", type=int, default=20_000)

    screen = sub.add_parser("screen", help="capture/OCR the macOS screen and ask about it")
    screen_sub = screen.add_subparsers(dest="screen_cmd", required=True)
    screen_cap = screen_sub.add_parser("capture", help="save a screenshot PNG")
    screen_cap.add_argument("--path", default=None)
    screen_cap.add_argument("--region", default=None, help="x,y,w,h")
    screen_ocr = screen_sub.add_parser("ocr", help="OCR an image or the screen")
    screen_ocr.add_argument("--path", default=None)
    screen_ocr.add_argument("--region", default=None)
    screen_qa = screen_sub.add_parser("qa", help="answer a question from screen OCR")
    screen_qa.add_argument("question", nargs="+")
    screen_qa.add_argument("--path", default=None, help="image instead of capturing")

    control = sub.add_parser("control", help="safe desktop control (reads; --yes for mutations)")
    control_sub = control.add_subparsers(dest="control_cmd", required=True)
    control_sub.add_parser("windows", help="list windows")
    control_sub.add_parser("volume-get", help="read volume")
    volume_set = control_sub.add_parser("volume-set", help="set volume 0-100")
    volume_set.add_argument("level", type=int)
    control_sub.add_parser("brightness-get", help="read brightness (brightness CLI)")
    brightness_set = control_sub.add_parser("brightness-set", help="set brightness 0-100")
    brightness_set.add_argument("level", type=float)
    wifi = control_sub.add_parser("wifi", help="show Wi-Fi or set power with --yes")
    wifi_group = wifi.add_mutually_exclusive_group()
    wifi_group.add_argument("--on", action="store_true")
    wifi_group.add_argument("--off", action="store_false", dest="on")
    wifi.set_defaults(on=None, yes=False)
    wifi.add_argument("--yes", action="store_true", help="confirm changing Wi-Fi power")
    control_sub.add_parser("power", help="read power/battery")
    sleep_p = control_sub.add_parser("sleep", help="put the Mac to sleep (--yes)")
    sleep_p.add_argument("--yes", action="store_true", dest="yes", default=False)
    close_p = control_sub.add_parser("close-window", help="close one named window (--yes)")
    close_p.add_argument("app")
    close_p.add_argument("title")
    close_p.add_argument("--yes", action="store_true", dest="yes", default=False)
    hotkey_p = control_sub.add_parser("hotkey", help="send a keystroke combo (--yes)")
    hotkey_p.add_argument("combo")
    hotkey_p.add_argument("--app", default=None)
    hotkey_p.add_argument("--yes", action="store_true", dest="yes", default=False)
    control.set_defaults(yes=False)

    run = sub.add_parser("run", help="run the voice loop")
    run.add_argument("--config", default="config/jarvis.yaml")
    run.add_argument("--profile", default=None, help="LLM profile name (ollama|splash)")
    run.add_argument("--mode", choices=["file", "mic"], default="file")
    run.add_argument("--input", default=None, help="input wav for --mode file")
    run.add_argument("--output", default=None, help="output wav path")
    run.add_argument(
        "--duration",
        type=float,
        default=None,
        help="mic mode: push-to-talk records exactly N seconds; with wake word "
        "enabled, N is how long to listen for the wake word",
    )

    memory = sub.add_parser("memory", help="memory maintenance: reindex saved turns, export facts, stats")
    memory_sub = memory.add_subparsers(dest="memory_cmd", required=True)
    reindex = memory_sub.add_parser(
        "reindex", help="index saved conversation turns into memory (idempotent)"
    )
    reindex.add_argument("--config", default="config/jarvis.yaml")
    reindex.add_argument(
        "--conversations",
        default=None,
        help="conversation db to index (default: memory.conversations_db)",
    )
    reindex.add_argument("--limit", type=int, default=None, help="index only the newest N turns")
    reindex.add_argument(
        "--force", action="store_true", help="re-index turns even if already indexed"
    )
    export = memory_sub.add_parser("export", help="write facts to the notes folder")
    export.add_argument("--config", default="config/jarvis.yaml")
    export.add_argument("--day", default=None, help="YYYY-MM-DD (default: today)")
    stats = memory_sub.add_parser("stats", help="show fact/turn/chunk counts")
    stats.add_argument("--config", default="config/jarvis.yaml")
    args = parser.parse_args(argv)
    try:
        if args.cmd == "memory" or getattr(args, "memory_cmd", None):
            return _cmd_memory(args)
        if args.cmd == "stages":
            return _cmd_stages(args)
        if args.cmd == "doctor":
            return _cmd_doctor(args)
        if args.cmd == "desktop":
            return _cmd_desktop(args)
        if args.cmd == "ui":
            return _cmd_ui(args)
        if args.cmd == "email":
            return _cmd_email(args)
        if args.cmd == "research":
            return _cmd_research(args)
        if args.cmd == "agents":
            return _cmd_agents(args)
        if args.cmd == "files":
            return _cmd_files(args)
        if args.cmd == "clipboard":
            return _cmd_clipboard(args)
        if args.cmd == "screen":
            return _cmd_screen(args)
        if args.cmd == "control":
            return _cmd_control(args)
        if args.cmd == "teams":
            return teams_cli.run(args)
        if args.cmd in cli_platform.COMMANDS:
            return cli_platform.run(args)
        if args.cmd in cli_service.COMMANDS:
            return cli_service.run(args)
        if args.cmd in cli_heard.COMMANDS:
            return cli_heard.run(args)
        if args.cmd in cli_mcp.COMMANDS:
            return cli_mcp.run(args)
        if args.cmd in cli_secrets.COMMANDS:
            return cli_secrets.run(args)
        if args.cmd in cli_phone.COMMANDS:
            return cli_phone.run(args)
        if args.cmd in cli_system.COMMANDS:
            return cli_system.run(args)
        if args.cmd in cli_audit.COMMANDS:
            return cli_audit.run(args)
        if args.cmd in cli_learning.COMMANDS:
            return cli_learning.run(args)
        if args.cmd in cli_tasks.COMMANDS:
            return cli_tasks.run(args)
        return _cmd_run(args)
    except (ConfigError, StageError) as e:
        # StageError covers PipelineError and every stage failure
        # (LlmError/SttError/TtsError/WakeError/VadError): QA BUG-2.
        print(f"error: {e}", file=sys.stderr)
        return 1
    except (wave.Error, EOFError, FileNotFoundError, ValueError) as e:
        # Bad input wav (malformed / empty / missing) from io.read_wav:
        # QA BUG-2, second manifestation. Clean message, no traceback.
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())