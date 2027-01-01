"""Local web dashboard for Jarvis (stdlib `http.server` only).

One module, zero new dependencies:

    jarvis ui [--host 127.0.0.1] [--port 28700] [--config config/jarvis.yaml]

It serves a single full-bleed HTML page plus a small JSON API. Every panel
reads real data from the existing modules in this package:

    Overview   config summary, FTS5 chunk count, reminder count, today's
               calendar, media budget, last browser audit entry
    Chat       POST /api/chat -> the configured LLM stage (Splash
               OpenAI-compatible, or the Ollama-native fallback)
    Voice      POST /api/voice -> browser mic recording -> ffmpeg (16 kHz
               mono wav) -> STT stage -> the same chat path -> TTS stage ->
               a wav served at GET /api/voice/audio/<id> and played in-page
    Memory     read-only FTS5 retrieve/list over the memory DB
    Reminders  read-only list over the reminders SQLite file
    Calendar   read-only Apple EventKit range query (never prompts)
    Media      UsageLog budget + last usage.jsonl entries
    Browser    AuditLog tail + screenshot gallery
    Config     the YAML with secret-looking values redacted
    Platform   Skills catalog (agentskills.io), presets, and scheduled jobs:
               reads the skills root / presets / scheduler DB, and can run or
               cancel a job or install a preset (the only state-changing
               endpoints; /api/platform/presets/<name>/install and
               /api/platform/schedules/<id>/{run,cancel})

Security invariants:

- The socket binds loopback only; any other host is refused at construction.
- `/api/chat`, `/api/voice` and the Platform actions accept a body. Chat/voice
  never change Jarvis state (no writes to memory, reminders, calendar or
  config); the Platform actions are the only writes: installing a preset writes
  one config file, and run/cancel change job state in the scheduler DB. Voice
  replies go to a per-run temp dir.
- `/api/voice` caps the upload (10 MB by default), bounds the ffmpeg
  conversion with a timeout, accepts audio/* only, and returns clean JSON
  errors (no traceback) for oversize, non-audio, decode and stage failures.
- SQLite files are opened with `mode=ro`, so a panel can never mutate them.
- Secret-looking config values (`password`, `token`, `*_key`, ...) are
  redacted before they leave the process, and the *values* of any referenced
  `*_env` variables are scrubbed from text output too - including the voice
  transcript and reply. `*_env` keys keep their value only when it is a bare
  env-var NAME (it is not the secret).
- No traceback ever reaches the client: every collector returns a clean
  `{"ok": false, "error": "..."}` payload instead.
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import ipaddress
import json
import os
import re
import secrets
import shutil
import socket
import sqlite3
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from datetime import datetime, timedelta
from email import policy as _email_policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote

from . import phone as phone_module, presets as presets_module, proactive, scheduler, skills, tls_util
from .config import ConfigError, JarvisConfig
from .io import read_wav, write_wav
from .memory import MemoryHit, search_memory_fts
from .stages.base import StageError

from .dashboard_data import (  # noqa: F401 - re-exported for callers/tests
    DEFAULT_CONFIG,
    MAX_CHAT_CHARS,
    MAX_HISTORY,
    MAX_QUERY_K,
    MAX_VOICE_BYTES,
    REDACTED,
    SHOT_SUFFIXES,
    VERSION,
    VOICE_FFMPEG_TIMEOUT_S,
    VOICE_MAX_SECONDS,
    DashboardData,
    _connect_ro,
    _endpoint_hint,
    is_secret_key,
    needs_redaction,
    redact_obj,
    redact_text,
    secret_env_values,
)
from .text_redact import scrub

# HTTP + browser-voice specifics (the shared collectors live in dashboard_data).
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 28700
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
MAX_BODY_BYTES = 1_000_000
TOKEN_HEADER = "X-Jarvis-Token"
# Hostnames a browser may legitimately use to reach this loopback-only UI.
_ALLOWED_HOSTNAMES = frozenset({"127.0.0.1", "localhost", "::1"})
# Reply wavs kept in the audio dir (oldest pruned first).
MAX_VOICE_REPLY_FILES = 50
# Upload bytes that start like a playlist/concat script ffmpeg would follow.
_AUDIO_FORMATS = frozenset(
    {"wav", "mp3", "ogg", "flac", "aac", "matroska", "webm", "mov", "mp4", "m4a", "3gp", "3g2", "mj2",
     "aiff", "caf", "opus", "amr", "w64"}
)
_PLAYLIST_MAGIC = (b"#extm3u", b"ffconcat", b"<?xml", b"<mpd", b"#ext-x")

VOICE_ID_RE = re.compile(r"^[0-9a-f]{32}\.wav$")
_AUDIO_SUFFIXES = frozenset(
    {".wav", ".webm", ".ogg", ".oga", ".mp3", ".m4a", ".mp4", ".aac", ".caf", ".aiff", ".flac"}
)
_SHOT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,120}$")

# ---------------------------------------------------------------------------
# voice upload parsing (browser push-to-talk)
# ---------------------------------------------------------------------------


class VoiceUploadError(ValueError):
    """A clean, client-facing voice-upload rejection."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = int(status)


def _is_audio_type(content_type: str, filename: str = "") -> bool:
    """True for the recording types a browser can hand us."""
    ctype = str(content_type or "").split(";")[0].strip().lower()
    if ctype.startswith("audio/"):
        return True
    # Chrome's MediaRecorder labels an audio-only blob video/webm.
    if ctype == "video/webm":
        return True
    if ctype in ("", "application/octet-stream"):
        return Path(str(filename or "")).suffix.lower() in _AUDIO_SUFFIXES
    return False


def _parse_multipart_audio(content_type: str, body: bytes) -> tuple[bytes, str]:
    """Pull the first audio part out of a multipart/form-data body.

    stdlib `email` parses the multipart framing; the body was already capped
    by the caller, so this cannot read more than the upload limit.
    """
    header = (
        b"Content-Type: " + str(content_type).encode("utf-8", "replace") + b"\r\n"
        b"MIME-Version: 1.0\r\n\r\n"
    )
    try:
        message = BytesParser(policy=_email_policy.default).parsebytes(header + body)
    except Exception as exc:  # noqa: BLE001 - malformed body is a 400
        raise VoiceUploadError(f"malformed multipart body: {exc}") from None
    if not message.is_multipart():
        raise VoiceUploadError("malformed multipart body: no boundary parts")
    for part in message.walk():
        if part.is_multipart():
            continue
        name = str(part.get_param("name", header="content-disposition") or "")
        filename = str(part.get_filename() or "")
        part_type = str(part.get_content_type() or "")
        if name != "audio" and not part_type.startswith("audio/"):
            continue
        payload = part.get_payload(decode=True)
        if not isinstance(payload, (bytes, bytearray)) or not payload:
            raise VoiceUploadError("the audio part is empty")
        if not _is_audio_type(part_type, filename):
            raise VoiceUploadError(
                f"unsupported audio type: {part_type or 'unknown'} "
                "(send audio/webm, audio/wav, audio/ogg or audio/mp4)",
                415,
            )
        return bytes(payload), part_type
    raise VoiceUploadError("multipart body has no 'audio' part")


def _parse_json_audio(payload: dict) -> tuple[bytes, str]:
    """Decode `{"audio_b64": "...", "mime": "audio/webm"}`."""
    encoded = payload.get("audio_b64")
    if not isinstance(encoded, str) or not encoded.strip():
        raise VoiceUploadError("audio_b64 is required")
    try:
        data = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        raise VoiceUploadError("audio_b64 is not valid base64") from None
    mime = str(payload.get("mime") or "")
    if not _is_audio_type(mime):
        raise VoiceUploadError(
            f"unsupported audio type: {mime or 'missing mime'} "
            "(send audio/webm, audio/wav, audio/ogg or audio/mp4)",
            415,
        )
    if not data:
        raise VoiceUploadError("the audio payload is empty")
    return data, mime


def _ffmpeg_detail(stderr: bytes) -> str:
    lines = [line.strip() for line in (stderr or b"").decode("utf-8", "replace").splitlines() if line.strip()]
    return f": {lines[-1][:200]}" if lines else ""


# ---------------------------------------------------------------------------
# sqlite helpers (read-only)
# ---------------------------------------------------------------------------


def _connect_ro(path: Path) -> sqlite3.Connection:
    """Open a SQLite file read-only; raises sqlite3.Error when unavailable."""
    uri = "file:" + quote(str(path), safe="/") + "?mode=ro"
    return sqlite3.connect(uri, uri=True)


# ---------------------------------------------------------------------------
# the application: every collector returns a plain dict, never raises
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# the application: collectors live in dashboard_data.py; this adds browser voice
# ---------------------------------------------------------------------------


def _client_error(where: str, exc: BaseException) -> str:
    """Generic text for the browser; the real exception (paths, internals) goes to the server log."""
    print(f"[ui] {where} failed: {type(exc).__name__}: {exc}", file=sys.stderr)
    return f"{where} failed (see the server log)"


class JarvisApp(DashboardData):
    """Web dashboard: the shared collectors plus the browser push-to-talk turn."""

    def __init__(self, config_path: str | Path = DEFAULT_CONFIG, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT):
        self.config_path = str(config_path)
        self.host = host
        self.port = int(port)
        self._cached: JarvisConfig | None = None
        self._cached_mtime: float | None = None
        # Voice stages load lazily (Whisper/Kokoro are heavy) and can be
        # replaced by tests; the audio dir is created on first TTS write.
        self._stt_stage = None
        self._tts_stage = None
        self._audio_dir: Path | None = None
        self._tts_dir: Path | None = None
        self._scheduler = None
        # Per-run secret the page must echo on every POST (CSRF guard).
        self.csrf_token = secrets.token_urlsafe(32)
        # Lazy stages are built once, and each model runs one inference at a time
        # (ThreadingHTTPServer serves requests on separate threads).
        self._init_lock = threading.Lock()
        self._stt_lock = threading.Lock()
        self._tts_lock = threading.Lock()

    def status(self) -> dict:
        data = super().status()
        # The UI has write endpoints (chat, voice, presets, schedules): say so.
        data["read_only"] = False
        data["writes"] = ["chat", "voice", "platform presets install", "platform schedules run/cancel/enable"]
        return data

    # -- voice (browser push-to-talk) --------------------------------------

    def stt_stage(self):
        """Configured STT stage, built once on first use."""
        with self._init_lock:
            if self._stt_stage is None:
                from .stages import build_stt

                self._stt_stage = build_stt(self.cfg())
        return self._stt_stage

    def tts_stage(self):
        """Configured TTS stage, built once on first use."""
        with self._init_lock:
            if self._tts_stage is None:
                from .stages import build_tts

                self._tts_stage = build_tts(self.cfg())
        return self._tts_stage

    def audio_dir(self) -> Path:
        """Where generated reply wavs live (per-run temp dir by default)."""
        with self._init_lock:
            if self._audio_dir is None:
                configured = self.voice_cfg()["audio_dir"]
                base = Path(configured).expanduser() if configured else Path(tempfile.mkdtemp(prefix="jarvis-voice-"))
                base.mkdir(parents=True, exist_ok=True)
                self._audio_dir = base
        return self._audio_dir

    def _prune_audio_dir(self, keep: int = MAX_VOICE_REPLY_FILES) -> None:
        """Keep only the newest `keep` reply wavs so the dir cannot grow forever."""
        try:
            files = sorted(
                (p for p in self.audio_dir().iterdir() if VOICE_ID_RE.match(p.name)),
                key=lambda p: p.stat().st_mtime,
            )
            for old in files[: max(0, len(files) - keep)]:
                old.unlink(missing_ok=True)
        except OSError:
            pass

    def voice_audio_path(self, name: str) -> Path | None:
        """Resolve a served wav id; None for anything outside the audio dir."""
        if not VOICE_ID_RE.match(str(name or "")):
            return None
        if self._audio_dir is None:
            configured = self.voice_cfg()["audio_dir"]
            if not configured:
                return None
            self._audio_dir = Path(configured).expanduser()
        base = self._audio_dir.resolve()
        target = (base / name).resolve()
        if target.parent != base or not target.is_file():
            return None
        return target

    def _probe_upload(self, ffmpeg: str, audio: bytes, vcfg: dict) -> tuple[str | None, int]:
        """ffprobe the container before any decode: only plain audio containers are allowed.

        Playlists, concat scripts, SDP and image sequences name other files or URLs; the
        prefix check above only catches the obvious ones. Returns (error text, http status),
        or (None, 200) when the format is fine (or ffprobe is not installed: ffmpeg's own protocol
        whitelist still applies).
        """
        sibling = Path(ffmpeg).with_name("ffprobe")
        probe = str(sibling) if sibling.exists() else shutil.which("ffprobe")
        if not probe:
            return None, 200
        try:
            with tempfile.TemporaryDirectory(prefix="jarvis-probe-") as tmp:
                src = Path(tmp) / "upload.bin"
                src.write_bytes(audio)
                proc = subprocess.run(
                    [probe, "-v", "error", "-protocol_whitelist", "file", "-show_entries",
                     "format=format_name", "-of", "default=noprint_wrappers=1:nokey=1", str(src)],
                    capture_output=True, timeout=float(vcfg["ffmpeg_timeout_s"]), check=False,
                )
        except subprocess.TimeoutExpired:
            return "audio conversion timed out", 504
        except OSError:
            return "could not inspect the uploaded audio", 400
        names = {n.strip().lower() for n in proc.stdout.decode("utf-8", "replace").strip().split(",") if n.strip()}
        if proc.returncode != 0 or not names or not names <= _AUDIO_FORMATS:
            return "could not decode the uploaded audio (unsupported container)", 400
        return None, 200

    def _convert_upload(self, audio: bytes, vcfg: dict):
        """ffmpeg: browser recording -> 16 kHz mono AudioClip.

        Returns (clip, error, http_status). ffmpeg runs as an argv list (never
        a shell string) with a hard timeout; the upload is a temp file that is
        removed with its directory.
        """
        ffmpeg = vcfg["ffmpeg"] or shutil.which("ffmpeg")
        if not ffmpeg:
            return (
                None,
                "ffmpeg was not found; install it (`brew install ffmpeg`) "
                "or set voice.ffmpeg in config/jarvis.yaml",
                503,
            )
        # Never let ffmpeg follow a playlist/concat script to other files or URLs.
        if audio.lstrip()[:16].lower().startswith(_PLAYLIST_MAGIC):
            return None, "could not decode the uploaded audio", 400
        probe_error, probe_status = self._probe_upload(ffmpeg, audio, vcfg)
        if probe_error:
            return None, probe_error, probe_status
        argv_tail = [
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-y",
            "-protocol_whitelist",
            "file",
            "-i",
            "{src}",
            "-t",
            f"{float(vcfg['max_seconds']) + 1:.0f}",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "wav",
            "{dst}",
        ]
        try:
            with tempfile.TemporaryDirectory(prefix="jarvis-voice-") as tmp:
                src = Path(tmp) / "upload.bin"
                dst = Path(tmp) / "clip.wav"
                src.write_bytes(audio)
                argv = [ffmpeg]
                for part in argv_tail:
                    if part == "{src}":
                        argv.append(str(src))
                    elif part == "{dst}":
                        argv.append(str(dst))
                    else:
                        argv.append(part)
                try:
                    proc = subprocess.run(
                        argv,
                        capture_output=True,
                        timeout=float(vcfg["ffmpeg_timeout_s"]),
                        check=False,
                    )
                except subprocess.TimeoutExpired:
                    return None, "audio conversion timed out", 504
                except OSError as exc:
                    return None, f"cannot run ffmpeg: {exc}", 503
                if proc.returncode != 0 or not dst.exists() or dst.stat().st_size <= 44:
                    return None, "could not decode the uploaded audio" + _ffmpeg_detail(proc.stderr), 400
                try:
                    clip = read_wav(dst, target_rate=16000)
                except Exception as exc:  # noqa: BLE001 - any bad wav is a clean 400
                    return None, f"could not read the converted audio: {exc}", 400
        except (OSError, EOFError) as exc:
            return None, f"could not write the upload for conversion: {exc}", 500
        if clip.duration_s > float(vcfg["max_seconds"]):
            return (
                None,
                f"recording is too long ({clip.duration_s:.0f}s; "
                f"max {float(vcfg['max_seconds']):.0f}s)",
                413,
            )
        return clip, None, 200

    def voice(self, audio: bytes, mime: str = "", history: list | None = None) -> dict:
        """One push-to-talk turn: audio -> transcript -> reply -> wav.

        Never raises; every failure is a clean `{"ok": false, "error": ...}`
        plus an HTTP status hint that the handler strips.
        """
        vcfg = self.voice_cfg()
        if not vcfg["enabled"]:
            return {"ok": False, "error": "voice input is disabled (voice.enabled: false)", "status": 403}
        if not audio:
            return {"ok": False, "error": "empty audio upload", "status": 400}
        if len(audio) > vcfg["max_upload_bytes"]:
            return {
                "ok": False,
                "error": f"audio upload is too large (max {vcfg['max_upload_bytes']} bytes)",
                "status": 413,
            }
        started = time.monotonic()
        clip, error, status = self._convert_upload(audio, vcfg)
        if clip is None:
            return {"ok": False, "error": error, "status": status}
        if getattr(clip, "samples", None) is not None and len(clip.samples) == 0:
            return {"ok": False, "error": "the recording is empty (no audio frames)", "status": 400}

        try:
            stt = self.stt_stage()
            with self._stt_lock:
                transcript = stt.transcribe(clip)
        except StageError as exc:
            return {"ok": False, "error": str(exc), "status": 502}
        except Exception as exc:  # noqa: BLE001 - clean message, never a traceback
            print(f"[ui] voice stt failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            return {"ok": False, "error": "speech recognition failed", "status": 502}

        env_values = secret_env_values(self.cfg().raw)
        text = scrub(str(getattr(transcript, "text", "") or "").strip(), env_values).strip()
        if not text:
            return {"ok": False, "error": "no speech was recognized in the recording", "status": 422}

        chat = self.chat(text, history=history)
        if not chat.get("ok"):
            return {**chat, "status": 502 if chat.get("hint") else 400}
        reply = scrub(str(chat["data"].get("reply") or ""), env_values)

        audio_url = None
        tts_error = None
        try:
            tts = self.tts_stage()
            with self._tts_lock:
                clip_out = tts.synthesize(reply)
            voice_id = uuid.uuid4().hex + ".wav"
            write_wav(self.audio_dir() / voice_id, clip_out)
            self._prune_audio_dir()
            audio_url = f"/api/voice/audio/{voice_id}"
        except StageError as exc:
            tts_error = str(exc)
        except Exception as exc:  # noqa: BLE001 - the text reply still ships
            print(f"[ui] voice tts failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            tts_error = "speech synthesis failed"

        data = dict(chat["data"])
        data.update(
            {
                "transcript": text,
                "reply": reply,
                "audio_url": audio_url,
                "tts_error": tts_error,
                "llm_ms": data.get("elapsed_ms"),
                "elapsed_ms": int((time.monotonic() - started) * 1000),
            }
        )
        return {"ok": True, "data": data}


    # -- platform: skills / presets / schedules ---------------------------

    def _skill_roots(self) -> list[Path]:
        cfg = self.cfg().raw.get("skills") or {}
        roots = [cfg.get("dir") or skills.DEFAULT_SKILLS_DIR]
        roots.extend(cfg.get("extra_dirs") or [])
        return [Path(str(p)).expanduser() for p in roots]

    def platform_skills(self) -> dict:
        """Read-only catalog from the configured skills root(s)."""
        cfg = self.cfg().raw.get("skills") or {}
        if not cfg.get("enabled", True):
            return {"enabled": False, "count": 0, "skills": [], "error": None}
        roots = self._skill_roots()
        if not any(root.is_dir() for root in roots):
            return {
                "enabled": True,
                "count": 0,
                "skills": [],
                "roots": [str(root) for root in roots],
                "error": None,
            }
        try:
            catalog = skills.SkillCatalog.load(roots, config=self.cfg().raw)  # honours skills.trusted_dirs
        except Exception as exc:  # noqa: BLE001 - a panel must not crash the page
            return {"enabled": True, "count": 0, "skills": [], "error": _client_error("skills", exc)}
        return {
            "enabled": True,
            "count": len(catalog),
            "duplicates": list(catalog.duplicates),
            "skills": [item.to_dict() for item in catalog.skills],
            "roots": [str(root) for root in roots],
            "error": None,
        }

    def platform_skill(self, name: str) -> dict:
        try:
            catalog = skills.SkillCatalog.load(self._skill_roots(), config=self.cfg().raw)
            skill = catalog.get(name)
            if skill is None:
                return {"ok": False, "error": f"unknown skill {name!r}"}
            return {
                "ok": True,
                "data": {
                    "name": skill.name,
                    "description": skill.description,
                    "version": skill.version,
                    "root": str(skill.root),
                    "instructions": skill.prompt(),
                    "files": list(skill.files),
                },
            }
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": _client_error("skill", exc)}

    def platform_presets(self) -> dict:
        try:
            items = presets_module.list_presets()
        except Exception as exc:  # noqa: BLE001
            return {"presets": [], "installed": [], "error": _client_error("presets", exc)}
        installed = []
        for item in items:
            path = presets_module.default_preset_path(item["name"], Path.cwd())
            if path.exists():
                installed.append({"name": item["name"], "path": str(path)})
        return {"presets": items, "installed": installed, "error": None}

    def _schedule_store(self):
        cfg = self.cfg().raw
        scfg = cfg.get("schedules") or {}
        clock = scheduler.Clock()
        store = scheduler.ScheduleStore(scfg.get("db_path") or scheduler.DEFAULT_DB, clock=clock)
        return store, clock, cfg

    def platform_schedules(self) -> dict:
        try:
            store, _, raw = self._schedule_store()
            declared = scheduler.declared_jobs_from_config(raw) if (raw.get("schedules") or {}).get("enabled") else []
            if not store.path.exists() and not declared:
                return {"db": str(store.path), "jobs": [], "error": None}
            # Materialize config-declared jobs so the panel shows the full picture.
            scheduler.ensure_declared(store, raw)
            return {
                "db": str(store.path),
                "jobs": [job.public_dict() for job in store.list_jobs()],
                "error": None,
            }
        except Exception as exc:  # noqa: BLE001
            return {"db": "", "jobs": [], "error": _client_error("schedules", exc)}

    def _ui_tts_dir(self) -> Path:
        """One private temp dir for all scheduled-TTS wavs of this run."""
        with self._init_lock:
            if self._tts_dir is None:
                self._tts_dir = Path(tempfile.mkdtemp(prefix="jarvis-ui-tts-"))
        return self._tts_dir

    def _ui_speaker(self, cfg):
        """TTS to a temp wav (no audio device); lazy so idle UI costs nothing."""
        from .io import write_wav
        from .stages import build_tts

        tts = build_tts(cfg)
        directory = self._ui_tts_dir()

        def speak(text: str) -> None:
            clip = tts.synthesize(text)
            path = directory / f"{uuid.uuid4().hex}.wav"
            write_wav(path, clip)
            print(f"ui tts: {path}")

        return speak

    def _ui_scheduler(self, cfg):
        if self._scheduler is not None:
            return self._scheduler
        raw = cfg.raw
        scfg = raw.get("schedules") or {}
        clock = scheduler.Clock()
        store = scheduler.ScheduleStore(scfg.get("db_path") or scheduler.DEFAULT_DB, clock=clock)
        scheduler.ensure_declared(store, raw)
        memory = None
        if (raw.get("memory") or {}).get("enabled"):
            from .memory import build_memory_service

            memory = build_memory_service(raw.get("memory") or {})
        speaker = None
        if any("tts" in job.channels for job in store.list_jobs()):
            speaker = self._ui_speaker(cfg)
        self._scheduler = scheduler.Scheduler(
            store,
            scheduler.make_runner(self.config_path, clock=clock),
            clock,
            memory=memory,
            outbox_dir=scfg.get("outbox_dir") or scheduler.DEFAULT_OUTBOX,
            speaker=speaker,
            proactive=proactive.from_config(raw, banner=proactive.silent_banner(raw)),
        )
        return self._scheduler

    def platform_run_schedule(self, job_id: str, action: str) -> dict:
        try:
            if action in ("cancel", "enable"):
                store, _, _ = self._schedule_store()
                job = store.cancel(job_id) if action == "cancel" else store.enable(job_id)
                if job is None:
                    return {"ok": False, "error": f"unknown job {job_id!r}"}
                return {"ok": True, "data": {"job": job.public_dict()}}
            if action == "run":
                sched = self._ui_scheduler(self.cfg())
                outcome = sched.run_job(job_id, manual=True)
                return {"ok": outcome.status in ("ok", "skipped"), "data": outcome.to_dict()}
            return {"ok": False, "error": f"unknown action {action!r}"}
        except scheduler.ScheduleError as exc:  # deliberate, user-facing text (unknown job ...)
            return {"ok": False, "error": str(exc)}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": _client_error("schedule action", exc)}

    def platform_install_preset(self, name: str, *, force: bool, path: str | None) -> dict:
        try:
            target = presets_module.install_preset(
                name,
                path,
                force=force,
                base=Path.cwd(),
                confine_to=Path.cwd() / presets_module.DEFAULT_PRESET_DIR,
            )
            return {"ok": True, "data": {"written": str(target)}}
        except presets_module.PresetError as exc:
            return {"ok": False, "error": str(exc)}
        except (OSError, ValueError) as exc:
            # ValueError covers a path with a NUL/surrogate: a bad value is a refusal, not a 500.
            return {"ok": False, "error": _client_error("preset install", exc)}

# ---------------------------------------------------------------------------
# HTTP layer
# ---------------------------------------------------------------------------


class _Handler(BaseHTTPRequestHandler):
    server_version = "JarvisWebUI/" + VERSION
    protocol_version = "HTTP/1.1"
    # Idle socket timeout: a stalled client cannot hold a thread forever.
    timeout = 60
    _sent = False
    _csp_nonce = ""

    # -- plumbing ---------------------------------------------------------

    @property
    def app(self) -> JarvisApp:
        return self.server.app  # type: ignore[attr-defined]

    def log_message(self, format: str, *args) -> None:  # noqa: A002 - stdlib signature
        sys.stderr.write("[ui] %s\n" % (format % args))

    def _send(self, body: bytes, content_type: str, status: int = 200) -> None:
        self._sent = True
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if self.command == "POST" and status >= 400:
            # An error may leave the request body unread on a keep-alive socket;
            # close it so leftover bytes are never parsed as the next request.
            self.send_header("Connection", "close")
            self.close_connection = True
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        script_src = f"script-src 'self' 'nonce-{self._csp_nonce}'" if self._csp_nonce else "script-src 'self'"
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; "
            f"{script_src}; img-src 'self' data:; "
            "connect-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'",
        )
        self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False, sort_keys=False).encode("utf-8")
        self._send(body, "application/json; charset=utf-8", status)

    # -- GET --------------------------------------------------------------

    def do_HEAD(self) -> None:  # noqa: N802 - stdlib name
        self.do_GET()

    def do_GET(self) -> None:  # noqa: N802
        try:
            self._route_get()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:  # noqa: BLE001 - the page must not die
            if not self._sent:
                self.log_message("%s internal error: %s: %s", self.command, type(exc).__name__, exc)
                self._json({"ok": False, "error": "internal error"}, 500)

    # -- request guards ---------------------------------------------------

    @staticmethod
    def _hostname(value: str) -> str:
        """Hostname part of a Host header value ('[::1]:80' -> '::1')."""
        value = (value or "").strip().lower()
        if value.startswith("["):
            return value[1:].split("]", 1)[0]
        return value.rsplit(":", 1)[0] if value.count(":") == 1 else value

    def _host_ok(self) -> bool:
        """Reject foreign Host headers (DNS rebinding)."""
        return self._hostname(self.headers.get("Host") or "") in _ALLOWED_HOSTNAMES

    def _origin_ok(self) -> bool:
        """A present Origin must be a loopback http origin ('null' is refused)."""
        origin = self.headers.get("Origin")
        if origin is None:
            return True
        match = re.match(r"^https?://([^/:]+|\[[0-9a-f:]+\])(?::\d+)?$", origin.strip().lower())
        return bool(match) and self._hostname(match.group(1)) in _ALLOWED_HOSTNAMES

    def _token_ok(self) -> bool:
        expected = str(getattr(self.app, "csrf_token", "") or "")
        given = self.headers.get(TOKEN_HEADER) or ""
        return bool(expected) and secrets.compare_digest(expected.encode(), given.encode())

    def _guard_get(self) -> bool:
        if not self._host_ok():
            self._json({"ok": False, "error": "forbidden host"}, 403)
            return False
        return True

    def _guard_post(self) -> bool:
        """Host + Origin + per-run token, checked before any body is read."""
        if not self._host_ok():
            self._json({"ok": False, "error": "forbidden host"}, 403)
            return False
        if not self._origin_ok():
            self._json({"ok": False, "error": "forbidden origin"}, 403)
            return False
        if not self._token_ok():
            self._json({"ok": False, "error": "missing or invalid session token"}, 403)
            return False
        return True

    def _require_json_type(self) -> bool:
        ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        if ctype != "application/json":
            self._json({"ok": False, "error": "Content-Type must be application/json"}, 415)
            return False
        return True

    def _route_get(self) -> None:
        if not self._guard_get():
            return
        path, _, query = self.path.partition("?")
        params = parse_qs(query)
        app = self.app

        if path in ("/", "/index.html"):
            self._csp_nonce = secrets.token_urlsafe(16)
            page = PAGE.replace("<head>", '<head>\n<meta name="jarvis-token" content="%s">' % app.csrf_token, 1)
            page = page.replace("<script>", '<script nonce="%s">' % self._csp_nonce, 1)
            self._send(page.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path == "/api/status":
            self._json({"ok": True, "data": app.status()})
            return
        if path == "/api/overview":
            self._json({"ok": True, "data": app.overview()})
            return
        if path == "/api/memory":
            q = (params.get("q") or [""])[0]
            k = _clamp_int((params.get("k") or ["20"])[0], 1, MAX_QUERY_K, 20)
            self._json({"ok": True, "data": app.memory(q, k)})
            return
        if path == "/api/reminders":
            self._json({"ok": True, "data": app.reminders()})
            return
        if path == "/api/calendar":
            days = _clamp_int((params.get("days") or ["7"])[0], 1, 90, 7)
            self._json({"ok": True, "data": app.calendar(days)})
            return
        if path == "/api/media":
            self._json({"ok": True, "data": app.media()})
            return
        if path == "/api/browser":
            self._json({"ok": True, "data": app.browser()})
            return
        if path == "/api/config":
            self._json({"ok": True, "data": app.config_view()})
            return
        if path == "/api/platform/skills":
            self._json({"ok": True, "data": app.platform_skills()})
            return
        if path == "/api/platform/presets":
            self._json({"ok": True, "data": app.platform_presets()})
            return
        if path == "/api/platform/schedules":
            self._json({"ok": True, "data": app.platform_schedules()})
            return
        if path.startswith("/api/platform/skills/"):
            name = unquote(path[len("/api/platform/skills/") :])
            result = app.platform_skill(name)
            self._json(result, 200 if result.get("ok") else 404)
            return
        if path.startswith("/shots/"):
            self._serve_shot(unquote(path[len("/shots/"):]))
            return
        if path.startswith("/api/voice/audio/"):
            self._serve_voice_audio(unquote(path[len("/api/voice/audio/"):]))
            return
        if path == "/favicon.ico":
            self._send(b"", "image/x-icon", 204)
            return
        self._json({"ok": False, "error": f"not found: {path}"}, 404)

    def _serve_shot(self, name: str) -> None:
        if not _SHOT_NAME_RE.match(name or ""):
            self._json({"ok": False, "error": "invalid screenshot name"}, 404)
            return
        shots_dir = (Path(self.app.cfg().browser_cfg()["audit_log"]).expanduser().parent / "shots").resolve()
        target = (shots_dir / name).resolve()
        if target.parent != shots_dir or not target.is_file():
            self._json({"ok": False, "error": f"no such screenshot: {name}"}, 404)
            return
        suffix = target.suffix.lower()
        if suffix not in SHOT_SUFFIXES:
            self._json({"ok": False, "error": "unsupported image type"}, 415)
            return
        content_type = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
        }[suffix]
        self._send(target.read_bytes(), content_type)

    # -- POST --------------------------------------------------------------

    def do_POST(self) -> None:  # noqa: N802
        try:
            self._route_post()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:  # noqa: BLE001 - the server must not die
            if not self._sent:
                self.log_message("%s internal error: %s: %s", self.command, type(exc).__name__, exc)
                self._json({"ok": False, "error": "internal error"}, 500)

    def _method_not_allowed(self) -> None:
        self._json({"ok": False, "error": f"method {self.command} not allowed"}, 405)

    do_PUT = do_DELETE = do_PATCH = do_OPTIONS = _method_not_allowed  # noqa: N815

    def _route_post(self) -> None:
        if not self._guard_post():
            return
        path = self.path.partition("?")[0]
        if path != "/api/voice" and not self._require_json_type():
            return
        if path.startswith("/api/platform/schedules/"):
            self._discard_body()  # these routes take no body; never leave it on a keep-alive socket
            parts = [unquote(part) for part in path.strip("/").split("/")]
            if len(parts) == 5 and parts[0] == "api" and parts[1] == "platform" and parts[2] == "schedules" and parts[4] in {"run", "cancel", "enable"}:
                result = self.app.platform_run_schedule(parts[3], parts[4])
                self._json(result, 200 if result.get("ok") else 404)
                return
            self._json({"ok": False, "error": f"no write endpoint at {path}"}, 405)
            return
        if path.startswith("/api/platform/presets/") and path.endswith("/install"):
            try:
                payload = self._read_json()
            except _BodyTooLarge as exc:
                self._json({"ok": False, "error": str(exc)}, 413)
                return
            except ValueError as exc:
                self._json({"ok": False, "error": str(exc)}, 400)
                return
            name = unquote(path[len("/api/platform/presets/") : -len("/install")])
            target = payload.get("path") if isinstance(payload.get("path"), str) and payload.get("path") else None
            result = self.app.platform_install_preset(
                name, force=bool(payload.get("force")), path=target
            )
            self._json(result, 200 if result.get("ok") else 409)
            return
        if path == "/api/voice":
            self._post_voice()
            return
        if path != "/api/chat":
            self._json({"ok": False, "error": f"no write endpoint at {path}"}, 405)
            return
        try:
            payload = self._read_json()
        except _BodyTooLarge as exc:
            self._json({"ok": False, "error": str(exc)}, 413)
            return
        except ValueError as exc:
            self._json({"ok": False, "error": str(exc)}, 400)
            return
        message = payload.get("message")
        if message is not None and not isinstance(message, str):
            self._json({"ok": False, "error": "message must be a string"}, 400)
            return
        result = self.app.chat(
            message or "",
            history=payload.get("history") if isinstance(payload.get("history"), list) else None,
            profile=payload.get("profile") if isinstance(payload.get("profile"), str) else None,
        )
        if result.get("ok"):
            self._json(result)
            return
        # The request was well-formed; the assistant just could not answer.
        self._json(result, 502 if "hint" in result and result.get("hint") else 400)

    def _post_voice(self) -> None:
        try:
            limit = self.app.voice_cfg()["max_upload_bytes"]
            content_type = self.headers.get("Content-Type") or ""
            audio, mime = self._read_voice_upload(content_type, limit)
        except _BodyTooLarge as exc:
            self._json({"ok": False, "error": str(exc)}, 413)
            return
        except VoiceUploadError as exc:
            self._json({"ok": False, "error": str(exc)}, exc.status)
            return
        except ValueError as exc:
            self._json({"ok": False, "error": str(exc)}, 400)
            return
        result = self.app.voice(audio, mime)
        status = int(result.pop("status", 200 if result.get("ok") else 400))
        self._json(result, status)

    def _read_voice_upload(self, content_type: str, limit: int) -> tuple[bytes, str]:
        header = str(content_type or "")
        ctype = header.split(";")[0].strip().lower()
        body = self._read_body(limit)
        if not body:
            raise VoiceUploadError("request body is empty")
        if ctype == "multipart/form-data":
            return _parse_multipart_audio(header, body)
        if ctype == "application/json":
            try:
                parsed = json.loads(body)
            except json.JSONDecodeError as exc:
                raise VoiceUploadError(f"invalid JSON body: {exc.msg}") from None
            if not isinstance(parsed, dict):
                raise VoiceUploadError("JSON body must be an object")
            return _parse_json_audio(parsed)
        if _is_audio_type(ctype):
            return body, ctype
        raise VoiceUploadError(
            f"unsupported content type: {ctype or 'missing'} (send multipart/form-data "
            "with an audio part, application/json with audio_b64, or a raw audio/* body)",
            415,
        )

    def _discard_body(self) -> None:
        """Read and drop a request body we do not use (or close the connection if it is odd)."""
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length < 0 or length > MAX_BODY_BYTES:
            self.close_connection = True
            return
        if length:
            self.rfile.read(length)

    def _read_body(self, limit: int) -> bytes:
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            raise ValueError("Content-Length header is required")
        try:
            length = int(raw_length)
        except ValueError:
            raise ValueError("invalid Content-Length header") from None
        if length < 0:
            raise ValueError("invalid Content-Length header")
        if length > limit:
            raise _BodyTooLarge(f"request body is too large (max {limit} bytes)")
        body = self.rfile.read(length)
        if len(body) != length:
            raise ValueError("incomplete request body")
        return body

    def _read_json(self) -> dict:
        # POST /api/chat without a body was historically allowed (it then
        # failed the "message is required" check); keep that shape.
        if self.headers.get("Content-Length") is None:
            return {}
        body = self._read_body(MAX_BODY_BYTES)
        try:
            parsed = json.loads(body or b"{}")
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON body: {exc.msg}") from None
        if not isinstance(parsed, dict):
            raise ValueError("JSON body must be an object")
        return parsed

    def _serve_voice_audio(self, name: str) -> None:
        target = self.app.voice_audio_path(name)
        if target is None:
            self._json({"ok": False, "error": "no such voice reply"}, 404)
            return
        try:
            body = target.read_bytes()
        except OSError as exc:
            self._json({"ok": False, "error": f"cannot read the voice reply: {exc}"}, 404)
            return
        self._send(body, "audio/wav")


class _BodyTooLarge(ValueError):
    """Body exceeded the endpoint's cap -> HTTP 413."""


def _clamp_int(raw: str, low: int, high: int, default: int) -> int:
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, value))


def create_server(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    config_path: str | Path = DEFAULT_CONFIG,
    app: JarvisApp | None = None,
) -> ThreadingHTTPServer:
    """Build the HTTP server. Loopback only; port 0 picks an ephemeral port."""
    if host not in LOOPBACK_HOSTS:
        raise ValueError(
            f"the Jarvis UI binds loopback only; refusing to bind {host!r} "
            f"(allowed: {sorted(LOOPBACK_HOSTS)})"
        )
    if not 0 <= int(port) <= 65535:
        raise ValueError(f"invalid port: {port!r}")
    app = app or JarvisApp(config_path, host, int(port))
    httpd = ThreadingHTTPServer((host, int(port)), _Handler)
    httpd.daemon_threads = True
    httpd.app = app  # type: ignore[attr-defined]
    bound_host, bound_port = httpd.server_address[0], httpd.server_address[1]
    app.host, app.port = str(bound_host), int(bound_port)
    return httpd


def run_ui(
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
    config_path: str | Path = DEFAULT_CONFIG,
) -> int:
    """`jarvis ui` entry point: load the config once, then serve until Ctrl-C."""
    try:
        JarvisConfig.load(config_path)  # fail fast with a clean ConfigError
    except ConfigError:
        raise
    except OSError as exc:
        print(f"error: cannot read config {config_path}: {exc}", file=sys.stderr)
        return 1
    app = JarvisApp(config_path, host, int(port))
    try:
        httpd = create_server(host, int(port), config_path, app=app)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"error: cannot bind {host}:{port}: {exc}", file=sys.stderr)
        return 1

    bound_host, bound_port = httpd.server_address[0], httpd.server_address[1]
    phone_httpd = None
    try:
        # Handlers first: whoever reads "Ctrl-C to stop" may signal the process at once.
        _install_stop_handlers()
        print(f"Jarvis UI  http://{bound_host}:{bound_port}/   (loopback only)")
        print(f"config     {config_path}")
        print("Ctrl-C to stop.")
        phone_httpd = start_phone_server(app)  # None unless `phone.enabled: true` (row 2368)
        httpd.serve_forever(poll_interval=0.4)
    except KeyboardInterrupt:
        print("\nstopping")
    finally:
        if phone_httpd is not None:
            phone_httpd.shutdown()
            phone_httpd.server_close()
        httpd.server_close()
    return 0


def _install_stop_handlers() -> None:
    """Make every way the UI can be stopped visible in the log.

    SIGTERM/SIGHUP (a closed terminal, a tool cleanup, another process's kill) used to end
    the UI silently with the log stopping at the last request. faulthandler also dumps a
    traceback on a fatal signal (SIGSEGV, SIGABRT) instead of dying without a trace.
    """
    import faulthandler
    import signal

    with contextlib.suppress(Exception):
        faulthandler.enable(file=sys.stderr, all_threads=True)
    if threading.current_thread() is not threading.main_thread():
        return

    def stop(signum, _frame) -> None:
        print(f"[ui] received {signal.Signals(signum).name}; stopping", file=sys.stderr, flush=True)
        raise KeyboardInterrupt

    for name in ("SIGTERM", "SIGHUP"):
        sig = getattr(signal, name, None)
        if sig is not None:
            with contextlib.suppress(ValueError, OSError):
                signal.signal(sig, stop)


# ---------------------------------------------------------------------------
# phone dashboard (row 2368, Lane H4): a SEPARATE HTTPS server, strict allowlist
#
# Nothing below shares routing with `_Handler._route_get/_route_post` above: the
# subclass reuses only the byte plumbing (`_send`, `_json`, `_read_body`,
# `_read_voice_upload`). Pairing/tokens/rate limits live in `phone.py`.
# Default OFF; loopback only until `phone.allow_lan` is reviewed (docs/phone.md).
# ---------------------------------------------------------------------------

PHONE_PAGE_FILE = Path(__file__).with_name("static") / "phone.html"
_PHONE_GET = frozenset({"/phone", "/phone/", "/phone/api/status", "/phone/api/conversations"})
_PHONE_POST = frozenset(
    {
        "/phone/api/pair/hello",
        "/phone/api/pair/confirm",
        "/phone/api/pair/complete",
        "/phone/api/chat",
        "/phone/api/voice",
        "/phone/api/logout",
    }
)
_PHONE_AUDIO_PREFIX = "/phone/api/voice/audio/"
_PHONE_PUBLIC = frozenset(
    {"/phone", "/phone/", "/phone/api/pair/hello", "/phone/api/pair/confirm", "/phone/api/pair/complete"}
)
_PHONE_METHODS = frozenset({"GET", "HEAD", "POST"})  # everything else is 405 before any do_* runs
_PHONE_ERRORS = {
    400: "bad request",
    404: "not found",
    405: "method not allowed",
    408: "request timeout",
    413: "request too large",
    414: "request too long",
    417: "expectation not supported",
    415: "unsupported media type",
    431: "request headers too large",
    501: "method not allowed",
    505: "http version not supported",
}
_phone_page_cache: str | None = None


def _phone_page() -> str:
    global _phone_page_cache
    if _phone_page_cache is None:
        _phone_page_cache = PHONE_PAGE_FILE.read_text(encoding="utf-8")
    return _phone_page_cache


class _BodyReader:
    """rfile wrapper: every body `read(n)` runs under a total deadline (5 s + n at 64 KB/s, max 60 s)."""

    def __init__(self, inner, server, sock):
        self._inner, self._server, self._sock = inner, server, sock

    def read(self, n: int = -1):
        size = 65536 if n is None or n < 0 else int(n)
        self._server.arm(self._sock, min(self._server.BODY_MAX_S, self._server.BODY_BASE_S + size / self._server.BODY_MIN_RATE))
        try:
            return self._inner.read(n)
        finally:
            self._server.arm(self._sock, None)

    def __getattr__(self, name):
        return getattr(self._inner, name)


class _PhoneHandler(_Handler):
    """The phone port. It reuses only the byte plumbing of the admin handler.

    Every HTTP method is decided HERE: `parse_request` answers anything but GET/HEAD/POST with 405 before a
    `do_*` can run, and this class defines every `do_*` itself, so a method added to the admin handler later
    never goes live on the phone port (test: `test_phone_handler_defines_every_do_method_itself`).
    """

    server_version = "JarvisPhone"
    sys_version = ""
    protocol_version = "HTTP/1.1"
    timeout = 10  # per socket operation; the total deadlines live in `_PhoneServer` (slow-connection defence)
    _status = 0
    _device_id = ""

    @property
    def phone(self):
        return self.server.phone  # type: ignore[attr-defined]

    # -- plumbing ---------------------------------------------------------------

    def setup(self) -> None:
        # The TLS handshake runs here (in the worker thread, under the server's handshake deadline), never in accept().
        self.request.settimeout(10)
        self.request.do_handshake()
        super().setup()
        self.rfile = _BodyReader(self.rfile, self.server, self.request)

    def handle_one_request(self) -> None:
        # request line + headers (also the keep-alive wait) must finish within one total deadline
        self.server.arm(self.request, self.server.IDLE_S)
        try:
            super().handle_one_request()
        finally:
            self.server.arm(self.request, None)
            self.server.touch(self.request)  # idle time counts from the end of the last request

    def parse_request(self) -> bool:
        ok = super().parse_request()
        if ok and self.request_version not in ("HTTP/1.0", "HTTP/1.1"):
            self.request_version = "HTTP/1.1"  # `HTTP/0.9` would make the stdlib write a bare body without headers (N-05)
            self.close_connection = True
        self.server.arm(self.request, None)  # headers are in: the handler (chat can be slow) has no read deadline
        if ok and self.command not in _PHONE_METHODS:
            self._refuse_method()
            return False
        return ok

    def version_string(self) -> str:
        return self.server_version  # no trailing space / python version

    def log_message(self, format: str, *args) -> None:  # noqa: A002 - stdlib signature
        try:
            line = format % args
        except (TypeError, ValueError):
            line = str(format)
        sys.stderr.write("[phone] %s\n" % phone_module.clean_log(line))

    def log_request(self, code="-", size="-") -> None:
        # method + path without the query string only: no request line, no headers; control chars stripped.
        path = str(getattr(self, "path", "") or "").partition("?")[0]
        sys.stderr.write(
            "[phone] %s %s %s\n"
            % (phone_module.clean_log(getattr(self, "command", "") or "-", 16), phone_module.clean_log(path, 100), code)
        )

    def handle_expect_100(self) -> bool:
        """Never answer `100 Continue` before the method, Host and token were checked (N-04): a flat 417."""
        self.send_error(417)
        return False

    def end_headers(self) -> None:
        if self.close_connection and not any(h.lower().startswith(b"connection:") for h in getattr(self, "_headers_buffer", [])):
            self.send_header("Connection", "close")  # say so when the server will hang up (lifetime cap, errors)
        super().end_headers()

    def send_error(self, code, message=None, explain=None) -> None:  # noqa: A003 - stdlib signature
        """JSON with the security headers, never the stdlib HTML page (which echoes request text)."""
        self.close_connection = True
        if self.request_version not in ("HTTP/1.0", "HTTP/1.1"):
            self.request_version = "HTTP/1.1"  # an odd version string still gets a status line and headers (N-05)
        with contextlib.suppress(OSError, ValueError):
            self._json({"ok": False, "error": _PHONE_ERRORS.get(int(code), "request refused")}, int(code))

    def _send(self, body: bytes, content_type: str, status: int = 200) -> None:
        self._status = status
        if status >= 400:
            # An error can leave an unread body on a keep-alive socket (any method): drop the connection.
            self.close_connection = True
        super()._send(body, content_type, status)

    # -- guards -------------------------------------------------------------------

    def _host_ok(self) -> bool:
        hosts = self.headers.get_all("Host") or []
        return len(hosts) == 1 and self.phone.host_ok(hosts[0])

    def _origin_ok(self) -> bool:
        origins = self.headers.get_all("Origin") or []
        if not origins:
            return True
        return len(origins) == 1 and origins[0].strip().lower() in self.phone.origins

    def _bearer(self) -> str | None:
        value = (self.headers.get("Authorization") or "").strip()
        scheme, _, token = value.partition(" ")
        return token.strip() if scheme.lower() == "bearer" and token.strip() else None

    def _admit(self, path: str) -> dict | None:
        """Host, Origin, then (for non-public routes) token + rate. Sends the refusal itself."""
        if not self._host_ok():
            self._json({"ok": False, "error": "forbidden host"}, 403)
            return None
        if not self._origin_ok():
            self._json({"ok": False, "error": "forbidden origin"}, 403)
            return None
        if path in _PHONE_PUBLIC:
            return {}
        device = self.phone.store.verify_token(self._bearer())
        if not device:
            self._json({"ok": False, "error": "not signed in"}, 401)
            return None
        self._device_id = device["id"]
        # A paired phone no longer counts as an unauthenticated socket, but it has caps too (per phone and in
        # total, N-01): past them the oldest-idle socket of the heaviest phone goes, or this request is refused.
        if not self.server.authenticate(self.request, device["id"]):
            self.close_connection = True
            self._json({"ok": False, "error": "too many open connections for this phone"}, 429)
            return None
        if self.server.life_over(self.request):
            self.close_connection = True  # a connection lives at most AUTH_LIFE_S; the phone just opens a new one
        if not self.phone.rate.allow(device["id"]):
            self._json({"ok": False, "error": "too many requests, slow down"}, 429)
            return None
        return device

    def _audit(self) -> None:
        path = self.path.partition("?")[0]
        # Page loads and unknown paths are noise; everything else (incl. refusals) is recorded.
        if not self._status or self._status == 404 or path in ("/phone", "/phone/"):
            return
        self.phone.audit.record(
            "request", device=self._device_id, path=path[:100], status=self._status, ip=self.client_address[0]
        )

    # -- dispatch -----------------------------------------------------------------

    def _guarded(self, route) -> None:
        self._status = 0
        try:
            route()
        except (BrokenPipeError, ConnectionResetError, TimeoutError, ssl.SSLError):
            pass
        except Exception as exc:  # noqa: BLE001 - the phone server must not die
            if not self._sent:
                self.log_message("%s internal error: %s", self.command, type(exc).__name__)
                self._json({"ok": False, "error": "internal error"}, 500)
        finally:
            self._audit()

    def do_GET(self) -> None:  # noqa: N802
        self._guarded(self._phone_get)

    def do_HEAD(self) -> None:  # noqa: N802
        self._guarded(self._phone_get)

    def do_POST(self) -> None:  # noqa: N802
        self._guarded(self._phone_post)

    def _refuse_method(self) -> None:
        """405 for every method but GET/HEAD/POST (Host still checked first)."""
        self._guarded(self._method_refusal)

    def _method_refusal(self) -> None:
        if not self._host_ok():
            self._json({"ok": False, "error": "forbidden host"}, 403)
            return
        self._json({"ok": False, "error": "method not allowed"}, 405)

    # Never inherited from the admin handler: the phone class names each of these itself.
    do_PUT = do_DELETE = do_PATCH = do_OPTIONS = _refuse_method  # noqa: N815

    def _phone_get(self) -> None:
        path = self.path.partition("?")[0]
        query = self.path.partition("?")[2]
        is_audio = path.startswith(_PHONE_AUDIO_PREFIX)
        if path not in _PHONE_GET and path not in _PHONE_POST and not is_audio:
            if not self._host_ok():
                self._json({"ok": False, "error": "forbidden host"}, 403)
                return
            self._json({"ok": False, "error": "not found"}, 404)
            return
        device = self._admit(path)
        if device is None:
            return
        if path in _PHONE_POST:
            self._json({"ok": False, "error": "method GET not allowed"}, 405)
            return
        if path in ("/phone", "/phone/"):
            self._csp_nonce = secrets.token_urlsafe(16)
            page = _phone_page().replace("__NONCE__", self._csp_nonce)
            self._send(page.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path == "/phone/api/status":
            self._json({"ok": True, "data": self._phone_status(device)})
            return
        if path == "/phone/api/conversations":
            limit = _clamp_int((parse_qs(query).get("limit") or ["20"])[0], 1, 50, 20)
            # Titles only (P-05): no message text, preview or count ever leaves for the phone.
            items = [
                {"id": c.id, "title": c.title, "updated_at": c.updated_at}
                for c in self.phone.conversations().list(limit)
            ]
            self._json({"ok": True, "data": {"conversations": items}})
            return
        self._serve_voice_audio(unquote(path[len(_PHONE_AUDIO_PREFIX):]))

    def _phone_post(self) -> None:
        path = self.path.partition("?")[0]
        if path not in _PHONE_POST:
            if path in _PHONE_GET or path.startswith(_PHONE_AUDIO_PREFIX):
                if not self._host_ok():
                    self._json({"ok": False, "error": "forbidden host"}, 403)
                    return
                self._json({"ok": False, "error": "method POST not allowed"}, 405)
                return
            if not self._host_ok():
                self._json({"ok": False, "error": "forbidden host"}, 403)
                return
            self._json({"ok": False, "error": "not found"}, 404)
            return
        device = self._admit(path)
        if device is None:
            return
        if path == "/phone/api/pair/hello":
            self._pair_hello()
        elif path == "/phone/api/pair/confirm":
            self._pair_confirm()
        elif path == "/phone/api/pair/complete":
            self._pair_complete()
        elif path == "/phone/api/chat":
            self._phone_chat(device)
        elif path == "/phone/api/voice":
            self._phone_voice(device)
        else:  # /phone/api/logout
            self._discard_body()
            self.phone.store.revoke(device["id"])
            self._json({"ok": True})

    # -- JSON body ------------------------------------------------------------------

    def _body_json(self, limit: int) -> dict | None:
        if not self._require_json_type():
            return None
        try:
            raw = self._read_body(limit)
        except _BodyTooLarge as exc:
            self._json({"ok": False, "error": str(exc)}, 413)
            return None
        except ValueError as exc:
            self._json({"ok": False, "error": str(exc)}, 400)
            return None
        try:
            parsed = json.loads(raw or b"{}")
        except (ValueError, RecursionError):
            self._json({"ok": False, "error": "invalid JSON body"}, 400)
            return None
        if not isinstance(parsed, dict):
            self._json({"ok": False, "error": "JSON body must be an object"}, 400)
            return None
        return parsed

    # -- pairing: hello -> confirm (manual fingerprint compare) -> complete ---------------------

    def _peer(self) -> str:
        return phone_module.address_key(self.client_address[0])

    def _pair_step(self) -> tuple[dict, bool] | None:
        """Shared start of every pairing call -> (body, code id is live). Sends the refusal itself."""
        key = self._peer()
        if self.phone.gate.locked(key):
            self._json({"ok": False, "error": "too many wrong codes from this address, try again later"}, 429)
            return None
        body = self._body_json(phone_module.MAX_PAIR_BODY)
        if body is None:
            return None
        live = self.phone.store.code_live(body.get("cid"))
        if not live and not self.phone.gate.allow_blind(key):
            # Only requests WITHOUT a live code id are throttled; a flood never blocks the real pairing.
            self._json({"ok": False, "error": "too many requests, try again in a minute"}, 429)
            return None
        return body, live

    def _pair_refuse(self, live: bool, status: int = 403, error: str = "invalid or expired code") -> None:
        if live:  # only a wrong code for a live code id counts as guessing
            self.phone.gate.fail(self._peer())
        self._json({"ok": False, "error": error}, status)

    def _pair_hello(self) -> None:
        step = self._pair_step()
        if step is None:
            return
        body, live = step
        cid, nonce = body.get("cid"), body.get("nonce")
        if not isinstance(cid, str) or not isinstance(nonce, str) or not phone_module.PAIR_NONCE_RE.match(nonce):
            self._pair_refuse(live, 400, "bad request")
            return
        self.server.refresh_tls()
        proof = self.phone.store.server_proof(cid, nonce, self.phone.fingerprint)
        if proof is None:
            self._pair_refuse(live)
            return
        self._json({"ok": True, "proof": proof, "fingerprint": self.phone.fingerprint})

    def _pair_confirm(self) -> None:
        """The person compared the short fingerprint with the Mac and tapped "They match"."""
        step = self._pair_step()
        if step is None:
            return
        body, live = step
        cid, code, shown = body.get("cid"), body.get("code"), body.get("fp")
        if not isinstance(cid, str) or not isinstance(code, str) or len(code) > 100 or not isinstance(shown, str) or len(shown) > 64:
            self._pair_refuse(live, 400, "bad request")
            return
        self.server.refresh_tls()
        try:
            self.phone.store.confirm(cid, code, shown, self.phone.fingerprint)
        except phone_module.PairError as exc:
            if exc.reason == "order":
                self._json({"ok": False, "error": "start pairing again from the QR"}, 409)
            elif exc.reason == "mismatch":
                self._pair_refuse(live, 403, "the fingerprint does not match this server")
            else:
                self._pair_refuse(live)
            return
        self._json({"ok": True})

    def _pair_complete(self) -> None:
        step = self._pair_step()
        if step is None:
            return
        body, live = step
        cid, code = body.get("cid"), body.get("code")
        if not isinstance(cid, str) or not isinstance(code, str) or len(code) > 100:
            self._pair_refuse(live, 400, "bad request")
            return
        cfg = self.phone.cfg
        try:
            token, device = self.phone.store.redeem(
                cid, code, ttl_s=cfg.session_ttl_days * 86400, idle_s=cfg.session_idle_days * 86400
            )
        except phone_module.PairError as exc:
            if exc.reason == "limit":
                self._json({"ok": False, "error": "too many paired devices; revoke one first"}, 409)
            elif exc.reason == "unconfirmed":
                self._json({"ok": False, "error": "confirm the fingerprint first (They match)"}, 409)
            else:
                self._pair_refuse(live)
            return
        self._device_id = device["id"]
        self._json({"ok": True, "token": token, "device": {"id": device["id"], "name": device["name"]}, "expires": device["expires"]})

    # -- the allowed actions -------------------------------------------------------------

    def _phone_status(self, device: dict) -> dict:
        return {
            "service": "jarvis-phone",
            "version": VERSION,
            "time": datetime.now().astimezone().isoformat(timespec="seconds"),
            "voice": bool(self.app.voice_cfg().get("enabled")),
            "device": {"id": device["id"], "name": device["name"], "expires": device["expires"]},
        }

    def _busy(self) -> None:
        self._json({"ok": False, "error": "this phone already has requests running, wait a moment"}, 429)

    def _phone_chat(self, device: dict) -> None:
        # The call slot is claimed BEFORE the body is read (N-01): a trickled body holds one of the 2 slots.
        if not self.phone.begin_heavy(device["id"]):
            self._busy()
            return
        try:
            body = self._body_json(self.phone.cfg.max_chat_bytes)
            if body is None:
                return
            message = body.get("message")
            if not isinstance(message, str):
                self._json({"ok": False, "error": "message must be a string"}, 400)
                return
            history = body.get("history") if isinstance(body.get("history"), list) else None
            self.server.set_working(self.request, True)
            try:
                # No `profile`, tools or any other admin knob is read from the phone body.
                result = self.app.chat(message, history=history)
            finally:
                self.server.set_working(self.request, False)
        finally:
            self.phone.end_heavy(device["id"])
        if result.get("ok"):
            self._json(result)
            return
        detail = str(result.get("error") or "")
        if result.get("hint") or not _PHONE_SAFE_CHAT_ERROR.match(detail):
            # Never send an endpoint, path or exception text to the phone (P-12): detail stays in the local log.
            self.log_message("chat failed: %s", detail[:200])
            self._json({"ok": False, "error": "Jarvis could not answer right now. Try again in a moment."}, 502 if result.get("hint") else 400)
            return
        self._json({"ok": False, "error": detail}, 400)

    def _phone_voice(self, device: dict) -> None:
        # Slot first, then the upload (N-01): at most 2 uploads/calls per phone, each under the body deadline.
        if not self.phone.begin_heavy(device["id"]):
            self._busy()
            return
        try:
            try:
                limit = min(self.app.voice_cfg()["max_upload_bytes"], self.phone.cfg.max_voice_bytes)
                audio, mime = self._read_voice_upload(self.headers.get("Content-Type") or "", limit)
            except _BodyTooLarge as exc:
                self._json({"ok": False, "error": str(exc)}, 413)
                return
            except VoiceUploadError as exc:
                self._json({"ok": False, "error": self._phone_voice_error(str(exc), exc.status)}, exc.status)
                return
            except ValueError as exc:
                self._json({"ok": False, "error": str(exc)}, 400)
                return
            self.server.set_working(self.request, True)
            try:
                result = self.app.voice(audio, mime)
            finally:
                self.server.set_working(self.request, False)
        finally:
            self.phone.end_heavy(device["id"])
        status = int(result.pop("status", 200 if result.get("ok") else 400))
        result.pop("hint", None)
        if not result.get("ok"):
            result["error"] = self._phone_voice_error(str(result.get("error") or ""), status)
        data = result.get("data")
        if isinstance(data, dict):
            if data.get("tts_error"):
                self.log_message("voice reply speech failed: %s", str(data["tts_error"])[:200])
                data["tts_error"] = "speech unavailable"
            if str(data.get("audio_url") or "").startswith("/api/voice/audio/"):
                data["audio_url"] = "/phone" + data["audio_url"]
        self._json(result, status)

    def _phone_voice_error(self, detail: str, status: int) -> str:
        """Short, generic voice error for the phone (P-12); the detail (paths, ffmpeg output) stays local."""
        if detail:
            self.log_message("voice failed (%s): %s", status, detail[:200])
        if status >= 500:
            return "Voice is not available right now."
        return phone_module.clean_log(detail.split(":", 1)[0], 120) or "Could not use that audio."


_PHONE_SAFE_CHAT_ERROR = re.compile(r"^(message is required|message is too long \(max \d+ characters\))$")


class _PhoneServer(ThreadingHTTPServer):
    """HTTPS server with worker caps, total read deadlines and socket budgets (P-02, N-01, N-02).

    A reaper thread closes any socket past its phase deadline (TLS handshake, request line + headers, one body
    read), however slowly bytes trickle in. The socket budgets live in `phone.ConnTable`: unauthenticated
    sockets `MAX_UNAUTH` in total and `MAX_PER_ADDR` per address; paired phones `MAX_AUTH` in total and
    `MAX_PER_TOKEN` per phone. The abusive source (most sockets) pays first, a legit young socket of another
    address is never pushed out, and worker slots (`MAX_CONNECTIONS` = both budgets) never run dry.
    """

    daemon_threads = True
    request_queue_size = 16
    MAX_UNAUTH = 16
    MAX_PER_ADDR = 4
    MAX_AUTH = 24
    MAX_PER_TOKEN = 6
    MAX_CONNECTIONS = MAX_UNAUTH + MAX_AUTH
    YOUNG_S = 2.0  # a socket this young from another address is never evicted for a newcomer
    AUTH_LIFE_S = 900.0  # one connection serves a phone at most this long, then it reconnects
    HANDSHAKE_S = 10.0
    IDLE_S = 15.0  # request line + headers, also the keep-alive wait
    BODY_BASE_S = 5.0
    BODY_MIN_RATE = 65536.0  # bytes per second a body must sustain
    BODY_MAX_S = 60.0
    REAP_EVERY_S = 0.25
    MAINTAIN_EVERY_S = 3600.0

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._slots = threading.BoundedSemaphore(self.MAX_CONNECTIONS)
        self._table = phone_module.ConnTable()
        self._stop = threading.Event()
        self._reaper: threading.Thread | None = None
        self._tls_lock = threading.Lock()
        self._tls_ctx = None
        self._tls_dir = None
        self._tls_hosts: list[str] = []

    # -- connection bookkeeping ---------------------------------------------------------------

    def arm(self, sock, seconds: float | None) -> None:
        self._table.arm(sock, None if seconds is None else time.monotonic() + float(seconds))

    def touch(self, sock) -> None:
        self._table.touch(sock, time.monotonic())

    def set_working(self, sock, working: bool) -> None:
        self._table.set_working(sock, working)

    def authenticate(self, sock, device_id: str) -> bool:
        """The token of `sock` checked out. False: this phone is at its socket cap and every socket is mid-call."""
        ok, victims = self._table.authenticate(
            sock, device_id, time.monotonic(), max_auth=self.MAX_AUTH, per_token=self.MAX_PER_TOKEN
        )
        for victim in victims:
            self._kill(victim)
        return ok

    def life_over(self, sock) -> bool:
        conn = self._table.get(sock)
        return conn is not None and time.monotonic() - conn.born > self.AUTH_LIFE_S

    @staticmethod
    def _kill(conn) -> None:
        phone_module.ConnTable.kill(conn)
        with contextlib.suppress(OSError, ValueError, TypeError):
            socket.socket.shutdown(conn.sock, socket.SHUT_RDWR)  # base shutdown: the SSL layer stays intact

    def _ensure_reaper(self) -> None:
        if self._reaper is None or not self._reaper.is_alive():
            self._reaper = threading.Thread(target=self._reap_loop, name="phone-reaper", daemon=True)
            self._reaper.start()

    def _reap_loop(self) -> None:
        next_maintenance = time.monotonic() + self.MAINTAIN_EVERY_S
        while not self._stop.wait(self.REAP_EVERY_S):
            now = time.monotonic()
            for conn in self._table.late(now):
                self._kill(conn)
            if now >= next_maintenance:
                next_maintenance = now + self.MAINTAIN_EVERY_S
                with contextlib.suppress(Exception):
                    self.refresh_tls(renew=True)

    def process_request(self, request, client_address) -> None:
        key = phone_module.address_key(client_address[0])
        now = time.monotonic()
        conn, victims = self._table.add(
            request, key, now, now + self.HANDSHAKE_S,
            max_unauth=self.MAX_UNAUTH, per_addr=self.MAX_PER_ADDR, protect_s=self.YOUNG_S,
        )
        for victim in victims:
            self._kill(victim)
        if conn is None:  # nobody could be pushed out fairly: the newcomer is turned away
            self.shutdown_request(request)
            return
        self._ensure_reaper()
        if not self._slots.acquire(timeout=1.0):  # cap worker threads
            self._forget(request)
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._slots.release()
            self._forget(request)
            raise

    def _forget(self, request) -> None:
        self._table.forget(request)

    def process_request_thread(self, request, client_address) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._forget(request)
            self._slots.release()

    def server_close(self) -> None:
        self._stop.set()
        super().server_close()

    def handle_error(self, request, client_address) -> None:
        # A bad TLS handshake, a reaped slow socket or a plain-HTTP probe is routine: one short line, no traceback.
        err = sys.exc_info()[1]
        print(f"[phone] connection from {phone_module.clean_log(client_address[0], 45)} dropped: {type(err).__name__}", file=sys.stderr)

    # -- certificate rotation (P-10): new connections use the new cert, pairing uses its fingerprint -------

    def refresh_tls(self, renew: bool = False) -> None:
        """Reload the certificate when the file changed (CLI regenerated it); `renew` also renews when due."""
        if self._tls_ctx is None:
            return
        with self._tls_lock:
            if renew:
                material = tls_util.ensure_cert(self._tls_dir, self._tls_hosts)
            else:
                material = None
            # The pair is read AND loaded under the shared flock: the CLI replaces key then cert under the exclusive
            # one, so no half-replaced pair is ever seen (N-07). A pair that still does not load keeps the old context.
            with tls_util.shared_lock(self._tls_dir):
                if material is None:
                    cert = self._tls_dir / "cert.pem"
                    material = tls_util.TlsMaterial(cert, self._tls_dir / "key.pem", tls_util.fingerprint_of(cert))
                if material.fingerprint != self.phone.fingerprint:  # type: ignore[attr-defined]
                    try:
                        self._tls_ctx.load_cert_chain(str(material.cert_path), str(material.key_path))
                    except (ssl.SSLError, OSError):
                        return  # try again on the next request or hourly check; the old certificate keeps serving
                    self.phone.fingerprint = material.fingerprint  # type: ignore[attr-defined]


def create_phone_server(app: JarvisApp, cfg, store=None, tls_dir: str | Path | None = None) -> _PhoneServer:
    """Build the phone HTTPS server. Loopback unless `cfg.allow_lan`; port 0 picks an ephemeral port."""
    try:
        wildcard = ipaddress.ip_address(str(cfg.bind_host)).is_unspecified
    except ValueError:
        wildcard = str(cfg.bind_host) in ("", "*", "0")
    if wildcard or str(cfg.bind_host) in ("*", "0", ""):
        raise ValueError("the phone server never binds a wildcard address (0.0.0.0, ::); set one explicit LAN address")
    if cfg.bind_host not in LOOPBACK_HOSTS and not cfg.allow_lan:
        raise ValueError(
            f"the phone server binds loopback only; refusing {cfg.bind_host!r} (phone.allow_lan is false)"
        )
    store = store or phone_module.PhoneStore()
    hosts = phone_module.cert_hosts(cfg)
    material = tls_util.ensure_cert(tls_dir or store.tls_dir, hosts)
    httpd = _PhoneServer((cfg.bind_host, int(cfg.port)), _PhoneHandler)
    ctx = tls_util.server_context(material)
    httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True, do_handshake_on_connect=False)
    httpd.app = app  # type: ignore[attr-defined]
    httpd.phone = phone_module.PhoneService(cfg, store, material.fingerprint, httpd.server_address[1])  # type: ignore[attr-defined]
    httpd._tls_ctx, httpd._tls_dir, httpd._tls_hosts = ctx, Path(tls_dir or store.tls_dir), hosts
    return httpd


def start_phone_server(app: JarvisApp) -> _PhoneServer | None:
    """Start the phone server in a daemon thread when `phone.enabled`; None when off or on error."""
    cfg = phone_module.PhoneConfig.from_raw(app.cfg().raw)
    for problem in cfg.problems:
        print(f"[phone] config: {problem}", file=sys.stderr)
    if not cfg.enabled:
        return None
    try:
        httpd = create_phone_server(app, cfg)
    except (ValueError, OSError, tls_util.TlsError) as exc:
        print(f"[phone] not started: {exc}", file=sys.stderr)
        return None
    thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.4}, daemon=True)
    thread.start()
    where = "LAN" if cfg.allow_lan else "loopback only"
    print(f"Jarvis phone  https://{cfg.host}:{httpd.server_address[1]}/phone   ({where}; `jarvis phone pair`)")
    return httpd


# ---------------------------------------------------------------------------
# the page: one full-bleed dark dashboard, no external assets, no build step
# ---------------------------------------------------------------------------

PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="dark">
<title>Jarvis · AI-OS</title>
<style>
:root{
  --bg:#06080a; --panel:#0f1417; --panel2:#131a1f; --line:#1d262c; --line2:#28343c;
  --text:#e8eef4; --dim:#8ea0ae; --dim2:#6b7d8a;
  --acc:#34e0b0; --acc2:#58c7f5; --warn:#f5c451; --bad:#ff7a7a;
  --mono:ui-monospace,SFMono-Regular,"SF Mono",Menlo,Consolas,monospace;
}
*,*::before,*::after{box-sizing:border-box}
html,body{margin:0;padding:0;width:100%;min-height:100%}
body{
  background:
    radial-gradient(1200px 620px at 10% -12%, rgba(52,224,176,.10), transparent 62%),
    radial-gradient(1000px 520px at 102% -4%, rgba(88,199,245,.09), transparent 58%),
    var(--bg);
  color:var(--text);
  font:14px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,system-ui,sans-serif;
  -webkit-font-smoothing:antialiased;
}
a{color:var(--acc2);text-decoration:none}
.mono{font-family:var(--mono)}
.dim{color:var(--dim)}

/* shell: rail + main, full width, no centered column */
.app{display:grid;grid-template-columns:236px minmax(0,1fr);width:100%;min-height:100vh}
.rail{
  position:sticky;top:0;height:100vh;display:flex;flex-direction:column;gap:16px;
  padding:20px 14px 16px;border-right:1px solid var(--line);
  background:linear-gradient(180deg,rgba(15,20,23,.92),rgba(8,11,13,.96));
  backdrop-filter:blur(10px);
}
.brand{display:flex;align-items:center;gap:11px;padding:2px 6px 4px}
.mark{
  width:32px;height:32px;border-radius:10px;display:grid;place-items:center;
  background:linear-gradient(140deg,var(--acc),var(--acc2));color:#04120e;
  font-weight:800;font-size:15px;letter-spacing:-.02em;
  box-shadow:0 0 22px rgba(52,224,176,.35);
}
.brand-name{font-weight:650;letter-spacing:-.01em;line-height:1.1}
.brand-sub{font-size:10.5px;letter-spacing:.12em;text-transform:uppercase;color:var(--dim2)}
#nav{display:flex;flex-direction:column;gap:3px}
.nav-item{
  display:flex;align-items:center;gap:10px;width:100%;padding:9px 11px;
  border:1px solid transparent;border-radius:9px;background:transparent;color:var(--dim);
  font:inherit;font-size:13.5px;text-align:left;cursor:pointer;transition:.14s ease;
}
.nav-item:hover{background:rgba(255,255,255,.045);color:var(--text)}
.nav-item.active{background:rgba(52,224,176,.10);border-color:rgba(52,224,176,.26);color:#dcfbf2}
.nav-item .glyph{width:17px;text-align:center;opacity:.9;font-size:12.5px}
.nav-item em{margin-left:auto;font-style:normal;font-size:10px;letter-spacing:.09em;text-transform:uppercase;color:var(--dim2)}
.rail-foot{margin-top:auto;display:flex;flex-direction:column;gap:8px;padding:12px 8px 2px;border-top:1px solid var(--line)}
.dot-row{display:flex;align-items:center;gap:8px;font-size:12px;color:var(--dim)}
.dot{width:7px;height:7px;border-radius:99px;background:var(--dim2);box-shadow:0 0 0 3px rgba(255,255,255,.03)}
.dot.ok{background:var(--acc);box-shadow:0 0 0 3px rgba(52,224,176,.14)}
.dot.bad{background:var(--bad);box-shadow:0 0 0 3px rgba(255,122,122,.14)}
.endpoint{font:11px/1.45 var(--mono);color:var(--dim2);overflow-wrap:anywhere}

.main{min-width:0;width:100%;display:flex;flex-direction:column}
.topbar{
  position:sticky;top:0;z-index:6;display:flex;align-items:center;justify-content:space-between;
  gap:18px;padding:13px 30px;border-bottom:1px solid var(--line);
  background:rgba(6,8,10,.82);backdrop-filter:blur(12px);
}
.crumbs{display:flex;align-items:center;gap:9px;min-width:0}
.crumbs .sep{color:var(--dim2)}
h1{font-size:16px;font-weight:600;margin:0;letter-spacing:-.01em;white-space:nowrap}
.top-actions{display:flex;align-items:center;gap:10px}
.panel{display:none;padding:26px 30px 72px;width:100%}
.panel.active{display:block}
.panel-head{margin-bottom:18px}
.panel-head h2{font-size:19px;margin:0 0 3px;letter-spacing:-.015em;font-weight:620}
.panel-head p{margin:0;color:var(--dim);font-size:13px}

/* primitives */
.btn{
  background:rgba(52,224,176,.12);border:1px solid rgba(52,224,176,.30);color:#d8fff4;
  border-radius:9px;padding:8px 14px;font:inherit;font-size:13px;cursor:pointer;transition:.14s;
}
.btn:hover{background:rgba(52,224,176,.20)}
.btn.ghost{background:rgba(255,255,255,.04);border-color:var(--line2);color:var(--text)}
.btn.ghost:hover{background:rgba(255,255,255,.09)}
.badge{
  display:inline-flex;align-items:center;gap:6px;padding:3px 9px;border-radius:99px;
  font-size:10.5px;letter-spacing:.07em;text-transform:uppercase;border:1px solid var(--line2);color:var(--dim);
}
.badge.on{color:#bdf9e8;border-color:rgba(52,224,176,.34);background:rgba(52,224,176,.10)}
.badge.off{color:var(--dim2)}
.badge.warn{color:#ffe6ab;border-color:rgba(245,196,81,.32);background:rgba(245,196,81,.09)}
.badge.path{text-transform:none;letter-spacing:0;font-family:var(--mono);font-size:10.5px;color:var(--dim)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px;align-items:start}
.card{
  border:1px solid var(--line);border-radius:14px;padding:18px;min-width:0;
  background:linear-gradient(180deg,rgba(19,26,31,.92),rgba(12,17,20,.92));
}
.card-h{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:10px}
.card h3{margin:0;font-size:11px;letter-spacing:.11em;text-transform:uppercase;color:var(--dim2);font-weight:640}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(196px,1fr));gap:14px;margin-bottom:18px}
.stat{border:1px solid var(--line);border-radius:14px;padding:16px 18px;background:linear-gradient(180deg,rgba(19,26,31,.85),rgba(11,15,18,.9))}
.stat .k{font-size:10.5px;letter-spacing:.11em;text-transform:uppercase;color:var(--dim2)}
.stat .n{font:600 30px/1.15 var(--mono);letter-spacing:-.03em;margin-top:6px}
.stat .s{font-size:12px;color:var(--dim);margin-top:2px}
.kv{display:flex;justify-content:space-between;gap:16px;padding:7px 0;border-bottom:1px dashed rgba(255,255,255,.055);font-size:13px}
.kv:last-child{border-bottom:0}
.kv span{color:var(--dim);flex:none}
.kv b{font-weight:500;text-align:right;overflow-wrap:anywhere;min-width:0}
.empty{color:var(--dim2);font-size:13px;padding:6px 0}
.loading{color:var(--dim2);font:12.5px var(--mono);padding:16px 0}
.alert{border:1px solid;border-radius:11px;padding:11px 13px;font-size:12.8px;margin:0 0 12px;overflow-wrap:anywhere}
.alert.bad{background:rgba(255,122,122,.08);border-color:rgba(255,122,122,.28);color:#ffd9d9}
.alert.warn{background:rgba(245,196,81,.08);border-color:rgba(245,196,81,.30);color:#ffe9bd}
.alert.info{background:rgba(88,199,245,.07);border-color:rgba(88,199,245,.24);color:#d3ecff}
.bar{height:8px;border-radius:99px;background:rgba(255,255,255,.07);overflow:hidden;margin:11px 0 6px}
.bar i{display:block;height:100%;border-radius:99px;background:linear-gradient(90deg,var(--acc),var(--acc2))}
.bar i.hot{background:linear-gradient(90deg,var(--warn),var(--bad))}

table{width:100%;border-collapse:collapse;font-size:13px}
th{
  text-align:left;font-size:10px;letter-spacing:.1em;text-transform:uppercase;color:var(--dim2);
  font-weight:640;padding:0 12px 8px 0;border-bottom:1px solid var(--line);white-space:nowrap;
}
td{padding:9px 12px 9px 0;border-bottom:1px solid rgba(255,255,255,.05);vertical-align:top;overflow-wrap:anywhere}
tr:last-child td{border-bottom:0}
td.num{font-family:var(--mono);text-align:right;white-space:nowrap}
.tablewrap{overflow-x:auto}

input[type=text],input[type=search],textarea,select{
  background:#080b0e;border:1px solid var(--line2);color:var(--text);border-radius:9px;
  padding:10px 12px;font:inherit;width:100%;
}
select{width:auto;padding:8px 10px}
input:focus,textarea:focus,select:focus{outline:0;border-color:rgba(52,224,176,.5);box-shadow:0 0 0 3px rgba(52,224,176,.10)}
.toolbar{display:flex;gap:10px;align-items:center;margin-bottom:16px;flex-wrap:wrap}
.toolbar .grow{flex:1;min-width:180px}

/* chat */
.chat-wrap{
  display:flex;flex-direction:column;height:calc(100vh - 208px);min-height:360px;
  border:1px solid var(--line);border-radius:14px;background:rgba(11,16,19,.85);overflow:hidden;
}
.chat-log{flex:1;overflow-y:auto;padding:20px;display:flex;flex-direction:column;gap:13px}
.msg{
  padding:11px 14px;border-radius:12px;font-size:14px;white-space:pre-wrap;overflow-wrap:anywhere;
  width:fit-content;max-inline-size:min(920px,88%);
}
.msg.user{align-self:flex-end;background:rgba(88,199,245,.13);border:1px solid rgba(88,199,245,.28)}
.msg.bot{align-self:flex-start;background:rgba(255,255,255,.045);border:1px solid var(--line)}
.msg.err{align-self:flex-start;background:rgba(255,122,122,.09);border-color:rgba(255,122,122,.32);color:#ffdada}
.msg .who{display:block;font-size:9.5px;letter-spacing:.11em;text-transform:uppercase;color:var(--dim2);margin-bottom:5px}
.chat-form{display:flex;gap:10px;padding:13px;border-top:1px solid var(--line);background:rgba(8,11,14,.92)}
.chat-form textarea{resize:none;height:54px;line-height:1.5}
.mic{
  display:inline-flex;align-items:center;justify-content:center;gap:8px;
  min-width:104px;white-space:nowrap;
}
.mic .livedot{display:none;width:8px;height:8px;border-radius:99px;background:var(--bad);box-shadow:0 0 0 3px rgba(255,122,122,.18)}
.mic.rec{border-color:rgba(255,122,122,.55);background:rgba(255,122,122,.16);color:#ffe1e1}
.mic.rec .livedot{display:inline-block;animation:pulse 1.1s ease-in-out infinite}
.mic:disabled{opacity:.6;cursor:not-allowed}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.25}}
.voice-row{
  display:flex;align-items:center;gap:8px;padding:0 14px 12px;
  background:rgba(8,11,14,.92);font:11.5px/1.5 var(--mono);color:var(--dim2);
  overflow-wrap:anywhere;
}

/* gallery + config */
.gallery{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:12px;margin-top:4px}
.shot{border:1px solid var(--line);border-radius:10px;overflow:hidden;background:#080b0e}
.shot img{display:block;width:100%;height:auto}
.shot .cap{padding:8px 10px;font:11px/1.45 var(--mono);color:var(--dim);overflow-wrap:anywhere}
pre.yaml{
  margin:0;padding:18px;border:1px solid var(--line);border-radius:12px;background:#070a0c;
  color:#cfe3dc;font:12.5px/1.62 var(--mono);overflow:auto;white-space:pre;max-height:calc(100vh - 250px);
}

/* narrow: the rail becomes a top bar, the main column keeps 100% width */
@media (width < 900px){
  .app{grid-template-columns:1fr}
  .rail{
    position:static;height:auto;width:100%;flex-direction:row;flex-wrap:wrap;align-items:center;
    gap:10px;padding:12px 14px;border-right:0;border-bottom:1px solid var(--line);
  }
  #nav{flex-direction:row;flex-wrap:wrap;gap:5px;width:100%;order:3}
  .nav-item{width:auto;padding:7px 10px;font-size:12.5px}
  .nav-item em{display:none}
  .rail-foot{margin:0 0 0 auto;border-top:0;padding:0;flex-direction:row;align-items:center;gap:12px}
  .endpoint{display:none}
  .panel{padding:18px 16px 60px}
  .topbar{padding:11px 16px}
  .chat-wrap{height:calc(100vh - 300px)}
}
.tabs { display: flex; gap: 6px; margin: 10px 0 12px; border-bottom: 1px solid var(--line, #262626); }
.tab { background: none; border: 0; border-bottom: 2px solid transparent; color: var(--dim, #9a9a9a);
  padding: 8px 12px; cursor: pointer; font: inherit; }
.tab.active { color: var(--fg, #e8e8e8); border-bottom-color: var(--accent, #6ea8fe); }
.tab-body { min-height: 120px; }
.rows { display: flex; flex-direction: column; gap: 8px; }
.row { display: flex; gap: 12px; align-items: flex-start; justify-content: space-between;
  border: 1px solid var(--line, #262626); border-radius: 8px; padding: 10px 12px; }
.row-main { min-width: 0; }
.row-title { font-weight: 600; }
.row-sub { color: var(--dim, #9a9a9a); font-size: 12px; }
.mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
.dim { color: var(--dim, #9a9a9a); }
.empty { color: var(--dim, #9a9a9a); padding: 14px 2px; }
pre.yaml, pre.detail { margin: 10px 0 0; padding: 12px; overflow: auto; max-height: 420px;
  background: rgba(255,255,255,0.03); border: 1px solid var(--line, #262626); border-radius: 8px;
  font-size: 12px; }
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th, td { text-align: left; padding: 7px 8px; border-bottom: 1px solid var(--line, #262626); vertical-align: top; }
th { color: var(--dim, #9a9a9a); font-weight: 500; }
</style>
</head>
<body>
<div class="app">
  <aside class="rail">
    <div class="brand">
      <div class="mark">J</div>
      <div>
        <div class="brand-name">Jarvis</div>
        <div class="brand-sub">AI-OS · local</div>
      </div>
    </div>
    <nav id="nav">
      <button class="nav-item active" data-panel="overview"><span class="glyph">◈</span>Overview<em>live</em></button>
      <button class="nav-item" data-panel="chat"><span class="glyph">▣</span>Chat</button>
      <button class="nav-item" data-panel="memory"><span class="glyph">◇</span>Memory</button>
      <button class="nav-item" data-panel="reminders"><span class="glyph">◷</span>Reminders</button>
      <button class="nav-item" data-panel="calendar"><span class="glyph">▤</span>Calendar</button>
      <button class="nav-item" data-panel="media"><span class="glyph">◑</span>Media</button>
      <button class="nav-item" data-panel="browser"><span class="glyph">⬡</span>Browser</button>
      <button class="nav-item" data-panel="platform"><span class="glyph">◆</span>Platform</button>
      <button class="nav-item" data-panel="config"><span class="glyph">⚙</span>Config</button>
    </nav>
    <div class="rail-foot">
      <div class="endpoint" id="endpoint">connecting…</div>
      <div class="dot-row"><span class="dot" id="health"></span><span id="health-text">connecting</span></div>
    </div>
  </aside>

  <main class="main">
    <header class="topbar">
      <div class="crumbs">
        <span class="mono dim" style="font-size:12px">jarvis</span>
        <span class="sep">/</span>
        <h1 id="panel-title">Overview</h1>
      </div>
      <div class="top-actions">
        <span class="badge" id="pill-llm">llm</span>
        <button class="btn ghost" id="refresh">Refresh</button>
      </div>
    </header>

    <section class="panel active" id="panel-overview">
      <div class="panel-head">
        <h2>Overview</h2>
        <p>Live, read-only snapshot of the local AI-OS stack.</p>
      </div>
      <div id="ov-body"></div>
    </section>

    <section class="panel" id="panel-chat">
      <div class="panel-head">
        <h2>Chat</h2>
        <p>Text runs through the configured LLM stage (Splash 127.0.0.1:8000, or Ollama). Nothing is written back.</p>
      </div>
      <div class="chat-wrap">
        <div class="chat-log" id="chat-log">
          <div class="msg bot"><span class="who">jarvis</span>Ask me anything. This box talks to the local model configured in <span class="mono">config/jarvis.yaml</span>. Tap <b>Mic</b> to talk instead of typing.</div>
        </div>
        <form class="chat-form" id="chat-form">
          <textarea id="chat-input" placeholder="Message Jarvis…  (Enter to send, Shift+Enter for a new line)"></textarea>
          <button class="btn ghost mic" id="chat-mic" type="button" aria-label="Push to talk" title="Push to talk: click to start recording, click again to stop and send"><span class="livedot"></span><span id="mic-label">Mic</span></button>
          <button class="btn" type="submit">Send</button>
        </form>
        <div class="voice-row" id="voice-row"><span>voice: idle</span></div>
      </div>
    </section>

    <section class="panel" id="panel-memory">
      <div class="panel-head">
        <h2>Memory</h2>
        <p>Read-only FTS5 search over the memory index. Same retrieval path the voice loop uses.</p>
      </div>
      <div class="toolbar">
        <input class="grow" type="search" id="mem-q" placeholder="Search memory…  e.g. router, invoice, dentist">
        <button class="btn" id="mem-go">Search</button>
      </div>
      <div id="mem-body"></div>
    </section>

    <section class="panel" id="panel-reminders">
      <div class="panel-head">
        <h2>Reminders</h2>
        <p>Rows from the reminders SQLite store. Pending first, then by fire time.</p>
      </div>
      <div id="rem-body"></div>
    </section>

    <section class="panel" id="panel-calendar">
      <div class="panel-head">
        <h2>Calendar</h2>
        <p>Read-only Apple EventKit query. This surface has no write path and never prompts for access.</p>
      </div>
      <div class="toolbar">
        <select id="cal-days">
          <option value="1">Today</option>
          <option value="7" selected>Next 7 days</option>
          <option value="30">Next 30 days</option>
        </select>
        <button class="btn" id="cal-go">Load</button>
      </div>
      <div id="cal-body"></div>
    </section>

    <section class="panel" id="panel-media">
      <div class="panel-head">
        <h2>Media</h2>
        <p>Monthly budget and the local usage log for hosted image/video generation.</p>
      </div>
      <div id="med-body"></div>
    </section>

    <section class="panel" id="panel-browser">
      <div class="panel-head">
        <h2>Browser</h2>
        <p>The guard's append-only audit log and the screenshots it captured.</p>
      </div>
      <div id="br-body"></div>
    </section>

    <section class="panel" id="panel-config">
      <div class="panel-head">
        <h2>Config</h2>
        <p>Read-only view of the YAML. Password/token/key values are redacted before they leave the server.</p>
      </div>
      <div id="cfg-body"></div>
    </section>

    <section class="panel" id="panel-platform">
      <div class="panel-head">
        <h2>Platform</h2>
        <p>Agent Skills catalog (agentskills.io), starter presets, and scheduled jobs. Install/sync skills and presets from the CLI; this panel can inspect, run/cancel jobs, and install a preset (writes one config file or scheduler state).</p>
      </div>
      <div class="tabs" id="platform-tabs">
        <button class="tab active" data-tab="skills">Skills</button>
        <button class="tab" data-tab="presets">Presets</button>
        <button class="tab" data-tab="schedules">Schedules</button>
      </div>
      <div id="platform-skills" class="tab-body"></div>
      <div id="platform-presets" class="tab-body" hidden></div>
      <div id="platform-schedules" class="tab-body" hidden></div>
    </section>
  </main>
</div>

<script>
const $ = (sel, root) => (root || document).querySelector(sel);
const $$ = (sel, root) => Array.from((root || document).querySelectorAll(sel));
const esc = (v) => String(v === null || v === undefined ? "" : v).replace(/[&<>"']/g,
  (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const csrfToken = (document.querySelector('meta[name="jarvis-token"]') || {}).content || "";
async function api(path, opts) {
  opts = opts || {};
  if (opts.method && opts.method.toUpperCase() !== "GET") {
    opts.headers = Object.assign({ "X-Jarvis-Token": csrfToken }, opts.headers || {});
  }
  const res = await fetch(path, opts);
  let body = null;
  try { body = await res.json(); } catch (e) { body = null; }
  if (!body) throw new Error("HTTP " + res.status + " from " + path);
  return body;
}
const loading = () => '<div class="loading">loading…</div>';
function alertBox(message, kind) {
  return '<div class="alert ' + (kind || "bad") + '">' + esc(message) + "</div>";
}
const badge = (on, onText, offText) =>
  '<span class="badge ' + (on ? "on" : "off") + '">' + esc(on ? (onText || "on") : (offText || "off")) + "</span>";

const TITLES = {
  overview: "Overview", chat: "Chat", memory: "Memory", reminders: "Reminders",
  calendar: "Calendar", media: "Media", browser: "Browser", config: "Config"
};

function fmtTime(iso) {
  if (!iso) return "";
  const d = new Date(iso);
  if (isNaN(d)) return String(iso);
  return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}
function fmtDay(iso) {
  if (!iso) return "";
  const d = new Date(iso);
  if (isNaN(d)) return String(iso);
  return d.toLocaleDateString([], { month: "short", day: "numeric" });
}
function fmtWhen(ev) {
  if (ev.all_day) return fmtDay(ev.start) + " · all-day";
  return fmtDay(ev.start) + " " + fmtTime(ev.start) + "–" + fmtTime(ev.end);
}
const money = (n) => "$" + Number(n || 0).toFixed(2);

/* ---- overview ---- */
async function loadOverview() {
  const box = $("#ov-body");
  box.innerHTML = loading();
  let r;
  try { r = await api("/api/overview"); } catch (e) { box.innerHTML = alertBox(e.message); return; }
  if (!r.ok) { box.innerHTML = alertBox(r.error); return; }
  const d = r.data, s = d.status, m = d.memory, rem = d.reminders, cal = d.calendar, med = d.media, br = d.browser;
  const pct = med.cap_usd > 0 ? Math.min(100, (med.used_usd / med.cap_usd) * 100) : 0;
  const hot = med.cap_usd > 0 && med.used_usd >= med.cap_usd * med.alert_fraction;

  const stats = [
    ["Memory chunks", m.chunks, m.enabled ? "FTS5 index" : "memory disabled"],
    ["Reminders", rem.pending, rem.total + " total"],
    ["Calendar today", cal.today_count, cal.error ? "needs attention" : (cal.backend || "")],
    ["Media left", money(med.remaining_usd), "of " + money(med.cap_usd) + " / month"]
  ].map((row) => '<div class="stat"><div class="k">' + esc(row[0]) + '</div><div class="n">' +
      esc(row[1]) + '</div><div class="s">' + esc(row[2]) + "</div></div>").join("");

  const stageRows = [["Wake", s.stages.wake], ["VAD", s.stages.vad], ["STT", s.stages.stt], ["TTS", s.stages.tts]]
    .map((row) => '<div class="kv"><span>' + esc(row[0]) + '</span><b class="mono">' + esc(row[1]) + "</b></div>").join("");

  const llmRows = [
    ["Profile", s.llm.profile], ["Client", s.llm.stage], ["Endpoint", s.llm.base_url], ["Model", s.llm.model]
  ].map((row) => '<div class="kv"><span>' + esc(row[0]) + '</span><b class="mono">' + esc(row[1]) + "</b></div>").join("");

  let calInner;
  if (cal.error) calInner = alertBox(cal.error, "warn");
  else if (!cal.events.length) calInner = '<div class="empty">No events today.</div>';
  else calInner = cal.events.slice(0, 6).map((ev) =>
    '<div class="kv"><span>' + esc(fmtWhen(ev)) + '</span><b>' + esc(ev.title) +
    (ev.calendar ? ' <span class="dim">· ' + esc(ev.calendar) + "</span>" : "") + "</b></div>").join("");
  const calNote = cal.note ? '<div class="alert info" style="margin:0 0 10px">' + esc(cal.note) + "</div>" : "";

  const memInner = '<div class="kv"><span>Database</span><b class="mono">' + esc(m.db) + "</b></div>" +
    '<div class="kv"><span>Chunks</span><b class="mono">' + esc(m.chunks) + "</b></div>" +
    '<div class="kv"><span>Status</span><b>' + badge(m.enabled, "enabled", "disabled") + "</b></div>" +
    (m.error ? alertBox(m.error, "warn") : "");

  const browseInner =
    '<div class="kv"><span>Audit entries</span><b class="mono">' + esc(br.count) + "</b></div>" +
    '<div class="kv"><span>Screenshots</span><b class="mono">' + esc(br.shots) + "</b></div>" +
    '<div class="kv"><span>State</span><b>' + badge(br.enabled, "enabled", "disabled") + "</b></div>" +
    (br.last ? '<div class="kv"><span>Last</span><b class="mono">' + esc(br.last.action) + " · " + esc(br.last.ts) + "</b></div>" : "");

  const mediaInner =
    '<div class="kv"><span>Used this month</span><b class="mono">' + money(med.used_usd) + "</b></div>" +
    '<div class="bar"><i class="' + (hot ? "hot" : "") + '" style="width:' + pct.toFixed(1) + '%"></i></div>' +
    '<div class="kv"><span>Remaining</span><b class="mono">' + money(med.remaining_usd) + "</b></div>" +
    '<div class="kv"><span>State</span><b>' + badge(med.enabled, "enabled", "disabled") + "</b></div>";

  const features = Object.entries(s.features)
    .map(([name, on]) => badge(on, name + " on", name + " off")).join(" ");

  box.innerHTML =
    '<div class="stats">' + stats + "</div>" +
    '<div class="grid">' +
      '<div class="card"><div class="card-h"><h3>Pipeline</h3>' + badge(s.wake_word, "wake word", "wake word off") +
        '</div>' + stageRows + "</div>" +
      '<div class="card"><div class="card-h"><h3>LLM</h3><span class="badge">' + esc(s.llm.profile) + "</span></div>" +
        llmRows + "</div>" +
      '<div class="card"><div class="card-h"><h3>Calendar · today</h3>' +
        badge(cal.enabled, "enabled", "preview") + "</div>" + calNote + calInner + "</div>" +
      '<div class="card"><div class="card-h"><h3>Media budget</h3><span class="badge">' + esc(med.backend) +
        "</span></div>" + mediaInner + "</div>" +
      '<div class="card"><div class="card-h"><h3>Memory</h3></div>' + memInner + "</div>" +
      '<div class="card"><div class="card-h"><h3>Browser</h3></div>' + browseInner + "</div>" +
      '<div class="card"><div class="card-h"><h3>Config · features</h3><span class="badge path">' + esc(s.config) +
        '</span></div><div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:4px">' + features + "</div></div>" +
      '<div class="card"><div class="card-h"><h3>Runtime</h3></div>' +
        '<div class="kv"><span>Bind</span><b class="mono">' + esc(s.bind) + "</b></div>" +
        '<div class="kv"><span>Version</span><b class="mono">' + esc(s.version) + "</b></div>" +
        '<div class="kv"><span>Server time</span><b class="mono">' + esc(s.time) + "</b></div></div>" +
    "</div>";
  $("#pill-llm").textContent = s.llm.profile + " · " + s.llm.stage;
}

/* ---- chat ---- */
const chatHistory = [];
function appendMsg(kind, text) {
  const log = $("#chat-log");
  const node = document.createElement("div");
  node.className = "msg " + kind;
  const who = document.createElement("span");
  who.className = "who";
  who.textContent = kind === "user" ? "you" : (kind === "err" ? "error" : "jarvis");
  node.appendChild(who);
  node.appendChild(document.createTextNode(text));
  log.appendChild(node);
  log.scrollTop = log.scrollHeight;
  return node;
}
async function sendChat(ev) {
  ev.preventDefault();
  const input = $("#chat-input");
  const text = input.value.trim();
  if (!text) return;
  input.value = "";
  appendMsg("user", text);
  const pending = appendMsg("bot", "…");
  const r = await api("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message: text, history: chatHistory.slice(-20) })
  }).catch((e) => ({ ok: false, error: e.message }));
  pending.remove();
  if (r.ok) {
    appendMsg("bot", r.data.reply || "(empty reply)");
    chatHistory.push({ role: "user", content: text });
    chatHistory.push({ role: "assistant", content: r.data.reply || "" });
    chatHistory.splice(0, Math.max(0, chatHistory.length - 20));
  } else {
    appendMsg("err", "LLM request failed: " + r.error + (r.hint ? "\n\n" + r.hint : ""));
  }
}

/* ---- voice: push to talk ---- */
const mic = { rec: null, stream: null, chunks: [], timer: null, sending: false };
const micSupported = !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia && window.MediaRecorder);
function micLabel(text) { const el = $("#mic-label"); if (el) el.textContent = text; }
function voiceStatus(text) { const el = $("#voice-row"); if (el) el.textContent = "voice: " + text; }
function micRelease() {
  if (mic.stream) { mic.stream.getTracks().forEach((t) => t.stop()); mic.stream = null; }
}
function micMime() {
  const candidates = ["audio/webm;codecs=opus", "audio/webm", "audio/mp4", "audio/ogg;codecs=opus"];
  for (let i = 0; i < candidates.length; i += 1) {
    if (MediaRecorder.isTypeSupported && MediaRecorder.isTypeSupported(candidates[i])) return candidates[i];
  }
  return "";
}
function micIdle() {
  const btn = $("#chat-mic");
  if (btn) { btn.classList.remove("rec"); btn.disabled = false; }
  micLabel("Mic");
}
async function micStart() {
  if (!micSupported) {
    appendMsg("err", "This browser cannot record audio. Use Chrome or Safari on this Mac, or type instead.");
    return;
  }
  let stream;
  try { stream = await navigator.mediaDevices.getUserMedia({ audio: true }); }
  catch (e) {
    appendMsg("err", "Microphone access failed: " + e.message + "\n\nAllow the browser under System Settings → Privacy & Security → Microphone, then reload this page.");
    return;
  }
  const mime = micMime();
  let rec;
  try { rec = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined); }
  catch (e) {
    stream.getTracks().forEach((t) => t.stop());
    appendMsg("err", "Could not start recording: " + e.message);
    return;
  }
  mic.stream = stream; mic.rec = rec; mic.chunks = [];
  rec.ondataavailable = (ev) => { if (ev.data && ev.data.size) mic.chunks.push(ev.data); };
  rec.onstop = () => {
    if (mic.timer) { clearTimeout(mic.timer); mic.timer = null; }
    micRelease();
    const type = rec.mimeType || mime || "audio/webm";
    micSend(new Blob(mic.chunks, { type: type }), type);
  };
  rec.start();
  $("#chat-mic").classList.add("rec");
  micLabel("Stop");
  voiceStatus("recording… click Stop to send (auto-stops at 30 s)");
  mic.timer = setTimeout(() => { if (mic.rec && mic.rec.state === "recording") mic.rec.stop(); }, 30000);
}
function micStop() {
  if (mic.timer) { clearTimeout(mic.timer); mic.timer = null; }
  if (mic.rec && mic.rec.state !== "inactive") mic.rec.stop();
}
function toggleMic() {
  if (mic.sending) return;
  if (mic.rec && mic.rec.state === "recording") { micStop(); return; }
  micStart();
}
async function micSend(blob, type) {
  mic.rec = null;
  const btn = $("#chat-mic");
  if (!blob.size) { micIdle(); voiceStatus("nothing recorded"); return; }
  mic.sending = true; btn.disabled = true; micLabel("…");
  voiceStatus("transcribing " + Math.max(1, Math.round(blob.size / 1024)) + " KB…");
  const suffix = type.indexOf("mp4") >= 0 ? "m4a" : (type.indexOf("ogg") >= 0 ? "ogg" : "webm");
  const form = new FormData();
  form.append("audio", blob, "speech." + suffix);
  const pending = appendMsg("bot", "…");
  let r;
  try { r = await api("/api/voice", { method: "POST", body: form }); }
  catch (e) { r = { ok: false, error: e.message }; }
  pending.remove();
  mic.sending = false; micIdle();
  if (!r.ok) { appendMsg("err", "Voice request failed: " + r.error); voiceStatus("failed"); return; }
  const d = r.data;
  appendMsg("user", d.transcript);
  appendMsg("bot", d.reply || "(empty reply)");
  chatHistory.push({ role: "user", content: d.transcript });
  chatHistory.push({ role: "assistant", content: d.reply || "" });
  chatHistory.splice(0, Math.max(0, chatHistory.length - 20));
  if (d.audio_url) {
    const player = new Audio(d.audio_url);
    player.onended = () => voiceStatus("idle");
    player.onerror = () => voiceStatus("reply audio could not be loaded");
    player.play().catch((e) => voiceStatus("reply ready; playback blocked (" + e.message + ")"));
    voiceStatus("playing reply…" + (d.tts_error ? " (TTS note: " + d.tts_error + ")" : ""));
  } else {
    voiceStatus("reply ready; no audio" + (d.tts_error ? " (" + d.tts_error + ")" : ""));
  }
}

/* ---- memory ---- */
async function loadMemory() {
  const box = $("#mem-body");
  const q = $("#mem-q").value.trim();
  box.innerHTML = loading();
  let r;
  try { r = await api("/api/memory?k=25&q=" + encodeURIComponent(q)); }
  catch (e) { box.innerHTML = alertBox(e.message); return; }
  if (!r.ok) { box.innerHTML = alertBox(r.error); return; }
  const d = r.data;
  let html = '<div class="toolbar"><span class="dim mono">' + esc(d.chunks) + " chunks indexed · query " +
    (q ? "“" + esc(q) + "”" : "(recent)") + "</span></div>";
  if (d.error) html += alertBox(d.error, "warn");
  if (!d.hits.length) html += '<div class="empty">No memory rows matched.</div>';
  else html += '<div class="tablewrap"><table><thead><tr><th>#</th><th>Text</th><th>Source</th><th>Score</th></tr></thead><tbody>' +
    d.hits.map((h) => "<tr><td class=num>" + esc(h.id) + "</td><td>" + esc(h.text) + "</td><td class=mono style='font-size:11.5px;color:var(--dim)'>" +
      esc(h.source) + "</td><td class=num>" + esc(h.score) + "</td></tr>").join("") + "</tbody></table></div>";
  box.innerHTML = html;
}

/* ---- reminders ---- */
async function loadReminders() {
  const box = $("#rem-body");
  box.innerHTML = loading();
  let r;
  try { r = await api("/api/reminders"); } catch (e) { box.innerHTML = alertBox(e.message); return; }
  if (!r.ok) { box.innerHTML = alertBox(r.error); return; }
  const d = r.data;
  let html = '<div class="toolbar"><span class="dim mono">' + esc(d.pending) + " pending · " + esc(d.total) + " total · " +
    esc(d.db) + "</span></div>";
  if (d.error) html += alertBox(d.error, "warn");
  if (!d.items.length) html += '<div class="empty">No reminders yet.</div>';
  else html += '<div class="tablewrap"><table><thead><tr><th>#</th><th>Reminder</th><th>Fires</th><th>Repeat</th><th>Status</th></tr></thead><tbody>' +
    d.items.map((it) => "<tr><td class=num>" + esc(it.id) + "</td><td>" + esc(it.text) + "</td><td class=mono>" + esc(it.fire_at) +
      "</td><td>" + esc(it.recurrence) + (it.interval_s ? " · " + esc(it.interval_s) + "s" : "") +
      "</td><td>" + badge(it.status === "pending", it.status, it.status) + "</td></tr>").join("") +
    "</tbody></table></div>";
  box.innerHTML = html;
}

/* ---- calendar ---- */
async function loadCalendar() {
  const box = $("#cal-body");
  const days = $("#cal-days").value;
  box.innerHTML = loading();
  let r;
  try { r = await api("/api/calendar?days=" + encodeURIComponent(days)); }
  catch (e) { box.innerHTML = alertBox(e.message); return; }
  if (!r.ok) { box.innerHTML = alertBox(r.error); return; }
  const d = r.data;
  let html = '<div class="toolbar"><span class="dim mono">' + esc(d.backend) + " · " + esc(d.start.slice(0, 10)) +
    " → " + esc(d.end.slice(0, 10)) + " · " + esc(d.count) + " events · " + esc(d.today_count) +
    " today</span>" + badge(d.enabled, "enabled", "preview") + "</div>";
  if (d.note) html += alertBox(d.note, "info");
  if (d.error) html += alertBox(d.error, "warn");
  if (!d.events.length && !d.error) html += '<div class="empty">No events in this range.</div>';
  if (d.events.length) html += '<div class="tablewrap"><table><thead><tr><th>When</th><th>Event</th><th>Calendar</th><th>Location</th></tr></thead><tbody>' +
    d.events.map((ev) => "<tr><td class=mono style='white-space:nowrap'>" + esc(fmtWhen(ev)) + "</td><td>" + esc(ev.title) +
      "</td><td>" + esc(ev.calendar || "—") + "</td><td>" + esc(ev.location || "—") + "</td></tr>").join("") +
    "</tbody></table></div>";
  box.innerHTML = html;
}

/* ---- media ---- */
async function loadMedia() {
  const box = $("#med-body");
  box.innerHTML = loading();
  let r;
  try { r = await api("/api/media"); } catch (e) { box.innerHTML = alertBox(e.message); return; }
  if (!r.ok) { box.innerHTML = alertBox(r.error); return; }
  const d = r.data;
  const pct = d.cap_usd > 0 ? Math.min(100, (d.used_usd / d.cap_usd) * 100) : 0;
  let html = '<div class="stats">' +
    '<div class="stat"><div class="k">Used this month</div><div class="n">' + money(d.used_usd) + '</div><div class="s">' + esc(d.count) + " logged requests</div></div>" +
    '<div class="stat"><div class="k">Remaining</div><div class="n">' + money(d.remaining_usd) + '</div><div class="s">cap ' + money(d.cap_usd) + "</div></div>" +
    '<div class="stat"><div class="k">Backend</div><div class="n" style="font-size:20px">' + esc(d.backend) + '</div><div class="s">' + (d.enabled ? "enabled" : "disabled in config") + "</div></div>" +
    "</div>";
  html += '<div class="card" style="margin-bottom:16px"><div class="card-h"><h3>Budget</h3><span class="badge">alert at ' +
    Math.round(d.alert_fraction * 100) + '%</span></div><div class="bar"><i class="' +
    (pct >= d.alert_fraction * 100 ? "hot" : "") + '" style="width:' + pct.toFixed(1) + '%"></i></div>' +
    '<div class="kv"><span>Usage log</span><b class="mono">' + esc(d.log) + "</b></div></div>";
  if (!d.entries.length) html += '<div class="empty">No usage entries logged yet.</div>';
  else html += '<div class="tablewrap"><table><thead><tr><th>When</th><th>Provider</th><th>Model</th><th>Kind</th><th>Est.</th><th>Actual</th><th>Status</th></tr></thead><tbody>' +
    d.entries.map((e) => "<tr><td class=mono style='white-space:nowrap'>" + esc(e.ts) + "</td><td>" + esc(e.provider) +
      "</td><td class=mono style='font-size:11.5px'>" + esc(e.model) + "</td><td>" + esc(e.kind) +
      "</td><td class=num>" + money(e.estimate_usd) + "</td><td class=num>" + money(e.actual_usd) +
      "</td><td>" + esc(e.status) + "</td></tr>").join("") + "</tbody></table></div>";
  box.innerHTML = html;
}

/* ---- browser ---- */
async function loadBrowser() {
  const box = $("#br-body");
  box.innerHTML = loading();
  let r;
  try { r = await api("/api/browser"); } catch (e) { box.innerHTML = alertBox(e.message); return; }
  if (!r.ok) { box.innerHTML = alertBox(r.error); return; }
  const d = r.data;
  let html = '<div class="toolbar"><span class="dim mono">' + esc(d.count) + " audit entries · " + esc(d.shots.length) +
    " screenshots</span>" + badge(d.enabled, "enabled", "disabled") +
    '<span class="badge ' + (d.dry_run ? "warn" : "on") + '">' + (d.dry_run ? "dry-run" : "live") + "</span></div>";
  html += '<div class="alert info">audit log: ' + esc(d.audit_log) + "</div>";
  if (!d.entries.length) html += '<div class="empty">No audited actions yet.</div>';
  else html += '<div class="tablewrap"><table><thead><tr><th>Time</th><th>Action</th><th>URL</th><th>Intent</th><th>Result</th></tr></thead><tbody>' +
    d.entries.map((e) => "<tr><td class=mono style='white-space:nowrap'>" + esc(e.ts) + "</td><td>" + esc(e.action) +
      "</td><td class=mono style='font-size:11.5px'>" + esc(e.url) + "</td><td>" + esc(e.intent || "—") +
      "</td><td>" + esc(e.result) + "</td></tr>").join("") + "</tbody></table></div>";
  if (d.shots.length) {
    html += '<div class="card-h" style="margin:22px 0 4px"><h3>Screenshots</h3><span class="badge path">' + esc(d.shots_dir) + "</span></div>" +
      '<div class="gallery">' + d.shots.map((s) => '<div class="shot"><img src="' + esc(s.src) + '" alt="' + esc(s.name) +
        '" loading="lazy"><div class="cap">' + esc(s.name) + " · " + esc(s.mtime) + "</div></div>").join("") + "</div>";
  }
  box.innerHTML = html;
}

/* ---- config ---- */
async function loadConfig() {
  const box = $("#cfg-body");
  box.innerHTML = loading();
  let r;
  try { r = await api("/api/config"); } catch (e) { box.innerHTML = alertBox(e.message); return; }
  if (!r.ok) { box.innerHTML = alertBox(r.error); return; }
  const d = r.data;
  let html = "";
  if (d.error) html += alertBox(d.error, "warn");
  html += '<div class="toolbar"><span class="dim mono">' + esc(d.path) + " · " + esc(d.bytes) + " bytes · " +
    esc(d.redactions) + " value(s) redacted</span></div>";
  html += '<pre class="yaml">' + esc(d.text) + "</pre>";
  box.innerHTML = html;
}

/* ---- platform: skills / presets / schedules ---- */
async function loadPlatformSkills() {
  const box = $("#platform-skills");
  box.innerHTML = loading();
  let r;
  try { r = await api("/api/platform/skills"); } catch (e) { box.innerHTML = alertBox(e.message); return; }
  if (!r.ok) { box.innerHTML = alertBox(r.error); return; }
  const d = r.data;
  if (d.error) { box.innerHTML = alertBox(d.error, "warn"); return; }
  if (!d.enabled) { box.innerHTML = '<div class="empty">Skills are disabled (skills.enabled: false).</div>'; return; }
  if (!d.count) {
    box.innerHTML = '<div class="empty">No skills installed in <span class="mono">' +
      esc((d.roots || [])[0] || "~/.jarvis/skills") + '</span>.<br>' +
      'Install a skill folder or git repo with <span class="mono">jarvis skills install &lt;path|git-url&gt;</span> ' +
      '(or <span class="mono">jarvis skills import &lt;hermes-or-openclaw-tree&gt;</span>).</div>';
    return;
  }
  let html = '<div class="toolbar"><span class="dim mono">' + d.count + ' skill(s)</span></div><div class="rows">';
  for (const s of d.skills) {
    html += '<div class="row"><div class="row-main"><div class="row-title">' + esc(s.name) +
      ' <span class="dim mono">' + esc(s.version || "no version") + '</span></div>' +
      '<div class="row-sub">' + esc(s.description) + '</div>' +
      '<div class="row-sub mono">' + (s.scripts || []).length + ' script(s) · ' +
      (s.references || []).length + ' reference(s) · ' + (s.assets || []).length + ' asset(s) · ' +
      '<span class="dim">' + esc(s.root) + '</span></div></div>' +
      '<button class="btn ghost" data-show-skill="' + esc(s.name) + '">Instructions</button></div>';
  }
  html += '</div><div id="skill-detail"></div>';
  box.innerHTML = html;
  box.querySelectorAll("[data-show-skill]").forEach((btn) => btn.addEventListener("click", async () => {
    const detail = $("#skill-detail");
    detail.innerHTML = loading();
    try {
      const one = await api("/api/platform/skills/" + encodeURIComponent(btn.dataset.showSkill));
      if (!one.ok) { detail.innerHTML = alertBox(one.error); return; }
      detail.innerHTML = '<div class="row-title" style="margin-top:12px">Instructions · ' +
        esc(one.data.name) + '</div><pre class="detail">' + esc(one.data.instructions) + '</pre>';
    } catch (e) { detail.innerHTML = alertBox(e.message); }
  }));
}

async function loadPlatformPresets() {
  const box = $("#platform-presets");
  box.innerHTML = loading();
  let r;
  try { r = await api("/api/platform/presets"); } catch (e) { box.innerHTML = alertBox(e.message); return; }
  if (!r.ok) { box.innerHTML = alertBox(r.error); return; }
  const d = r.data;
  if (d.error) { box.innerHTML = alertBox(d.error, "warn"); return; }
  const installed = new Map((d.installed || []).map((p) => [p.name, p.path]));
  let html = '<div class="toolbar"><span class="dim mono">starter configs (merged over config/jarvis.yaml, validated)</span></div><div class="rows">';
  for (const p of d.presets) {
    const has = installed.has(p.name);
    html += '<div class="row"><div class="row-main"><div class="row-title">' + esc(p.title) +
      ' <span class="badge ' + (has ? "on" : "off") + '">' + (has ? "installed" : "not installed") + '</span></div>' +
      '<div class="row-sub">' + esc(p.summary) + '</div>' +
      '<div class="row-sub">channels: ' + esc(p.channels.join(", ")) + ' · jobs: ' +
      esc(p.jobs.join(", ") || "-") + '</div>' +
      (has ? '<div class="row-sub mono">' + esc(installed.get(p.name)) + '</div>' : "") + '</div>' +
      '<button class="btn" data-install-preset="' + esc(p.name) + '">Install</button></div>';
  }
  html += "</div>";
  box.innerHTML = html;
  box.querySelectorAll("[data-install-preset]").forEach((btn) => btn.addEventListener("click", async () => {
    const name = btn.dataset.installPreset;
    const force = window.confirm("Overwrite an existing config/presets/" + name + ".yaml if present?");
    if (force === false && installed.has(name)) return;
    btn.disabled = true;
    try {
      const r = await api("/api/platform/presets/" + encodeURIComponent(name) + "/install",
        { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ force: Boolean(force) }) });
      const data = await r.json();
      if (!data.ok) { alertBox(data.error); }
      else { window.alert("Installed: " + data.data.written); }
    } catch (e) { alertBox(e.message); }
    loadPlatformPresets();
  }));
}

async function loadPlatformSchedules() {
  const box = $("#platform-schedules");
  box.innerHTML = loading();
  let r;
  try { r = await api("/api/platform/schedules"); } catch (e) { box.innerHTML = alertBox(e.message); return; }
  if (!r.ok) { box.innerHTML = alertBox(r.error); return; }
  const d = r.data;
  if (d.error) { box.innerHTML = alertBox(d.error, "warn"); return; }
  if (!d.jobs.length) {
    box.innerHTML = '<div class="empty">No jobs. Add one with <span class="mono">jarvis schedule add --name N --schedule "every 30 minutes" --prompt "..."</span>, or declare jobs under <span class="mono">schedules.jobs</span> in the config.</div>';
    return;
  }
  let html = '<div class="toolbar"><span class="dim mono">' + esc(d.db) + '</span></div>' +
    '<table><thead><tr><th>Job</th><th>Schedule</th><th>State</th><th>Next</th><th>Last</th><th>Runs</th><th></th></tr></thead><tbody>';
  for (const j of d.jobs) {
    html += '<tr><td><div class="row-title">' + esc(j.name) + '</div><div class="row-sub mono">' + esc(j.id) + '</div></td>' +
      '<td>' + esc(j.schedule) + '<br><span class="dim">' + esc(j.schedule_label || "") + '</span></td>' +
      '<td>' + badge(j.enabled, "on", "off") + '</td>' +
      '<td class="mono">' + esc(j.next_run_at || "-") + '</td>' +
      '<td class="mono">' + esc(j.last_run_at || "-") + '<br><span class="dim">' + esc(j.last_status || "never") + '</span></td>' +
      '<td>' + j.run_count + '</td>' +
      '<td><button class="btn ghost" data-run="' + esc(j.id) + '">Run</button> ' +
      '<button class="btn ghost" data-toggle="' + esc(j.id) + '" data-enabled="' + (j.enabled ? "0" : "1") + '">' +
      (j.enabled ? "Cancel" : "Enable") + '</button></td></tr>';
  }
  html += "</tbody></table>";
  box.innerHTML = html;
  box.querySelectorAll("[data-run]").forEach((btn) => btn.addEventListener("click", async () => {
    btn.disabled = true;
    try {
      const r = await api("/api/platform/schedules/" + encodeURIComponent(btn.dataset.run) + "/run",
        { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
      const data = await r.json();
      window.alert(data.ok ? "Ran: " + (data.data.status || "") + (data.data.error ? "\n" + data.data.error : "") : (data.error || "failed"));
    } catch (e) { alertBox(e.message); }
    loadPlatformSchedules();
  }));
  box.querySelectorAll("[data-toggle]").forEach((btn) => btn.addEventListener("click", async () => {
    const id = btn.dataset.toggle;
    const action = btn.dataset.enabled === "1" ? "cancel" : "enable";
    btn.disabled = true;
    try {
      const r = await api("/api/platform/schedules/" + encodeURIComponent(id) + "/" + action,
        { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
      const data = await r.json();
      if (!data.ok) alertBox(data.error);
    } catch (e) { alertBox(e.message); }
    loadPlatformSchedules();
  }));
}

$$("#platform-tabs .tab").forEach((tab) => tab.addEventListener("click", () => {
  $$("#platform-tabs .tab").forEach((t) => t.classList.toggle("active", t === tab));
  $("#platform-skills").hidden = tab.dataset.tab !== "skills";
  $("#platform-presets").hidden = tab.dataset.tab !== "presets";
  $("#platform-schedules").hidden = tab.dataset.tab !== "schedules";
  if (tab.dataset.tab === "skills") loadPlatformSkills();
  if (tab.dataset.tab === "presets") loadPlatformPresets();
  if (tab.dataset.tab === "schedules") loadPlatformSchedules();
}));

/* ---- shell ---- */
const LOADERS = {
  overview: loadOverview, chat: () => {}, memory: loadMemory, reminders: loadReminders,
  calendar: loadCalendar, media: loadMedia, browser: loadBrowser, config: loadConfig,
  platform: () => { if (!$("#platform-skills").hidden) loadPlatformSkills(); }
};
let current = "overview";

function show(name) {
  if (!LOADERS[name]) name = "overview";
  current = name;
  $$(".nav-item").forEach((b) => b.classList.toggle("active", b.dataset.panel === name));
  $$(".panel").forEach((p) => p.classList.toggle("active", p.id === "panel-" + name));
  $("#panel-title").textContent = TITLES[name];
  document.title = "Jarvis · " + TITLES[name];
  if (location.hash !== "#" + name) history.replaceState(null, "", "#" + name);
  LOADERS[name]();
}

async function probe() {
  const dot = $("#health"), text = $("#health-text"), pill = $("#pill-llm");
  try {
    const r = await api("/api/status");
    if (!r.ok) throw new Error(r.error || "status failed");
    const d = r.data;
    dot.className = "dot ok";
    text.textContent = "serving · local";
    $("#endpoint").textContent = d.llm.base_url;
    pill.textContent = d.llm.profile + " · " + d.llm.stage;
  } catch (e) {
    dot.className = "dot bad";
    text.textContent = "server unreachable";
    pill.textContent = "offline";
  }
}

$$(".nav-item").forEach((btn) => btn.addEventListener("click", () => show(btn.dataset.panel)));
$("#refresh").addEventListener("click", () => { probe(); LOADERS[current](); });
$("#chat-form").addEventListener("submit", sendChat);
$("#chat-mic").addEventListener("click", toggleMic);
$("#chat-input").addEventListener("keydown", (ev) => {
  if (ev.key === "Enter" && !ev.shiftKey) { ev.preventDefault(); $("#chat-form").requestSubmit(); }
});
$("#mem-go").addEventListener("click", loadMemory);
$("#mem-q").addEventListener("keydown", (ev) => { if (ev.key === "Enter") loadMemory(); });
$("#cal-go").addEventListener("click", loadCalendar);
$("#cal-days").addEventListener("change", loadCalendar);
window.addEventListener("hashchange", () => show(location.hash.replace("#", "") || "overview"));

probe();
show(location.hash.replace("#", "") || "overview");
setInterval(probe, 20000);
</script>
</body>
</html>
"""

