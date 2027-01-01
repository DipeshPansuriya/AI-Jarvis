"""Read-only data collectors behind every Jarvis surface (shared).

Both front ends call these methods and get plain dicts back; nothing here
writes to memory, reminders, calendar or the config file, and nothing raises -
a broken panel becomes a clean ``error`` string instead of a crashed app.

Surfaces:
  * ``jarvis desktop`` (native Tkinter app, the shipped one)
  * ``jarvis ui``      (optional loopback web dashboard, dev tool)

Keeping the collectors in one module is what keeps the two surfaces from
drifting apart.
"""

from __future__ import annotations

import os
import re
import sqlite3
import time
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import quote

from .config import ConfigError, JarvisConfig
from .memory import MemoryHit, search_memory_fts
from .stages.base import StageError
from .stages.reasoning import public_reply_text

try:  # pragma: no cover - packaging metadata is optional at runtime
    from importlib.metadata import version as _pkg_version

    VERSION = _pkg_version("jarvis")
except Exception:  # pragma: no cover
    VERSION = "0.1.0"

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 28700
DEFAULT_CONFIG = "config/jarvis.yaml"
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

MAX_CHAT_CHARS = 4000
MAX_HISTORY = 12
MAX_QUERY_K = 50

# Voice settings shared by both surfaces (config/jarvis.yaml `voice:` wins).
MAX_VOICE_BYTES = 10 * 1024 * 1024
VOICE_FFMPEG_TIMEOUT_S = 30.0
VOICE_MAX_SECONDS = 60.0

REDACTED = "***REDACTED***"
SHOT_SUFFIXES = frozenset({".png", ".jpg", ".jpeg", ".webp"})

# A key is secret-looking when its name contains one of these words. The
# trailing \b keeps plural/inflected non-secrets ("max_tokens") untouched.
_SECRET_KEY_RE = re.compile(
    r"(pass(word|wd)?|secret|token|api[_-]?key|apikey|credential|"
    r"private[_-]?key|access[_-]?key|auth[_-]?key|bearer)\b",
    re.IGNORECASE,
)
# `password_env` / `api_key_env` hold the NAME of an env var, not a secret.
_ENV_REF_RE = re.compile(r"_env$", re.IGNORECASE)
# Only a conventional, ALL-CAPS env-var NAME is safe to display for a
# `*_env` key. A pasted secret ("hunter2", "s3cr3t!") fails this and is
# redacted like any other credential.
_ENV_NAME_RE = re.compile(r"[A-Z][A-Z0-9_]*")  # always fullmatch: `$` accepts a trailing newline
_YAML_LINE_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<key>[A-Za-z0-9_.\-]+)[ \t]*:[ \t]*(?P<value>.*)$"
)
_EMPTY_YAML_VALUES = frozenset({"", "null", "~", '""', "''"})
_SHOT_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,120}$")


# ---------------------------------------------------------------------------
# redaction
# ---------------------------------------------------------------------------


def is_secret_key(key: str) -> bool:
    """True when a config key name looks like it holds a credential."""
    return bool(_SECRET_KEY_RE.search(str(key or "")))


def _keeps_env_name(key: str, value) -> bool:
    """`api_key_env: FAL_KEY` is a reference, not a secret - keep it."""
    return (
        bool(_ENV_REF_RE.search(str(key or "")))
        and isinstance(value, str)
        and bool(_ENV_NAME_RE.fullmatch(value.strip()))
    )


def needs_redaction(key: str, value) -> bool:
    """Whether this key/value pair must be scrubbed before display.

    `*_env` keys are name references: their value stays only when it is a
    bare environment-variable NAME. Anything else under such a key is a
    misconfigured secret and gets redacted like a normal credential.
    """
    if _ENV_REF_RE.search(str(key or "")):
        return not _keeps_env_name(key, value)
    return is_secret_key(key)


def _split_comment(raw_value: str) -> tuple[str, str]:
    """Split a YAML scalar from a trailing `  # comment` (if any)."""
    if " #" not in raw_value:
        return raw_value.strip(), ""
    bare, _, comment = raw_value.partition(" #")
    return bare.strip(), " #" + comment


_BLOCK_SCALAR_RE = re.compile(r"^[ \t]*[^#\n]+:[ \t]*[|>][+-]?[ \t]*(?:#.*)?$")


def _strip_yaml_comment(line: str) -> str:
    """Drop one trailing YAML comment, ignoring a `#` inside single or double quotes."""
    quote = ""
    index = 0
    while index < len(line):
        char = line[index]
        if quote:
            if quote == '"' and char == "\\":
                index += 2
                continue
            if char == quote:
                quote = ""
        elif char in ("'", '"'):
            quote = char
        elif char == "#" and (index == 0 or line[index - 1] in " \t"):
            return line[:index].rstrip()
        index += 1
    return line.rstrip()


def strip_comments(text: str) -> str:
    """Serve YAML without comments (J-29): notes in the base file are not for the browser.

    Quote-aware, and literal block scalars (`key: |`) keep their indented content
    verbatim - a `#` there is text, not a comment. Blank lines outside blocks go too.
    """
    out: list[str] = []
    block_indent: int | None = None
    for raw_line in str(text or "").splitlines():
        indent = len(raw_line) - len(raw_line.lstrip(" \t"))
        if block_indent is not None:
            if not raw_line.strip() or indent > block_indent:
                out.append(raw_line.rstrip())
                continue
            block_indent = None
        stripped = _strip_yaml_comment(raw_line)
        if not stripped.strip():
            continue
        out.append(stripped)
        if _BLOCK_SCALAR_RE.match(stripped):
            block_indent = indent
    while out and not out[-1].strip():
        out.pop()
    return "\n".join(out) + ("\n" if out else "")


def _secret_value(name: str) -> str:
    """The value behind a secret NAME from the one resolver; "" when unset or unreadable (never raises)."""
    try:
        from . import secrets

        got = secrets.get_secret(name)
        return got.reveal() if got is not None else ""
    except Exception:  # noqa: BLE001 - scrubbing must not crash a panel
        return os.environ.get(name, "")


def secret_env_values(raw: dict) -> list[str]:
    """Values of env vars referenced by any `*_env` key in the config.

    These must never be echoed back: a misconfigured file could hold the
    real secret inline, and the env value is what `redact_text` scrubs.
    """
    found: set[str] = set()

    def walk(node) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if _ENV_REF_RE.search(str(key)) and isinstance(value, str):
                    name = value.strip()
                    if _ENV_NAME_RE.fullmatch(name):
                        env_value = _secret_value(name)  # env, Keychain or project .env (row 2397)
                        if len(env_value) >= 6:
                            found.add(env_value)
                walk(value)
        elif isinstance(node, (list, tuple)):
            for item in node:
                walk(item)

    walk(raw or {})
    return sorted(found, key=len, reverse=True)


def redact_text(text: str, env_values: list[str] | None = None) -> tuple[str, int]:
    """Scrub secret values from YAML text; returns (text, redaction count)."""
    out: list[str] = []
    count = 0
    for line in str(text or "").splitlines():
        match = _YAML_LINE_RE.match(line)
        if match:
            key = match.group("key")
            bare, comment = _split_comment(match.group("value"))
            if bare and bare not in _EMPTY_YAML_VALUES and needs_redaction(key, bare):
                line = f"{match.group('indent')}{key}: {REDACTED}{comment}"
                count += 1
        out.append(line)
    cleaned = "\n".join(out)
    for secret in env_values or []:
        if secret and secret in cleaned:
            cleaned = cleaned.replace(secret, REDACTED)
            count += 1
    return cleaned, count


def redact_obj(value, env_values: list[str] | None = None):
    """Deep redaction for JSON views of config data."""
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if needs_redaction(key, item) and item not in (None, "", [], {}):
                out[key] = REDACTED
            else:
                out[key] = redact_obj(item, env_values)
        return out
    if isinstance(value, (list, tuple)):
        return [redact_obj(item, env_values) for item in value]
    if isinstance(value, str):
        cleaned, _ = redact_text(value, env_values)
        # A bare value that is itself an env secret is scrubbed regardless of shape.
        for secret in env_values or []:
            if secret and secret in cleaned:
                cleaned = cleaned.replace(secret, REDACTED)
        return cleaned
    return value


def _connect_ro(path: Path) -> sqlite3.Connection:
    """Open a SQLite file read-only; raises sqlite3.Error when unavailable."""
    uri = "file:" + quote(str(path), safe="/") + "?mode=ro"
    return sqlite3.connect(uri, uri=True)


# ---------------------------------------------------------------------------
# the application: every collector returns a plain dict, never raises
# ---------------------------------------------------------------------------


def _timer_filter(conn) -> str:
    """Timers share the reminder table; they are not reminders (old files lack `kind`)."""
    columns = {row[1] for row in conn.execute("PRAGMA table_info(reminders)")}
    return "WHERE kind != 'timer' " if "kind" in columns else ""


class DashboardData:
    """Read-only collectors shared by the desktop app and the web dashboard."""

    def __init__(
        self,
        config_path: str | Path = DEFAULT_CONFIG,
        host: str = "127.0.0.1",
        port: int = 28700,
    ):
        self.config_path = str(config_path)
        self.host = host
        self.port = int(port)
        self._cached: JarvisConfig | None = None
        self._cached_mtime: float | None = None

    # -- config -----------------------------------------------------------

    def cfg(self) -> JarvisConfig:
        """Load (and cache by mtime) the config file."""
        try:
            mtime: float | None = os.stat(self.config_path).st_mtime
        except OSError:
            mtime = None
        if self._cached is None or mtime != self._cached_mtime:
            self._cached = JarvisConfig.load(self.config_path)
            self._cached_mtime = mtime
        return self._cached


    def voice_cfg(self) -> dict:
        """`voice:` config with safe defaults (never raises on bad values)."""
        raw = self.cfg().raw.get("voice")
        raw = raw if isinstance(raw, dict) else {}

        def _num(key: str, default, cast):
            try:
                return cast(raw.get(key, default))
            except (TypeError, ValueError):
                return default

        return {
            "enabled": bool(raw.get("enabled", True)),
            "ffmpeg": str(raw["ffmpeg"]) if raw.get("ffmpeg") else None,
            "ffmpeg_timeout_s": _num("ffmpeg_timeout_s", VOICE_FFMPEG_TIMEOUT_S, float),
            "max_upload_bytes": max(1024, _num("max_upload_bytes", MAX_VOICE_BYTES, int)),
            "max_seconds": _num("max_seconds", VOICE_MAX_SECONDS, float),
            "audio_dir": str(raw["audio_dir"]) if raw.get("audio_dir") else None,
        }


    # -- voice (browser push-to-talk) --------------------------------------

    # -- status -----------------------------------------------------------

    def status(self) -> dict:
        cfg = self.cfg()
        raw = cfg.raw
        profile = cfg.llm_profile()
        stages = raw["pipeline"]["stages"]
        return {
            "service": "jarvis-webui",
            "version": VERSION,
            "read_only": True,
            "config": self.config_path,
            "bind": f"{self.host}:{self.port}",
            "time": datetime.now().astimezone().isoformat(timespec="seconds"),
            "llm": redact_obj(
                {
                    "profile": profile["_name"],
                    "stage": profile["stage"],
                    "base_url": profile["base_url"],
                    "model": profile["model"],
                    "profiles": sorted(raw["llm"]["profiles"]),
                }
            ),
            "stages": {
                "wake": stages["wake"],
                "vad": stages["vad"],
                "stt": stages["stt"],
                "tts": stages["tts"],
            },
            "wake_word": bool((raw.get("wake") or {}).get("wake_word", {}).get("enabled", False)),
            "features": {
                "memory": bool(cfg.memory_cfg().get("enabled")),
                "tools": bool(cfg.tools_cfg().get("enabled")),
                "calendar": bool(cfg.calendar_cfg().get("enabled")),
                "media": bool(cfg.media_cfg().get("enabled")),
                "email": bool(cfg.email_cfg().get("enabled")),
                "browser": bool(cfg.browser_cfg().get("enabled")),
                "voice": bool(self.voice_cfg().get("enabled")),
            },
        }


    # -- memory -----------------------------------------------------------

    def memory(self, query: str = "", k: int = 20) -> dict:
        mem = self.cfg().memory_cfg()
        db_path = Path(mem["db_path"]).expanduser()
        out: dict = {
            "enabled": bool(mem.get("enabled")),
            "db": str(db_path),
            "chunks": 0,
            "query": str(query or ""),
            "hits": [],
            "error": None,
        }
        if not db_path.exists():
            out["error"] = f"memory database not found at {db_path}"
            return out
        try:
            conn = _connect_ro(db_path)
        except sqlite3.Error as exc:
            out["error"] = f"cannot open the memory database read-only: {exc}"
            return out
        try:
            out["chunks"] = int(conn.execute("SELECT count(*) FROM memory_fts").fetchone()[0])
            if out["query"].strip():
                hits = search_memory_fts(conn, out["query"], int(k))
            else:
                rows = conn.execute(
                    "SELECT rowid, content, source FROM memory_fts "
                    "ORDER BY rowid DESC LIMIT ?",
                    (int(k),),
                ).fetchall()
                hits = [
                    MemoryHit(id=row[0], text=row[1], metadata={"source": row[2]})
                    for row in rows
                ]
            out["hits"] = [
                {
                    "id": hit.id,
                    "text": hit.text,
                    "source": str(hit.metadata.get("source", "")),
                    "score": round(float(hit.score or 0.0), 4),
                }
                for hit in hits
            ]
        except sqlite3.Error as exc:
            out["error"] = f"memory query failed: {exc}"
        finally:
            conn.close()
        return out


    # -- reminders --------------------------------------------------------

    def reminders(self) -> dict:
        tools = self.cfg().tools_cfg()
        db_path = Path(tools["reminders_db"]).expanduser()
        out: dict = {"db": str(db_path), "total": 0, "pending": 0, "items": [], "error": None}
        if not db_path.exists():
            out["error"] = f"reminders database not found at {db_path}"
            return out
        try:
            conn = _connect_ro(db_path)
        except sqlite3.Error as exc:
            out["error"] = f"cannot open the reminders database read-only: {exc}"
            return out
        try:
            rows = conn.execute(
                "SELECT id, text, fire_at, recurrence, interval_s, status FROM reminders "
                + _timer_filter(conn) +
                "ORDER BY CASE status WHEN 'pending' THEN 0 ELSE 1 END, fire_at"
            ).fetchall()
            out["items"] = [
                {
                    "id": row[0],
                    "text": row[1],
                    "fire_at": row[2],
                    "recurrence": row[3],
                    "interval_s": row[4],
                    "status": row[5],
                }
                for row in rows
            ]
            out["total"] = len(out["items"])
            out["pending"] = sum(1 for item in out["items"] if item["status"] == "pending")
        except sqlite3.Error as exc:
            out["error"] = f"reminders query failed: {exc}"
        finally:
            conn.close()
        return out


    # -- calendar ---------------------------------------------------------

    def calendar(self, days: int = 7, past_days: int = 0) -> dict:
        """Read-only range query. Never prompts for access."""
        from .calendar import CalendarError, CalendarQuery, build_calendar_backend

        cal = self.cfg().calendar_cfg()
        now = datetime.now().astimezone()
        try:
            span = max(1, min(int(days), 90))
        except (TypeError, ValueError):
            span = 7
        start = datetime.combine(now.date(), datetime.min.time(), tzinfo=now.tzinfo)
        end = start + timedelta(days=span)
        back = max(0, min(int(past_days), 90))
        start -= timedelta(days=back)
        out: dict = {
            "enabled": bool(cal.get("enabled")),
            "backend": cal.get("backend"),
            "note": "",
            "error": None,
            "events": [],
            "count": 0,
            "today_count": 0,
            "start": start.isoformat(),
            "end": end.isoformat(),
        }
        if not out["enabled"]:
            # The web UI is a read-only viewer: when the voice path has
            # calendar disabled it still shows a preview through the same
            # adapter, with prompt_for_access forced off.
            out["note"] = (
                "calendar.enabled is false in config; showing a read-only "
                "preview (access is never requested from this page)"
            )
        try:
            backend = build_calendar_backend({**cal, "enabled": True})
            if backend is None:
                out["error"] = "no calendar backend is configured"
                return out
            events = backend.list_events(CalendarQuery(start=start, end=end, limit=200 if back else 50))
        except CalendarError as exc:
            out["error"] = str(exc)
            return out
        except Exception as exc:  # noqa: BLE001 - a panel must never 500
            out["error"] = f"calendar read failed: {type(exc).__name__}: {exc}"
            return out
        out["events"] = [event.to_dict() for event in events]
        out["count"] = len(out["events"])
        today = now.date().isoformat()
        out["today_count"] = sum(
            1 for event in out["events"] if str(event.get("start", ""))[:10] == today
        )
        return out


    # -- media ------------------------------------------------------------

    def media(self) -> dict:
        from .media import UsageLog

        media_cfg = self.cfg().media_cfg()
        log = UsageLog(media_cfg["usage_log"])
        caps = dict(media_cfg.get("caps") or {})
        cap = float(caps.get("monthly_usd", 0) or 0)
        used = float(log.month_total())
        entries = log.entries()
        return {
            "enabled": bool(media_cfg.get("enabled")),
            "backend": media_cfg.get("backend"),
            "log": str(log.path),
            "used_usd": round(used, 6),
            "cap_usd": cap,
            "remaining_usd": round(max(0.0, cap - used), 6),
            "alert_fraction": float(caps.get("alert_fraction", 0.8) or 0.8),
            "per_request_usd": {
                str(k): float(v) for k, v in (caps.get("per_request_usd") or {}).items()
            },
            "count": len(entries),
            "entries": entries[-25:][::-1],
        }


    # -- browser ----------------------------------------------------------

    def browser(self) -> dict:
        from .browser_guard import AuditLog

        browser_cfg = self.cfg().browser_cfg()
        log = AuditLog(browser_cfg["audit_log"])
        entries = log.entries()
        shots_dir = Path(browser_cfg["audit_log"]).expanduser().parent / "shots"
        shots: list[dict] = []
        if shots_dir.is_dir():
            files = [p for p in shots_dir.iterdir() if p.is_file() and p.suffix.lower() in SHOT_SUFFIXES]
            files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            for path in files[:24]:
                stat = path.stat()
                shots.append(
                    {
                        "name": path.name,
                        "src": "/shots/" + quote(path.name),
                        "bytes": stat.st_size,
                        "mtime": datetime.fromtimestamp(stat.st_mtime)
                        .astimezone()
                        .isoformat(timespec="seconds"),
                    }
                )
        return {
            "enabled": bool(browser_cfg.get("enabled")),
            "backend": browser_cfg.get("backend"),
            "dry_run": bool(browser_cfg.get("dry_run")),
            "audit_log": str(log.path),
            "shots_dir": str(shots_dir),
            "count": len(entries),
            "entries": entries[-25:][::-1],
            "shots": shots,
        }


    # -- config -----------------------------------------------------------

    def config_view(self) -> dict:
        path = Path(self.config_path)
        if not path.exists():
            return {"path": str(path), "text": "", "redactions": 0, "error": f"config file not found: {path}"}
        env_values = secret_env_values(self.cfg().raw)
        text, count = redact_text(strip_comments(path.read_text()), env_values)
        return {
            "path": str(path),
            "bytes": path.stat().st_size,
            "redactions": count,
            "text": text,
            "error": None,
        }


    # -- overview ---------------------------------------------------------

    def overview(self) -> dict:
        status = self.status()
        memory = self.memory(k=1)
        reminders = self.reminders()
        calendar = self.calendar(days=1)
        media = self.media()
        browser = self.browser()
        return {
            "status": status,
            "memory": {k: memory[k] for k in ("enabled", "db", "chunks", "error")},
            "reminders": {k: reminders[k] for k in ("db", "total", "pending", "error")},
            "calendar": {
                k: calendar[k]
                for k in ("enabled", "backend", "note", "error", "count", "today_count", "events")
            },
            "media": {
                k: media[k]
                for k in ("enabled", "backend", "used_usd", "cap_usd", "remaining_usd", "alert_fraction", "count")
            },
            "browser": {
                "enabled": browser["enabled"],
                "count": browser["count"],
                "shots": len(browser["shots"]),
                "last": browser["entries"][0] if browser["entries"] else None,
            },
        }


    # -- chat -------------------------------------------------------------

    def chat(self, message: str, history: list | None = None, profile: str | None = None) -> dict:
        text = str(message or "").strip()
        if not text:
            return {"ok": False, "error": "message is required"}
        if len(text) > MAX_CHAT_CHARS:
            return {"ok": False, "error": f"message is too long (max {MAX_CHAT_CHARS} characters)"}
        cfg = self.cfg()
        name = profile or cfg.raw["llm"].get("active_profile")
        if name not in (cfg.raw["llm"].get("profiles") or {}):
            return {"ok": False, "error": f"unknown llm profile: {name!r}"}
        prof = cfg.llm_profile(name)

        # Imported lazily: the stage package pulls in STT/TTS libraries that
        # the dashboard does not need just to serve a page.
        from .pipeline import with_turn_context
        from .session_compression import compress_chat_history
        from .stages import build_llm
        from .stages.base import ChatMessage, StageError
        from .tools import UNBACKED_CLAIM_FALLBACK, claimed_action

        messages: list = []
        # Same date/time + "never claim an unsaved reminder" lines as the voice turn
        # (N-2, N-1); this chat has no tools, so any claimed write is untrue.
        system_prompt = with_turn_context(str(prof.get("system_prompt") or "").strip(), False)
        messages.append(ChatMessage(role="system", content=system_prompt))

        started = time.monotonic()
        compression = None
        try:
            llm = build_llm(prof)
            # Row 2598: the pipeline's fallback router (shared with the window)
            # so typed chat also falls back when the local LLM is offline.
            router = getattr(self, "llm_router", None)
            if router is not None:
                llm, name = router.turn()
                prof = dict(prof)
                prof["_name"] = name
            # P3-01: flag-gated session compression. Off by default; when on,
            # the oldest turns become one marked summary (local LLM only) and
            # the newest turns plus MAX_HISTORY cap ride along untouched.
            compression = compress_chat_history(
                history,
                llm,
                cfg.chat_cfg(),
                max_recent_messages=MAX_HISTORY,
                message_max_chars=MAX_CHAT_CHARS,
            )
            messages.extend(compression.messages)
            messages.append(ChatMessage(role="user", content=text))
            reply = llm.complete(messages)
        except StageError as exc:  # LlmError, the expected upstream failure
            return {"ok": False, "error": str(exc), "hint": _endpoint_hint(prof)}
        except (ConfigError, ValueError) as exc:
            return {"ok": False, "error": str(exc), "hint": ""}
        except Exception as exc:  # noqa: BLE001 - clean message, never a traceback
            return {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "hint": _endpoint_hint(prof),
            }
        reply_text = public_reply_text(reply.text)
        if claimed_action(reply_text) is not None:
            reply_text = UNBACKED_CLAIM_FALLBACK
        data = {
            # Defense in depth: the LLM stage already filters, but the
            # payload must never carry reasoning even if a future client
            # or proxy returns it in content.
            "reply": reply_text,
            "model": reply.model,
            "profile": name,
            "elapsed_ms": int((time.monotonic() - started) * 1000),
        }
        if compression is not None and compression.compressed:
            # P3-01: the summary is stored in the returned history as a marked
            # system entry and shown in the payload as a summary, never as a
            # fake user/assistant turn. A client may adopt data["history"].
            data["summary"] = {
                "text": compression.summary or "",
                "replaced_turns": compression.summarized_turns,
                "kept_turns": compression.kept_turns,
            }
            data["history"] = compression.to_history()
        return {"ok": True, "data": data}




def _endpoint_hint(profile: dict) -> str:
    base = str(profile.get("base_url") or "")
    if ":8000" in base:
        return "Splash looks unreachable - start Splash.app (127.0.0.1:8000) or switch llm.active_profile to ollama."
    if ":11434" in base:
        return "Ollama looks unreachable - run `ollama serve` and check the model tag in config."
    return f"Check that the LLM server at {base or 'the configured base_url'} is running."
