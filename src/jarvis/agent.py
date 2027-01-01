"""The AI Agent page: allowlist-only, confirmation-gated actions.

Design rules (all of them are enforced by tests):

* Deny by default. Only the ids in ``ALLOWED`` can ever run. Anything else
  produces a clear "not enabled"/"not allowlisted" line - the local model is
  never asked to decide what is allowed, so a prompt injection or a guessed
  intent cannot reach a write path.
* Every action needs an explicit confirmation before it runs. The gate lives
  in the UI (a dialog that names the target), not in a helper a caller can
  skip; ``execute`` is the last step only.
* The allowlist is read-only-ish by construction: launching an app / opening
  a URL / opening a file cannot modify data; system status, today's calendar
  and the unread count only read. Sending, buying, changing permissions and
  deleting are not implemented anywhere in this module.
* Logging is injected (``log`` / ``voice_log`` callables) so the module works
  headless in tests and can be used by a future CLI without a Qt app.

Nothing here shells out through a shell: arguments are passed as a list, and
URL schemes are restricted to http/https while paths must exist and be files.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable

TIMEOUT_S = 10.0
MAX_TARGET_LEN = 300

#: What the agent can do. ``param`` names the single target key, if any.
#: ``read_only`` is documentation for the UI/dialog; no action in this
#: allowlist writes to disk, mail, calendar or system settings.
@dataclass(frozen=True)
class Action:
    id: str
    param: str | None = None
    read_only: bool = False


ALLOWED: tuple[Action, ...] = (
    Action("launch_app", "app"),
    Action("open_url", "url"),
    Action("open_file", "path"),
    Action("system_status", None, True),
    Action("calendar_today", None, True),
    Action("email_unread", None, True),
)
ALLOWED_BY_ID = {action.id: action for action in ALLOWED}

#: Deliberately absent, with the i18n key of the reason shown on the page.
#: Adding one of these is a policy change, not a bug fix - keep them out.
DISABLED: tuple[tuple[str, str], ...] = (
    ("send_message", "agent.disabled.send_message"),
    ("purchase", "agent.disabled.purchase"),
    ("permissions", "agent.disabled.permissions"),
    ("delete", "agent.disabled.delete"),
)

#: Intent kinds: "action" (allowlisted, needs confirmation), "denied"
#: (recognized but not enabled), "unknown" (not allowlisted at all).
ACTION = "action"
DENIED = "denied"
UNKNOWN = "unknown"


@dataclass(frozen=True)
class Intent:
    kind: str
    action_id: str = ""
    params: dict = field(default_factory=dict)
    reason: str = ""  # i18n key for DENIED / UNKNOWN


@dataclass(frozen=True)
class Result:
    ok: bool
    action_id: str
    lines: tuple[str, ...] = ()
    detail: str = ""


_LEAD = r"^(?:can\s+you\s+|could\s+you\s+|would\s+you\s+|please\s+)?"
_OPEN_WORDS = r"(?:open|launch|start|run|focus|show)"

# Recognized but not enabled. Verbs are anchored so a filename containing
# "delete" ("open notes_delete_me.txt") is not mistaken for a delete request.
_DENY: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(_LEAD + r"(?:send|text|email|dm|whatsapp|sms|call|notify)\b", re.I),
     "agent.disabled.send_message"),
    (re.compile(_LEAD + r"(?:buy|purchase|order|pay|checkout|subscribe|renew)\b", re.I),
     "agent.disabled.purchase"),
    (re.compile(_LEAD + r"(?:change|grant|revoke|disable|enable|toggle|set)\b"
                 r"[^\n]{0,60}\b(permissions?|privacy|access|security|location|"
                 r"notifications?|microphone|camera|settings)\b", re.I),
     "agent.disabled.permissions"),
    (re.compile(_LEAD + r"(?:delete|remove|erase|trash|uninstall|destroy|wipe)\b", re.I),
     "agent.disabled.delete"),
)

_URL_RE = re.compile(_LEAD + r"(?:open|go\s+to|visit|launch)\s+(?P<target>https?://\S+)", re.I)
_URL_BARE_RE = re.compile(
    _LEAD + r"(?:open|go\s+to|visit)\s+(?P<target>(?:[a-z0-9-]+\.)+[a-z]{2,}(?:/\S*)?)", re.I
)
_FILE_RE = re.compile(
    _LEAD + rf"(?:{_OPEN_WORDS}|open\s+up)\s+(?:the\s+(?:file\s+)?)?"
    r"(?P<target>(?:/|~)?[\w@+.,:/= -]+\.\w+)",
    re.I,
)
_ABS_PATH_RE = re.compile(
    _LEAD + rf"(?:{_OPEN_WORDS}|open\s+up)\s+(?:the\s+)?(?P<target>(?:/|~)[^\s]+)",
    re.I,
)
_LAUNCH_RE = re.compile(
    _LEAD + rf"(?:{_OPEN_WORDS})\s+(?:the\s+)?(?P<target>.+?)\s*(?:app|application)?\s*$",
    re.I,
)
_STATUS_RE = re.compile(
    _LEAD + r"(?:show\s+)?(?:system\s+)?(?:status|status\s+report|"
    r"how(?:'s| is)\s+the\s+(?:mac|system|computer)|uptime|disk\s+space|battery)",
    re.I,
)
_CALENDAR_RE = re.compile(
    _LEAD
    + r"(?:"
    r"(?:show\s+)?(?:what(?:'s| is)\s+on\s+)?(?:my\s+|all\s+)?(?:today'?s\s+)?"
    r"(?:calendars?|schedules?)\b.*\btoday'?s?\b"
    r"|(?:show|what(?:'s| is)\s+on|what(?:'s| is)\s+up)\b.{0,80}"
    r"\b(?:calendars?|schedules?)\b.{0,40}\btoday'?s?\b"
    r"|(?:(?:show|open|what(?:'s| is)\s+on)\s+)?(?:today'?s\s+)?(?:the\s+)?(?:calendars?|schedules?)\s+(?:for|in|on)\b"
    r"|(?:show|open|what(?:'s| is)\s+on)\s+(?:my\s+|all\s+)?(?:today'?s\s+)?(?:calendars?|schedules?)\b"
    r"|what(?:'s| is)\s+up\s+today"
    r")",
    re.I,
)
_MAIL_RE = re.compile(
    _LEAD + r"(?:how\s+many\s+|any\s+|all\s+)?(?:unread\s+)?(?:emails?|mails?|mail)\s+"
    r"(?:in\s+my\s+)?inbox"
    r"|how\s+many\s+unread\s+(?:emails?|mails?)"
    r"|unread\s+(?:emails?|mails?)",
    re.I,
)
_ACCOUNT_STOPWORDS = frozenset({
    "my", "the", "all", "every", "inbox", "mail", "email", "emails", "message",
    "messages", "account", "accounts", "default",
})
_CAL_FOR_RE = re.compile(
    r"\b(?:calendar|schedule)\b[^,\n?]{0,40}?\b(?:for|in|on)\s+(?P<calendar>[^,\n?]{1,60})",
    re.I,
)
_CAL_NAME_RE = re.compile(
    r"(?P<calendar>(?:my\s+)?[A-Z][^,\n?]{1,60}?)\s+(?:calendar|schedule)\b"
)
_TAIL_STOP_RE = re.compile(
    r"\b(?:today|tomorrow|this\s+week|this\s+afternoon|next\s+week)\b", re.I
)


def _extract_mail_account(raw: str) -> str | None:
    """Pull an account name from phrases like 'unread mail in work'."""
    match = re.search(r"\b(?:in|for|on|from)\s+([A-Za-z0-9][A-Za-z0-9._@+-]*)", raw, re.I)
    if not match:
        return None
    candidate = match.group(1).strip(" .,;:")
    if candidate.casefold() in _ACCOUNT_STOPWORDS:
        return None
    return candidate


def _extract_calendar(raw: str) -> str | None:
    """Pull a calendar name from phrases like 'calendar for Work' or 'Work calendar'.

    Only explicit phrases select a calendar; a bare 'show today's calendar'
    leaves the configured default in place. Unknown names fail closed at
    execution time with the available list.
    """
    match = _CAL_FOR_RE.search(raw) or _CAL_NAME_RE.search(raw)
    if not match:
        return None
    name = _TAIL_STOP_RE.split(match.group("calendar"))[0]
    name = re.sub(r"^(?:the|a|an|my)\s+", "", name.strip(" .,-:;"), flags=re.I).strip()
    if not name or name.casefold() in ("today", "tomorrow"):
        return None
    return name[:60]


def route(text: str) -> Intent:
    """Classify one request. Pure: no I/O, no execution, easy to test."""
    raw = " ".join(str(text or "").split())
    if not raw:
        return Intent(UNKNOWN, reason="agent.unknown")
    for pattern, key in _DENY:
        if pattern.match(raw):
            return Intent(DENIED, reason=key)
    match = _URL_RE.match(raw) or _URL_BARE_RE.match(raw)
    if match:
        return Intent(ACTION, "open_url", {"url": match.group("target").strip()})
    match = _ABS_PATH_RE.match(raw)
    if match:
        target = match.group("target").strip()
        if target.lower().endswith(".app"):
            # A bundle path is an app, not a file: `open -a` handles it.
            return Intent(ACTION, "launch_app", {"app": target})
        return Intent(ACTION, "open_file", {"path": target})
    match = _FILE_RE.match(raw)
    if match:
        return Intent(ACTION, "open_file", {"path": match.group("target").strip()})
    # Status/calendar/mail before launch: "show system status" must not be
    # read as launching an app called "system status".
    if _STATUS_RE.match(raw):
        return Intent(ACTION, "system_status")
    if _CALENDAR_RE.match(raw):
        params: dict = {}
        calendar = _extract_calendar(raw)
        if calendar:
            params["calendar"] = calendar
        if re.search(r"\b(?:all|every)\b", raw, re.I):
            params["aggregate"] = True
        return Intent(ACTION, "calendar_today", params)
    if _MAIL_RE.match(raw):
        params = {}
        account = _extract_mail_account(raw)
        if account:
            params["account"] = account
        if re.search(r"\b(?:all|every)\b", raw, re.I):
            params["aggregate"] = True
        return Intent(ACTION, "email_unread", params)
    match = _LAUNCH_RE.match(raw)
    if match:
        return Intent(ACTION, "launch_app", {"app": match.group("target").strip()})
    return Intent(UNKNOWN, reason="agent.unknown")


def check_target(action_id: str, params: dict) -> tuple[bool, str]:
    """Validate a parsed target. Returns (ok, detail) with detail usable in
    the "that doesn't look like something I can do" line."""
    action = ALLOWED_BY_ID.get(action_id)
    if action is None:
        return False, "unknown action"
    if action.param is None:
        return True, ""
    if action.param == "app":
        app = str((params or {}).get("app") or "").strip()
        if not app:
            return False, "no app name"
        if len(app) > MAX_TARGET_LEN:
            return False, "the app name is too long"
        if app.startswith("-"):
            return False, "the app name cannot start with '-'"
        if any(ch in app for ch in "\r\n\t\0"):
            return False, "the app name contains invalid characters"
        return True, ""
    if action.param == "url":
        url = str((params or {}).get("url") or "").strip()
        if any(ch in url for ch in "\r\n\t\0"):
            return False, "the link contains line breaks"
        parsed = _urlparse(url)
        if parsed.scheme not in ("http", "https"):
            return False, "only http:// and https:// links are allowed"
        if not parsed.netloc:
            return False, "the link has no host"
        return True, ""
    if action.param == "path":
        raw = str((params or {}).get("path") or "").strip()
        if not raw:
            return False, "no path"
        if "\x00" in raw or any(ch in raw for ch in "\r\n\t"):
            return False, "the path contains invalid characters"
        try:
            path = Path(raw).expanduser()
        except (RuntimeError, OSError):
            return False, "that path is not valid"
        if not path.exists():
            return False, f"no such file: {raw}"
        if not path.is_file():
            return False, f"not a file: {raw}"
        if len(str(path)) > MAX_TARGET_LEN:
            return False, "the path is too long"
        return True, str(path)
    return False, "unknown action"


def _urlparse(url: str):
    from urllib.parse import urlparse

    return urlparse(url)


def _run(argv: list[str]) -> tuple[int, str]:
    """Run a command without a shell. Returns (returncode, combined output)."""
    try:
        proc = subprocess.run(
            argv, capture_output=True, text=True, timeout=TIMEOUT_S, check=False
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return 127, f"{type(exc).__name__}: {exc}"
    output = (proc.stderr or proc.stdout or "").strip()
    return proc.returncode, output


def _launcher() -> str | None:
    for name in ("open", "xdg-open"):
        if shutil.which(name):
            return name
    return None


def _open_target(target: str) -> tuple[int, str]:
    launcher = _launcher()
    if launcher is None:
        return 127, "no launcher found (need `open` on macOS or xdg-open on Linux)"
    return _run([launcher, target])


def _running_apps() -> tuple[int | None, str]:
    """Running app count. AppleScript via System Events where permitted,
    falling back to a unique-process count (labelled honestly)."""
    if sys.platform == "darwin":
        code, out = _run(
            ["osascript", "-e", 'tell application "System Events" to get count of processes']
        )
        if code == 0:
            try:
                return int(out.strip()), "apps"
            except ValueError:
                pass
    code, out = _run(["ps", "-eo", "comm="])
    if code == 0 and out.strip():
        return len({line.strip() for line in out.splitlines() if line.strip()}), "processes"
    return None, "unavailable"


def _system_status() -> Result:
    lines: list[str] = []
    code, out = _run(["uptime"])
    if code == 0 and out:
        lines.append("uptime: " + out.replace("\n", " "))
    else:
        lines.append("uptime: unavailable")

    code, out = _run(["df", "-h", "/"])
    if code == 0:
        rows = [row.split() for row in out.splitlines()[1:] if row.split()]
        if rows and len(rows[0]) >= 6:
            fs = rows[0]
            lines.append(f"disk /: {fs[2]} used of {fs[1]} ({fs[4]} free {fs[3]})")
        else:
            lines.append("disk /: unavailable")
    else:
        lines.append("disk /: unavailable")

    code, out = _run(["pmset", "-g", "batt"])
    battery = ""
    if code == 0:
        for row in out.splitlines():
            if "%" in row:
                battery = row.strip()
                break
    lines.append(f"battery: {battery}" if battery else "battery: unavailable")

    count, label = _running_apps()
    lines.append(
        f"running {label}: {count}" if count is not None else "running apps: unavailable"
    )
    return Result(True, "system_status", tuple(lines))


def _calendar_today(
    config_path: str,
    calendar: str | None = None,
    aggregate: bool = False,
) -> Result:
    from .calendar import CalendarError, CalendarQuery, build_calendar_manager

    try:
        cfg = _load_config(config_path)
        manager = build_calendar_manager(cfg.calendar_cfg())
        if manager is None:
            return Result(False, "calendar_today", (), "calendar is not enabled")
        now = datetime.now().astimezone()
        start = datetime.combine(now.date(), datetime.min.time(), tzinfo=now.tzinfo)
        selector = calendar
        use_aggregate = aggregate or selector in ("all", "*")
        if selector is None and manager.default is not None:
            selector = manager.default
        elif selector is None:
            use_aggregate = True
        query = CalendarQuery(
            start=start,
            end=start + timedelta(days=1),
            calendar=None if use_aggregate else selector,
            limit=100,
        )
        events = manager.list_events(query, aggregate=use_aggregate)
        if use_aggregate:
            if not events:
                return Result(True, "calendar_today", ("Nothing on any calendar today.",))
            by_calendar: dict[str, int] = {}
            for event in events:
                name = event.calendar or "calendar"
                by_calendar[name] = by_calendar.get(name, 0) + 1
            lines = [
                f"Today across {len(by_calendar)} calendar(s): {len(events)} event(s)"
            ]
            lines.extend(f"- {name}: {count}" for name, count in sorted(by_calendar.items()))
            lines.extend(
                f"{event.start:%H:%M}  {event.title}  [{event.calendar or 'calendar'}]"
                for event in events[:20]
            )
            if len(events) > 20:
                lines.append(f"(+{len(events) - 20} more not shown)")
            return Result(True, "calendar_today", tuple(lines))

        name = selector or manager.default or "calendar"
        if not events:
            return Result(True, "calendar_today", (f"Nothing on the calendar today in {name}.",))
        lines = [f"Today in {name}: {len(events)} event(s)"]
        lines.extend(
            f"{event.start:%H:%M}  {event.title}  [{event.calendar or name}]"
            for event in events[:20]
        )
        if len(events) > 20:
            lines.append(f"(+{len(events) - 20} more not shown)")
        return Result(True, "calendar_today", tuple(lines))
    except CalendarError as exc:
        return Result(False, "calendar_today", (), f"calendar unavailable: {exc}")
    except Exception as exc:  # noqa: BLE001 - surface a clean line, never a traceback
        return Result(False, "calendar_today", (), f"calendar unavailable: {type(exc).__name__}: {exc}")


def _load_config(config_path: str):
    from .config import JarvisConfig

    return JarvisConfig.load(config_path)


def _email_unread(
    config_path: str,
    account: str | None = None,
    aggregate: bool = False,
) -> Result:
    from . import mail

    try:
        cfg = _load_config(config_path)
        backend = mail.build_email_backend(cfg.email_cfg())
        if backend is None:
            return Result(False, "email_unread", (), "email is not enabled")
        if isinstance(backend, mail.MultiEmailBackend):
            if aggregate or account in (None, "", "all"):
                summary = backend.unread_summary()
                lines: list[str] = []
                if summary["ok"]:
                    lines.append(
                        f"Total: {summary['total']} unread across "
                        f"{len(summary['by_account'])} account(s)"
                    )
                else:
                    lines.append(
                        f"Partial: {summary['total']} unread across "
                        f"{len(summary['by_account'])} account(s); "
                        f"{len(summary['errors'])} unavailable"
                    )
                for name, count in summary["by_account"].items():
                    lines.append(f"- {name}: {count}")
                for name, error in summary["errors"].items():
                    lines.append(f"- {name}: ERROR {error}")
                for name in summary["disabled"]:
                    lines.append(f"- {name}: disabled")
                if not summary["ok"]:
                    lines.append("error: one or more mail accounts are unavailable")
                return Result(summary["ok"], "email_unread", tuple(lines))
            try:
                counts = backend.unread_counts()
                selected = backend.account(account)
                name = selected.name
                count = counts[name]
                return Result(
                    True,
                    "email_unread",
                    (f"{name} ({selected.label}): {count} unread message(s) in the inbox.",),
                )
            except mail.EmailError as exc:
                return Result(False, "email_unread", (), f"mail unavailable: {exc}")

        # Legacy single-account path: unchanged behavior, still labelled.
        if account not in (None, "", "default", "all"):
            return Result(
                False,
                "email_unread",
                (),
                f"unknown mail account {account!r}; available: default",
            )
        try:
            unread = int(backend.unread_count())
        finally:
            close = getattr(backend, "close", None)
            if callable(close):
                close()
        return Result(True, "email_unread", (f"default: {unread} unread message(s) in the inbox.",))
    except Exception as exc:  # noqa: BLE001 - never leak a credential or traceback
        return Result(False, "email_unread", (), f"mail unavailable: {exc}")


def execute(
    action_id: str,
    params: dict | None = None,
    *,
    config_path: str = "config/jarvis.yaml",
) -> Result:
    """Run one allowlisted action. The UI calls this only after confirmation.

    Returns a Result; it never raises for expected failures (missing app, no
    calendar permission, mail not configured) - those come back as ok=False
    with a human-readable detail.
    """
    params = dict(params or {})
    if action_id not in ALLOWED_BY_ID:
        return Result(False, action_id, (), "not an allowlisted action")
    ok, detail = check_target(action_id, params)
    if not ok:
        return Result(False, action_id, (), detail)

    if action_id == "launch_app":
        code, out = _run(["open", "-a", params["app"]]) if sys.platform == "darwin" else _open_target(params["app"])
        if code == 0:
            return Result(True, action_id, (f"Launched {params['app']}.",))
        return Result(False, action_id, (), f"could not launch {params['app']}: {out[:200]}")
    if action_id == "open_url":
        code, out = _open_target(params["url"])
        if code == 0:
            return Result(True, action_id, (f"Opened {params['url']}.",))
        return Result(False, action_id, (), f"could not open {params['url']}: {out[:200]}")
    if action_id == "open_file":
        code, out = _open_target(params["path"])
        if code == 0:
            return Result(True, action_id, (f"Opened {params['path']}.",))
        return Result(False, action_id, (), f"could not open {params['path']}: {out[:200]}")
    if action_id == "system_status":
        return _system_status()
    if action_id == "calendar_today":
        return _calendar_today(
            config_path,
            params.get("calendar"),
            bool(params.get("aggregate")),
        )
    if action_id == "email_unread":
        return _email_unread(
            config_path,
            params.get("account"),
            bool(params.get("aggregate")),
        )
    return Result(False, action_id, (), "not an allowlisted action")


def execute_logged(
    action_id: str,
    params: dict | None,
    *,
    log: Callable[[str], None] | None = None,
    voice_log: Callable[[str], None] | None = None,
    config_path: str = "config/jarvis.yaml",
) -> Result:
    """Execute and write the audit line. Returns the same Result as execute().

    The log line is written before execution (intent) and after (outcome), so
    a crash mid-action still leaves a record in app.log/voice.log.
    """
    target = params or {}
    if log is not None:
        log(f"agent: action {action_id} target={target!r}")
    if voice_log is not None:
        voice_log(f"agent: {action_id} {target}")
    result = execute(action_id, params, config_path=config_path)
    if log is not None:
        log(
            f"agent: {action_id} {'ok' if result.ok else 'failed'} "
            f"detail={result.detail!r} lines={list(result.lines)!r}"
        )
    if voice_log is not None:
        voice_log(f"agent: {action_id} {'ok' if result.ok else 'failed'} {result.detail}")
    return result