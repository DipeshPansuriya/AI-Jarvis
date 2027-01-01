"""First-run IMAP setup for the end user: non-secret fields only.

`jarvis email setup` walks the account owner (not the developer) through:

1. IMAP host / port / username, written to a per-user override
   (`~/.jarvis/config.yaml` by default) or an explicit `--write` path.
2. A reminder to export the app password under the env-var NAME from
   config (`email.imap.password_env`, default `JARVIS_EMAIL_PASSWORD`).
   This module never prompts for, reads, echoes or stores the password.
3. A read-only connection check (`readonly=True`, `uid search ALL` only):
   it prints the message count or a clean, scrubbed error.

The tracked `config/jarvis.yaml` is never rewritten by default; when
`--write` does point at a full config file, only the scalar values in the
`email:` / `email.imap:` blocks are replaced (comments survive) and a
`.bak` copy is kept.
"""

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from .config import ConfigError, JarvisConfig
from .mail import DEFAULT_PASSWORD_ENV, EmailError, ImapEmailBackend

DEFAULT_CONFIG = "config/jarvis.yaml"
DEFAULT_WRITE = "~/.jarvis/config.yaml"
DEFAULT_PORT = 993
DEFAULT_MAILBOX = "INBOX"
DEFAULT_TIMEOUT_S = 15.0

_HEADER = (
    "# Jarvis per-user config override (non-secret settings only).\n"
    "# Written by `jarvis email setup`; merged over config/jarvis.yaml.\n"
    "# The app password lives in an environment variable, never in this file.\n"
)

PROVIDER_HINTS = (
    ("Gmail", "imap.gmail.com", "993", "app password (2-Step Verification required)"),
    ("iCloud", "imap.mail.me.com", "993", "app-specific password"),
    ("Outlook/M365", "outlook.office365.com", "993", "OAuth caveat; basic auth is off"),
    ("Fastmail", "imap.fastmail.com", "993", "app password"),
)

_HOST_RE = re.compile(r"^[A-Za-z0-9]([A-Za-z0-9.-]*[A-Za-z0-9])?$")


class SetupError(ValueError):
    """Invalid non-secret value entered at the setup prompt."""


@dataclass(frozen=True)
class ImapSettings:
    host: str
    port: int = DEFAULT_PORT
    username: str = ""
    password_env: str = DEFAULT_PASSWORD_ENV
    mailbox: str = DEFAULT_MAILBOX
    timeout_s: float = DEFAULT_TIMEOUT_S
    limit: int = 10
    body_char_limit: int = 4000
    attachment_metadata_limit: int = 20

    def email_section(self) -> dict:
        """The `email:` YAML block: only non-secret fields."""
        return {
            "enabled": True,
            "backend": "imap",
            "limit": int(self.limit),
            "body_char_limit": int(self.body_char_limit),
            "attachment_metadata_limit": int(self.attachment_metadata_limit),
            "imap": {
                "host": self.host,
                "port": int(self.port),
                "username": self.username,
                "password_env": self.password_env,
                "mailbox": self.mailbox,
                "timeout_s": float(self.timeout_s),
            },
        }


def validate_host(value: str) -> str:
    host = str(value or "").strip()
    if not host or not _HOST_RE.match(host) or ".." in host:
        raise SetupError(
            f"invalid IMAP host {value!r}: use a hostname such as imap.gmail.com "
            f"(no scheme, no path, no spaces)"
        )
    return host


def validate_port(value) -> int:
    try:
        port = int(value)
    except (TypeError, ValueError) as e:
        raise SetupError(f"invalid IMAP port {value!r}: use a number 1-65535") from e
    if not 1 <= port <= 65535:
        raise SetupError(f"invalid IMAP port {port}: use a number 1-65535")
    return port


def validate_username(value: str) -> str:
    username = str(value or "").strip()
    if not username or any(ch.isspace() or ord(ch) < 32 for ch in username):
        raise SetupError(
            f"invalid IMAP username {value!r}: use the full email address, no spaces"
        )
    return username


def validate_env_name(value: str) -> str:
    name = str(value or "").strip()
    # Upper case with an underscore: a pasted password (letters only) is not a name.
    if not re.fullmatch(r"(?=[A-Z0-9_]*_)[A-Z_][A-Z0-9_]*", name):
        raise SetupError(
            f"invalid password env-var name: use a NAME such as "
            f"JARVIS_EMAIL_PASSWORD: upper case with an underscore (not the password itself)"
        )
    return name


# ---------- config writing ----------


def _yaml_scalar(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    text = str(value)
    if not text:
        return '""'
    return text if re.match(r"^[A-Za-z0-9_.@+-]+$", text) else json.dumps(text)


def _block_bounds(lines: list[str], name: str, indent: int, lo: int = 0, hi: int | None = None):
    hi = len(lines) if hi is None else hi
    pattern = re.compile(rf"^{' ' * indent}{re.escape(name)}:\s*(#.*)?$")
    start = None
    for i in range(lo, hi):
        if pattern.match(lines[i]):
            start = i
            break
    if start is None:
        return None
    end = hi
    for j in range(start + 1, hi):
        line = lines[j]
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if len(line) - len(line.lstrip()) <= indent:
            end = j
            break
    return start, end


def _set_scalar(lines: list[str], lo: int, hi: int, key: str, indent: int, value) -> None:
    prefix = " " * indent
    pattern = re.compile(rf"^{prefix}{re.escape(key)}:\s*([^#]*?)(\s*#.*)?$")
    for i in range(lo, hi):
        match = pattern.match(lines[i])
        if match:
            lines[i] = f"{prefix}{key}: {_yaml_scalar(value)}{match.group(2) or ''}"
            return
    lines.insert(hi, f"{prefix}{key}: {_yaml_scalar(value)}")


def _update_email_block(text: str, email_cfg: dict) -> str:
    """Replace only email/imap scalars in a full config; keep everything else."""
    lines = text.splitlines()
    bounds = _block_bounds(lines, "email", 0)
    if bounds is None:
        return text.rstrip() + "\n\n" + _HEADER + yaml.safe_dump(
            {"email": email_cfg}, sort_keys=False, default_flow_style=False
        )
    start, end = bounds
    _set_scalar(lines, start + 1, end, "enabled", 2, email_cfg["enabled"])
    _set_scalar(lines, start + 1, end, "backend", 2, email_cfg["backend"])
    _set_scalar(lines, start + 1, end, "limit", 2, email_cfg["limit"])
    _set_scalar(lines, start + 1, end, "body_char_limit", 2, email_cfg["body_char_limit"])
    _set_scalar(
        lines, start + 1, end,
        "attachment_metadata_limit", 2, email_cfg["attachment_metadata_limit"],
    )
    imap = email_cfg["imap"]
    imap_bounds = _block_bounds(lines, "imap", 2, start + 1, end)
    if imap_bounds is None:
        insert_at = end
        lines.insert(insert_at, "  imap:")
        insert_at += 1
        for key in ("host", "port", "username", "password_env", "mailbox", "timeout_s"):
            lines.insert(insert_at, f"    {key}: {_yaml_scalar(imap[key])}")
            insert_at += 1
    else:
        lo, hi = imap_bounds
        for key in ("host", "port", "username", "password_env", "mailbox", "timeout_s"):
            _set_scalar(lines, lo + 1, hi, key, 4, imap[key])
    return "\n".join(lines) + ("\n" if text.endswith("\n") else "")


def write_email_settings(path: str | Path, email_cfg: dict) -> Path:
    """Write non-secret email settings; never a password.

    A full existing config is edited in place (comments kept, `.bak` left
    behind); a new or email-only file is written as a small override.
    """
    dest = Path(path).expanduser()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        text = dest.read_text()
        try:
            existing = yaml.safe_load(text)
        except yaml.YAMLError:
            existing = None
        if isinstance(existing, dict) and set(existing) - {"email"}:
            dest.with_name(dest.name + ".bak").write_text(text)
            dest.write_text(_update_email_block(text, email_cfg))
            return dest
        merged = dict(existing) if isinstance(existing, dict) else {}
        merged["email"] = email_cfg
    else:
        merged = {"email": email_cfg}
    body = yaml.safe_dump(merged, sort_keys=False, default_flow_style=False)
    dest.write_text(_HEADER + body)
    return dest


# ---------- prompts + check ----------


def _prompt(label: str, default: str, input_fn) -> str:
    suffix = f" [{default}]" if default else ""
    try:
        answer = input_fn(f"{label}{suffix}: ")
    except EOFError:
        answer = ""
    answer = str(answer or "").strip()
    return answer or str(default)


def _settings_from(base: dict) -> dict:
    email_cfg = base.get("email") if isinstance(base, dict) else {}
    imap = (email_cfg or {}).get("imap") or {}
    return {
        "host": str(imap.get("host") or ""),
        "port": int(imap.get("port") or DEFAULT_PORT),
        "username": str(imap.get("username") or ""),
        "password_env": str(imap.get("password_env") or DEFAULT_PASSWORD_ENV),
        "mailbox": str(imap.get("mailbox") or DEFAULT_MAILBOX),
        "timeout_s": float(imap.get("timeout_s") or DEFAULT_TIMEOUT_S),
        "limit": int((email_cfg or {}).get("limit") or 10),
        "body_char_limit": int((email_cfg or {}).get("body_char_limit") or 4000),
        "attachment_metadata_limit": int(
            (email_cfg or {}).get("attachment_metadata_limit") or 20
        ),
    }


def connection_check(settings: ImapSettings, imap_factory=None) -> dict:
    """Read-only login + message count. Never fetches a body or a header."""
    backend = ImapEmailBackend(
        {
            "limit": settings.limit,
            "body_char_limit": settings.body_char_limit,
            "attachment_metadata_limit": settings.attachment_metadata_limit,
            "imap": settings.email_section()["imap"],
        },
        imap_factory=imap_factory,
    )
    return backend.check_connection()


def run_setup(
    *,
    config_path: str | Path = DEFAULT_CONFIG,
    write_path: str | Path | None = None,
    host: str | None = None,
    port=None,
    username: str | None = None,
    password_env: str | None = None,
    mailbox: str | None = None,
    check: bool = True,
    assume_yes: bool = False,
    input_fn=input,
    out=print,
    imap_factory=None,
) -> int:
    """Interactive first-run setup. Returns a process exit code."""
    try:
        base = JarvisConfig.load(config_path).raw
    except ConfigError as e:
        out(f"error: {e}")
        return 1
    current = _settings_from(base)

    if not assume_yes:
        out("Jarvis email setup — read-only IMAP, non-secret fields only.")
        out("Provider presets:")
        for name, example_host, example_port, note in PROVIDER_HINTS:
            out(f"  {name:<16} {example_host}:{example_port}  ({note})")
        out("")
        host = _prompt("IMAP host", str(host or current["host"]), input_fn)
        port = _prompt("IMAP port", str(port or current["port"]), input_fn)
        username = _prompt("IMAP username (full email)", str(username or current["username"]), input_fn)
        password_env = _prompt(
            "Password env-var NAME", str(password_env or current["password_env"]), input_fn
        )

    try:
        settings = ImapSettings(
            host=validate_host(host or current["host"]),
            port=validate_port(port if port is not None else current["port"]),
            username=validate_username(username or current["username"]),
            password_env=validate_env_name(password_env or current["password_env"]),
            mailbox=str(mailbox or current["mailbox"]),
            timeout_s=current["timeout_s"],
            limit=current["limit"],
            body_char_limit=current["body_char_limit"],
            attachment_metadata_limit=current["attachment_metadata_limit"],
        )
    except SetupError as e:
        out(f"error: {e}")
        return 1

    email_cfg = settings.email_section()
    target = (
        Path(write_path).expanduser()
        if write_path
        else Path(os.environ.get("JARVIS_USER_CONFIG") or DEFAULT_WRITE).expanduser()
    )
    dest = write_email_settings(target, email_cfg)
    out(f"wrote non-secret IMAP settings to {dest} (email.enabled: true, backend: imap)")

    secret = os.environ.get(settings.password_env, "")
    out(
        f"Next: export the app password in {settings.password_env} — never in the "
        f"config file and never on this command line:"
    )
    out(f'  export {settings.password_env}="<your app password>"')
    out(
        "Use your provider's app password (Gmail: 2-Step Verification → App passwords; "
        "iCloud: app-specific password)."
    )

    if not check:
        return 0
    if not secret.strip():
        out(
            f"{settings.password_env} is not set in this shell, so the connection "
            f"check was skipped. Export it and run:"
        )
        out(f"  jarvis email setup --check-only --config {config_path}")
        return 0
    return _report_check(settings, out, imap_factory)


def run_check(
    *,
    config_path: str | Path = DEFAULT_CONFIG,
    out=print,
    imap_factory=None,
) -> int:
    """Read-only connection check against the current (merged) config."""
    try:
        base = JarvisConfig.load(config_path).raw
    except ConfigError as e:
        out(f"error: {e}")
        return 1
    current = _settings_from(base)
    try:
        settings = ImapSettings(
            host=validate_host(current["host"]),
            port=validate_port(current["port"]),
            username=validate_username(current["username"]),
            password_env=validate_env_name(current["password_env"]),
            mailbox=current["mailbox"],
            timeout_s=current["timeout_s"],
            limit=current["limit"],
            body_char_limit=current["body_char_limit"],
            attachment_metadata_limit=current["attachment_metadata_limit"],
        )
    except SetupError as e:
        out(f"error: {e} (run `jarvis email setup` first)")
        return 1
    if not os.environ.get(settings.password_env, "").strip():
        out(
            f"error: {settings.password_env} is not set; export the app password "
            f"first (never commit it)"
        )
        return 1
    return _report_check(settings, out, imap_factory)


def _report_check(settings: ImapSettings, out, imap_factory) -> int:
    try:
        info = connection_check(settings, imap_factory=imap_factory)
    except EmailError as e:
        out(f"error: {e}")
        return 1
    out(
        f"connected: {info['messages']} message(s) in {info['mailbox']} at "
        f"{info['host']}:{info['port']} (readonly=True)"
    )
    return 0
