"""The one place the app looks up a secret (row 2397, lane K1).

Every feature (voice, email, media, Telegram, MCP...) asks here; nobody reads ``os.environ`` for a
key on their own any more. Names only are ever logged or shown; a value never is.

Lookup order for ``get_secret(NAME)``:

1. the process environment (an explicit export wins, e.g. CI or a one-off shell);
2. the macOS Keychain, service ``AI-OS``, account = NAME (``jarvis secrets set NAME``);
3. the AI-Jarvis project ``.env`` file, read by NAME only. It is parsed, never ``source``d and never
   copied into ``os.environ``, so a child process (an MCP server, a shell tool) does not inherit it.

``where_is(NAME)`` says which of ``env`` / ``keychain`` / ``dotenv`` / ``missing`` holds it, never the
value. ``Secret`` wraps a value so a stray ``print``, f-string, ``repr``, log line or ``json.dumps`` of
the object cannot leak it: call ``.reveal()`` at the one place that needs the text (an HTTP header, a
login call). A blank value counts as missing.

Not covered (honest limits): the Keychain write goes through ``/usr/bin/security`` and briefly shows the
value in ``ps`` for the same user (see ``keychain.py``); a value you export in your own shell is as safe
as that shell; a ``.env`` is plain text on disk (kept 0600 and git-ignored, ``jarvis doctor`` checks).
"""

from __future__ import annotations

import contextlib
import fcntl
import hmac
import logging
import os
import re
import stat
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from . import keychain

log = logging.getLogger(__name__)

SOURCES = ("env", "keychain", "dotenv")
KEYCHAIN_SERVICE = keychain.KEYCHAIN_SERVICE
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENV_FILE = PROJECT_ROOT / ".env"
ENV_FILE_VARIABLE = "JARVIS_ENV_FILE"  # tests and unusual installs: point at another .env
_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")  # used with fullmatch: `$` would accept a trailing newline
REDACTED = "[redacted]"


class SecretError(RuntimeError):
    """A secret operation failed. The message never contains a secret value."""


def valid_name(name) -> bool:
    return isinstance(name, str) and bool(_NAME_RE.fullmatch(name))


def _need_name(name) -> str:
    if not valid_name(name):
        raise SecretError("invalid secret name: use letters, digits and underscore only (max 64)")
    return name


# ---------------------------------------------------------------------------
# the wrapper
# ---------------------------------------------------------------------------


class Secret:
    """A secret value that does not print itself.

    ``repr``/``str``/``format``/``%``/``json`` show ``***``. No ``__dict__``, no ``__len__`` (length is
    a leak), cannot be pickled or hashed. ``reveal()`` is the one explicit way to get the text.
    """

    __slots__ = ("name", "_value")

    def __init__(self, name: str, value: str):
        object.__setattr__(self, "name", str(name))
        object.__setattr__(self, "_value", str(value))

    def reveal(self) -> str:
        return self._value

    def __repr__(self) -> str:
        return f"Secret({self.name}, ***)"

    def __str__(self) -> str:
        return "***"

    def __format__(self, spec: str) -> str:
        return format("***", spec)

    def __bool__(self) -> bool:
        return bool(self._value)

    def __eq__(self, other) -> bool:
        if not isinstance(other, Secret):
            return NotImplemented
        return hmac.compare_digest(self._value.encode(), other._value.encode())

    __hash__ = None  # type: ignore[assignment]

    def __setattr__(self, key, value):
        raise AttributeError("a Secret is read-only")

    def __copy__(self) -> "Secret":
        return Secret(self.name, self._value)

    def __deepcopy__(self, memo) -> "Secret":
        return Secret(self.name, self._value)

    def __reduce__(self):
        raise TypeError("a Secret cannot be pickled")

    def __reduce_ex__(self, protocol):
        raise TypeError("a Secret cannot be pickled")


# ---------------------------------------------------------------------------
# registry: every secret the app knows
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SecretSpec:
    name: str
    purpose: str
    feature: str
    required_for: str
    used_in: str
    how_to_create: str
    rotation: str
    shape: str = ""  # regex the value must fully match; "" = only "one line, long enough"
    shape_hint: str = ""


REGISTRY: dict[str, SecretSpec] = {
    spec.name: spec
    for spec in (
        SecretSpec(
            name="SARVAM_API_KEY",
            purpose="Sarvam voice (Bulbul speech out, Saaras speech in) for Indian languages",
            feature="Voice (Sarvam)",
            required_for="voice.provider: sarvam",
            used_in="stages/sarvam.py, voice_showcase.py, Settings > Voice",
            how_to_create="Create an API key in the Sarvam dashboard (dashboard.sarvam.ai), then `jarvis secrets set SARVAM_API_KEY`.",
            rotation="Create a new key in the dashboard, `jarvis secrets set SARVAM_API_KEY` again, then delete the old key there. Every 90 days is sensible.",
            shape=r"[A-Za-z0-9_\-\.]{16,}",
            shape_hint="16 or more letters, digits, - _ . with no spaces",
        ),
        SecretSpec(
            name="FAL_KEY",
            purpose="fal.ai image and video generation",
            feature="Media (fal)",
            required_for="media.backend: fal",
            used_in="media.py",
            how_to_create="Create a key at fal.ai > Dashboard > Keys, then `jarvis secrets set FAL_KEY`.",
            rotation="Create a new key, set it again, delete the old key at fal.ai. Set a spend limit there too.",
            shape=r"[A-Za-z0-9_\-:\.]{16,}",
            shape_hint="16 or more letters, digits, - _ : . with no spaces",
        ),
        SecretSpec(
            name="NOUS_API_KEY",
            purpose="Hermes models on the Nous Portal (optional LLM profile `hermes`, OpenAI-compatible API)",
            feature="LLM (Hermes)",
            required_for="jarvis run --profile hermes (never needed for the default profile)",
            used_in="stages/llm.py (llm.profiles.hermes.api_key_env)",
            how_to_create="Create an API key in the Nous Portal (portal.nousresearch.com), then `jarvis secrets set NOUS_API_KEY`.",
            rotation="Create a new key in the Portal, `jarvis secrets set NOUS_API_KEY` again, then delete the old key there.",
            shape=r"[A-Za-z0-9_\-\.]{16,}",
            shape_hint="16 or more letters, digits, - _ . with no spaces",
        ),
        SecretSpec(
            name="JARVIS_EMAIL_PASSWORD",
            purpose="App password for the mailbox (IMAP read-only)",
            feature="Email",
            required_for="email.backend: imap",
            used_in="mail.py, email_setup.py, Settings > Email",
            how_to_create="Make an app password in your mail provider's security page (not your normal password), then `jarvis secrets set JARVIS_EMAIL_PASSWORD`.",
            rotation="Revoke the app password at the provider, make a new one, set it again.",
            shape=r"\S(?:.{6,}\S)",
            shape_hint="at least 8 characters on one line",
        ),
        SecretSpec(
            name="TELEGRAM_BOT_TOKEN",
            purpose="Telegram bot that lets you talk to Jarvis from your phone",
            feature="Telegram channel",
            required_for="channels.telegram.enabled: true",
            used_in="channels/telegram.py",
            how_to_create="Message @BotFather on Telegram, /newbot, copy the token, then `jarvis secrets set TELEGRAM_BOT_TOKEN`.",
            rotation="In BotFather send /revoke to get a new token, then set it again.",
            shape=r"[0-9]{3,}:[A-Za-z0-9_-]{10,}",
            shape_hint="digits, a colon, then 10 or more letters/digits (like 123456:ABC...)",
        ),
    )
}

GENERIC_HINT = "at least 6 characters on one line"


def spec_for(name: str) -> SecretSpec | None:
    return REGISTRY.get(name)


def feature_of(name: str) -> str:
    spec = REGISTRY.get(name)
    return spec.feature if spec else "Custom (from your config)"


def _walk_names(node, found: set[str]) -> None:
    if isinstance(node, Mapping):
        for key, value in node.items():
            if str(key).endswith("_env") and isinstance(value, str) and valid_name(value.strip()):
                found.add(value.strip())
            elif key == "env" and isinstance(value, (list, tuple)):
                found.update(v.strip() for v in value if isinstance(v, str) and valid_name(v.strip()))
            _walk_names(value, found)
    elif isinstance(node, (list, tuple)):
        for item in node:
            _walk_names(item, found)


def names_from_config(raw) -> list[str]:
    """Secret NAMES the config points at (every ``*_env`` field and ``mcp.servers.*.env`` entry), sorted."""
    found: set[str] = set()
    _walk_names(raw if isinstance(raw, Mapping) else {}, found)
    return sorted(found)


def export_names(raw=None) -> list[str]:
    """Every secret name the app knows or the config references. Names only."""
    return sorted(set(REGISTRY) | set(names_from_config(raw)))


# ---------------------------------------------------------------------------
# .env file (parsed by name; never exported)
# ---------------------------------------------------------------------------


_ENV_KEY = re.compile(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=", re.ASCII)
_INLINE_COMMENT = re.compile(r"\s+#")


@dataclass(frozen=True)
class _EnvEntry:
    key: str
    value: str
    first: int  # first and last line index (inclusive) of the assignment; a quoted value may span lines
    last: int


def _read_quoted(rest: str, lines: list[str], index: int) -> tuple[str, int] | None:
    """A quoted value that starts at ``rest`` (line ``index``): (value, last line index), None if never closed.

    Double quotes know ``\\"`` and ``\\\\``; single quotes have no escapes (the writer never escapes them). The text after the
    closing quote (a comment) is ignored. The value may continue over following lines.
    """
    quote = rest[0]
    out: list[str] = []
    text, row, pos = rest, index, 1
    while True:
        while pos < len(text):
            ch = text[pos]
            if quote == '"' and ch == "\\" and pos + 1 < len(text) and text[pos + 1] in ('"', "\\"):
                out.append(text[pos + 1])
                pos += 2
                continue
            if ch == quote:
                return "".join(out), row
            out.append(ch)
            pos += 1
        row += 1
        if row >= len(lines):
            return None
        out.append("\n")
        text, pos = lines[row], 0


def _scan_env(text: str) -> list[_EnvEntry]:
    """Every ``NAME=value`` assignment in a .env text (CRLF ok, comments and ``export`` handled, quotes honoured)."""
    lines = str(text).replace("\r\n", "\n").replace("\r", "\n").split("\n")
    entries: list[_EnvEntry] = []
    index = 0
    while index < len(lines):
        stripped = lines[index].strip()
        match = None if (not stripped or stripped.startswith("#")) else _ENV_KEY.match(stripped)
        if not match:
            index += 1
            continue
        rest = stripped[match.end():].lstrip()
        last = index
        if rest[:1] in ("'", '"'):
            quoted = _read_quoted(rest, lines, index)
            if quoted is None:  # never closed: take the rest of this line only, do not swallow the file
                value = rest[1:]
            else:
                value, last = quoted
        else:
            value = _INLINE_COMMENT.split(rest, 1)[0].strip()
        entries.append(_EnvEntry(match.group(1), value, index, last))
        index = last + 1
    return entries


def _parse_env_line(line: str) -> tuple[str, str] | None:
    """One line (kept for callers and tests that parse a single assignment)."""
    found = _scan_env(line)
    return (found[0].key, found[0].value) if found else None


def dotenv_path(env: Mapping | None = None) -> Path:
    env = os.environ if env is None else env
    override = str(env.get(ENV_FILE_VARIABLE) or "").strip()
    return Path(override).expanduser() if override else DEFAULT_ENV_FILE


def _resolve_file(env_file, env) -> Path | None:
    if env_file is False:
        return None
    return Path(env_file) if env_file is not None else dotenv_path(env)


_warned_modes: set[str] = set()


def read_dotenv(path: str | Path | None = None) -> dict[str, str]:
    """Name -> value for every non-blank assignment in the file. Missing/unreadable file = ``{}``.

    Callers that only need one value use ``get_secret`` (it never exposes the other lines).
    """
    target = Path(path) if path is not None else dotenv_path()
    try:
        text = target.read_text(encoding="utf-8")
        mode = target.stat().st_mode
    except OSError:
        return {}
    if mode & (stat.S_IRWXG | stat.S_IRWXO) and str(target) not in _warned_modes:
        _warned_modes.add(str(target))
        log.warning("%s is readable by other users; run: chmod 600 on it", target.name)
    out: dict[str, str] = {}
    for entry in _scan_env(text):
        if entry.value.strip():
            out[entry.key] = entry.value
    return out


def _quote(value: str) -> str:
    if not re.search(r"""[\s"'\\]""", value) and not value.startswith("#"):
        return value
    if "'" not in value:
        return f"'{value}'"
    if '"' not in value and "\\" not in value:
        return f'"{value}"'
    raise SecretError("this value mixes both kinds of quote and cannot be stored in a .env file; use the Keychain")


@contextlib.contextmanager
def _dotenv_lock(target: Path):
    """An exclusive lock on a sidecar file so two writers (CLI, UI, another process) cannot lose each other's update."""
    lock_path = target.with_name(f"{target.name}.lock")
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    except OSError as exc:
        raise SecretError(f"cannot lock {target.name}: {type(exc).__name__}") from None
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _drop_spans(lines: list[str], entries: list[_EnvEntry], name: str, replacement: str | None) -> tuple[list[str], bool]:
    """``lines`` without every assignment of ``name``; the first one is replaced by ``replacement`` when given."""
    out: list[str] = []
    changed = placed = False
    skip: dict[int, _EnvEntry] = {e.first: e for e in entries if e.key == name}
    index = 0
    while index < len(lines):
        entry = skip.get(index)
        if entry is None:
            out.append(lines[index])
            index += 1
            continue
        changed = True
        if replacement is not None and not placed:
            out.append(replacement)
            placed = True
        index = entry.last + 1
    if replacement is not None and not placed:
        out.append(replacement)
        changed = True
    return out, changed


def _read_lines(target: Path) -> list[str]:
    text = target.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n")
    return text[:-1].split("\n") if text.endswith("\n") else (text.split("\n") if text else [])


def write_dotenv(name: str, value: str, path: str | Path | None = None) -> Path:
    """Set ``NAME=value`` in the .env file: locked, atomic, mode 0600, other lines kept. Never echoes the value."""
    _need_name(name)
    if not isinstance(value, str) or not value.strip():
        raise SecretError("the value is empty")
    if any(ch in value for ch in "\r\n\x00"):
        raise SecretError("the value must be one line (no line breaks)")
    target = Path(path) if path is not None else dotenv_path()
    line = f"{name}={_quote(value)}"
    with _dotenv_lock(target):
        try:
            existing = _read_lines(target) if target.exists() else []
        except OSError as exc:
            raise SecretError(f"cannot read {target.name}: {type(exc).__name__}") from None
        out, _ = _drop_spans(existing, _scan_env("\n".join(existing)), name, line)
        _atomic_write(target, "\n".join(out) + "\n")
    return target


def remove_dotenv(name: str, path: str | Path | None = None) -> bool:
    """Drop ``NAME`` from the .env file. True when a line was removed."""
    _need_name(name)
    target = Path(path) if path is not None else dotenv_path()
    if not target.exists():
        return False
    with _dotenv_lock(target):
        try:
            lines = _read_lines(target)
        except OSError:
            return False
        kept, changed = _drop_spans(lines, _scan_env("\n".join(lines)), name, None)
        if not changed:
            return False
        _atomic_write(target, ("\n".join(kept) + "\n") if kept else "")
    return True


def _atomic_write(target: Path, text: str) -> None:
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(text)
            os.chmod(tmp, 0o600)
            os.replace(tmp, target)
        finally:
            if tmp.exists():
                tmp.unlink()
    except OSError as exc:
        raise SecretError(f"cannot write {target.name}: {type(exc).__name__}") from None


def dotenv_problems(path: str | Path | None = None, runner: Callable | None = None) -> list[tuple[str, str]]:
    """What is unsafe about the .env file, as ``(kind, plain message)``. Empty when fine or absent.

    ``mode``: readable by group/others. ``not_ignored``: inside a git work tree but not git-ignored.
    Outside a git repository (or without git) there is nothing to commit, so no ``not_ignored``.
    """
    target = Path(path) if path is not None else dotenv_path()
    try:
        mode = stat.S_IMODE(target.stat().st_mode)
    except OSError:
        return []
    problems: list[tuple[str, str]] = []
    if mode & (stat.S_IRWXG | stat.S_IRWXO):
        problems.append(("mode", f"{target.name} is readable by other users (mode {mode:o}); run: chmod 600 {target}"))
    run = runner or subprocess.run
    try:
        proc = run(["git", "-C", str(target.parent), "check-ignore", "-q", "--no-index", target.name],
                   capture_output=True, text=True, timeout=5)
        code = proc.returncode
    except (OSError, subprocess.SubprocessError):
        code = 128
    if code == 1:
        problems.append(("not_ignored", f"{target.name} is not git-ignored: add a line `{target.name}` to .gitignore so it is never committed"))
    return problems


# ---------------------------------------------------------------------------
# resolver
# ---------------------------------------------------------------------------


def resolve(
    name: str,
    *,
    env: Mapping | None = None,
    backend=None,
    env_file=None,
    keychain_account: str | None = None,
    raise_keychain: bool = False,
) -> tuple[Secret | None, str]:
    """``(Secret or None, source)``; source is ``env`` / ``keychain`` / ``dotenv`` / ``missing``.

    ``env_file=False`` skips the .env step; ``None`` = the project default. ``keychain_account`` lets a
    renamed env var keep its fixed Keychain account (Sarvam). A Keychain failure is skipped (and the
    next source tried); it is raised only when ``raise_keychain`` and nothing else had the value.
    """
    _need_name(name)
    environ = os.environ if env is None else env
    value = str(environ.get(name) or "").strip()
    if value:
        return Secret(name, value), "env"

    keychain_error: keychain.KeychainError | None = None
    store = backend if backend is not None else keychain.default_backend()
    try:
        stored = str(store.get(KEYCHAIN_SERVICE, keychain_account or name) or "").strip()
    except keychain.KeychainError as exc:
        keychain_error, stored = exc, ""
        log.warning("keychain could not be read for %s", name)
    if stored:
        return Secret(name, stored), "keychain"

    path = _resolve_file(env_file, environ)
    if path is not None:
        from_file = str(read_dotenv(path).get(name) or "").strip()
        if from_file:
            return Secret(name, from_file), "dotenv"

    if keychain_error is not None and raise_keychain:
        raise keychain_error
    return None, "missing"


def get_secret(name: str, **kw) -> Secret | None:
    """The secret, or None when no source has it. See ``resolve`` for the keywords."""
    return resolve(name, **kw)[0]


def where_is(name: str, **kw) -> str:
    """``env`` / ``keychain`` / ``dotenv`` / ``missing``. Never the value."""
    return resolve(name, **kw)[1]


def require_secret(name: str, hint: str = "", **kw) -> Secret:
    """Like ``get_secret`` but raises ``SecretError`` naming the variable and how to set it."""
    got = get_secret(name, **kw)
    if got is None:
        more = f" {hint}" if hint else ""
        raise SecretError(
            f"{name} is not set. Run `jarvis secrets set {name}` (stored in the macOS Keychain), "
            f"or export {name}, or add it to the project .env.{more}"
        )
    return got


def list_rows(raw=None, **kw) -> list[dict]:
    """One row per known/configured secret: name, feature, purpose, status (set/missing), source."""
    rows = []
    for name in export_names(raw):
        source = where_is(name, **kw)
        spec = REGISTRY.get(name)
        rows.append({
            "name": name,
            "feature": feature_of(name),
            "purpose": spec.purpose if spec else "Named in your config",
            "required_for": spec.required_for if spec else "the config entry that names it",
            "status": "missing" if source == "missing" else "set",
            "source": source,
            "known": spec is not None,
        })
    return rows


# ---------------------------------------------------------------------------
# shape checks, secret-looking text, scrubbing
# ---------------------------------------------------------------------------


def check_shape(name: str, value) -> tuple[bool, str]:
    """Does the value look like this kind of secret? Loose on purpose; the message never has the value."""
    text = value.reveal() if isinstance(value, Secret) else value
    if not isinstance(text, str) or not text.strip():
        return False, "it is empty"
    if any(ch in text for ch in "\r\n\x00"):
        return False, "it has a line break; a secret is one line"
    spec = REGISTRY.get(name)
    if spec is not None and spec.shape:
        if not re.fullmatch(spec.shape, text.strip()):
            return False, f"it does not look like a {spec.feature} secret: expected {spec.shape_hint}"
        return True, ""
    if len(text.strip()) < 6:
        return False, f"it is too short: expected {GENERIC_HINT}"
    return True, ""


_SHAPES = (
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"(?<![A-Za-z0-9])(?:sk|pk|rk)[-_][A-Za-z0-9_\-]{12,}"),
    re.compile(r"(?<![A-Za-z0-9])gh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"(?<![A-Za-z0-9])github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"(?<![A-Za-z0-9])AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"(?<![A-Za-z0-9])hf_[A-Za-z0-9]{20,}"),
    re.compile(r"(?<![A-Za-z0-9])AKIA[0-9A-Z]{16}"),
    re.compile(r"(?<![A-Za-z0-9])xox[abprs]-[A-Za-z0-9-]{10,}"),
    re.compile(r"(?<![A-Za-z0-9])eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"),
)
_HEX_TOKEN = re.compile(r"^[0-9a-fA-F]{32,}$")
_B64_TOKEN = re.compile(r"^[A-Za-z0-9+_-]{32,}={0,2}$")


def looks_like_secret(text) -> bool:
    """True when plain text holds a well-known token shape or a long hex/base64 blob.

    Meant for config fields that must never hold a credential. Honest limits: a short password, a
    base64 value containing ``/``, or a secret split over words is not caught; ordinary words, paths,
    URLs and model ids are not flagged.
    """
    if not isinstance(text, str) or not text.strip():
        return False
    if any(p.search(text) for p in _SHAPES):
        return True
    for token in text.split():
        if _HEX_TOKEN.match(token):
            return True
        if _B64_TOKEN.match(token) and any(c.islower() for c in token) and any(c.isupper() for c in token) \
                and any(c.isdigit() for c in token):
            return True
    return False


def scrub_text(text, *values) -> str:
    """Remove the given secret values and any known token shape from ``text`` (error/log lines)."""
    out = str(text or "")
    for value in values:
        raw = value.reveal() if isinstance(value, Secret) else value
        if isinstance(raw, str):
            for form in keychain.secret_forms(raw):  # the value, its hex (both cases) and its base64 forms
                out = out.replace(form, REDACTED)
    for pattern in _SHAPES:
        out = pattern.sub(REDACTED, out)
    return out


# ---------------------------------------------------------------------------
# optional online check (only when a person asks; never in tests)
# ---------------------------------------------------------------------------


def online_check(name: str, raw: Mapping | None = None, *, tester: Callable | None = None, **kw) -> tuple[bool, str]:
    """A cheap authenticated call through an existing connection test. Needs the network.

    Email: the read-only IMAP login test. Telegram: ``getMe``. Sarvam and fal have no free
    authenticated call, so they report that honestly instead of spending money.
    """
    _need_name(name)
    raw = raw if isinstance(raw, Mapping) else {}
    if tester is not None:
        return tester(name, raw)
    secret = get_secret(name, **kw)
    if secret is None:
        return False, f"{name} is not set"
    if name == "TELEGRAM_BOT_TOKEN" or name == str((((raw.get("channels") or {}).get("telegram")) or {}).get("token_env") or ""):
        from .channels.telegram import TelegramChannel

        try:
            TelegramChannel(secret.reveal())._call("getMe", {}, 10.0)
        except Exception as exc:  # noqa: BLE001
            return False, scrub_text(f"telegram getMe failed: {exc}", secret)
        return True, "Telegram accepted the token (getMe)"
    imap = ((raw.get("email") or {}).get("imap")) or {}
    if name == str(imap.get("password_env") or "JARVIS_EMAIL_PASSWORD") and imap.get("host") and imap.get("username"):
        from . import settings

        ok, message = settings.test_imap(imap["host"], imap.get("port", 993), imap["username"], name)
        return ok, scrub_text(message, secret)
    return False, "no cheap test exists for this secret (a real call would spend credit); only the shape was checked"
