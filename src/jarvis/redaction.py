"""Hide secret values in YAML text and config data. A leaf module: it imports nothing from jarvis."""

from __future__ import annotations

import re

REDACTED = "***REDACTED***"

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
