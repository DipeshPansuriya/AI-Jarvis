"""macOS Keychain access for the one secret the app itself collects (Sarvam).

Config files are plain text and get committed/synced by accident, so a key the
user pastes into Settings > Voice goes to the login Keychain instead, never
into the override:

    security -i   (stdin: add-generic-password -U -s AI-OS -a SARVAM_API_KEY -X <hex of key>)
    security find-generic-password -s AI-OS -a SARVAM_API_KEY -w
    security delete-generic-password -s AI-OS -a SARVAM_API_KEY

Every call runs /usr/bin/security with an argv list (never a shell), so a key
containing quotes, ``$``, backslashes or spaces cannot be reinterpreted. The
password is NOT passed as an argument (that would show in ``ps``): the add
command goes on stdin of ``security -i``, hex encoded. It is not written to any
file, log or config.

Only the stdlib is used and importing this module touches nothing (no subprocess,
no Keychain). Tests inject a fake backend; the suite never reads a real key.
"""

from __future__ import annotations

import base64
import os
import re
import subprocess
from typing import Protocol, runtime_checkable

KEYCHAIN_SERVICE = "AI-OS"
# The account is fixed on purpose: the app stores exactly one Sarvam key, and
# the Settings UI also writes this name into voice_selection.sarvam.api_key_env
# so config, env lookup and Keychain all agree.
KEYCHAIN_ACCOUNT = "SARVAM_API_KEY"
SECURITY_BINARY = "/usr/bin/security"
_SAFE_ID = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}")  # fullmatch (not `$`: a trailing newline would slip a second command into `security -i`); names go on stdin, keep them plain

# errSecItemNotFound: the item (or key) is not in the login Keychain.
_ERR_NOT_FOUND = 44


def secret_forms(value: str) -> list[str]:
    """The value and the encodings it can show up in (hex of ``-X`` in both cases, base64, url-safe base64, unpadded)."""
    if not value or len(value) < 4:
        return []
    try:
        raw = value.encode("utf-8")
    except UnicodeError:
        return [value]
    forms = [value, raw.hex(), raw.hex().upper()]
    for encode in (base64.b64encode, base64.urlsafe_b64encode):
        text = encode(raw).decode("ascii")
        forms += [text, text.rstrip("=")]
    return sorted(set(forms), key=len, reverse=True)  # longest first: no half-removed leftovers


def secrets_scrub(text: str, value: str) -> str:
    """Remove the value and its hex/base64 forms from ``text`` (error output of a tool that echoed our argument)."""
    out = text
    for form in secret_forms(value):
        out = out.replace(form, "***")
    return out


class KeychainError(RuntimeError):
    """The Keychain could not be read/written (missing binary, ACL, IO error)."""


@runtime_checkable
class KeychainBackend(Protocol):
    """The surface the app needs.

    Implementations must not log the password and must be safe to call from the
    UI thread (they are short local processes / dict lookups in tests).
    """

    def add(self, service: str, account: str, password: str) -> None:
        """Store (or update) the password for service/account."""

    def get(self, service: str, account: str) -> str | None:
        """Return the password, or None when the item does not exist."""

    def delete(self, service: str, account: str) -> bool:
        """Remove the item. True when it is gone (also when it was already)."""

    def contains(self, service: str, account: str) -> bool:
        """True when an item exists (used to show/remove the key in the UI)."""


class SecurityKeychain:
    """Real macOS backend: shell out to `/usr/bin/security`.

    ``runner`` is injectable so tests can assert the exact argv (and the exit
    codes) without touching the user's Keychain.
    """

    def __init__(
        self,
        binary: str = SECURITY_BINARY,
        runner=None,  # callable(argv) -> CompletedProcess; defaults to subprocess.run
    ):
        self.binary = binary
        self._run = runner or subprocess.run

    def _run_security(self, args: list[str], stdin: str | None = None) -> subprocess.CompletedProcess:
        try:
            if stdin is None:
                return self._run([self.binary, *args], capture_output=True, text=True)
            return self._run([self.binary, *args], capture_output=True, text=True, input=stdin)
        except FileNotFoundError as exc:
            raise KeychainError(f"security binary not found at {self.binary}") from exc
        except OSError as exc:
            raise KeychainError(f"could not run {self.binary}: {exc}") from exc

    @staticmethod
    def _failure(proc: subprocess.CompletedProcess, action: str, secret: str | None = None) -> KeychainError:
        detail = (proc.stderr or proc.stdout or "").strip()
        if secret:
            detail = secrets_scrub(detail, secret)  # a tool that echoes its arguments must not leak the value
        if len(detail) > 500:
            detail = detail[:500] + "..."
        suffix = f": {detail}" if detail else ""
        return KeychainError(f"security {action} failed (exit {proc.returncode}){suffix}")

    def add(self, service: str, account: str, password: str) -> None:
        """Add or update the item (-U updates when it already exists).

        The value never goes in argv (that shows in ``ps`` to any same-user process). The command is
        sent on stdin of ``security -i`` with the value hex-encoded (``-X``), which also means quotes,
        spaces, ``$`` and backslashes need no escaping. Only printable ASCII values are accepted (API
        keys and app passwords are); the write is read back, because ``security -i`` can report success
        for a failed inner command. Live behaviour against the real Keychain is UNVERIFIED here.
        """
        if not (_SAFE_ID.fullmatch(service or "") and _SAFE_ID.fullmatch(account or "")):
            raise KeychainError("the Keychain service/account name has characters that are not accepted")
        if not password or not all(0x20 <= ord(ch) <= 0x7E for ch in password):
            raise KeychainError("the value must be one line of printable ASCII characters to be stored safely")
        command = f"add-generic-password -U -s {service} -a {account} -X {password.encode('ascii').hex()}\n"
        proc = self._run_security(["-i"], stdin=command)
        if proc.returncode != 0:
            raise self._failure(proc, "add-generic-password", password)
        if self.get(service, account) != password:  # `security -i` can exit 0 for a failed inner command
            detail = secrets_scrub((proc.stderr or "").strip(), password)
            raise KeychainError("security reported success but the value was not stored" + (f": {detail}" if detail else ""))

    def get(self, service: str, account: str) -> str | None:
        proc = self._run_security(
            ["find-generic-password", "-s", service, "-a", account, "-w"]
        )
        if proc.returncode == 0:
            return proc.stdout.rstrip("\n")
        if proc.returncode == _ERR_NOT_FOUND or "could not be found" in (
            proc.stderr or ""
        ).lower():
            return None
        raise self._failure(proc, "find-generic-password")

    def delete(self, service: str, account: str) -> bool:
        proc = self._run_security(
            ["delete-generic-password", "-s", service, "-a", account]
        )
        if proc.returncode == 0:
            return True
        if proc.returncode == _ERR_NOT_FOUND or "could not be found" in (
            proc.stderr or ""
        ).lower():
            # Already gone: removal is idempotent, so "Remove key" is safe to
            # offer twice and after a failed save.
            return True
        raise self._failure(proc, "delete-generic-password")

    def contains(self, service: str, account: str) -> bool:
        return self.get(service, account) is not None


# ---------------------------------------------------------------------------
# process-wide default (the UI/store use this; tests swap in a fake)
# ---------------------------------------------------------------------------

_default: KeychainBackend | None = None


def default_backend() -> KeychainBackend:
    """The backend the app uses unless a caller injects one."""
    global _default
    if _default is None:
        _default = SecurityKeychain()
    return _default


def use_backend(backend: KeychainBackend | None) -> None:
    """Install (or, with None, reset) the process-wide backend. Tests only."""
    global _default
    _default = backend


def api_key(env_name: str, backend: KeychainBackend | None = None) -> str | None:
    """The Sarvam key: the env var if set, else the Keychain, else the project .env.

    The env var wins when it is set (an explicit environment should override
    the store). Returns None when neither has a non-empty value. Never logs the
    key; a KeychainError propagates so callers can say *why* it is unavailable.
    """
    # One resolver for every feature (row 2397): env, then Keychain (the fixed Sarvam account even when
    # the env var is renamed), then the project .env. A Keychain failure is raised only if nothing else
    # had the key.
    from . import secrets

    found = secrets.get_secret(
        env_name, backend=backend, keychain_account=KEYCHAIN_ACCOUNT, raise_keychain=True
    )
    return found.reveal() if found else None


def key_available(env_name: str, backend: KeychainBackend | None = None) -> bool:
    """True when a key is reachable via env or Keychain (never raises)."""
    try:
        return api_key(env_name, backend) is not None
    except KeychainError:
        return False