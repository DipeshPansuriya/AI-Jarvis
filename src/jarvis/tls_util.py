"""Self-signed TLS material for the phone dashboard (row 2368, Lane H4).

No new package: the system ``/usr/bin/openssl`` CLI is run with an argv list (never a shell) and
Python's own ``ssl`` loads the result. The cert is generated once, kept in a 0700 directory with a
0600 key, and regenerated only when the host list or certificate profile changes or it is close to expiry (read from the cert). The SHA-256
fingerprint of the DER certificate goes into the pairing QR so the phone can verify the server.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import ipaddress
import json
import os
import re
import ssl
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

OPENSSL = "/usr/bin/openssl"
CERT_DAYS = 365  # under the 398 day limit phones enforce for server certificates
PROFILE = 2  # bump when the certificate shape changes: older certs are renewed on the next start
RENEW_BEFORE_S = 30 * 86400
DEFAULT_HOSTS = ("127.0.0.1", "localhost")
_DNS_RE = re.compile(r"^(?=.{1,253}$)[A-Za-z0-9]([A-Za-z0-9-]{0,61}[A-Za-z0-9])?(\.[A-Za-z0-9]([A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*$")


class TlsError(RuntimeError):
    """openssl missing or failed."""


@dataclass(frozen=True)
class TlsMaterial:
    cert_path: Path
    key_path: Path
    fingerprint: str  # lowercase hex SHA-256 of the DER certificate


def _san_entry(host: str) -> str:
    """`IP:x` or `DNS:x` for a validated host; ValueError for anything else."""
    host = str(host or "")
    try:
        ipaddress.ip_address(host)
        return f"IP:{host}"
    except ValueError:
        pass
    if host.startswith("-") or not _DNS_RE.match(host):
        raise ValueError(f"not a valid host name or IP for the certificate: {host!r}")
    return f"DNS:{host}"


def fingerprint_of(cert_path: Path) -> str:
    der = ssl.PEM_cert_to_DER_cert(Path(cert_path).read_text())
    return hashlib.sha256(der).hexdigest()


def _private_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(path, 0o700)


def cert_not_after(cert_path: str | Path) -> float:
    """Expiry (epoch seconds) read from the certificate itself; 0.0 when it cannot be read."""
    try:
        proc = subprocess.run(
            [OPENSSL, "x509", "-noout", "-enddate", "-in", str(cert_path)],
            capture_output=True, text=True, timeout=20, check=False,
        )
        if proc.returncode != 0 or not proc.stdout.startswith("notAfter="):
            return 0.0
        return float(ssl.cert_time_to_seconds(proc.stdout.split("=", 1)[1].strip()))
    except (OSError, ValueError, subprocess.SubprocessError):
        return 0.0


def cert_days_left(cert_path: str | Path) -> float:
    end = cert_not_after(cert_path)
    return max(0.0, (end - time.time()) / 86400) if end else 0.0


def _reusable(cert: Path, key: Path, meta: Path, hosts: list[str]) -> bool:
    if not (cert.is_file() and key.is_file() and meta.is_file()):
        return False
    try:
        data = json.loads(meta.read_text())
    except (OSError, ValueError):
        return False
    if sorted(data.get("hosts") or []) != hosts or data.get("profile") != PROFILE:
        return False
    # the real notAfter of the certificate decides, never a number in meta.json
    return cert_not_after(cert) - time.time() > RENEW_BEFORE_S


def _touch_private(path: Path) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.close(fd)
    os.chmod(path, 0o600)


def ensure_cert(tls_dir: str | Path, hosts: tuple[str, ...] | list[str] = DEFAULT_HOSTS) -> TlsMaterial:
    """Return the cert/key under ``tls_dir``, generating them once. Raises ValueError/TlsError.

    The certificate is a leaf: basicConstraints CA:FALSE, keyUsage digitalSignature, extendedKeyUsage
    serverAuth, SAN for every host. Trusting it on a phone therefore never makes it a CA for other sites.
    A flock keeps the CLI and the running server from writing the key and cert at the same time.
    """
    names = sorted({str(h) for h in hosts})
    sans = [_san_entry(h) for h in names]  # validates every host before any file work
    directory = Path(tls_dir).expanduser()
    _private_dir(directory)
    lock_fd = os.open(directory / "tls.lock", os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        return _ensure_locked(directory, names, sans)
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)


@contextlib.contextmanager
def shared_lock(tls_dir: str | Path):
    """Hold the shared flock while reading cert.pem + key.pem: `ensure_cert` replaces the pair under the exclusive
    one, so a reader never sees a new key with an old cert (row 2388, N-07)."""
    directory = Path(tls_dir).expanduser()
    _private_dir(directory)
    lock_fd = os.open(directory / "tls.lock", os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_SH)
        yield
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)


def _ensure_locked(directory: Path, names: list[str], sans: list[str]) -> TlsMaterial:
    cert, key, meta = directory / "cert.pem", directory / "key.pem", directory / "meta.json"
    if _reusable(cert, key, meta, names):
        return TlsMaterial(cert, key, fingerprint_of(cert))

    if not os.path.exists(OPENSSL):
        raise TlsError(f"{OPENSSL} not found; cannot create the phone certificate")
    cert_tmp, key_tmp = directory / "cert.pem.tmp", directory / "key.pem.tmp"
    _touch_private(key_tmp)  # the key file exists at 0600 before openssl writes into it
    _touch_private(cert_tmp)
    cmd = [
        OPENSSL, "req", "-x509", "-newkey", "ec", "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes",
        "-keyout", str(key_tmp), "-out", str(cert_tmp), "-days", str(CERT_DAYS),
        "-subj", "/CN=Jarvis Phone",
        "-addext", "basicConstraints=critical,CA:FALSE",
        "-addext", "keyUsage=critical,digitalSignature",
        "-addext", "extendedKeyUsage=serverAuth",
        "-addext", "subjectAltName=" + ",".join(sans),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        raise TlsError(f"openssl could not run: {type(exc).__name__}") from None
    if proc.returncode != 0:
        for leftover in (key_tmp, cert_tmp):
            leftover.unlink(missing_ok=True)
        raise TlsError("openssl failed to create the certificate: " + (proc.stderr or "").strip()[:200])
    os.chmod(key_tmp, 0o600)
    os.replace(key_tmp, key)
    os.replace(cert_tmp, cert)
    os.chmod(cert, 0o644)
    meta.write_text(json.dumps({"hosts": names, "profile": PROFILE, "not_after": time.time() + CERT_DAYS * 86400}))
    os.chmod(meta, 0o600)
    return TlsMaterial(cert, key, fingerprint_of(cert))


def server_context(material: TlsMaterial) -> ssl.SSLContext:
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(str(material.cert_path), str(material.key_path))
    return ctx
