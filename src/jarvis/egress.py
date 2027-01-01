"""Where is my data going: a record of every outward network call our own code makes (row 2385, W2).

The "data-flow disclosure" idea from the Freefall cross-check (MIT, pattern only, own code). One
thread-safe, capped, in-memory log with an optional 0600 jsonl file. It stores only the KIND of call,
the HOST, byte counts, a short purpose word, ok/fail and a timestamp: never a message, a URL path or
query, a header or a secret. A failed attempt still counts as "contacted" (DNS and the connect itself
already told the network something).

API (everything is safe to call from any thread and never raises into the caller)::

    from jarvis import egress

    egress.record_egress("llm", "https://api.example.com/v1/chat", sent=1200, received=800,
                         purpose="chat", ok=True)        # kinds: llm stt tts web connector mcp telegram phone
    egress.summary(last=20)    # {"local_only": bool, "total_calls": n, "by_kind": {...}, "by_host": {...}, "last": [...]}
    egress.is_local_only()     # True when only loopback / stdio hosts were contacted
    egress.is_local_host(host) # loopback address, exactly "localhost", "stdio:<server>" (NOT "*.localhost")
    egress.reset()             # forget everything (new session, tests)
    egress.configure(raw_cfg)  # reads the ``egress:`` section of jarvis.yaml (see below)

Connect-time address check and outbound scrub (items 6 and 7)::

    egress.check_connect_host(host, port)   # resolve, refuse private/loopback/link-local, return the IP
    egress.PinnedHTTPSConnection / PinnedHTTPSHandler   # dials the validated IP (no second DNS lookup)
    egress.scrub_outbound(host_or_url, text)   # secret scrub (text_redact) unless the host is local
    egress.scrub_payload(host_or_url, obj)     # same, walking dicts / lists / tuples

Config (``egress:`` in config/jarvis.yaml, all optional)::

    egress:
      enabled: true               # record at all
      persist: false              # also append to a 0600 jsonl file
      persist_path: ~/.jarvis/egress.jsonl
      cap: 500                    # records kept in memory (10-5000)
      allow_private_hosts: []     # names/addresses that may resolve to a private address (e.g. a NAS)

Honest limits: MCP servers run as local child processes (stdio), recorded as host ``stdio:<server>``
which counts as local; what such a child does on the network itself is not visible to us.

One-line hook for the stage code (Lane W1 owns ``stages/llm.py`` and friends): before sending, call
``payload = egress.scrub_payload(url, payload)``; after the call, ``egress.record_egress("llm", url,
sent=len(body), received=n, purpose="chat", ok=True)`` (also on failure with ``ok=False``).
"""

from __future__ import annotations

import collections
import functools
import http.client
import ipaddress
import json
import os
import socket
import ssl
import tempfile
import threading
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit

from .browser_guard import peer_ip_blocked

KINDS = ("llm", "stt", "tts", "web", "connector", "mcp", "telegram", "phone")
OTHER_KIND = "other"
OTHER_HOSTS = "(other hosts)"
DEFAULT_CAP = 500
MIN_CAP, MAX_CAP = 10, 5000
MAX_HOSTS = 200
MAX_PURPOSE_CHARS = 80
MAX_HOST_CHARS = 253
MAX_FILE_BYTES = 1_000_000
DEFAULT_PERSIST_PATH = "~/.jarvis/egress.jsonl"


class EgressBlocked(RuntimeError):
    """An outward connection was refused (the message never shows the resolved address)."""


# ---------------------------------------------------------------- host helpers


def host_of(value) -> str:
    """The bare lower-case host of a URL, ``host:port``, ``[v6]:port`` or host; ``"unknown"`` when empty."""
    text = str(value or "").strip().lower()
    if not text:
        return "unknown"
    if text.startswith("stdio:"):
        return text[:MAX_HOST_CHARS]
    if "://" in text:
        try:
            host = urlsplit(text).hostname or ""
        except ValueError:
            host = ""
    else:
        host = text.split("/", 1)[0].rsplit("@", 1)[-1]
        if host.startswith("["):
            host = host[1:].split("]", 1)[0]
        elif host.count(":") == 1:
            name, _, port = host.partition(":")
            host = name if port.isdigit() else host
    host = "".join(ch for ch in host.strip("[]").rstrip(".") if ch.isprintable() and not ch.isspace())
    return host[:MAX_HOST_CHARS] or "unknown"


def is_local_host(host) -> bool:
    """True for ``localhost`` (exact), literal loopback addresses and stdio children. A LAN address is NOT local."""
    name = host_of(host)
    if name == "unknown":
        return False
    # Exactly "localhost": "evil.localhost" / "localhost.evil.com" resolve wherever their DNS says (row 2394).
    if name.startswith("stdio:") or name == "localhost":
        return True
    try:
        ip = ipaddress.ip_address(name.split("%")[0])
    except ValueError:
        return False
    ip = getattr(ip, "ipv4_mapped", None) or ip
    return ip.is_loopback


def _count(value) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return 0
    return number if number > 0 else 0


# ---------------------------------------------------------------- the log


class EgressLog:
    """Capped ring of records plus running totals (the totals are not capped by the ring)."""

    def __init__(
        self,
        *,
        cap: int = DEFAULT_CAP,
        persist_path: str | None = None,
        enabled: bool = True,
        clock: Callable[[], float] | None = None,
    ):
        self._lock = threading.Lock()
        self._clock = clock or time.time
        self._cap = max(1, int(cap))
        self.enabled = bool(enabled)
        self.persist_path = str(persist_path) if persist_path else None
        self._records: collections.deque = collections.deque(maxlen=self._cap)
        self._by_kind: dict[str, dict] = {}
        self._by_host: dict[str, dict] = {}
        self._total = 0
        self._remote_seen = False

    # -- config ----------------------------------------------------------
    def apply(self, *, enabled: bool, cap: int, persist_path: str | None) -> None:
        with self._lock:
            self.enabled = bool(enabled)
            self.persist_path = persist_path
            if cap != self._cap:
                self._cap = cap
                self._records = collections.deque(self._records, maxlen=cap)

    # -- recording -------------------------------------------------------
    def record(self, kind, host, *, sent=0, received=0, purpose="", ok=True) -> None:
        if not self.enabled:
            return
        try:
            self._record(kind, host, sent, received, purpose, ok)
        except Exception:  # noqa: BLE001 - a log must never break the call it describes
            pass

    def _record(self, kind, host, sent, received, purpose, ok) -> None:
        kind = str(kind) if str(kind) in KINDS else OTHER_KIND
        name = host_of(host)
        sent, received = _count(sent), _count(received)
        why = " ".join(self._scrub_purpose(purpose).split())[:MAX_PURPOSE_CHARS]
        ok = bool(ok)
        rec = {
            "ts": datetime.fromtimestamp(self._clock(), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "kind": kind, "host": name, "sent": sent, "received": received, "purpose": why, "ok": ok,
        }
        with self._lock:
            self._records.append(rec)
            self._total += 1
            if not is_local_host(name):
                self._remote_seen = True
            self._add(self._by_kind, kind, sent, received, ok)
            key = name if (name in self._by_host or len(self._by_host) < MAX_HOSTS) else OTHER_HOSTS
            entry = self._add(self._by_host, key, sent, received, ok)
            entry.setdefault("kinds", set()).add(kind)
            if self.persist_path:
                # Under the lock: one writer at a time, so two threads cannot interleave a trim and an append.
                self._persist(self.persist_path, rec, self._cap)

    @staticmethod
    def _scrub_purpose(purpose) -> str:
        from .text_redact import redact_free_text

        return redact_free_text(str(purpose or ""))

    @staticmethod
    def _add(table: dict, key: str, sent: int, received: int, ok: bool) -> dict:
        row = table.setdefault(key, {"calls": 0, "sent": 0, "received": 0, "failed": 0})
        row["calls"] += 1
        row["sent"] += sent
        row["received"] += received
        row["failed"] += 0 if ok else 1
        return row

    # -- persistence -----------------------------------------------------
    def _persist(self, path: str, rec: dict, cap: int) -> None:
        """Append one line (called with the lock held). Never follows a symlink; 0600."""
        try:
            target = Path(path).expanduser()
            target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0), 0o600)
            try:
                os.fchmod(fd, 0o600)
                os.write(fd, (json.dumps(rec, ensure_ascii=True) + "\n").encode("ascii"))
                size = os.fstat(fd).st_size
            finally:
                os.close(fd)
            if size > MAX_FILE_BYTES:
                self._trim(target, max(1, cap // 2))
        except Exception:  # noqa: BLE001 - disk trouble must not stop the record in memory
            pass

    @staticmethod
    def _trim(target: Path, keep: int) -> None:
        """Keep the last ``keep`` lines: a unique 0600 temp file (O_EXCL) in the same folder, then replace."""
        fd = os.open(target, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(fd, "rb") as handle:
            lines = handle.read().splitlines()[-keep:]
        tmp_fd, tmp = tempfile.mkstemp(prefix=".egress-trim-", dir=str(target.parent))  # 0600, O_EXCL
        try:
            with os.fdopen(tmp_fd, "wb") as out:
                out.write(b"\n".join(lines) + b"\n")
            os.replace(tmp, target)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass  # best-effort cleanup; the original error is re-raised
            raise

    # -- reading ---------------------------------------------------------
    def is_local_only(self) -> bool:
        with self._lock:
            return not self._remote_seen

    def summary(self, last: int = 20) -> dict:
        count = max(0, _count(last))
        with self._lock:
            records = list(self._records)[-count:] if count else []
            return {
                "local_only": not self._remote_seen,
                "total_calls": self._total,
                "by_kind": {k: dict(v) for k, v in self._by_kind.items()},
                "by_host": {h: {**{k: v for k, v in row.items() if k != "kinds"}, "kinds": sorted(row.get("kinds", ()))}
                            for h, row in self._by_host.items()},
                "last": [dict(r) for r in records],
            }

    def reset(self) -> None:
        with self._lock:
            self._records.clear()
            self._by_kind.clear()
            self._by_host.clear()
            self._total = 0
            self._remote_seen = False


# ---------------------------------------------------------------- module-level log + config

_LOG = EgressLog()
_ALLOW_PRIVATE: tuple[str, ...] = ()


def get_log() -> EgressLog:
    return _LOG


def record_egress(kind, host, *, sent=0, received=0, purpose="", ok=True) -> None:
    """Record one outward call (never raises). ``host`` may be a URL; only the host is kept."""
    _LOG.record(kind, host, sent=sent, received=received, purpose=purpose, ok=ok)


def summary(last: int = 20) -> dict:
    return _LOG.summary(last)


def is_local_only() -> bool:
    return _LOG.is_local_only()


def reset() -> None:
    _LOG.reset()


def allowed_private_hosts() -> tuple[str, ...]:
    return _ALLOW_PRIVATE


def configure(raw_cfg) -> None:
    """Apply the ``egress:`` section. Bad values fall back to the defaults; never raises."""
    global _ALLOW_PRIVATE
    section = raw_cfg.get("egress") if isinstance(raw_cfg, dict) else None
    section = section if isinstance(section, dict) else {}

    def flag(name: str, default: bool) -> bool:
        value = section.get(name, default)
        return value if isinstance(value, bool) else default

    cap = section.get("cap", DEFAULT_CAP)
    cap = DEFAULT_CAP if isinstance(cap, bool) or not isinstance(cap, int) else max(MIN_CAP, min(MAX_CAP, cap))
    path = None
    if flag("persist", False):
        value = section.get("persist_path") or DEFAULT_PERSIST_PATH
        path = str(Path(str(value)).expanduser()) if isinstance(value, str) else str(Path(DEFAULT_PERSIST_PATH).expanduser())
    allow = section.get("allow_private_hosts", [])
    _ALLOW_PRIVATE = tuple(
        str(h).strip().lower() for h in allow if isinstance(h, str) and h.strip()
    ) if isinstance(allow, list) else ()
    _LOG.apply(enabled=flag("enabled", True), cap=cap, persist_path=path)


# ---------------------------------------------------------------- connect-time address check


def _resolve_all(host: str, port: int) -> list[str]:
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError:
        return []
    return list(dict.fromkeys(str(info[4][0]) for info in infos))


def check_connect_host(host: str, port: int = 443, *, resolver=None, allow=None) -> str:
    """Resolve ``host`` NOW and return the address to dial, or raise ``EgressBlocked``.

    Every resolved address must be globally routable (no loopback, private, link-local, shared,
    multicast), unless ``host`` itself is on the allowlist (``allow`` or ``egress.allow_private_hosts``).
    Re-run at connect time, not only when a URL is saved: DNS can change between the two.
    The error text never contains the resolved address.
    """
    name = host_of(host)
    permitted = tuple(allow) if allow is not None else _ALLOW_PRIVATE
    addrs = [str(a) for a in (resolver or _resolve_all)(name, int(port))]
    if not addrs:
        raise EgressBlocked(f"could not resolve {name}")
    if name not in {str(p).strip().lower() for p in permitted} and any(peer_ip_blocked(a) for a in addrs):
        raise EgressBlocked(f"refused {name}: it resolves to a local or private address "
                            "(add it to egress.allow_private_hosts only if you trust it)")
    return addrs[0]


def _dial_tls(ip: str, port: int, host: str, timeout) -> socket.socket:
    raw = socket.create_connection((ip, port), timeout=timeout)
    try:
        context = ssl.create_default_context()
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        return context.wrap_socket(raw, server_hostname=host)
    except BaseException:
        raw.close()
        raise


class PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPS that validates the address at connect and dials THAT address (no second DNS lookup)."""

    def __init__(self, host, port=None, *, resolver=None, dialer=None, allow=None, **kwargs):
        super().__init__(host, port, **kwargs)
        self._resolver, self._dialer, self._allow = resolver, dialer or _dial_tls, allow

    def connect(self) -> None:
        port = self.port or 443
        ip = check_connect_host(self.host, port, resolver=self._resolver, allow=self._allow)
        self.sock = self._dialer(ip, port, self.host, self.timeout)


class PinnedHTTPSHandler(urllib.request.HTTPSHandler):
    """``urllib`` handler that opens https through :class:`PinnedHTTPSConnection`."""

    def __init__(self, *, resolver=None, dialer=None, allow=None):
        super().__init__()
        self._make = functools.partial(PinnedHTTPSConnection, resolver=resolver, dialer=dialer, allow=allow)

    def https_open(self, req):
        return self.do_open(self._make, req, context=self._context)


# ---------------------------------------------------------------- outbound secret scrub


def scrub_outbound(host, text, *, always: bool = False):
    """Text bound for a non-local host goes through ``text_redact.scrub`` first; local hosts pass through.

    ``always=True`` scrubs even for a local host (an untrusted local child such as an MCP server).
    """
    if not isinstance(text, str) or (is_local_host(host) and not always):
        return text
    try:
        from .text_redact import scrub

        return scrub(text)
    except Exception:  # noqa: BLE001 - if scrubbing fails, send nothing readable rather than the raw text
        return "[redacted]"


MAX_PAYLOAD_DEPTH = 64
MAX_PAYLOAD_NODES = 200_000


def scrub_payload(host, obj, *, always: bool = False):
    """``scrub_outbound`` over every string in a JSON-like payload (a copy; dict keys untouched).

    Bounded and fail-closed (row 2394): containers nested deeper than ``MAX_PAYLOAD_DEPTH``, a
    container that contains itself, more than ``MAX_PAYLOAD_NODES`` nodes, or any error while walking
    become ``"[redacted]"`` (the subtree, or the whole payload on an unexpected error): never a
    RecursionError in the caller's LLM/STT/Telegram call, never raw text sent in its place.
    Honest limit: only strings are scrubbed; dict KEYS, bytes and numbers pass through.
    """
    if is_local_host(host) and not always:
        return obj
    on_path: set[int] = set()
    nodes = [0]

    def walk(item, depth):
        nodes[0] += 1
        if nodes[0] > MAX_PAYLOAD_NODES:
            return "[redacted]"
        if isinstance(item, str):
            return scrub_outbound(host, item, always=always)
        if isinstance(item, (dict, list, tuple)):
            if depth >= MAX_PAYLOAD_DEPTH or id(item) in on_path:
                return "[redacted]"
            on_path.add(id(item))
            try:
                if isinstance(item, dict):
                    return {k: walk(v, depth + 1) for k, v in item.items()}
                if isinstance(item, list):
                    return [walk(v, depth + 1) for v in item]
                return tuple(walk(v, depth + 1) for v in item)
            finally:
                on_path.discard(id(item))
        return item

    try:
        return walk(obj, 0)
    except Exception:  # noqa: BLE001 - RecursionError, a hostile __iter__, a broken scrubber: send nothing readable
        return "[redacted]"
