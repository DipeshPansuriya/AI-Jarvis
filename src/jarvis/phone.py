"""Phone dashboard (row 2368, Lane H4): pairing, session tokens, and a strict-allowlist HTTPS server.

Default OFF. Loopback only: the server never binds beyond 127.0.0.1 unless ``phone.allow_lan: true``
AND an explicit ``phone.advertise_host`` is set (security review pending, see docs/phone.md).

Design (threat model: .agents/reports/ai-jarvis-laneH4-plan.md in the hub repo):

- A SEPARATE HTTPS server with its own exact-match route allowlist. It never shares routing with the
  admin dashboard in ``webui.py`` (the handler subclass replaces every ``do_*`` and ``_route_*``).
- State lives in a 0600 JSON file (``~/.jarvis/phone``, override ``JARVIS_PHONE_DIR``) guarded by
  flock, so ``jarvis phone pair|devices|revoke`` and the server share it with no IPC.
- Pairing: 128-bit one-time code, valid 120 s, usable once, stored hashed. The phone first checks
  the server (HMAC over the cert fingerprint from the QR keyed by the code hash), then sends the code.
- Session token: ``<device id>.<256-bit secret>``; only sha256(secret) is stored; sent as
  ``Authorization: Bearer`` (no cookie, so no CSRF); expiry; constant-time compare; revoke one or all.
- Audit log: events, device id, route, status, client ip. Never message text, codes or tokens.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import hmac
import ipaddress
import json
import os
import re
import secrets
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from pathlib import Path

PHONE_DIR_ENV = "JARVIS_PHONE_DIR"
DEFAULT_DIR = "~/.jarvis/phone"
DEFAULT_TLS_DIR = "~/.jarvis/tls"
DEFAULT_PORT = 28743
LOOPBACK = "127.0.0.1"
MAX_TRIES_PER_CODE = 5
MAX_DEVICES = 10
MAX_NAME = 40
MAX_HEAVY_PER_DEVICE = 2  # parallel chat/voice calls one phone may run
LAST_SEEN_STEP_S = 60
IDLE_DEFAULT_S = 7 * 86400
SHORT_FP_HEX = 24  # 6 groups of 4 hex = 96 bits, short enough to compare by eye
_TOKEN_RE = re.compile(r"^[0-9a-f]{8}\.[A-Za-z0-9_-]{43}$")
_CID_RE = re.compile(r"^[0-9a-f]{16}$")
_NAME_OK = re.compile(r"[^\w .'\-]", re.UNICODE)


def phone_dir() -> Path:
    return Path(os.environ.get(PHONE_DIR_ENV) or DEFAULT_DIR).expanduser()


# ---------------------------------------------------------------------------
# config: never raises, bad values fall back and are reported in `problems`
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PhoneConfig:
    enabled: bool = False
    allow_lan: bool = False  # security review pending: stays false until karan-security signs off
    bind_host: str = LOOPBACK
    host: str = LOOPBACK  # what the QR/cert advertise
    port: int = DEFAULT_PORT
    session_ttl_days: int = 30  # hard maximum age of a paired phone
    session_idle_days: int = 7  # a phone unused this long must pair again (sliding)
    code_ttl_s: int = 120
    rate_per_min: int = 60
    max_chat_bytes: int = 65536
    max_voice_bytes: int = 4_000_000  # phone voice upload cap (the admin cap is higher); 413 on the header alone
    problems: tuple[str, ...] = field(default=())
    conversations_db: str = ""  # memory.conversations_db

    @classmethod
    def from_raw(cls, raw: dict | None) -> "PhoneConfig":
        section = (raw or {}).get("phone") if isinstance(raw, dict) else None
        section = section if isinstance(section, dict) else {}
        problems: list[str] = []

        def flag(name: str) -> bool:
            value = section.get(name, False)
            if isinstance(value, bool):
                return value
            problems.append(f"phone.{name} must be true or false; using false")
            return False

        def num(name: str, default: int, low: int, high: int) -> int:
            if name not in section:
                return default
            try:
                value = int(section[name])
            except (TypeError, ValueError):
                problems.append(f"phone.{name} must be a number; using {default}")
                return default
            return max(low, min(high, value))

        def ip_literal(value) -> str | None:
            try:
                return str(ipaddress.ip_address(str(value)))
            except ValueError:
                return None

        def wildcard(value: str) -> bool:
            """`0.0.0.0`, `::`, `*`, `0`, multicast: never an address to listen on or to advertise."""
            if value in ("*", "0", "[::]", "::", "0.0.0.0"):
                return True
            literal = ip_literal(value)
            if literal is None:
                return False
            ip = ipaddress.ip_address(literal)
            return ip.is_unspecified or ip.is_multicast

        enabled = flag("enabled")
        allow_lan = flag("allow_lan")
        advertise = str(section.get("advertise_host") or "").strip()
        bind = str(section.get("bind_host") or "").strip()
        bind_host = host = LOOPBACK
        if allow_lan:
            if not advertise:
                problems.append("phone.allow_lan needs an explicit phone.advertise_host; staying on 127.0.0.1")
            elif wildcard(advertise):
                problems.append("phone.advertise_host must be one real address, not a wildcard; staying on 127.0.0.1")
            elif not ip_literal(advertise) and not re.match(r"^[A-Za-z0-9][A-Za-z0-9.-]{0,252}$", advertise):
                problems.append("phone.advertise_host is not a valid host; staying on 127.0.0.1")
            elif bind and wildcard(bind):
                problems.append("phone.bind_host must be one explicit address, not 0.0.0.0, :: or *; staying on 127.0.0.1")
            else:
                chosen = bind or (advertise if ip_literal(advertise) else "")
                if not ip_literal(chosen):
                    problems.append("phone.bind_host must be an IP address; staying on 127.0.0.1")
                elif ipaddress.ip_address(ip_literal(chosen)).is_global:
                    problems.append("phone.bind_host must be a private LAN address, not a public one; staying on 127.0.0.1")
                else:
                    bind_host, host = str(ip_literal(chosen)), advertise
        elif advertise not in ("", LOOPBACK) or bind not in ("", LOOPBACK):
            problems.append("phone.bind_host/advertise_host ignored: phone.allow_lan is false (loopback only)")
        ttl_days = num("session_ttl_days", 30, 1, 90)
        return cls(
            conversations_db=str(((raw or {}).get("memory") or {}).get("conversations_db") or "") if isinstance(raw, dict) else "",
            enabled=enabled,
            allow_lan=allow_lan and bind_host != LOOPBACK,
            bind_host=bind_host,
            host=host,
            port=num("port", DEFAULT_PORT, 0, 65535),
            session_ttl_days=ttl_days,
            session_idle_days=min(num("session_idle_days", 7, 1, 90), ttl_days),
            code_ttl_s=num("code_ttl_s", 120, 30, 600),
            rate_per_min=num("rate_per_min", 60, 5, 600),
            max_chat_bytes=num("max_chat_bytes", 65536, 1024, 1_000_000),
            max_voice_bytes=num("max_voice_bytes", 4_000_000, 10_000, 50_000_000),
            problems=tuple(problems),
        )


# ---------------------------------------------------------------------------
# small guards: lockout on bad codes, per-device request window
# ---------------------------------------------------------------------------


class FailureGate:
    """Pairing abuse limits that cannot lock the real phone out (row 2378, P-03; bounded in row 2388, N-03).

    - `fail(key)`: a WRONG code for a LIVE code id (real guessing). `limit` of them from one address lock only
      that address. A code also dies after `MAX_TRIES_PER_CODE` wrong tries (store).
    - `allow_blind(key)`: requests that carry no live code id (unknown, spent, malformed). They never lock
      anyone; they are throttled per address and, as a bounded global budget, for all addresses. Requests with
      a live code id are not counted here, so a flood cannot stop the user pairing.

    Memory: every table is an LRU with a hard `MAX_KEYS`; expired entries are dropped on every call (also on the
    reject path) and a rejected key is never created, so many source addresses cannot grow it.
    """

    MAX_KEYS = 1000

    def __init__(
        self,
        limit: int = 5,
        window_s: float = 600,
        lockout_s: float = 900,
        blind_per_addr: int = 20,
        blind_global: int = 120,
        blind_window_s: float = 60,
    ):
        self.limit, self.window_s, self.lockout_s = limit, window_s, lockout_s
        self.blind_per_addr, self.blind_global, self.blind_window_s = blind_per_addr, blind_global, blind_window_s
        self._fails: OrderedDict[str, list[float]] = OrderedDict()
        self._until: OrderedDict[str, float] = OrderedDict()
        self._blind: OrderedDict[str, deque] = OrderedDict()
        self._blind_all: deque = deque()
        self._lock = threading.Lock()

    def _trim_fails(self, now: float) -> None:
        while self._fails:
            key, hits = next(iter(self._fails.items()))
            if hits and now - hits[-1] < self.window_s:
                break
            del self._fails[key]  # least recently touched and expired
        while len(self._fails) > self.MAX_KEYS:
            self._fails.popitem(last=False)
        while self._until:
            key, until = next(iter(self._until.items()))
            if until > now:
                break
            del self._until[key]
        while len(self._until) > self.MAX_KEYS:
            self._until.popitem(last=False)

    def locked(self, key: str, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        with self._lock:
            return self._until.get(key, 0.0) > now

    def fail(self, key: str, now: float | None = None) -> None:
        now = time.time() if now is None else now
        with self._lock:
            recent = [t for t in self._fails.get(key, []) if now - t < self.window_s] + [now]
            if len(recent) >= self.limit:
                self._until[key] = now + self.lockout_s
                self._until.move_to_end(key)
                self._fails.pop(key, None)
            else:
                self._fails[key] = recent
                self._fails.move_to_end(key)
            self._trim_fails(now)

    def allow_blind(self, key: str, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        with self._lock:
            while self._blind_all and now - self._blind_all[0] >= self.blind_window_s:
                self._blind_all.popleft()
            while self._blind:  # least recently used first: expired keys leave on every call, reject path too
                oldest, hits = next(iter(self._blind.items()))
                if hits and now - hits[-1] < self.blind_window_s:
                    break
                del self._blind[oldest]
            hits = self._blind.get(key)
            if hits is not None:
                while hits and now - hits[0] >= self.blind_window_s:
                    hits.popleft()
            if (hits is not None and len(hits) >= self.blind_per_addr) or len(self._blind_all) >= self.blind_global:
                return False  # a rejected key is never created
            if hits is None:
                hits = self._blind[key] = deque()
            hits.append(now)
            self._blind.move_to_end(key)
            self._blind_all.append(now)
            while len(self._blind) > self.MAX_KEYS:
                self._blind.popitem(last=False)
            return True

    def reset(self, key: str) -> None:
        with self._lock:
            self._fails.pop(key, None)


def address_key(ip: object) -> str:
    """Limit key for a client address: IPv6 counts per /64 (one host owns a whole /64), no zone id."""
    text = str(ip or "").split("%", 1)[0]
    try:
        addr = ipaddress.ip_address(text)
    except ValueError:
        return text[:45]
    if isinstance(addr, ipaddress.IPv6Address):
        if addr.ipv4_mapped:
            return str(addr.ipv4_mapped)
        return str(ipaddress.ip_network(f"{text}/64", strict=False).network_address) + "/64"
    return str(addr)


class Conn:
    """One accepted socket in the phone server's table (row 2388, N-01/N-02)."""

    __slots__ = ("sock", "key", "born", "last_active", "deadline", "token", "working", "dead")

    def __init__(self, sock, key: str, born: float, deadline: float | None):
        self.sock, self.key, self.born, self.last_active, self.deadline = sock, key, born, born, deadline
        self.token: str | None = None  # device id once the bearer token was verified
        self.working = False  # inside the chat/voice call: never evicted
        self.dead = False  # closed by us: stops counting at once, before its thread ends

    @property
    def authed(self) -> bool:
        return self.token is not None


class ConnTable:
    """Socket accounting with no socket I/O: who may stay, who is pushed out, who is refused.

    Unauthenticated sockets: `max_unauth` in total, `per_addr` per source address. Authenticated sockets:
    `max_auth` in total, `per_token` per paired phone. When a limit is hit the victim is chosen by abuse, not
    by age alone: the address (or token) holding the MOST sockets pays first, with its oldest-idle socket that
    is not inside a chat/voice call. A young socket (under `protect_s`) of ANOTHER address is never a victim:
    when only such sockets are left, the NEW socket is refused, so a legit phone is not pushed out by a burst
    from many addresses. A token whose sockets are all inside calls gets the new socket refused, never another
    phone's socket evicted for it.
    """

    def __init__(self):
        self._conns: dict = {}
        self._lock = threading.Lock()

    # -- lookups ------------------------------------------------------------------------------------

    def get(self, sock) -> Conn | None:
        return self._conns.get(sock)

    def __len__(self) -> int:
        return len(self._conns)

    def _live(self, authed: bool | None = None) -> list[Conn]:
        return [c for c in self._conns.values() if not c.dead and (authed is None or c.authed == authed)]

    def count_unauth(self, key: str | None = None) -> int:
        with self._lock:
            return sum(1 for c in self._live(False) if key is None or c.key == key)

    def count_auth(self, token: str | None = None) -> int:
        with self._lock:
            return sum(1 for c in self._live(True) if token is None or c.token == token)

    # -- mutations ----------------------------------------------------------------------------------

    def arm(self, sock, deadline: float | None) -> None:
        conn = self._conns.get(sock)
        if conn is not None:
            conn.deadline = deadline

    def touch(self, sock, now: float) -> None:
        conn = self._conns.get(sock)
        if conn is not None:
            conn.last_active = now

    def set_working(self, sock, working: bool) -> None:
        conn = self._conns.get(sock)
        if conn is not None and conn.authed:  # a call needs a verified token: a stranger is never shielded
            conn.working = working

    def forget(self, sock) -> None:
        with self._lock:
            self._conns.pop(sock, None)

    @staticmethod
    def kill(conn: Conn) -> None:
        conn.dead = True
        conn.deadline = None

    def late(self, now: float) -> list[Conn]:
        with self._lock:
            return [c for c in self._conns.values() if not c.dead and c.deadline is not None and now > c.deadline]

    @staticmethod
    def _heaviest(group_of, pool: list[Conn]) -> list[Conn]:
        """The members of the group with the most sockets (ties: the group holding the oldest socket)."""
        groups: dict = {}
        for conn in pool:
            groups.setdefault(group_of(conn), []).append(conn)
        if not groups:
            return []
        best = max(groups.values(), key=lambda g: (len(g), -min(c.born for c in g)))
        return best

    def add(self, sock, key: str, now: float, deadline: float | None, *, max_unauth: int, per_addr: int,
            protect_s: float = 2.0) -> tuple[Conn | None, list[Conn]]:
        """Register a new, unauthenticated socket -> (its Conn, or None when it is refused; victims to close)."""
        conn = Conn(sock, key, now, deadline)
        victims: list[Conn] = []
        with self._lock:
            unauth = self._live(False)
            mine = sorted((c for c in unauth if c.key == key), key=lambda c: c.last_active)
            if len(mine) >= per_addr:  # an address only ever pushes out its own socket
                victims.append(mine[0])  # unauthenticated sockets are never `working`, so no fallback is needed
            rest = [c for c in unauth if c not in victims]
            if len(rest) >= max_unauth:
                pool = [c for c in rest if c.key == key or now - c.born >= protect_s]
                group = self._heaviest(lambda c: c.key, pool)
                if group:
                    victims.append(min(group, key=lambda c: (c.last_active, c.born)))
                else:
                    return None, []  # nobody can be pushed out fairly: the newcomer waits outside
            for victim in victims:
                self.kill(victim)
            self._conns[sock] = conn
        return conn, victims

    def authenticate(self, sock, token: str, now: float, *, max_auth: int, per_token: int) -> tuple[bool, list[Conn]]:
        """The bearer token of `sock` checked out -> (accepted, victims to close). False = refuse this request."""
        victims: list[Conn] = []
        with self._lock:
            conn = self._conns.get(sock)
            if conn is None or conn.dead:
                return True, victims  # gone already; the handler ends on its own
            if conn.token == token:
                conn.last_active = now
                return True, victims
            authed = [c for c in self._live(True) if c is not conn]
            mine = [c for c in authed if c.token == token]
            if len(mine) >= per_token:
                idle = [c for c in mine if not c.working]
                if not idle:
                    return False, victims
                victims.append(min(idle, key=lambda c: (c.last_active, c.born)))
            others = [c for c in authed if c not in victims]
            if len(others) >= max_auth:
                pool = [c for c in others if not c.working]
                group = self._heaviest(lambda c: c.token, pool)
                if not group:
                    return False, victims
                victims.append(min(group, key=lambda c: (c.last_active, c.born)))
            for victim in victims:
                self.kill(victim)
            conn.token, conn.last_active = token, now
        return True, victims


class RateWindow:
    """At most `limit` requests per `window_s` per key."""

    def __init__(self, limit: int = 60, window_s: float = 60):
        self.limit, self.window_s = limit, window_s
        self._hits: dict[str, deque] = {}
        self._lock = threading.Lock()

    def allow(self, key: str, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        with self._lock:
            hits = self._hits.setdefault(key, deque())
            while hits and now - hits[0] >= self.window_s:
                hits.popleft()
            if len(hits) >= self.limit:
                return False
            hits.append(now)
            if len(self._hits) > 1000:
                self._hits = {k: v for k, v in self._hits.items() if v}
            return True


# ---------------------------------------------------------------------------
# audit log: 0600, capped, metadata only
# ---------------------------------------------------------------------------


# C0/C1 controls (incl. ESC, BEL, NUL), DEL, line/paragraph separators, zero-width and bidi override marks.
_UNSAFE_CHARS = re.compile("[\x00-\x1f\x7f-\x9f\u200b-\u200f\u2028-\u202e\u2066-\u2069\ufeff]+")


def _clean(text: object, limit: int) -> str:
    return _UNSAFE_CHARS.sub(" ", str(text or "")).strip()[:limit]


def clean_log(text: object, limit: int = 300) -> str:
    """One safe line for the terminal or a log file: no control or escape characters (row 2378, P-08)."""
    return _clean(text, limit)


class AuditLog:
    def __init__(self, path: str | Path, max_lines: int = 2000):
        self.path = Path(path)
        self.lock_path = self.path.with_suffix(".lock")
        self.max_lines = max(10, int(max_lines))
        self._lock = threading.Lock()
        self._count: int | None = None

    @contextlib.contextmanager
    def _file_lock(self):
        """Cross-process lock beside the audit file: the CLI and the server may append/trim at once."""
        fd = os.open(self.lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def record(self, event: str, *, device: str = "", path: str = "", status: int | None = None, ip: str = "", note: str = "") -> None:
        row = {
            "ts": round(time.time(), 3),
            "event": _clean(event, 40),
            "device": _clean(device, MAX_NAME + 8),
            "path": _clean(str(path).split("?", 1)[0], 100),
            "status": status,
            "ip": _clean(ip, 45),
            "note": _clean(note, 120),
        }
        line = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            with self._lock, self._file_lock():
                fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
                try:
                    os.fchmod(fd, 0o600)
                    os.write(fd, line)
                finally:
                    os.close(fd)
                # Count the real file under the same lock: the other process (CLI vs server) may have
                # appended since our last write, so a per-process counter alone could miss a trim.
                self._count = self._count_lines()
                if self._count > self.max_lines:
                    self._trim_locked()
        except OSError:
            pass  # auditing must never take the service down

    def _count_lines(self) -> int:
        try:
            with open(self.path, "rb") as fh:
                return sum(1 for _ in fh)
        except OSError:
            return 0

    def _trim(self) -> None:
        with self._file_lock():
            self._trim_locked()

    def _trim_locked(self) -> None:
        """Keep the newest half. The caller holds the file lock, so no other process can append meanwhile."""
        keep = self.max_lines // 2
        lines = self.path.read_bytes().splitlines(keepends=True)
        if len(lines) <= self.max_lines:
            self._count = len(lines)
            return
        lines = lines[-keep:]
        tmp = self.path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, b"".join(lines))
        finally:
            os.close(fd)
        os.replace(tmp, self.path)
        self._count = len(lines)


# ---------------------------------------------------------------------------
# the store: one-time codes + hashed session tokens
# ---------------------------------------------------------------------------


class PairError(Exception):
    """Pairing refused. `reason`: invalid | expired | limit | order | mismatch | unconfirmed."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def sanitize_name(name: object) -> str:
    cleaned = _NAME_OK.sub("", _UNSAFE_CHARS.sub(" ", str(name or ""))).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)[:MAX_NAME].strip()
    return cleaned or "phone"


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def expected_proof(code: str, nonce: str, fingerprint: str) -> str:
    """HMAC the phone can check with the QR fingerprint; only a holder of the code can compute it."""
    key = hashlib.sha256(str(code).encode("utf-8")).digest()
    msg = f"jarvis-phone-server|{nonce}|{fingerprint}".encode("utf-8")
    return hmac.new(key, msg, hashlib.sha256).hexdigest()


def short_fingerprint(fingerprint: str) -> str:
    """The first 96 bits of the cert fingerprint as 6 groups of 4 hex: what a person compares by eye."""
    hexed = re.sub(r"[^0-9a-f]", "", str(fingerprint or "").lower())[:SHORT_FP_HEX]
    return " ".join(hexed[i : i + 4] for i in range(0, len(hexed), 4))


def _norm_short(text: object) -> str:
    return re.sub(r"[^0-9a-f]", "", str(text or "").lower())[:64]


def _dev_expired(dev: dict, now: float) -> bool:
    """Past its hard maximum age, or unused for longer than its idle limit (sliding)."""
    if float(dev.get("expires", 0)) <= now:
        return True
    return now - float(dev.get("last_seen", 0)) > float(dev.get("idle_s", IDLE_DEFAULT_S))


class PhoneStore:
    def __init__(self, directory: str | Path | None = None, audit: AuditLog | None = None):
        self.dir = Path(directory).expanduser() if directory else phone_dir()
        self.dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.dir, 0o700)
        # Default layout: state in ~/.jarvis/phone, TLS in ~/.jarvis/tls; an explicit dir/env keeps both together.
        default_layout = directory is None and not os.environ.get(PHONE_DIR_ENV)
        self.tls_dir = Path(DEFAULT_TLS_DIR).expanduser() if default_layout else self.dir / "tls"
        self.state_path = self.dir / "state.json"
        self.lock_path = self.dir / "state.lock"
        self.audit = audit or AuditLog(self.dir / "audit.jsonl")

    # -- file plumbing -------------------------------------------------------------------------

    @contextlib.contextmanager
    def _locked(self):
        fd = os.open(self.lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            state = self._read()
            try:
                yield state
            finally:
                self._write(state)
        finally:
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def _read(self) -> dict:
        try:
            data = json.loads(self.state_path.read_text())
        except (OSError, ValueError):
            data = {}
        if not isinstance(data, dict):
            data = {}
        if not isinstance(data.get("devices"), dict):
            data["devices"] = {}
        if not isinstance(data.get("codes"), dict):
            data["codes"] = {}
        return data

    def _write(self, state: dict) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, json.dumps(state, separators=(",", ":")).encode("utf-8"))
        finally:
            os.close(fd)
        os.replace(tmp, self.state_path)

    @staticmethod
    def _purge(st: dict, now: float) -> None:
        """Drop expired devices so they never count toward MAX_DEVICES (row 2378, P-07)."""
        for did in [d for d, row in st["devices"].items() if _dev_expired(row, now)]:
            st["devices"].pop(did, None)

    # -- codes ---------------------------------------------------------------------------------

    def create_code(self, name: str = "phone", ttl_s: int = 120, now: float | None = None) -> tuple[str, str]:
        """New one-time code for a device name -> (code id, code). Only the hash is stored."""
        now = time.time() if now is None else now
        cid, code = secrets.token_hex(8), secrets.token_urlsafe(16)
        with self._locked() as st:
            self._purge(st, now)
            codes = {k: v for k, v in st["codes"].items() if v.get("expires", 0) > now and not v.get("used")}
            if len(codes) >= 5:  # keep the newest few; old pending codes are dropped
                for k in sorted(codes, key=lambda k: codes[k]["expires"])[: len(codes) - 4]:
                    codes.pop(k)
            codes[cid] = {"hash": _sha256_hex(code), "name": sanitize_name(name), "expires": now + ttl_s, "tries": 0}
            st["codes"] = codes
        self.audit.record("code_created", device=sanitize_name(name), note=f"ttl {ttl_s}s")
        return cid, code

    def code_live(self, cid: object, now: float | None = None) -> bool:
        """True when `cid` names a code that can still be used (not expired, spent or dead)."""
        now = time.time() if now is None else now
        if not isinstance(cid, str) or not _CID_RE.match(cid):
            return False
        row = self._read()["codes"].get(cid)
        return bool(row) and not row.get("used") and not row.get("dead") and row.get("expires", 0) > now

    def server_proof(self, cid: str, nonce: str, fingerprint: str, now: float | None = None) -> str | None:
        """HMAC proving this server knows the code behind `cid`; None if the code is unknown/spent/expired.

        This is step 1 ("hello") of the pairing state machine. It is NOT a defence against a relaying
        man in the middle (see docs/phone.md); the manual fingerprint compare (`confirm`) is.
        """
        now = time.time() if now is None else now
        if not _CID_RE.match(str(cid or "")):
            return None
        with self._locked() as st:
            row = st["codes"].get(cid)
            if not row or row.get("used") or row.get("dead") or row.get("expires", 0) <= now:
                return None
            row["stage"] = max(int(row.get("stage", 0)), 1)
            key = bytes.fromhex(row["hash"])
        msg = f"jarvis-phone-server|{nonce}|{fingerprint}".encode("utf-8")
        return hmac.new(key, msg, hashlib.sha256).hexdigest()

    def confirm(self, cid: str, code: str, shown: object, fingerprint: str, now: float | None = None) -> None:
        """Step 2: the person compared the short fingerprint and tapped "They match". Raises PairError.

        Needs the right one-time code, a prior hello, and `shown` (what the phone displayed) equal to the
        short fingerprint of the certificate this server really uses. Only then does `redeem` work.
        """
        now = time.time() if now is None else now
        cid, code = str(cid or ""), str(code or "")
        error: PairError | None = None
        with self._locked() as st:
            row = st["codes"].get(cid) if _CID_RE.match(cid) else None
            candidate = _sha256_hex(code[:200])
            want = _norm_short(short_fingerprint(fingerprint))
            got = _norm_short(shown)
            if not row or row.get("used") or row.get("dead"):
                error = PairError("invalid")
            elif row.get("expires", 0) <= now:
                error = PairError("expired")
            elif not hmac.compare_digest(candidate, str(row.get("hash", ""))):
                self._wrong_try(row)
                error = PairError("invalid")
            elif int(row.get("stage", 0)) < 1:
                error = PairError("order")
            elif len(want) != SHORT_FP_HEX or not hmac.compare_digest(got.ljust(64, "-"), want.ljust(64, "-")):
                self._wrong_try(row)
                error = PairError("mismatch")
            else:
                row["stage"] = 2
        if error is not None:
            self.audit.record("pair_confirm_failed", note=error.reason)
            raise error
        self.audit.record("pair_confirmed")

    @staticmethod
    def _wrong_try(row: dict) -> None:
        row["tries"] = int(row.get("tries", 0)) + 1
        if row["tries"] >= MAX_TRIES_PER_CODE:
            row["dead"] = True

    def redeem(
        self, cid: str, code: str, now: float | None = None, ttl_s: int = 30 * 86400, idle_s: int = IDLE_DEFAULT_S
    ) -> tuple[str, dict]:
        """Exchange a valid, hello'd AND confirmed code for a session token -> (token, device row).

        Raises PairError. There is no way around the confirm step (reason `unconfirmed`).
        """
        now = time.time() if now is None else now
        cid, code = str(cid or ""), str(code or "")
        error: PairError | None = None
        result: tuple[str, dict] | None = None
        with self._locked() as st:
            self._purge(st, now)
            row = st["codes"].get(cid) if _CID_RE.match(cid) else None
            # always hash, so a missing row costs the same as a wrong code
            candidate = _sha256_hex(code[:200])
            if not row or row.get("used") or row.get("dead"):
                error = PairError("invalid")
            elif row.get("expires", 0) <= now:
                error = PairError("expired")
            elif not hmac.compare_digest(candidate, str(row.get("hash", ""))):
                self._wrong_try(row)
                error = PairError("invalid")
            elif int(row.get("stage", 0)) < 2:
                error = PairError("unconfirmed")
            elif len(st["devices"]) >= MAX_DEVICES:
                error = PairError("limit")
            else:
                row["used"] = True  # spent before the token is handed out
                device_id = secrets.token_hex(4)
                while device_id in st["devices"]:
                    device_id = secrets.token_hex(4)
                secret = secrets.token_urlsafe(32)
                dev = {
                    "id": device_id,
                    "name": row.get("name") or "phone",
                    "token_hash": _sha256_hex(secret),
                    "created": now,
                    "expires": now + ttl_s,
                    "idle_s": min(int(idle_s), int(ttl_s)),
                    "last_seen": now,
                }
                st["devices"][device_id] = dev
                result = (f"{device_id}.{secret}", self._public(dev))
        if error is not None:
            self.audit.record("pair_failed", note=error.reason)
            raise error
        assert result is not None
        self.audit.record("paired", device=result[1]["id"], note=result[1]["name"])
        return result

    # -- tokens --------------------------------------------------------------------------------

    @staticmethod
    def _public(dev: dict) -> dict:
        row = {k: dev[k] for k in ("id", "name", "created", "expires", "last_seen")}
        row["idle_expires"] = float(dev["last_seen"]) + float(dev.get("idle_s", IDLE_DEFAULT_S))
        return row

    def verify_token(self, token: object, now: float | None = None) -> dict | None:
        """The device row (no secrets) for a valid token that is neither past its maximum age nor idle too long."""
        now = time.time() if now is None else now
        if not isinstance(token, str) or len(token) > 80 or not _TOKEN_RE.match(token):
            return None
        device_id, secret = token.split(".", 1)
        dev = self._read()["devices"].get(device_id)
        stored = str(dev.get("token_hash", "")) if dev else "0" * 64
        ok = hmac.compare_digest(_sha256_hex(secret), stored)  # same work whether or not the id exists
        if not dev or not ok or _dev_expired(dev, now):
            return None
        if now - float(dev.get("last_seen", 0)) > LAST_SEEN_STEP_S:  # sliding idle window
            with self._locked() as st:
                if device_id in st["devices"]:
                    st["devices"][device_id]["last_seen"] = now
                    dev = st["devices"][device_id]
                self._purge(st, now)
        return self._public(dev)

    def list_devices(self, now: float | None = None) -> list[dict]:
        now = time.time() if now is None else now
        live = [d for d in self._read()["devices"].values() if not _dev_expired(d, now)]
        return [self._public(d) for d in sorted(live, key=lambda d: d["created"])]

    def revoke(self, selector: str) -> int:
        """Revoke by device id or exact name; returns how many were removed."""
        selector = str(selector or "")
        removed: list[dict] = []
        with self._locked() as st:
            for did in [d for d, row in st["devices"].items() if selector and (d == selector or row.get("name") == selector)]:
                removed.append(st["devices"].pop(did))
        for dev in removed:
            self.audit.record("revoked", device=dev["id"])
        return len(removed)

    def revoke_all(self) -> int:
        with self._locked() as st:
            removed = list(st["devices"].values())
            st["devices"] = {}
        self.audit.record("revoked_all", note=f"{len(removed)} devices")
        return len(removed)


# ---------------------------------------------------------------------------
# service state shared by the HTTPS handler (webui._PhoneHandler) and the CLI
# ---------------------------------------------------------------------------

MAX_PAIR_BODY = 4096
PAIR_NONCE_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


class PhoneService:
    """Config + store + guards for one running phone server."""

    def __init__(self, cfg: PhoneConfig, store: PhoneStore, fingerprint: str, port: int):
        self.cfg, self.store, self.fingerprint, self.port = cfg, store, fingerprint, int(port)
        self.audit = store.audit
        self.gate = FailureGate()
        self.rate = RateWindow(limit=cfg.rate_per_min)
        names = {cfg.host.lower()} if cfg.allow_lan else {LOOPBACK, "localhost"}
        self.hosts = frozenset(f"{n}:{self.port}" for n in names)
        self.origins = frozenset("https://" + h for h in self.hosts)
        self._conversations = None
        self._conv_lock = threading.Lock()
        self._heavy: dict[str, int] = {}
        self._heavy_lock = threading.Lock()

    def host_ok(self, value: object) -> bool:
        """One exact Host header value: case-insensitive, but a padded value (trailing space) is refused (J-30)."""
        text = str(value or "")
        return text == text.strip() and text.lower() in self.hosts

    def begin_heavy(self, device_id: str) -> bool:
        """Claim one of `MAX_HEAVY_PER_DEVICE` chat/voice slots for a phone (P-13); False when it is busy."""
        with self._heavy_lock:
            if self._heavy.get(device_id, 0) >= MAX_HEAVY_PER_DEVICE:
                return False
            self._heavy[device_id] = self._heavy.get(device_id, 0) + 1
            return True

    def end_heavy(self, device_id: str) -> None:
        with self._heavy_lock:
            left = self._heavy.get(device_id, 0) - 1
            if left > 0:
                self._heavy[device_id] = left
            else:
                self._heavy.pop(device_id, None)

    def conversations(self):
        """The saved-conversation store (read only here), opened once."""
        with self._conv_lock:
            if self._conversations is None:
                from .conversations import DEFAULT_DB, ConversationStore

                self._conversations = ConversationStore(
                    os.environ.get("JARVIS_CONVERSATIONS_DB") or self.cfg.conversations_db or DEFAULT_DB
                )
            return self._conversations


def cert_hosts(cfg: PhoneConfig) -> list[str]:
    return sorted({cfg.host, "localhost", LOOPBACK})


def pairing_payload(
    cfg: PhoneConfig,
    store: PhoneStore | None = None,
    name: str = "phone",
    port: int | None = None,
    now: float | None = None,
) -> dict:
    """Make a one-time code and the QR URL for it. The secrets live in the URL #fragment only."""
    from .tls_util import ensure_cert

    store = store or PhoneStore()
    port = int(port if port is not None else cfg.port)
    if not 1 <= port <= 65535:
        raise ValueError("phone.port must be 1-65535 to pair a phone")
    material = ensure_cert(store.tls_dir, cert_hosts(cfg))
    now = time.time() if now is None else now
    cid, code = store.create_code(name, ttl_s=cfg.code_ttl_s, now=now)
    url = f"https://{cfg.host}:{port}/phone#cid={cid}&code={code}&fp={material.fingerprint}"
    return {
        "url": url,
        "cid": cid,
        "code": code,
        "fingerprint": material.fingerprint,
        "fingerprint_short": short_fingerprint(material.fingerprint),
        "host": cfg.host,
        "port": port,
        "name": sanitize_name(name),
        "ttl_s": cfg.code_ttl_s,
        "expires_at": now + cfg.code_ttl_s,
        "lan": cfg.allow_lan,
    }


def qr_text(url: str) -> str | None:
    """ASCII QR for a URL, or None when the optional `qrcode` package (extra `phone`) is missing."""
    try:
        import io

        import qrcode
    except ImportError:
        return None
    qr = qrcode.QRCode(border=2)
    qr.add_data(url)
    qr.make(fit=True)
    buf = io.StringIO()
    qr.print_ascii(out=buf, invert=True)
    return buf.getvalue()
