"""Browser guardrails (ADR phase 3, WP4b): policy, caps, audit, approval.

Everything the browser layer is allowed to do lives here, not in the
backend. The backend can only `open` / `extract` / `screenshot`; this
module decides whether a URL is allowed, how many steps/pages/seconds a
session may use, whether a page is a login wall or CAPTCHA, and whether
an action needs an explicit confirmation token.

Security invariants (all covered by tests):

- **Deny wins.** Explicit `denied_domains` and the sensitive categories
  (banking, payments, passwords) are checked before the allowlist. Page
  content is never consulted for a policy decision, so an injected
  "ignore previous instructions" cannot open a bank site or unlock an
  action.
- **Reads auto, writes confirm.** `open` and `extract` are auto-allowed.
  `click` / `type` / `submit` require a one-time token issued by
  `act()`; nothing executes until `confirm(token)` is called, and the
  token is single-use and expires.
- **Dry-run** returns a plan and never calls the backend's `perform`.
- **Audit JSONL** records url (query string stripped), intent, action
  and result. Typed text is recorded as a character count only — never
  the text, never a secret.
- **Login walls / CAPTCHAs** stop the session with a clear message; the
  user completes them in their own browser.
- **Caps** abort on max pages, max steps, or max duration.
- **SSRF / DNS rebinding.** The URL host is resolved and refused when any address
  is not globally routable (`_is_private_host`). That check and Chrome's own
  connection are two separate lookups, so a hostile DNS server can answer public
  first and private second. When the backend reports the address it really
  connected to (`Page.peer_ips`, from CDP `Network.responseReceived`
  `remoteIPAddress`), `BrowserSession.open` re-checks it against the same block
  list and refuses the page. LIMITS (documented, not hidden): the connection is
  not pinned to the checked address, so the request itself may already have been
  sent (a blind GET) before the refusal, only the response never reaches the
  model; a backend that cannot report the peer (the fake backend, an old
  harness without `drain_events`) gets only the pre-connect check.

The session only calls `backend.perform()` if the backend exposes that
opt-in capability; the read-only `BrowserBackend` ABC has no action
methods at all.
"""

import ipaddress
import json
import os
import re
import secrets
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from .browser import (
    DEFAULT_TEXT_CHAR_LIMIT,
    BrowserBackend,
    BrowserError,
    Page,
    build_browser_backend,
)
from .untrusted import scan_for_injection

DEFAULT_AUDIT_LOG = "~/.jarvis/browser/audit.jsonl"
DEFAULT_MAX_STEPS = 20
DEFAULT_MAX_PAGES = 10
DEFAULT_MAX_DURATION_S = 300.0
DEFAULT_APPROVAL_TTL_S = 120.0
STATE_CHANGING_ACTIONS = ("click", "type", "submit")

# Category -> host patterns. Conservative by design: a false positive
# stops a read, which is recoverable; a false negative acts on a bank.
SENSITIVE_CATEGORIES: dict[str, tuple[str, ...]] = {
    "banking": (
        r"bank",
        r"hsbc",
        r"icici",
        r"hdfc",
        r"\bsbi\b",
        r"chase\.com",
        r"barclays",
        r"citi(bank)?\.com",
        r"axisbank",
        r"kotak",
        r"wellsfargo",
        r"capitalone",
        r"federalbank",
    ),
    "payments": (
        r"paypal",
        r"stripe\.com",
        r"razorpay",
        r"venmo",
        r"cash\.app",
        r"wise\.com",
        r"paytm",
        r"phonepe",
        r"\bspi\b",
        r"checkout\.",
        r"^pay\.",
        r"billing\.",
    ),
    "passwords": (
        r"1password",
        r"lastpass",
        r"bitwarden",
        r"dashlane",
        r"keepersecurity",
        r"password",
        r"passkey",
    ),
}
KNOWN_CATEGORIES = tuple(SENSITIVE_CATEGORIES)

_LOGIN_PATTERNS = (
    re.compile(r"sign[ -]?in to continue", re.IGNORECASE),
    re.compile(r"log[ -]?in to continue", re.IGNORECASE),
    re.compile(r"sign[ -]?in required", re.IGNORECASE),
    re.compile(r"enter your password", re.IGNORECASE),
    re.compile(r"authentication required", re.IGNORECASE),
    re.compile(r"session (has )?expired[^.\n]{0,20}(sign|log)[ -]?in", re.IGNORECASE),
    re.compile(r"two[ -]factor authentication", re.IGNORECASE),
    re.compile(r"single sign-on", re.IGNORECASE),
)
_CAPTCHA_PATTERNS = (
    re.compile(r"\bcaptcha\b", re.IGNORECASE),
    re.compile(r"verify (that )?you are (a )?human", re.IGNORECASE),
    re.compile(r"are you a robot", re.IGNORECASE),
    re.compile(r"i'?m not a robot", re.IGNORECASE),
    re.compile(r"unusual traffic", re.IGNORECASE),
)
# Only the visible top of a page is scanned: fast, and a login wall is
# always above the fold.
_WALL_SCAN_CHARS = 8000

# Audit meta allowlist: typed text, bodies and tokens can never land in
# the log by accident.
_SAFE_META_KEYS = frozenset({"chars", "selector", "pages", "steps", "elapsed_s", "reason"})


class BrowserBlocked(BrowserError):
    """URL refused by domain policy."""


class BrowserLimitExceeded(BrowserError):
    """A cap (pages, steps, duration) was reached."""


class BrowserInterrupted(BrowserError):
    """Login wall or CAPTCHA: stop and let the user complete it."""


class ApprovalRequired(BrowserError):
    """A state-changing action needs an explicit confirmation token."""

    def __init__(self, message: str, token: str = ""):
        super().__init__(message)
        self.token = token


# ---------- domain policy ----------


def _normalize_domain(value: str) -> str:
    text = str(value or "").strip().lower()
    if "://" in text:
        text = urlsplit(text).hostname or ""
    text = text.strip(".")
    if not text:
        raise BrowserError("browser domain entries must be non-empty hostnames")
    return text


def _domain_matches(host: str, domains: list[str]) -> bool:
    return any(host == d or host.endswith("." + d) for d in domains)


def _parse_ipv4_legacy(host: str):
    """Parse inet_aton-style IPv4 (127.1, 0x7f.0.0.1, 0177.0.0.1, 2130706433).

    Returns an IPv4Address or None when `host` is not such a form.
    """
    parts = host.split(".")
    if not 1 <= len(parts) <= 4 or any(not p for p in parts):
        return None
    nums = []
    for p in parts:
        try:
            if p.startswith(("0x", "0X")):
                nums.append(int(p[2:], 16))
            elif len(p) > 1 and p.startswith("0"):
                nums.append(int(p, 8))
            elif p.isdigit():
                nums.append(int(p, 10))
            else:
                return None
        except ValueError:
            return None
    *head, last = nums
    if any(n > 255 for n in head) or last >= 256 ** (4 - len(head)):
        return None
    value = last
    for i, n in enumerate(head):
        value |= n << (8 * (3 - i))
    return ipaddress.IPv4Address(value)


def _resolve_host(host: str) -> list[str]:
    """All addresses a hostname resolves to (raises OSError when it does not)."""
    import socket

    return sorted({info[4][0] for info in socket.getaddrinfo(host, None)})


def _non_global(ip) -> bool:
    mapped = getattr(ip, "ipv4_mapped", None)
    if mapped is not None:
        ip = mapped
    return not ip.is_global or ip.is_multicast


def peer_ip_blocked(ip: str) -> bool:
    """True when a connected peer address is not globally routable (or not an IP).

    Empty means the backend could not see it: nothing to re-check, not blocked.
    """
    text = str(ip or "").strip().strip("[]").split("%")[0]
    if not text:
        return False
    try:
        return _non_global(ipaddress.ip_address(text))
    except ValueError:
        return True


def _is_private_host(host: str) -> bool:
    """True for loopback / private / shared / link-local / internal targets (SSRF).

    Every address form is normalised first; hostnames are resolved and blocked
    when ANY resolved address is not globally routable. A name that does not
    resolve is not blocked here (the browser cannot reach it either).
    """
    host = host.strip("[]").lower().rstrip(".")
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal", ".lan", ".home.arpa")):
        return True
    if "." not in host and ":" not in host and not host.isdigit() and not host.startswith("0x"):
        return True  # bare intranet name like "router"
    try:
        return _non_global(ipaddress.ip_address(host))
    except ValueError:
        pass
    legacy = _parse_ipv4_legacy(host)
    if legacy is not None:
        return _non_global(legacy)
    if re.fullmatch(r"(0x[0-9a-f]+|\d+)", host):
        return True  # numeric but unparsable: refuse
    try:
        addresses = _resolve_host(host)
    except OSError:
        return False
    for addr in addresses:
        try:
            if _non_global(ipaddress.ip_address(addr.split("%")[0])):
                return True
        except ValueError:
            return True
    return False


class DomainPolicy:
    """Deny/allow domain policy with default-denied sensitive categories."""

    def __init__(
        self,
        allowed_domains: list[str] | tuple[str, ...] = (),
        denied_domains: list[str] | tuple[str, ...] = (),
        deny_categories: list[str] | tuple[str, ...] = KNOWN_CATEGORIES,
        block_private_hosts: bool = True,
    ):
        self.block_private_hosts = bool(block_private_hosts)
        self.allowed = [_normalize_domain(d) for d in allowed_domains]
        self.denied = [_normalize_domain(d) for d in denied_domains]
        unknown = [c for c in deny_categories if c not in SENSITIVE_CATEGORIES]
        if unknown:
            raise BrowserError(
                f"unknown browser deny category {unknown!r}; known: {list(KNOWN_CATEGORIES)}"
            )
        self.deny_categories = tuple(deny_categories)

    def check(self, url: str) -> None:
        parts = urlsplit(str(url or ""))
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise BrowserBlocked(f"not an http(s) URL: {url!r}")
        if parts.username or parts.password:
            raise BrowserBlocked(
                "URLs with embedded credentials (user:pass@host) are refused; "
                "they are a common phishing pattern"
            )
        host = parts.hostname.lower()
        if self.block_private_hosts and _is_private_host(host):
            raise BrowserBlocked(
                f"{host} is a local/private address; browsing it is blocked (SSRF guard)"
            )
        if _domain_matches(host, self.denied):
            raise BrowserBlocked(f"{host} is on browser.denied_domains")
        for category in self.deny_categories:
            for pattern in SENSITIVE_CATEGORIES[category]:
                if re.search(pattern, host):
                    raise BrowserBlocked(
                        f"{host} looks like a {category} site; the {category} category is "
                        f"denied by browser.deny_categories"
                    )
        if self.allowed and not _domain_matches(host, self.allowed):
            raise BrowserBlocked(
                f"{host} is not in browser.allowed_domains "
                f"({', '.join(self.allowed)})"
            )

    def is_allowed(self, url: str) -> bool:
        try:
            self.check(url)
        except BrowserBlocked:
            return False
        return True


# ---------- caps ----------


@dataclass(frozen=True)
class BrowserCaps:
    max_steps: int = DEFAULT_MAX_STEPS
    max_pages: int = DEFAULT_MAX_PAGES
    max_duration_s: float = DEFAULT_MAX_DURATION_S


class CapsTracker:
    """Per-session budget. Clock is injectable so tests never sleep."""

    def __init__(self, caps: BrowserCaps | None = None, clock=None):
        self.caps = caps or BrowserCaps()
        self._clock = clock or time.monotonic
        self._start = self._clock()
        self.pages = 0
        self.steps = 0

    def elapsed_s(self) -> float:
        return self._clock() - self._start

    def _check_duration(self) -> None:
        if self.caps.max_duration_s and self.elapsed_s() > float(self.caps.max_duration_s):
            raise BrowserLimitExceeded(
                f"browser session exceeded max_duration_s "
                f"({self.caps.max_duration_s:g}s); start a new session"
            )

    def count_page(self) -> None:
        self._check_duration()
        self.pages += 1
        if self.pages > int(self.caps.max_pages):
            raise BrowserLimitExceeded(
                f"browser max_pages ({self.caps.max_pages}) reached; start a new "
                f"session or raise browser.max_pages"
            )

    def count_step(self, action: str = "step") -> None:
        self._check_duration()
        self.steps += 1
        if self.steps > int(self.caps.max_steps):
            raise BrowserLimitExceeded(
                f"browser max_steps ({self.caps.max_steps}) reached after {action!r}; "
                f"start a new session or raise browser.max_steps"
            )


# ---------- audit ----------


def _safe_url(url: str) -> str:
    """Strip query/fragment: tokens and search terms stay out of the log."""
    try:
        parts = urlsplit(str(url or ""))
    except ValueError:
        return str(url)[:200]
    if not parts.scheme or not parts.netloc:
        return str(url)[:200]
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


class AuditLog:
    """Append-only local JSONL audit log (no telemetry)."""

    MAX_RECORDS = 1000

    def __init__(self, path: str | Path | None = DEFAULT_AUDIT_LOG):
        self.path = Path(path).expanduser() if path else None
        self.records: list[dict] = []

    def record(
        self,
        *,
        url: str,
        action: str,
        result: str,
        intent: str = "",
        flags: tuple[str, ...] | list[str] = (),
        meta: dict | None = None,
    ) -> dict:
        entry = {
            "ts": datetime.now().astimezone().isoformat(timespec="seconds"),
            "url": _safe_url(url)[:500],
            "intent": str(intent or "")[:200],
            "action": str(action)[:40],
            "result": str(result)[:300],
        }
        if flags:
            entry["flags"] = [str(f) for f in flags][:10]
        safe = {
            key: value
            for key, value in sorted((meta or {}).items())
            if key in _SAFE_META_KEYS and isinstance(value, (str, int, float, bool))
        }
        if safe:
            entry["meta"] = {k: (v[:200] if isinstance(v, str) else v) for k, v in safe.items()}
        self.records.append(entry)
        if len(self.records) > self.MAX_RECORDS:
            del self.records[: len(self.records) - self.MAX_RECORDS]
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
            with os.fdopen(fd, "a") as f:
                f.write(json.dumps(entry, sort_keys=True, default=str) + "\n")
        return entry

    def entries(self) -> list[dict]:
        if self.path is None or not self.path.exists():
            return list(self.records)
        out: list[dict] = []
        for line in self.path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # tolerate a torn line; never crash a session
            if isinstance(row, dict):
                out.append(row)
        return out


# ---------- login wall / CAPTCHA ----------


def detect_login_wall(title: str = "", text: str = "") -> str | None:
    """Return 'captcha', 'login', or None. Fail closed: stopping is safe."""
    haystack = f"{title or ''}\n{(text or '')[:_WALL_SCAN_CHARS]}"
    for pattern in _CAPTCHA_PATTERNS:
        if pattern.search(haystack):
            return "captcha"
    for pattern in _LOGIN_PATTERNS:
        if pattern.search(haystack):
            return "login"
    return None


# ---------- approval + session ----------


@dataclass(frozen=True)
class ApprovalRequest:
    token: str
    action: str
    target: str
    url: str
    intent: str = ""
    text_len: int = 0
    created_at: float = 0.0

    def message(self, ttl_s: float = DEFAULT_APPROVAL_TTL_S) -> str:
        what = self.action + (f" {self.target}" if self.target else "")
        return (
            f"confirmation required: Jarvis wants to {what} on {self.url}"
            + (f" (intent: {self.intent})" if self.intent else "")
            + f". Nothing has been done yet. If the user explicitly confirms, call "
            f"browser_confirm with token {self.token} (single use, expires in "
            f"{ttl_s:.0f}s); otherwise do not retry."
        )


class BrowserSession:
    """Guardrailed, read-mostly browser session over a `BrowserBackend`."""

    def __init__(
        self,
        backend: BrowserBackend,
        policy: DomainPolicy | None = None,
        caps: BrowserCaps | None = None,
        audit: AuditLog | None = None,
        dry_run: bool = False,
        approval_ttl_s: float = DEFAULT_APPROVAL_TTL_S,
        text_char_limit: int = DEFAULT_TEXT_CHAR_LIMIT,
        clock=None,
    ):
        self.backend = backend
        self.policy = policy or DomainPolicy()
        self.tracker = CapsTracker(caps, clock=clock)
        self.audit = audit or AuditLog(None)
        self.dry_run = bool(dry_run)
        self.approval_ttl_s = float(approval_ttl_s)
        self.text_char_limit = int(text_char_limit)
        self._clock = clock or time.monotonic
        self._current: Page | None = None
        self._pending: dict[str, tuple[ApprovalRequest, Page, str]] = {}

    @property
    def current(self) -> Page | None:
        return self._current

    def pending(self) -> list[ApprovalRequest]:
        return [request for request, _page, _text in self._pending.values()]

    # -- read-only path ---------------------------------------------------

    def open(self, url: str, intent: str = "") -> Page:
        try:
            self.policy.check(url)
            self.tracker.count_page()
            page = self.backend.open(url)
            if page.url and page.url != url:
                # A redirect may land somewhere the policy would have refused.
                self.policy.check(page.url)
            # DNS rebinding: the name looked public when policy.check resolved it,
            # but the connection may have landed on a private address.
            for ip in page.peer_ips:
                if self.policy.block_private_hosts and peer_ip_blocked(ip):
                    raise BrowserBlocked(
                        f"refused {urlsplit(page.url).hostname}: connected address {ip} is "
                        f"local/private (SSRF guard, DNS-rebinding re-check)"
                    )
        except BrowserError as e:
            self.audit.record(url=url, intent=intent, action="open", result=f"refused: {e}")
            raise
        wall = detect_login_wall(page.title, page.text)
        if wall:
            self.audit.record(
                url=url,
                intent=intent,
                action="open",
                result=f"stopped: {wall}_wall",
                flags=page.injection_flags,
            )
            what = "a CAPTCHA/bot wall" if wall == "captcha" else "a login wall"
            raise BrowserInterrupted(
                f"{what} detected at {page.url}. Complete it yourself in your own "
                f"browser, then retry. Jarvis does not enter credentials or solve "
                f"CAPTCHAs."
            )
        self._current = page
        self.audit.record(
            url=page.url,
            intent=intent,
            action="open",
            result="ok",
            flags=page.injection_flags,
            meta={"pages": self.tracker.pages, "chars": len(page.text)},
        )
        return page

    def extract(
        self, page: Page | None = None, selector: str | None = None, intent: str = ""
    ) -> str:
        target = page or self._current
        if target is None:
            raise BrowserError("no page is open; call browser_open first")
        try:
            self.tracker.count_step("extract")
            text = self.backend.extract(target, selector)
        except BrowserError as e:
            self.audit.record(
                url=target.url, intent=intent, action="extract", result=f"refused: {e}"
            )
            raise
        self.audit.record(
            url=target.url,
            intent=intent,
            action="extract",
            result="ok",
            meta={"chars": len(text), "selector": selector or ""},
        )
        return text

    def screenshot(self, path: str | Path, page: Page | None = None, intent: str = "") -> Path:
        target = page or self._current
        if target is None:
            raise BrowserError("no page is open; call browser_open first")
        try:
            self.tracker.count_step("screenshot")
            saved = self.backend.screenshot(target, path)
        except BrowserError as e:
            self.audit.record(
                url=target.url, intent=intent, action="screenshot", result=f"refused: {e}"
            )
            raise
        self.audit.record(
            url=target.url, intent=intent, action="screenshot", result=f"ok: {saved}"
        )
        return saved

    # -- approval flow for state-changing actions -------------------------

    def act(
        self,
        action: str,
        target: str = "",
        text: str = "",
        page: Page | None = None,
        intent: str = "",
    ) -> str:
        """Request a state-changing action. Returns a dry-run plan or raises
        ApprovalRequired with a one-time token; nothing executes here."""
        action = str(action or "").strip().lower()
        if action not in STATE_CHANGING_ACTIONS:
            raise BrowserError(
                f"unknown browser action {action!r} (known: {', '.join(STATE_CHANGING_ACTIONS)})"
            )
        page = page or self._current
        if page is None:
            raise BrowserError("no page is open; call browser_open first")
        if action in ("click", "submit") and not str(target or "").strip():
            raise BrowserError(f"{action} needs a target (element or label)")
        if action == "type" and not text:
            raise BrowserError("type needs the text to enter")
        try:
            self.policy.check(page.url)
            self.tracker.count_step(action)
        except BrowserError as e:
            self.audit.record(
                url=page.url, intent=intent, action=action, result=f"refused: {e}"
            )
            raise
        what = action + (f" {target}" if target else "")
        if self.dry_run:
            result = f"dry-run: would {what} on {page.url} (not executed)"
            self.audit.record(
                url=page.url, intent=intent, action=action, result="dry_run",
                meta={"chars": len(text)},
            )
            return result
        request = ApprovalRequest(
            token=secrets.token_hex(4),
            action=action,
            target=str(target or ""),
            url=page.url,
            intent=str(intent or ""),
            text_len=len(text or ""),
            created_at=self._clock(),
        )
        self._pending[request.token] = (request, page, text or "")
        self.audit.record(
            url=page.url,
            intent=intent,
            action=action,
            result="approval_requested",
            meta={"chars": len(text or "")},
        )
        raise ApprovalRequired(request.message(self.approval_ttl_s), token=request.token)

    def confirm(self, token: str) -> str:
        """Execute one approved action; the token is single-use."""
        key = str(token or "").strip()
        item = self._pending.pop(key, None)
        if item is None:
            raise ApprovalRequired(
                f"unknown or already-used confirmation token {key!r}; "
                f"call browser_action again if the user still wants it"
            )
        request, page, text = item
        if request.created_at and self._clock() - request.created_at > self.approval_ttl_s:
            self.audit.record(
                url=page.url, intent=request.intent, action=request.action,
                result="approval_expired",
            )
            raise ApprovalRequired(
                f"confirmation token expired; call browser_action again"
            )
        if not hasattr(self.backend, "perform"):
            self.audit.record(
                url=page.url, intent=request.intent, action=request.action,
                result="failed: backend cannot perform actions",
            )
            raise BrowserError(
                f"browser backend {self.backend.name!r} cannot perform actions yet "
                f"(read-only boundary); the live adapter is pending D8/D9"
            )
        try:
            self.policy.check(page.url)  # policy is re-checked at execution time
            result = getattr(self.backend, "perform")(
                request.action, page, request.target, text
            )
        except BrowserError as e:
            self.audit.record(
                url=page.url, intent=request.intent, action=request.action,
                result=f"failed: {e}",
            )
            raise
        self.audit.record(
            url=page.url, intent=request.intent, action=request.action, result="ok",
            meta={"chars": len(text)},
        )
        return result

    def close(self) -> None:
        self._pending.clear()
        self._current = None
        self.backend.close()


# ---------- construction + tools ----------


def build_browser_session(browser_cfg: dict) -> BrowserSession | None:
    """Build a guardrailed session from the `browser` config section."""
    if not browser_cfg.get("enabled", False):
        return None
    backend = build_browser_backend(browser_cfg)
    if backend is None:
        return None
    policy = DomainPolicy(
        allowed_domains=browser_cfg.get("allowed_domains") or [],
        denied_domains=browser_cfg.get("denied_domains") or [],
        deny_categories=browser_cfg.get("deny_categories") or list(KNOWN_CATEGORIES),
    )
    caps = BrowserCaps(
        max_steps=int(browser_cfg.get("max_steps", DEFAULT_MAX_STEPS)),
        max_pages=int(browser_cfg.get("max_pages", DEFAULT_MAX_PAGES)),
        max_duration_s=float(browser_cfg.get("max_duration_s", DEFAULT_MAX_DURATION_S)),
    )
    audit = AuditLog(browser_cfg.get("audit_log", DEFAULT_AUDIT_LOG))
    return BrowserSession(
        backend=backend,
        policy=policy,
        caps=caps,
        audit=audit,
        dry_run=bool(browser_cfg.get("dry_run", True)),
        approval_ttl_s=float(browser_cfg.get("approval_ttl_s", DEFAULT_APPROVAL_TTL_S)),
        text_char_limit=int(browser_cfg.get("text_char_limit", DEFAULT_TEXT_CHAR_LIMIT)),
    )


def build_browser_tools(session: BrowserSession, text_char_limit: int | None = None) -> list:
    """Read tools + the two-step approval flow. No unconfirmed action tool."""
    from .tools import ToolSpec

    limit = int(text_char_limit or getattr(session, "text_char_limit", DEFAULT_TEXT_CHAR_LIMIT))

    def browser_open(url: str, intent: str = "") -> str:
        page = session.open(url, intent=intent)
        lines = [
            f"opened {page.url}",
            f"title: {page.title or '(no title)'}",
            page.rendered_text(limit),
        ]
        if page.links:
            shown = page.links[:10]
            lines.append("links:")
            lines.extend(f"- {link.text or '(no text)'} -> {link.href}" for link in shown)
            if len(page.links) > len(shown):
                lines.append(f"(+{len(page.links) - len(shown)} more links not shown)")
        return "\n".join(lines)

    def browser_extract(selector: str = "", intent: str = "") -> str:
        text = session.extract(selector=selector or None, intent=intent)
        if not text:
            return f"no text matched {selector!r}" if selector else "(page has no text)"
        flags = tuple(scan_for_injection(text))
        from .untrusted import mark_untrusted

        return mark_untrusted(text[:limit], flags)

    def browser_action(action: str, target: str = "", text: str = "", intent: str = "") -> str:
        try:
            return session.act(action, target=target, text=text, intent=intent)
        except ApprovalRequired as e:
            return str(e)

    def browser_confirm(token: str) -> str:
        return session.confirm(token)

    return [
        ToolSpec(
            name="browser_open",
            description=(
                "Open a public web page (read-only) and return its title, truncated "
                "text and links. Refuses denied domains; stops on login walls/CAPTCHAs."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "http(s) URL"},
                    "intent": {"type": "string", "description": "why (for the audit log)"},
                },
                "required": ["url"],
            },
            handler=browser_open,
        ),
        ToolSpec(
            name="browser_extract",
            description=(
                "Extract text from the page opened by browser_open. Optional selector "
                "('text:<substring>' or a simple element selector). Read-only."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "selector": {"type": "string", "description": "optional selector"},
                    "intent": {"type": "string"},
                },
            },
            handler=browser_extract,
        ),
        ToolSpec(
            name="browser_action",
            description=(
                "Request a state-changing action (click/type/submit) on the open page. "
                "Does NOT act: returns a confirmation token that must be passed to "
                "browser_confirm only after the user explicitly confirms."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": list(STATE_CHANGING_ACTIONS)},
                    "target": {"type": "string", "description": "element or label to click/submit"},
                    "text": {"type": "string", "description": "text to type (never logged)"},
                    "intent": {"type": "string"},
                },
                "required": ["action"],
            },
            handler=browser_action,
        ),
        ToolSpec(
            name="browser_confirm",
            description=(
                "Execute one approved browser action with its one-time token. Only call "
                "this after the user explicitly confirms the action."
            ),
            parameters={
                "type": "object",
                "properties": {"token": {"type": "string", "description": "token from browser_action"}},
                "required": ["token"],
            },
            handler=browser_confirm,
        ),
    ]
