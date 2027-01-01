"""LLM stage router: use the fallback profile when the active one is offline.

Row 2598: the configured primary endpoint was down while that profile was
active, so every voice turn failed instead of falling back to the fallback
profile. Before a turn we probe the active profile's models listing cheaply
(1.5 s timeout, cached 30 s). On a refusal or a timeout the router uses the
fallback profile for that turn, logs once per outage and tells the window
through a guarded notice hook; when the primary answers again it switches
back on its own.

The router is stage-level, so both the voice pipeline and the typed chat path
go through it: whoever built the pipeline passes a resolver
(``cfg.llm_profile``) and a builder (``build_llm``), and the pipeline swaps
``self.llm`` for the turn. No real network in tests: inject `probe`.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping

__all__ = [
    "LlmRouter",
    "LlmRouterOutage",
]

#: How long a probe result stays good (a local server comes up or goes down
#: within seconds; 30 s keeps a quiet turn free of probes).
DEFAULT_CACHE_S = 30.0
#: Health probe budget (task row 2598: 1.5 s).
DEFAULT_PROBE_TIMEOUT_S = 1.5

Probe = Callable[[str], tuple[bool, str]]
Resolver = Callable[[str], Mapping]
Builder = Callable[[Mapping], object]


class LlmRouterOutage(Exception):
    """The active profile is down and no usable fallback exists."""

    def __init__(self, primary: str, fallback: str | None, reason: str):
        self.primary = primary
        self.fallback = fallback
        self.reason = reason
        super().__init__(f"llm profile {primary!r} unavailable ({reason})")


def _models_url(profile: Mapping) -> str:
    base = str(profile.get("base_url") or "").rstrip("/")
    if not base:
        raise ValueError("profile has no base_url")
    return f"{base}/models"


def _is_local(base_url: str) -> bool:
    """True for loopback / private hosts: probing them cannot leak or cost.

    A remote endpoint (a hosted API) is treated as healthy: it needs a key and
    its models listing may require auth, and falling back from it silently
    would be worse than letting its real error surface.
    """
    from urllib.parse import urlparse

    try:
        host = (urlparse(base_url).hostname or "").lower()
    except Exception:  # noqa: BLE001 - a malformed URL is "not local"
        return False
    if host in {"localhost", "127.0.0.1", "::1", "0.0.0.0"}:
        return True
    if host.startswith("127."):
        return True
    parts = host.split(".")
    if len(parts) == 4 and all(p.isdigit() for p in parts):
        try:
            first = int(parts[0])
        except ValueError:
            return False
        return first in {10, 127, 169, 172, 192, 198} and (
            first != 172 or int(parts[1]) < 32
        )
    return False


def _fallback_notice(name: str, profile: Mapping) -> str:
    """Name the fallback model and say where the user's text goes.

    The URL alone is not enough: Ollama serves ``:cloud`` / ``-cloud`` tags on
    localhost but runs them on its cloud service.
    """
    import ipaddress
    from urllib.parse import urlparse

    model = str(profile.get("model") or "").strip()
    head = f"Local model offline. Using fallback {name}" + (f" ({model})" if model else "")
    host = (urlparse(str(profile.get("base_url") or "")).hostname or "").lower()
    try:
        address = ipaddress.ip_address(host)
    except ValueError:  # a host name: only localhost and LAN names are known to be near
        here = host == "localhost"
        near = here or host.endswith(".local")
    else:
        here = address.is_loopback or address.is_unspecified
        near = here or address.is_private
    if model.lower().endswith((":cloud", "-cloud")) or not near:
        return f"{head}, a cloud model: your text is sent to a cloud service."
    return f"{head} on {'this computer' if here else 'another computer on your network'}."


def _probe_models(profile: Mapping, timeout_s: float) -> tuple[bool, str]:
    """Probe the profile's endpoint for a models listing. False on refusal/timeout.

    Ollama answers /api/tags; OpenAI-compatible servers answer /models. A 404
    on every path means "this server is up but exposes no listing" - treated
    as healthy, because a dead endpoint refuses the connection instead.
    A listing that exists but does not contain the profile's model is *not*
    healthy: a stale server (or a swapped model) must fall back, not answer.
    """
    base = str(profile.get("base_url") or "").rstrip("/")
    if not base:
        return False, "profile has no base_url"
    if not _is_local(base):
        # Remote endpoint: do not spend a turn probing a private host; the
        # client's own error is the honest signal.
        return True, "remote endpoint (not probed)"
    paths = ["/api/tags"] if str(profile.get("stage") or "") == "ollama_native" else []
    paths.append("/models")
    model = str(profile.get("model") or "").strip()
    last_error = ""
    saw_listing = False
    for path in paths:
        url = f"{base}{path}"
        request = urllib.request.Request(url, method="GET", headers={"Accept": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=timeout_s) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            last_error = f"HTTP {exc.code}"
            if exc.code == 404:
                continue  # not this server's listing path; try the next one
            return False, last_error
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"[:200]
            return False, last_error
        try:
            payload = json.loads(raw.decode() or "{}")
        except ValueError:
            last_error = "unparseable models payload"
            continue
        if isinstance(payload, dict) and "data" not in payload and "models" not in payload:
            last_error = "unexpected models payload"
            continue
        saw_listing = True
        entries = payload.get("data") or payload.get("models") or []
        if model and isinstance(entries, list) and entries:
            ids = []
            for entry in entries:
                if isinstance(entry, dict):
                    ids.append(str(entry.get("id") or entry.get("name") or ""))
                else:
                    ids.append(str(entry))
            if ids and model not in ids:
                return False, f"model {model} not listed on this endpoint"
        return True, "ok"
    if saw_listing:
        return True, last_error or "ok"
    # Every path 404'd: the server answered, so it is up (no listing to check).
    return True, "no models listing (assumed up)"


class LlmRouter:
    """Pick the LLM profile for one turn, falling back when the primary is down."""

    def __init__(
        self,
        build: Builder,
        resolve: Resolver,
        *,
        primary: str,
        fallback: str | None = None,
        probe: Probe | None = None,
        clock: Callable[[], float] = time.monotonic,
        logger: Callable[[str], None] | None = None,
        notice: Callable[[str], None] | None = None,
        cache_s: float = DEFAULT_CACHE_S,
        probe_timeout_s: float = DEFAULT_PROBE_TIMEOUT_S,
    ):
        self._build = build
        self._resolve = resolve
        self._primary = primary
        self._fallback = fallback or None
        self._probe = probe or (lambda name: _probe_models(self._resolve(name), probe_timeout_s))
        self._clock = clock
        self._log = logger or (lambda _message: None)
        self._notice = notice or (lambda _message: None)
        self._cache_s = max(0.0, float(cache_s))
        # While serving the fallback, re-check the primary sooner (5 s) so the
        # switch-back happens quickly when it comes up, without probing every
        # turn: the fallback is the cheap path in that state.
        self._degraded_cache_s = 5.0
        self._built: dict[str, object] = {}
        self._health: dict[str, tuple[bool, float, str]] = {}
        self._active = primary
        self._outage: str | None = None
        self.outages = 0
        self.recoveries = 0
        self.fallback_turns = 0

    # -- health ------------------------------------------------------------

    def _healthy(self, name: str, *, force: bool = False) -> tuple[bool, str]:
        now = self._clock()
        cached = self._health.get(name)
        # Degraded (serving the fallback): watch the primary every 5 s, not 30.
        window = self._cache_s
        if self._active != self._primary and name == self._primary:
            window = min(window, self._degraded_cache_s)
        if cached is not None and not force and now - cached[1] < window:
            return cached[0], cached[2]
        try:
            ok, detail = self._probe(name)
        except Exception as exc:  # noqa: BLE001 - a broken probe means "not proven up"
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        ok = bool(ok)
        self._health[name] = (ok, now, detail[:200])
        return ok, detail

    def health(self, name: str | None = None) -> tuple[bool, str]:
        """(ok, detail) for a profile, probing now (no cache)."""
        return self._healthy(name or self._active, force=True)

    def snapshot(self) -> dict:
        return {
            "active_profile": self._active,
            "fallback_profile": self._fallback,
            "outage": self._outage,
            "outages": self.outages,
            "recoveries": self.recoveries,
            "fallback_turns": self.fallback_turns,
            "health": {
                name: {"ok": ok, "age_s": round(max(0.0, self._clock() - at), 1), "detail": detail[:120]}
                for name, (ok, at, detail) in self._health.items()
            },
        }

    # -- switching ---------------------------------------------------------

    def _build_profile(self, name: str) -> object:
        if name not in self._built:
            self._built[name] = self._build(dict(self._resolve(name)))
        return self._built[name]

    def turn(self) -> tuple[object, str]:
        """The (llm, profile_name) to use for the next turn.

        Primary when it answers; the fallback for this turn when it does not.
        Switches back automatically as soon as the primary answers again (the
        cached probe makes that check free within 30 s).
        """
        primary = self._primary
        ok, detail = self._healthy(primary)
        if ok:
            if self._outage is not None:
                self._outage = None
                self.recoveries += 1
                self._log(f"llm: {primary} is answering again; back on the active profile")
            if self._active != primary:
                self._active = primary
                self._log(f"llm: switched back to {primary}")
            return self._build_profile(primary), primary

        # Primary is down (or unprovable right now). Use the fallback for this turn.
        fallback = self._fallback
        if fallback and fallback != primary:
            fallback_ok, fallback_detail = self._healthy(fallback)
            if fallback_ok:
                if self._outage != primary:
                    self._outage = primary
                    self.outages += 1
                    self._log(
                        f"llm: {primary} offline ({detail[:160]}); using fallback "
                        f"{fallback} for this turn"
                    )
                    self._notice(_fallback_notice(fallback, self._resolve(fallback)))
                self.fallback_turns += 1
                self._active = fallback
                return self._build_profile(fallback), fallback
            # Both down: keep the primary so the real error says what is wrong.
            self._log(f"llm: {primary} offline ({detail[:160]}); fallback {fallback} "
                      f"also down ({fallback_detail[:120]})")
            return self._build_profile(primary), primary
        else:
            # No fallback configured: stay on the primary and log once, so the
            # outage is visible but the loop is not flooded.
            if self._outage != primary:
                self._outage = primary
                self.outages += 1
                self._log(f"llm: {primary} offline ({detail[:160]}); no fallback configured")
            return self._build_profile(primary), primary

    def force_refresh(self, name: str | None = None) -> None:
        """Drop the cache (used by a test or an explicit 'retry now')."""
        if name is None:
            self._health.clear()
        else:
            self._health.pop(name, None)


def build_router_from_config(cfg, *, logger=None, notice=None, probe=None, primary=None) -> LlmRouter:
    """Build a router from a JarvisConfig: primary = active_profile, fallback = llm.fallback_profile.

    ``primary`` overrides the configured active profile: an explicit
    ``VoicePipeline.from_config(cfg, llm_profile=...)`` / ``jarvis run --profile``
    must not be silently routed back to the shipped default.
    """
    from . import build_llm  # local import: this module must not pull stages at module load

    return LlmRouter(
        build=build_llm,
        resolve=lambda name: cfg.llm_profile(name),
        primary=primary or cfg.llm_profile()["_name"],
        fallback=cfg.llm_fallback_profile(),
        probe=probe,
        logger=logger,
        notice=notice,
    )