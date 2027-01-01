"""Config loading and validation.

All model names, endpoints, voices and versions live in the YAML file
(config/jarvis.yaml), never in stage code. This module only loads and
validates; it knows nothing about specific models.
"""

import copy
import ipaddress
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from . import i18n, keychain as keychain_mod
from .mail import MailConfigError, parse_mail_accounts
from .voice_models import (
    SARVAM_STT_DEFAULT_MODEL,
    SARVAM_STT_MODELS,
    SARVAM_TTS_DEFAULT_MODEL,
    SARVAM_TTS_MAX_TEXT_CHARS,
    SARVAM_TTS_MODELS,
    SARVAM_TTS_SPEAKERS,
    SARVAM_TTS_SAMPLE_RATES,
)

REQUIRED_SECTIONS = ("pipeline", "wake", "vad", "stt", "llm", "tts")
REQUIRED_STAGES = ("wake", "vad", "stt", "tts")
CALENDAR_BACKENDS = ("apple", "fake")
MEDIA_BACKENDS = ("fal",)
PRICING_MODES = ("per_megapixel", "per_second")
EMAIL_BACKENDS = ("imap", "fake")
BROWSER_BACKENDS = ("fake", "browser_use")
BROWSER_DENY_CATEGORIES = ("banking", "payments", "passwords")
# Security profiles (P3-07 / C-OJ-14). `personal` is today's behavior: the
# capability checks are opt-in. `shared` turns them on with default-deny, so a
# capability not named in security.capabilities.allow is refused.
SECURITY_PROFILES = ("personal", "shared")
SECURITY_DEFAULT_PROFILE = "personal"
SECURITY_CAPABILITIES = ("channels", "teams")
WILDCARD_HOSTS = frozenset({"0.0.0.0", "::", "[::]", "*", "0"})
ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")  # fullmatch: `$` would accept a trailing newline
# Per-user, non-secret override written by `jarvis email setup`. Deep-merged
# over the shipped config so the tracked file stays pristine. `JARVIS_USER_CONFIG`
# points somewhere else (tests use it); `user_config=False` skips it.
USER_CONFIG_PATH = "~/.jarvis/config.yaml"


def _deep_merge(base: dict, extra: dict) -> dict:
    merged = dict(base)
    for key, value in extra.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


class ConfigError(ValueError):
    """Raised when the config file is missing keys or malformed."""


def _require_bool(section: str, key: str, value) -> None:
    if not isinstance(value, bool):
        raise ConfigError(f"{section}.{key} must be true or false")


def _yaml_message(path, exc: Exception) -> str:
    """One clean line for a YAML parse error: file, line, column and the short problem."""
    mark = getattr(exc, "problem_mark", None)
    problem = " ".join(str(getattr(exc, "problem", "") or "bad syntax").split())
    where = f" at line {mark.line + 1}, column {mark.column + 1}" if mark is not None else ""
    return f"invalid YAML in {path}{where}: {problem}"


def strict_bool(value, default: bool = False) -> bool:
    """Parse a config switch fail-closed: only a real True or a clear "true"/"yes"/"on"/"1" string is on.

    ``bool("false")`` is True in Python, so a quoted string must never be passed to ``bool()``.
    """
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in ("true", "yes", "on", "1")
    return False


def _require_number(section: str, key: str, value, minimum: float | None = None) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{section}.{key} must be a number")
    if minimum is not None and float(value) < minimum:
        raise ConfigError(f"{section}.{key} must be >= {minimum}")


def _require_int(
    section: str,
    key: str,
    value,
    minimum: int | None = None,
    maximum: int | None = None,
) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{section}.{key} must be an integer")
    if minimum is not None and value < minimum:
        raise ConfigError(f"{section}.{key} must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise ConfigError(f"{section}.{key} must be <= {maximum}")


def _validate_pricing(section: str, pricing) -> None:
    if not isinstance(pricing, dict):
        raise ConfigError(f"{section} must be a mapping")
    mode = pricing.get("mode")
    if mode not in PRICING_MODES:
        raise ConfigError(f"{section}.mode must be one of {PRICING_MODES}, got {mode!r}")
    if mode == "per_megapixel":
        _require_number(f"{section}.usd_per_mp", "value", pricing.get("usd_per_mp"), 0.000001)
    else:
        tiers = pricing.get("tiers")
        if not isinstance(tiers, list) or not tiers:
            raise ConfigError(f"{section}.tiers must be a non-empty list for per_second pricing")
        for i, tier in enumerate(tiers):
            if not isinstance(tier, dict):
                raise ConfigError(f"{section}.tiers[{i}] must be a mapping")
            _require_number(f"{section}.tiers[{i}].max_height", "value", tier.get("max_height"), 1)
            _require_number(f"{section}.tiers[{i}].usd_per_s", "value", tier.get("usd_per_s"), 0.000001)


def _validate_calendar(cal: dict) -> None:
    if not isinstance(cal, dict):
        raise ConfigError("calendar must be a mapping")
    _require_bool("calendar", "enabled", cal.get("enabled", False))
    backend = cal.get("backend", "apple")
    if backend not in CALENDAR_BACKENDS:
        raise ConfigError(f"calendar.backend must be one of {CALENDAR_BACKENDS}, got {backend!r}")
    if cal.get("read_only", True) is not True:
        raise ConfigError("calendar.read_only must remain true in phase 3.1 (the read interface has no write methods)")
    # P3-13: creating events is a separate opt-in switch, default OFF.
    add_event = cal.get("add_event", False)
    _require_bool("calendar", "add_event", add_event)
    if add_event and not cal.get("enabled", False):
        raise ConfigError("calendar.add_event requires calendar.enabled: true")
    apple = cal.get("apple", {})
    if not isinstance(apple, dict):
        raise ConfigError("calendar.apple must be a mapping")
    _require_bool("calendar.apple", "prompt_for_access", apple.get("prompt_for_access", False))
    cals = apple.get("calendars", [])
    if not isinstance(cals, list) or not all(isinstance(c, str) for c in cals):
        raise ConfigError("calendar.apple.calendars must be a list of calendar names")
    top_calendars = cal.get("calendars", [])
    if not isinstance(top_calendars, list) or not all(
        isinstance(c, str) and c.strip() for c in top_calendars
    ):
        raise ConfigError("calendar.calendars must be a list of non-empty calendar names or ids")
    allowed = [str(c) for c in (*cals, *top_calendars)]
    default = cal.get("default_calendar")
    if default is not None:
        if not isinstance(default, str):
            raise ConfigError("calendar.default_calendar must be a calendar name or id")
        # An empty default means "use the first configured calendar"; a
        # non-empty default must be allowlisted.
        if default.strip() and allowed and default not in allowed:
            raise ConfigError(
                f"calendar.default_calendar {default!r} is not one of calendar.calendars/apple.calendars: {allowed}"
            )
    if "timeout_s" in apple:
        _require_number("calendar.apple", "timeout_s", apple["timeout_s"], 0.1)
    fake = cal.get("fake", {})
    if not isinstance(fake, dict):
        raise ConfigError("calendar.fake must be a mapping")
    fixtures = fake.get("fixtures", [])
    if not isinstance(fixtures, list):
        raise ConfigError("calendar.fake.fixtures must be a list")
    for i, row in enumerate(fixtures):
        if not isinstance(row, dict) or "start" not in row or "end" not in row:
            raise ConfigError(f"calendar.fake.fixtures[{i}] needs start and end ISO datetimes")


def _validate_media(media: dict) -> None:
    if not isinstance(media, dict):
        raise ConfigError("media must be a mapping")
    _require_bool("media", "enabled", media.get("enabled", False))
    backend = media.get("backend", "fal")
    if backend not in MEDIA_BACKENDS:
        raise ConfigError(f"media.backend must be one of {MEDIA_BACKENDS}, got {backend!r}")
    caps = media.get("caps", {})
    if not isinstance(caps, dict):
        raise ConfigError("media.caps must be a mapping")
    _require_number("media.caps", "monthly_usd", caps.get("monthly_usd"), 0.01)
    _require_number("media.caps", "alert_fraction", caps.get("alert_fraction", 0.8), 0.01)
    if float(caps.get("alert_fraction", 0.8)) > 1:
        raise ConfigError("media.caps.alert_fraction must be <= 1")
    per = caps.get("per_request_usd", {})
    if not isinstance(per, dict):
        raise ConfigError("media.caps.per_request_usd must be a mapping of kind -> USD")
    for kind in ("image", "video"):
        if kind not in per:
            raise ConfigError(f"media.caps.per_request_usd.{kind} is required")
        _require_number(f"media.caps.per_request_usd.{kind}", "value", per[kind], 0.0)
    fal = media.get("fal", {})
    if not isinstance(fal, dict):
        raise ConfigError("media.fal must be a mapping")
    image = fal.get("image", {})
    if not isinstance(image, dict) or not image.get("endpoint"):
        raise ConfigError("media.fal.image.endpoint is required")
    if not image.get("model"):
        raise ConfigError("media.fal.image.model is required")
    _validate_pricing("media.fal.image.pricing", image.get("pricing", {}))
    video = fal.get("video", {})
    if not isinstance(video, dict):
        raise ConfigError("media.fal.video must be a mapping")
    _require_bool("media.fal.video", "enabled", video.get("enabled", False))
    if video.get("enabled", False) and not video.get("endpoint"):
        raise ConfigError("media.fal.video.endpoint is required when video is enabled")
    if video.get("enabled", False):
        _validate_pricing("media.fal.video.pricing", video.get("pricing", {}))


def _validate_email(email_cfg: dict) -> None:
    """Email is read-only by construction; credentials never live in config."""
    if not isinstance(email_cfg, dict):
        raise ConfigError("email must be a mapping")
    _require_bool("email", "enabled", email_cfg.get("enabled", False))
    backend = email_cfg.get("backend", "fake")
    if backend not in EMAIL_BACKENDS:
        raise ConfigError(f"email.backend must be one of {EMAIL_BACKENDS}, got {backend!r}")
    _require_int("email", "limit", email_cfg.get("limit", 10), 1, 50)
    _require_int("email", "body_char_limit", email_cfg.get("body_char_limit", 4000), 1)
    _require_int(
        "email", "attachment_metadata_limit",
        email_cfg.get("attachment_metadata_limit", 20), 0,
    )
    imap = email_cfg.get("imap", {})
    if not isinstance(imap, dict):
        raise ConfigError("email.imap must be a mapping")
    for forbidden in ("password", "pass", "secret", "token", "api_key"):
        if forbidden in email_cfg:
            raise ConfigError(
                f"email.{forbidden} must not be stored in config; put the app "
                f"password in the environment variable named by email.imap.password_env"
            )
        if forbidden in imap:
            raise ConfigError(
                f"email.imap.{forbidden} must not be stored in config; put the app "
                f"password in the environment variable named by email.imap.password_env"
            )
    password_env = imap.get("password_env", "JARVIS_EMAIL_PASSWORD")
    if not isinstance(password_env, str) or not ENV_NAME.fullmatch(password_env):
        raise ConfigError(
            "email.imap.password_env must be the NAME of an environment variable "
            "(e.g. JARVIS_EMAIL_PASSWORD), not the password itself"
        )
    _require_int("email.imap", "port", imap.get("port", 993), 1, 65535)
    if "timeout_s" in imap:
        _require_number("email.imap", "timeout_s", imap["timeout_s"], 0.1)
    for key in ("host", "username", "mailbox"):
        if key in imap and not isinstance(imap[key], str):
            raise ConfigError(f"email.imap.{key} must be a string")
    if email_cfg.get("accounts"):
        try:
            parse_mail_accounts(email_cfg)
        except MailConfigError as exc:
            raise ConfigError(str(exc)) from exc
    elif email_cfg.get("enabled", False) and backend == "imap":
        for key in ("host", "username"):
            if not str(imap.get(key) or "").strip():
                raise ConfigError(
                    f"email.imap.{key} is required when email.enabled and backend: imap"
                )
    fake = email_cfg.get("fake", {})
    if not isinstance(fake, dict):
        raise ConfigError("email.fake must be a mapping")
    fixtures = fake.get("fixtures", [])
    if not isinstance(fixtures, list):
        raise ConfigError("email.fake.fixtures must be a list")
    for i, row in enumerate(fixtures):
        if not isinstance(row, dict):
            raise ConfigError(f"email.fake.fixtures[{i}] must be a mapping")
        if "uid" not in row:
            raise ConfigError(f"email.fake.fixtures[{i}] needs a uid")


def _validate_browser(browser_cfg: dict) -> None:
    """Browser is disabled by default; guardrails are enforced in code."""
    if not isinstance(browser_cfg, dict):
        raise ConfigError("browser must be a mapping")
    _require_bool("browser", "enabled", browser_cfg.get("enabled", False))
    _require_bool("browser", "dry_run", browser_cfg.get("dry_run", True))
    backend = browser_cfg.get("backend", "fake")
    if backend not in BROWSER_BACKENDS:
        raise ConfigError(f"browser.backend must be one of {BROWSER_BACKENDS}, got {backend!r}")
    for key, default in (("profile_dir", "~/.jarvis/browser/profile"), ("audit_log", "~/.jarvis/browser/audit.jsonl")):
        value = browser_cfg.get(key, default)
        if not isinstance(value, str) or not value.strip():
            raise ConfigError(f"browser.{key} must be a non-empty path string")
    _require_int("browser", "max_steps", browser_cfg.get("max_steps", 20), 1)
    _require_int("browser", "max_pages", browser_cfg.get("max_pages", 10), 1)
    _require_number("browser", "max_duration_s", browser_cfg.get("max_duration_s", 300), 0.1)
    _require_int("browser", "text_char_limit", browser_cfg.get("text_char_limit", 4000), 1)
    _require_bool("browser", "headless", browser_cfg.get("headless", True))
    if "timeout_s" in browser_cfg:
        _require_number("browser", "timeout_s", browser_cfg["timeout_s"], 1)
    if "max_text_chars" in browser_cfg:
        _require_int("browser", "max_text_chars", browser_cfg["max_text_chars"], 1000)
    if "max_links" in browser_cfg:
        _require_int("browser", "max_links", browser_cfg["max_links"], 0)
    if "chrome_path" in browser_cfg and browser_cfg["chrome_path"] is not None:
        if not isinstance(browser_cfg["chrome_path"], str):
            raise ConfigError("browser.chrome_path must be a path string or null")
    if "approval_ttl_s" in browser_cfg:
        _require_number("browser", "approval_ttl_s", browser_cfg["approval_ttl_s"], 1)
    for key in ("allowed_domains", "denied_domains"):
        domains = browser_cfg.get(key, [])
        if not isinstance(domains, list) or not all(isinstance(d, str) and d.strip() for d in domains):
            raise ConfigError(f"browser.{key} must be a list of non-empty hostnames")
    categories = browser_cfg.get("deny_categories", list(BROWSER_DENY_CATEGORIES))
    if not isinstance(categories, list) or not all(isinstance(c, str) for c in categories):
        raise ConfigError("browser.deny_categories must be a list of category names")
    unknown = [c for c in categories if c not in BROWSER_DENY_CATEGORIES]
    if unknown:
        raise ConfigError(
            f"browser.deny_categories has unknown {unknown!r}; "
            f"known: {list(BROWSER_DENY_CATEGORIES)}"
        )
    if not categories:
        raise ConfigError(
            "browser.deny_categories must not be empty; sensitive-category denial "
            "cannot be disabled in phase 3.2"
        )
    fake = browser_cfg.get("fake", {})
    if not isinstance(fake, dict):
        raise ConfigError("browser.fake must be a mapping")
    pages = fake.get("pages", {})
    if not isinstance(pages, dict):
        raise ConfigError("browser.fake.pages must be a mapping of url -> page")
    for url, page in pages.items():
        if not isinstance(url, str) or not url.startswith(("http://", "https://")):
            raise ConfigError(f"browser.fake.pages key must be an http(s) URL, got {url!r}")
        if not isinstance(page, dict):
            raise ConfigError(f"browser.fake.pages[{url!r}] must be a mapping")
        if "text" in page and not isinstance(page["text"], str):
            raise ConfigError(f"browser.fake.pages[{url!r}].text must be a string")
        links = page.get("links", [])
        if not isinstance(links, list):
            raise ConfigError(f"browser.fake.pages[{url!r}].links must be a list")


def _apply_safety_runtime(raw: dict) -> None:
    """Push the ``killswitch:`` and ``egress:`` sections into the running process (row 2385). Never raises."""
    try:
        from . import egress, killswitch

        egress.configure(raw)
        killswitch.get_killswitch().configure(raw)
    except Exception:  # noqa: BLE001 - safety plumbing must not stop the app from loading its config
        pass
    try:
        from . import freshness

        freshness.configure(raw)  # row 2417: freshness.max_age_minutes drives the footer and the prompt rule
    except Exception:  # noqa: BLE001
        pass


def _validate_killswitch(section: dict) -> None:
    """Esc-twice kill switch and the one-acting-agent lock (row 2385)."""
    if not isinstance(section, dict):
        raise ConfigError("killswitch must be a mapping")
    _require_bool("killswitch", "enabled", section.get("enabled", True))
    window = section.get("window_s", 1.5)
    _require_number("killswitch", "window_s", window, 0.2)
    if float(window) > 5:
        raise ConfigError("killswitch.window_s must be <= 5")
    _require_number("killswitch", "acting_wait_s", section.get("acting_wait_s", 1.0), 0)
    _require_number("killswitch", "acting_max_hold_s", section.get("acting_max_hold_s", 120), 1)


def _validate_egress(section: dict) -> None:
    """Record of outward network calls (row 2385)."""
    if not isinstance(section, dict):
        raise ConfigError("egress must be a mapping")
    _require_bool("egress", "enabled", section.get("enabled", True))
    _require_bool("egress", "persist", section.get("persist", False))
    _require_int("egress", "cap", section.get("cap", 500), 10, 5000)
    path = section.get("persist_path", "~/.jarvis/egress.jsonl")
    if not isinstance(path, str) or not path.strip():
        raise ConfigError("egress.persist_path must be a non-empty path string")
    hosts = section.get("allow_private_hosts", [])
    if not isinstance(hosts, list) or not all(isinstance(h, str) and h.strip() for h in hosts):
        raise ConfigError("egress.allow_private_hosts must be a list of host names")


# ---------------------------------------------------------------- security profiles
# P3-07 / C-OJ-14: `personal` and `shared` security profile presets. A profile
# is a capability policy, not a secret store: `shared` is default-deny for
# channels and teams, and it never lets the phone dashboard bind a wildcard.


def security_cfg(raw: dict) -> dict:
    """The ``security:`` block with profile defaults applied.

    ``personal`` (the default) keeps today's behavior: capability checks are
    opt-in, so ``enabled`` and ``default_deny`` both default to false.
    ``shared`` turns the checks on with default-deny: a capability is refused
    unless it is named in ``security.capabilities.allow``. An explicit
    ``enabled: false`` or ``default_deny: false`` is a deliberate opt-out.
    """
    section = raw.get("security") if isinstance(raw, dict) else None
    section = {} if section is None else section
    if not isinstance(section, dict):
        raise ConfigError("security must be a mapping")
    profile = str(section.get("profile") or SECURITY_DEFAULT_PROFILE).strip().lower()
    if profile not in SECURITY_PROFILES:
        raise ConfigError(
            f"security.profile must be one of {SECURITY_PROFILES}, got {profile!r} "
            "(the OpenJarvis 'server' profile is not supported)"
        )
    capabilities = section.get("capabilities")
    capabilities = {} if capabilities is None else capabilities
    if not isinstance(capabilities, dict):
        raise ConfigError("security.capabilities must be a mapping")
    shared = profile == "shared"
    for key, default in (("enabled", shared), ("default_deny", shared)):
        value = capabilities.get(key, default)
        if value is None:
            value = default
        if not isinstance(value, bool):
            raise ConfigError(f"security.capabilities.{key} must be true or false")
    allow = capabilities.get("allow") or []
    if not isinstance(allow, list) or not all(
        isinstance(name, str) and name.strip() for name in allow
    ):
        raise ConfigError("security.capabilities.allow must be a list of capability names")
    allow = [name.strip() for name in allow]
    unknown = [name for name in allow if name not in SECURITY_CAPABILITIES]
    if unknown:
        raise ConfigError(
            f"security.capabilities.allow has unknown {unknown!r}; "
            f"known: {list(SECURITY_CAPABILITIES)}"
        )
    return {
        "profile": profile,
        "capabilities": {
            "enabled": capabilities.get("enabled", shared) is True,
            "default_deny": capabilities.get("default_deny", shared) is True,
            "allow": list(dict.fromkeys(allow)),
        },
    }


def _wildcard_host(value) -> bool:
    """True for `0.0.0.0`, `::`, `*`, `0`, `[::]` and any unspecified address."""
    text = str(value or "").strip()
    if not text:
        return False
    if text.lower() in WILDCARD_HOSTS:
        return True
    try:
        return ipaddress.ip_address(text.strip("[]")).is_unspecified
    except ValueError:
        return False


def _enforce_security_profile(raw: dict) -> None:
    """Refuse a ``shared`` config that would open a channel, team or wildcard bind.

    Channels are the app's remote text surface and teams run allowlisted
    desktop actions; in a shared profile both stay denied until the user names
    the capability explicitly. Enabling a channel also needs an explicit
    ``allowed_chat_ids`` list because an empty list already denies everyone -
    an enabled-but-empty channel is a misconfiguration, not a safe default.
    """
    security = security_cfg(raw)
    if security["profile"] != "shared":
        return
    capabilities = security["capabilities"]
    if capabilities["enabled"] and capabilities["default_deny"]:
        granted = set(capabilities["allow"])
    else:
        granted = set(SECURITY_CAPABILITIES)  # explicit opt-out of the checks

    channels = raw.get("channels")
    channels = {} if channels is None else channels
    if not isinstance(channels, dict):
        raise ConfigError("channels must be a mapping")
    for name, section in channels.items():
        if not isinstance(section, dict):
            raise ConfigError(f"channels.{name} must be a mapping")
        enabled = section.get("enabled", False)
        if not isinstance(enabled, bool):
            raise ConfigError(f"channels.{name}.enabled must be true or false")
        for key in ("allowed_chat_ids", "allowed_sender_ids"):
            values = section.get(key) or []
            if not isinstance(values, (list, tuple)) or not all(
                isinstance(value, (str, int)) and not isinstance(value, bool)
                for value in values
            ):
                raise ConfigError(
                    f"channels.{name}.{key} must be a list of chat/sender ids"
                )
        if not enabled:
            continue
        if "channels" not in granted:
            raise ConfigError(
                "security.profile 'shared' denies channels by default; add "
                "'channels' to security.capabilities.allow to enable one"
            )
        if not (section.get("allowed_chat_ids") or []):
            raise ConfigError(
                f"security.profile 'shared': channels.{name}.enabled needs "
                "explicit allowed_chat_ids (an empty list denies everyone)"
            )

    teams = raw.get("teams")
    teams = {} if teams is None else teams
    if not isinstance(teams, dict):
        raise ConfigError("teams must be a mapping")
    if teams.get("enabled", False) is True and "teams" not in granted:
        raise ConfigError(
            "security.profile 'shared' denies teams by default; add 'teams' to "
            "security.capabilities.allow to enable team tasks"
        )

    phone = raw.get("phone")
    phone = {} if phone is None else phone
    if not isinstance(phone, dict):
        raise ConfigError("phone must be a mapping")
    if phone.get("allow_lan", False) is True:
        raise ConfigError(
            "security.profile 'shared' keeps the phone dashboard off the LAN; "
            "phone.allow_lan must stay false (use the personal profile if LAN "
            "access is required)"
        )
    for key in ("bind_host", "advertise_host"):
        if _wildcard_host(phone.get(key)):
            raise ConfigError(
                f"security.profile 'shared' never binds a wildcard address; "
                f"phone.{key} must be one explicit address"
            )


def _validate_teams(section: dict) -> None:
    """The optional ``teams:`` block (P3-07): only the on/off switch is config."""
    if not isinstance(section, dict):
        raise ConfigError("teams must be a mapping")
    _require_bool("teams", "enabled", section.get("enabled", False))


def voice_selection_cfg(raw: dict) -> dict:
    """The voice-selection block with defaults applied (a copy; raw untouched)."""
    voice = raw.get("voice_selection") or {}
    if not isinstance(voice, dict):
        raise ConfigError("voice_selection must be a mapping")
    sarvam = dict(voice.get("sarvam") or {})
    if not isinstance(sarvam, dict):
        raise ConfigError("voice_selection.sarvam must be a mapping")
    tts = dict(sarvam.get("tts") or {})
    stt = dict(sarvam.get("stt") or {})
    pricing = dict(sarvam.get("pricing") or {})
    caps = dict(sarvam.get("caps") or {})
    return {
        "provider": str(voice.get("provider") or "kokoro"),
        "sarvam": {
            "enabled": bool(sarvam.get("enabled", True)),
            "api_key_env": str(sarvam.get("api_key_env") or "SARVAM_API_KEY"),
            "language": str(sarvam.get("language") or "en"),
            "tts": {
                "model": str(tts.get("model") or SARVAM_TTS_DEFAULT_MODEL),
                "persona": str(tts.get("persona") or "ritu"),
                "sample_rate": int(tts.get("sample_rate") or 22050),
                "max_text_chars": int(tts.get("max_text_chars") or SARVAM_TTS_MAX_TEXT_CHARS),
            },
            "stt": {
                "model": str(stt.get("model") or SARVAM_STT_DEFAULT_MODEL),
                "language": stt.get("language", "en"),
            },
            "pricing": {
                "usd_per_million_chars": float(
                    pricing.get("usd_per_million_chars") or 0.0
                )
            },
            "caps": {
                "enabled": bool(caps.get("enabled", True)),
                "per_request_usd": float(caps.get("per_request_usd") or 0.05),
                "monthly_usd": float(caps.get("monthly_usd") or 5.0),
                "alert_fraction": float(caps.get("alert_fraction") or 0.8),
            },
            "usage_log": str(
                sarvam.get("usage_log") or "~/.jarvis/voice/sarvam_usage.jsonl"
            ),
        },
    }


def sarvam_key_available(raw: dict, keychain_backend=None) -> bool:
    """True when the Sarvam key is reachable - env var or macOS Keychain.

    The single source of truth for "Sarvam can run right now": the Settings
    row disables the provider and the Preview button with the same answer,
    the showcase lists Sarvam disabled, and the pipeline falls back to
    Kokoro. Never raises (a Keychain hiccup reads as "no key").
    """
    try:
        api_env = str(
            ((voice_selection_cfg(raw).get("sarvam") or {}).get("api_key_env"))
            or "SARVAM_API_KEY"
        )
    except Exception:  # noqa: BLE001 - a malformed config still answers false
        api_env = "SARVAM_API_KEY"
    try:  # env, Keychain or project .env: the one resolver (row 2397)
        return bool(keychain_mod.key_available(api_env, keychain_backend))
    except Exception:  # noqa: BLE001 - never let the check crash a panel
        return False


def effective_tts_provider(raw: dict, keychain_backend=None) -> str:
    """The TTS engine that will actually run for this config.

    Sarvam can only spend with a key in the environment or the Keychain. When
    it is selected (or its stage is chosen) without one, the pipeline falls
    back to Kokoro - local and free - instead of failing on the first spoken
    reply. Returning the engine that is real keeps the UI honest: the
    active-model line shows Kokoro (and warns that Sarvam is selected), while
    a configured key still selects Sarvam.
    """
    try:
        voice = voice_selection_cfg(raw)
    except Exception:  # noqa: BLE001 - missing/invalid voice_selection: default
        voice = {"provider": "kokoro", "sarvam": {"api_key_env": "SARVAM_API_KEY"}}
    stage = str(
        ((raw.get("pipeline") or {}).get("stages") or {}).get("tts")
        or voice.get("provider")
        or "kokoro"
    )
    if stage == "sarvam" and not sarvam_key_available(raw, keychain_backend):
        return "kokoro"
    return stage


def sarvam_tts_cfg(raw: dict) -> dict:
    """Flat TTS config for the Sarvam adapter (model, voice, caps, key ref)."""
    sarvam = voice_selection_cfg(raw)["sarvam"]
    tts = sarvam["tts"]
    return {
        "model": tts["model"],
        "persona": tts["persona"],
        "api_key_env": sarvam["api_key_env"],
        "language": sarvam["language"],
        "sample_rate": tts["sample_rate"],
        "max_text_chars": tts["max_text_chars"],
        "price_usd_per_million_chars": sarvam["pricing"]["usd_per_million_chars"],
        "caps": dict(sarvam["caps"]),
        "usage_log": sarvam["usage_log"],
        "enabled": sarvam["enabled"],
    }


def sarvam_stt_cfg(raw: dict) -> dict:
    """Flat STT config for the Sarvam adapter."""
    sarvam = voice_selection_cfg(raw)["sarvam"]
    stt = sarvam["stt"]
    return {
        "model": stt["model"],
        "language": stt["language"],
        "api_key_env": sarvam["api_key_env"],
        "sample_rate": 16000,
        "price_usd_per_million_chars": sarvam["pricing"]["usd_per_million_chars"],
        "caps": dict(sarvam["caps"]),
        "usage_log": sarvam["usage_log"],
        "enabled": sarvam["enabled"],
    }


def wake_mode(raw: dict) -> str:
    """The selected wake mode: explicit `wake.mode`, else derived.

    Derivations preserve the shipped behavior: wake_word.enabled true ->
    openwakeword ("hey jarvis"), false -> push_to_talk. An explicit
    pipeline.stages.wake: openwakeword still resolves to openwakeword (and
    build_wake raises a ConfigError when the engine is disabled).
    """
    wake = raw.get("wake") or {}
    if not isinstance(wake, dict):
        raise ConfigError("wake must be a mapping")
    mode = str(wake.get("mode") or "").strip()
    if mode:
        return mode
    if isinstance((wake.get("wake_word") or {}).get("enabled"), bool) and (
        wake["wake_word"]["enabled"]
    ):
        return "openwakeword"
    stages = (raw.get("pipeline") or {}).get("stages") or {}
    if isinstance(stages, dict) and stages.get("wake") == "openwakeword":
        return "openwakeword"
    return "push_to_talk"


def name_wake_cfg(raw: dict) -> dict:
    """Name-wake settings with the assistant name filled in from app.name."""
    wake = raw.get("wake") or {}
    block = dict(wake.get("name") or {})
    if not isinstance(block, dict):
        raise ConfigError("wake.name must be a mapping")
    block.setdefault("always_listen", True)
    block.setdefault("sensitivity", 0.6)
    block.setdefault("window_s", 3.0)
    block.setdefault("max_windows", 20)
    block.setdefault("match_position", "start")
    block.setdefault("alternate_wake_word", "hey jarvis")
    block["name"] = assistant_name(raw)
    return block


def _validate_wake(wake: dict) -> None:
    """Validate the wake section, including the optional name-wake block."""
    if not isinstance(wake, dict):
        raise ConfigError("wake must be a mapping")
    mode = str(wake.get("mode") or "").strip()
    if mode not in ("", "openwakeword", "name", "push_to_talk"):
        raise ConfigError(
            f"wake.mode must be one of '', 'openwakeword', 'name', "
            f"'push_to_talk', got {mode!r}"
        )
    wake_word = wake.get("wake_word") or {}
    if not isinstance(wake_word, dict):
        raise ConfigError("wake.wake_word must be a mapping")
    if mode == "openwakeword" and wake_word.get("enabled") is not True:
        raise ConfigError(
            "wake.mode 'openwakeword' requires wake.wake_word.enabled: true"
        )
    name = wake.get("name") or {}
    if not isinstance(name, dict):
        raise ConfigError("wake.name must be a mapping")
    sensitivity = name.get("sensitivity", 0.6)
    if isinstance(sensitivity, bool) or not isinstance(sensitivity, (int, float)):
        raise ConfigError("wake.name.sensitivity must be a number")
    if not 0.2 <= float(sensitivity) <= 1.0:
        raise ConfigError("wake.name.sensitivity must be between 0.2 and 1.0")
    _require_bool("wake.name", "always_listen", name.get("always_listen", True))
    window = name.get("window_s", 3.0)
    if isinstance(window, bool) or not isinstance(window, (int, float)):
        raise ConfigError("wake.name.window_s must be a number")
    if not 0.5 <= float(window) <= 10.0:
        raise ConfigError("wake.name.window_s must be between 0.5 and 10.0")
    max_windows = name.get("max_windows", 20)
    if isinstance(max_windows, bool) or not isinstance(max_windows, int):
        raise ConfigError("wake.name.max_windows must be an integer")
    if not 1 <= max_windows <= 200:
        raise ConfigError("wake.name.max_windows must be between 1 and 200")
    position = str(name.get("match_position", "start")).strip()
    if position not in ("start", "any"):
        raise ConfigError("wake.name.match_position must be 'start' or 'any'")
    alternate = name.get("alternate_wake_word", "hey jarvis")
    if not isinstance(alternate, str):
        raise ConfigError("wake.name.alternate_wake_word must be a string")


def _validate_voice_selection(voice: dict) -> None:
    """Validate the voice selection block (Kokoro vs Sarvam)."""
    if not isinstance(voice, dict):
        raise ConfigError("voice must be a mapping")
    provider = str(voice.get("provider", "kokoro")).strip()
    if provider not in ("kokoro", "sarvam"):
        raise ConfigError(
            f"voice.provider must be 'kokoro' or 'sarvam', got {provider!r}"
        )
    sarvam = voice.get("sarvam") or {}
    if not isinstance(sarvam, dict):
        raise ConfigError("voice.sarvam must be a mapping")
    _require_bool("voice.sarvam", "enabled", sarvam.get("enabled", True))
    api_env = sarvam.get("api_key_env", "SARVAM_API_KEY")
    if not isinstance(api_env, str) or not ENV_NAME.fullmatch(api_env):
        raise ConfigError(
            "voice.sarvam.api_key_env must be the NAME of an environment "
            f"variable (e.g. SARVAM_API_KEY), not the key itself: {api_env!r}"
        )
    language = str(sarvam.get("language", "en")).strip()
    if language not in ("en", "hi"):
        raise ConfigError("voice.sarvam.language must be 'en' or 'hi'")
    tts = sarvam.get("tts") or {}
    stt = sarvam.get("stt") or {}
    for label, section in (("voice.sarvam.tts", tts), ("voice.sarvam.stt", stt)):
        if not isinstance(section, dict):
            raise ConfigError(f"{label} must be a mapping")
    tts_model = tts.get("model") or SARVAM_TTS_DEFAULT_MODEL
    persona = tts.get("persona")
    if "model" in tts and not str(tts.get("model") or "").strip():
        raise ConfigError("voice.sarvam.tts.model is required")
    if not isinstance(tts_model, str) or not tts_model.strip():
        raise ConfigError("voice.sarvam.tts.model is required")
    if tts_model not in SARVAM_TTS_MODELS:
        raise ConfigError(
            f"voice.sarvam.tts.model must be one of {', '.join(SARVAM_TTS_MODELS)}; "
            f"{tts_model!r} is not a Bulbul model the API accepts "
            "(bulbul:v1/v2 are not in the model enum)"
        )
    if not isinstance(persona, str) or not persona.strip():
        raise ConfigError("voice.sarvam.tts.persona is required (a Sarvam speaker id)")
    speakers = SARVAM_TTS_SPEAKERS.get(tts_model)
    if speakers is not None and persona not in speakers:
        raise ConfigError(
            f"voice.sarvam.tts.persona {persona!r} is not a speaker for "
            f"{tts_model}; the API returns the valid list on a 400 "
            f"(e.g. {next(iter(speakers))})"
        )
    _require_number("voice.sarvam.tts", "sample_rate", tts.get("sample_rate", 22050), 8000)
    if int(tts.get("sample_rate") or 22050) not in SARVAM_TTS_SAMPLE_RATES:
        raise ConfigError(
            "voice.sarvam.tts.sample_rate must be one of "
            + "/".join(str(rate) for rate in SARVAM_TTS_SAMPLE_RATES)
        )
    _require_int("voice.sarvam.tts", "max_text_chars", tts.get("max_text_chars", 2500), 1)
    if int(tts.get("max_text_chars") or 2500) > SARVAM_TTS_MAX_TEXT_CHARS:
        raise ConfigError(
            f"voice.sarvam.tts.max_text_chars is {tts.get('max_text_chars')}; "
            f"Bulbul accepts at most {SARVAM_TTS_MAX_TEXT_CHARS} characters "
            "per request"
        )
    stt_model = stt.get("model") or SARVAM_STT_DEFAULT_MODEL
    if "model" in stt and not str(stt.get("model") or "").strip():
        raise ConfigError("voice.sarvam.stt.model is required")
    if not isinstance(stt_model, str) or not stt_model.strip():
        raise ConfigError("voice.sarvam.stt.model is required")
    if stt_model not in SARVAM_STT_MODELS:
        raise ConfigError(
            f"voice.sarvam.stt.model must be one of {', '.join(SARVAM_STT_MODELS)}; "
            f"{stt_model!r} is not a Saaras model the API accepts "
            "(e.g. 'sarvam-medium' is not a model id)"
        )
    stt_language = stt.get("language", "en")
    if stt_language is not None and not isinstance(stt_language, str):
        raise ConfigError("voice.sarvam.stt.language must be a language code or null")
    pricing = sarvam.get("pricing") or {}
    if not isinstance(pricing, dict):
        raise ConfigError("voice.sarvam.pricing must be a mapping")
    _require_number(
        "voice.sarvam.pricing",
        "usd_per_million_chars",
        pricing.get("usd_per_million_chars", 0.0),
        0.0,
    )
    caps = sarvam.get("caps") or {}
    if not isinstance(caps, dict):
        raise ConfigError("voice.sarvam.caps must be a mapping")
    _require_bool("voice.sarvam.caps", "enabled", caps.get("enabled", True))
    _require_number("voice.sarvam.caps", "per_request_usd", caps.get("per_request_usd", 0.05), 0.0)
    _require_number("voice.sarvam.caps", "monthly_usd", caps.get("monthly_usd", 5.0), 0.01)
    alert = float(caps.get("alert_fraction", 0.8))
    if not 0 < alert <= 1:
        raise ConfigError("voice.sarvam.caps.alert_fraction must be between 0 and 1")
    usage_log = sarvam.get("usage_log", "~/.jarvis/voice/sarvam_usage.jsonl")
    if not isinstance(usage_log, str) or not usage_log.strip():
        raise ConfigError("voice.sarvam.usage_log must be a path string")
    if provider == "sarvam" and sarvam.get("enabled", True) is not True:
        raise ConfigError(
            "voice.provider is 'sarvam' but voice.sarvam.enabled is false; "
            "set voice.provider to 'kokoro' or enable voice.sarvam"
        )


def ensure_private_file(path: "Path | str") -> None:
    """Make sure ``path`` exists and is owner-only (0600), creating it if needed.

    The three local databases hold personal text. A new one is created 0600 (not
    the umask's 0644) and an older one is tightened when it is opened (N-5).
    """
    text = str(path).strip()
    if text in ("", ":memory:") or text.startswith("file:"):
        return  # in-memory / URI databases are not files: leave them alone
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        os.close(os.open(path, os.O_CREAT | os.O_RDWR, 0o600))
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass  # not ours to change (read-only mount): opening it will still work


def assistant_name(raw: dict) -> str:
    """The user's assistant name, defaulted and never blank.

    Single source of truth for "what is the assistant called" so the Qt UI,
    the CLI and the LLM system prompt cannot drift apart.
    """
    app = raw.get("app") if isinstance(raw, dict) else None
    name = app.get("name") if isinstance(app, dict) else None
    text = str(name or "").strip()
    return text or "Jarvis"


def _validate_app(app: dict) -> None:
    """Validate the `app` section (name first: it is user-facing text)."""
    if not isinstance(app, dict):
        raise ConfigError("app must be a mapping")
    name = app.get("name", "Jarvis")
    if not isinstance(name, str):
        raise ConfigError("app.name must be a string")
    name = name.strip()
    if not name:
        raise ConfigError("app.name cannot be empty")
    if len(name) > 40:
        raise ConfigError(f"app.name must be at most 40 characters (got {len(name)})")
    if any(ch in name for ch in "\r\n\t"):
        raise ConfigError("app.name must be a single line (no line breaks)")
    theme = app.get("theme")
    if theme is not None and theme not in ("dark", "light", "system"):
        raise ConfigError("app.theme must be 'dark', 'light' or 'system'")
    # Row 2510: barge-in switch. Absent = on (the shipped default).
    _require_bool("app", "barge_in", app.get("barge_in", True))
    if name != app.get("name"):
        app["name"] = name  # normalised value; the UI shows what will be used


@dataclass
class JarvisConfig:
    raw: dict
    path: Path | None = None

    @classmethod
    def load(cls, path: str | Path, user_config: bool = True) -> "JarvisConfig":
        p = Path(path)
        if not p.exists():
            raise ConfigError(f"config file not found: {p}")
        try:
            raw = yaml.safe_load(p.read_text())
        except yaml.YAMLError as e:
            raise ConfigError(_yaml_message(p, e)) from e
        override = Path(os.environ.get("JARVIS_USER_CONFIG") or USER_CONFIG_PATH).expanduser()
        if user_config and override.exists():
            try:
                same_file = override.resolve() == p.resolve()
            except OSError:
                same_file = False
            if not same_file:
                try:
                    extra = yaml.safe_load(override.read_text())
                except yaml.YAMLError as e:
                    raise ConfigError(_yaml_message(override, e)) from e
                if isinstance(extra, dict) and isinstance(raw, dict):
                    raw = _deep_merge(raw, extra)
        cfg = cls.from_dict(raw, p)
        _apply_safety_runtime(cfg.raw)
        return cfg

    @classmethod
    def from_dict(cls, raw, path: Path | None = None) -> "JarvisConfig":
        if not isinstance(raw, dict):
            raise ConfigError("config root must be a mapping")
        # app.language drives STT/TTS/reply language; apply it to a copy so the
        # caller's dict is untouched and every consumer sees the same values.
        raw = i18n.apply_language(copy.deepcopy(raw))
        # The shipped prompt says "You are {assistant_name}"; a renamed app
        # must not keep instructing the model to answer as Jarvis.
        name = assistant_name(raw)
        llm = raw.get("llm")
        if isinstance(llm, dict) and "{assistant_name}" in str(llm.get("system_prompt") or ""):
            llm["system_prompt"] = str(llm["system_prompt"]).replace("{assistant_name}", name)
        for section in REQUIRED_SECTIONS:
            if section not in raw:
                raise ConfigError(f"missing config section: {section!r}")
            if not isinstance(raw[section], dict):
                raise ConfigError(f"config section {section!r} must be a mapping")
        stages = raw["pipeline"].get("stages")
        if not isinstance(stages, dict):
            raise ConfigError("pipeline.stages must be a mapping of stage -> name")
        for stage in REQUIRED_STAGES:
            if stage not in stages:
                raise ConfigError(f"pipeline.stages missing stage: {stage!r}")
        profiles = raw["llm"].get("profiles")
        if not isinstance(profiles, dict) or not profiles:
            raise ConfigError("llm.profiles must be a non-empty mapping")
        for profile_name, profile in profiles.items():
            if not isinstance(profile, dict):
                raise ConfigError(
                    f"llm profile {profile_name!r} must be a mapping with stage, base_url and model"
                )
            if "stage" not in profile or "base_url" not in profile or "model" not in profile:
                raise ConfigError(f"llm profile {profile_name!r} needs stage, base_url and model")
        if "app" in raw:
            _validate_app(raw["app"])
        if "calendar" in raw:
            _validate_calendar(raw["calendar"])
        if "media" in raw:
            _validate_media(raw["media"])
        if "email" in raw:
            _validate_email(raw["email"])
        if "browser" in raw:
            _validate_browser(raw["browser"])
        if "app_notes" in raw:
            from .app_notes import AppNotesError, validate_section as _validate_app_notes

            try:
                _validate_app_notes(raw["app_notes"])
            except AppNotesError as exc:
                raise ConfigError(str(exc)) from exc
        if "killswitch" in raw:
            _validate_killswitch(raw["killswitch"])
        if "egress" in raw:
            _validate_egress(raw["egress"])
        if "voice_selection" in raw:
            _validate_voice_selection(raw["voice_selection"])
            voice = raw.get("voice_selection") or {}
            if voice.get("provider"):
                stage = (raw.get("pipeline") or {}).get("stages", {}).get("tts")
                if stage == "maya2":
                    # Advanced opt-in stage, not exposed in the Settings UI yet.
                    # The provider stays the fallback (kokoro/sarvam);
                    # maya.enabled is the real switch.
                    if not (raw.get("maya") or {}).get("enabled", False):
                        raise ConfigError(
                            "pipeline.stages.tts 'maya2' requires maya.enabled: true"
                        )
                elif stage != voice["provider"]:
                    raise ConfigError(
                        f"voice_selection.provider {voice['provider']!r} requires "
                        f"pipeline.stages.tts {voice['provider']!r} (got {stage!r}); "
                        "the Settings UI keeps them in sync - set both, or remove "
                        "voice_selection.provider to use the stage alone"
                    )
        if "wake" in raw:
            _validate_wake(raw["wake"])
        if "teams" in raw:
            _validate_teams(raw["teams"])
        security_cfg(raw)  # validates the optional security section
        _enforce_security_profile(raw)  # no-op for the personal profile
        return cls(raw=raw, path=path)

    def assistant_name(self) -> str:
        """The configured assistant name (default \"Jarvis\")."""
        return assistant_name(self.raw)

    def llm_fallback_profile(self) -> str:
        """The profile used when the active one is offline (row 2598).

        Config key `llm.fallback_profile`, default "ollama". If the named
        profile does not exist we stay on the active one: a typo must not
        stop the app from starting, and the router logs it.
        """
        llm = self.raw.get("llm") or {}
        fallback = str(llm.get("fallback_profile") or "").strip()
        profiles = llm.get("profiles") or {}
        active = str(llm.get("active_profile") or "")
        if fallback and fallback in profiles:
            return fallback
        if fallback and active:
            return active
        return "ollama" if "ollama" in profiles else (active or "ollama")

    def llm_profile(self, name: str | None = None) -> dict:
        """Return the LLM profile dict merged with shared llm settings."""
        llm = self.raw["llm"]
        name = name or llm.get("active_profile")
        profiles = llm["profiles"]
        if name not in profiles:
            raise ConfigError(
                f"unknown LLM profile {name!r}; available: {sorted(profiles)}"
            )
        profile = dict(profiles[name])
        profile.setdefault("system_prompt", llm.get("system_prompt", ""))
        profile.setdefault("timeout_s", llm.get("timeout_s", 60))
        profile["_name"] = name
        return profile

    # ---- phase 3: chat session compression (P3-01 / C-OJ-07) ----

    def chat_cfg(self) -> dict:
        """`chat:` config with defaults. Compression is off unless the user opts in."""
        c = dict(self.raw.get("chat") or {})
        c.setdefault("compress_after_turns", 0)
        c.setdefault("keep_recent_turns", 4)
        c.setdefault("summary_max_chars", 1200)
        c.setdefault("summary_input_max_chars", 12000)
        c.setdefault("summary_timeout_s", 20)
        return c

    # ---- phase 3: security profile (P3-07 / C-OJ-14) ----

    def security_cfg(self) -> dict:
        """Effective security profile: `personal` (opt-in checks) or `shared` (default-deny)."""
        return security_cfg(self.raw)

    def capability_allowed(self, capability: str) -> bool:
        """True when the active security profile grants ``capability``.

        Personal keeps today's behavior: with checks opt-in (disabled) nothing
        is gated. Shared refuses a capability unless it is in
        ``security.capabilities.allow``; an explicit ``enabled: false`` or
        ``default_deny: false`` turns the checks back off. Unknown capability
        names are always denied (fail closed).
        """
        if capability not in SECURITY_CAPABILITIES:
            return False
        caps = security_cfg(self.raw)["capabilities"]
        if not caps["enabled"]:
            return True
        return capability in caps["allow"] or not caps["default_deny"]

    def teams_cfg(self) -> dict:
        """The ``teams:`` switch. Teams stay available on personal; shared denies them."""
        teams = dict(self.raw.get("teams") or {})
        teams.setdefault("enabled", security_cfg(self.raw)["profile"] != "shared")
        return teams

    # ---- phase 2 sections (memory / tools / images) ----
    # All optional: a config without these sections behaves like phase 1.

    def memory_cfg(self) -> dict:
        m = dict(self.raw.get("memory") or {})
        m.setdefault("enabled", False)
        m.setdefault("dir", "~/.jarvis/memory")
        m.setdefault("db_path", "~/.jarvis/memory.db")
        m.setdefault("facts_db", "~/.jarvis/facts.db")
        m.setdefault("conversations_db", "~/.jarvis/conversations.db")
        m.setdefault("index_paths", [])
        # Row 2599: auto_facts ships on. A config without the key still gets the
        # shipped default; a partial dict passed to build_fact_extractor stays
        # fail-closed there (it must not enable extraction on its own).
        m.setdefault("auto_facts", "auto")
        return m

    def tools_cfg(self) -> dict:
        t = dict(self.raw.get("tools") or {})
        t.setdefault("enabled", False)
        t.setdefault("max_iterations", 5)
        t.setdefault("sandbox_dir", "~/.jarvis/sandbox")
        t.setdefault("reminders_db", "~/.jarvis/reminders.db")
        t.setdefault("reminder_poll_interval_s", 5.0)
        # Tool-loop guard and rate limiter (row 2363): real defaults, user keys override one by one.
        from .tool_guard import loop_guard_defaults, rate_limit_defaults

        for key, defaults in (("loop_guard", loop_guard_defaults()), ("rate_limit", rate_limit_defaults())):
            user = t.get(key)
            t[key] = {**defaults, **(user if isinstance(user, dict) else {})}
        return t

    def images_cfg(self) -> dict:
        i = dict(self.raw.get("images") or {})
        i.setdefault("backend", "ollama_cli")
        i.setdefault("experimental", True)
        i.setdefault("output_dir", "~/.jarvis/images")
        i.setdefault("ollama_cli", {})
        i.setdefault("comfyui", {})
        return i

    # ---- phase 3 sections (calendar / media) ----
    # Optional and disabled by default: a phase 2 config keeps working.

    def calendar_cfg(self) -> dict:
        c = copy.deepcopy(dict(self.raw.get("calendar") or {}))
        c.setdefault("enabled", False)
        c.setdefault("backend", "apple")
        c.setdefault("read_only", True)
        c.setdefault("add_event", False)
        apple = dict(c.get("apple") or {})
        apple.setdefault("prompt_for_access", False)
        apple.setdefault("calendars", [])
        apple.setdefault("timeout_s", 10)
        c["apple"] = apple
        c.setdefault("default_calendar", "")
        c.setdefault("calendars", [])
        fake = dict(c.get("fake") or {})
        fake.setdefault("fixtures", [])
        c["fake"] = fake
        return c

    def media_cfg(self) -> dict:
        m = copy.deepcopy(dict(self.raw.get("media") or {}))
        m.setdefault("enabled", False)
        m.setdefault("backend", "fal")
        m.setdefault("inbox_dir", "~/.jarvis/media/inbox")
        m.setdefault("usage_log", "~/.jarvis/media/usage.jsonl")
        caps = dict(m.get("caps") or {})
        caps.setdefault("per_request_usd", {"image": 0.05, "video": 1.50})
        caps.setdefault("monthly_usd", 25.0)
        caps.setdefault("alert_fraction", 0.8)
        m["caps"] = caps
        fal = dict(m.get("fal") or {})
        fal.setdefault("api_key_env", "FAL_KEY")
        fal.setdefault("timeout_s", 180)
        fal.setdefault("video_timeout_s", 600)
        fal.setdefault("poll_interval_s", 1.0)
        fal.setdefault("image", {})
        fal.setdefault("video", {})
        m["fal"] = fal
        return m

    # ---- phase 3.2 sections (email / browser) ----
    # Optional and disabled by default; both add no installed dependency.

    def email_cfg(self) -> dict:
        e = copy.deepcopy(dict(self.raw.get("email") or {}))
        e.setdefault("enabled", False)
        e.setdefault("backend", "fake")
        e.setdefault("limit", 10)
        e.setdefault("body_char_limit", 4000)
        e.setdefault("attachment_metadata_limit", 20)
        imap = dict(e.get("imap") or {})
        imap.setdefault("host", "")
        imap.setdefault("port", 993)
        imap.setdefault("username", "")
        imap.setdefault("password_env", "JARVIS_EMAIL_PASSWORD")
        imap.setdefault("mailbox", "INBOX")
        imap.setdefault("timeout_s", 15)
        e["imap"] = imap
        e.setdefault("accounts", [])
        e.setdefault("default_account", "")
        fake = dict(e.get("fake") or {})
        fake.setdefault("fixtures", [])
        e["fake"] = fake
        return e

    def browser_cfg(self) -> dict:
        b = copy.deepcopy(dict(self.raw.get("browser") or {}))
        b.setdefault("enabled", False)
        b.setdefault("backend", "fake")
        b.setdefault("dry_run", True)
        b.setdefault("profile_dir", "~/.jarvis/browser/profile")
        b.setdefault("audit_log", "~/.jarvis/browser/audit.jsonl")
        b.setdefault("headless", True)
        b.setdefault("timeout_s", 30)
        b.setdefault("max_steps", 20)
        b.setdefault("max_pages", 10)
        b.setdefault("max_duration_s", 300)
        b.setdefault("max_text_chars", 200000)
        b.setdefault("max_links", 100)
        b.setdefault("text_char_limit", 4000)
        b.setdefault("approval_ttl_s", 120)
        b.setdefault("allowed_domains", [])
        b.setdefault("denied_domains", [])
        b.setdefault("deny_categories", list(BROWSER_DENY_CATEGORIES))
        fake = dict(b.get("fake") or {})
        fake.setdefault("pages", {})
        b["fake"] = fake
        return b

    # ---- voice selection / name wake (2026-12-15) ----
    # Optional sections: a config without them behaves like Kokoro + PTT.

    def voice_selection(self) -> dict:
        """Effective voice selection with defaults (never the raw nested dict)."""
        return voice_selection_cfg(self.raw)

    def sarvam_tts_config(self) -> dict:
        """Flat TTS config for the Sarvam adapter."""
        return sarvam_tts_cfg(self.raw)

    def sarvam_stt_config(self) -> dict:
        """Flat STT config for the Sarvam adapter."""
        return sarvam_stt_cfg(self.raw)

    def wake_mode(self) -> str:
        """'openwakeword' | 'name' | 'push_to_talk' (explicit or derived)."""
        return wake_mode(self.raw)

    def name_wake_config(self) -> dict:
        """Name-wake settings with the assistant name (app.name) filled in."""
        return name_wake_cfg(self.raw)