"""Freshness footer for tool data (row 2400, lane K4).

Weather, news, notes and music results are cached or read a moment ago; without a stamp a 40 minute old
forecast sounds live. Every such result ends with ``[Data as of 2026-12-16 10:05 +0530, 12 min old]`` and,
when it is older than the limit (default 30 minutes), `` - STALE: say how old this is``. A cached string is
re-aged every time it is read (``refresh``), so the age is always true at the moment the model sees it.
Row 2417 (R9): the footer is OURS only. Tool data is untrusted, so a lookalike ``[Data as of ...]`` line inside it is
neutralised before we add the real footer (``stamp``, and ``connectors.common.clean_text`` for every wrapped body); no
claimed time inside data is ever trusted. The limit comes from ``freshness.max_age_minutes`` (``configure`` or, when the
app has not called it, the shipped/user config read once) and is used by the footer, ``refresh`` and the prompt rule.
stdlib (and yaml for that one read); pure functions (``now`` is injectable).
"""

from __future__ import annotations

import re
from datetime import datetime

DEFAULT_MAX_AGE_MIN = 30
_FMT = "%Y-%m-%d %H:%M %z"
_FOOTER = re.compile(r"\[Data as of (?P<when>\d{4}-\d\d-\d\d \d\d:\d\d [+-]\d{4}), [^\]\n]*\]")
_FOOTER_LINE = re.compile(r"\n?[ \t]*" + _FOOTER.pattern + r"[ \t]*$", re.MULTILINE)
# Anything that reads like our footer (any case, odd spacing, any content): data may not carry one.
_LOOKALIKE = re.compile(r"\[\s*data\s+as\s+of\b[^\]\n]*\]", re.IGNORECASE)
_REMOVED = "[footer-like text removed]"
_TRAILING_FOOTER = re.compile(r"(?:\A|\n)[ \t]*" + _LOOKALIKE.pattern + r"[ \t]*\Z", re.IGNORECASE)

_max_age: float | None = None  # None = not configured yet


def _aware(value) -> datetime:
    if value is None:
        return datetime.now().astimezone()
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(float(value)).astimezone()
    if value.tzinfo is None:
        return value.astimezone()
    return value


def age_phrase(minutes: float) -> str:
    if minutes < 1:
        return "just now"
    if minutes < 120:
        return f"{int(minutes)} min old"
    if minutes < 60 * 48:
        return f"{int(minutes // 60)} hours old"
    return f"{int(minutes // (60 * 24))} days old"


def neutralise(text: str) -> str:
    """The text with every footer-lookalike replaced: data cannot fake how fresh it is."""
    return _LOOKALIKE.sub(_REMOVED, str(text or ""))


def configure(raw: dict | None) -> float:
    """Set the staleness limit from a loaded config (``freshness.max_age_minutes``). Returns it."""
    global _max_age
    _max_age = max_age_from(raw)
    return _max_age


def _autoload() -> float:
    """First use without ``configure``: read ``freshness`` from the shipped config and the user override once."""
    from pathlib import Path

    import os

    limit: object = None
    try:
        import yaml

        for path in (Path(__file__).resolve().parents[2] / "config" / "jarvis.yaml",
                     Path(os.environ.get("JARVIS_USER_CONFIG") or "~/.jarvis/config.yaml").expanduser()):
            try:
                data = yaml.safe_load(path.read_text(encoding="utf-8"))
            except (OSError, ValueError, yaml.YAMLError):
                continue
            sec = (data or {}).get("freshness") if isinstance(data, dict) else None
            if isinstance(sec, dict) and "max_age_minutes" in sec:
                limit = sec["max_age_minutes"]
    except ImportError:
        pass  # no YAML library: keep the default
    return configure({"freshness": {"max_age_minutes": limit}} if limit is not None else {})


def current_max_age() -> float:
    return _max_age if _max_age is not None else _autoload()


def _limit(value) -> float:
    return current_max_age() if value is None else (float(value) if value and value > 0 else float(DEFAULT_MAX_AGE_MIN))


def footer(as_of=None, now=None, max_age_min: float | None = None) -> str:
    max_age_min = _limit(max_age_min)
    when = _aware(as_of)
    current = _aware(now)
    minutes = max(0.0, (current - when).total_seconds() / 60.0)
    text = f"[Data as of {when.strftime(_FMT)}, {age_phrase(minutes)}"
    if minutes > max_age_min:
        text += " - STALE: say how old this is when you use it"
    return text + "]"


def parse_footer(text: str) -> datetime | None:
    match = _FOOTER.search(str(text or ""))
    if not match:
        return None
    try:
        return datetime.strptime(match.group("when"), _FMT)
    except ValueError:
        return None


def strip(text: str) -> str:
    """The text without any freshness footer (for speech and display)."""
    return _FOOTER_LINE.sub("", str(text or "")).rstrip()


def refresh(text: str, now=None, max_age_min: float | None = None) -> str:
    """Recompute the age in every footer of a (possibly cached) string."""

    def fix(match: re.Match) -> str:
        try:
            when = datetime.strptime(match.group("when"), _FMT)
        except ValueError:
            return match.group(0)
        return footer(when, now, max_age_min)

    return _FOOTER.sub(fix, str(text or ""))


def stamp(text: str, as_of=None, now=None, max_age_min: float | None = None) -> str:
    """The text with ONE footer of ours at the end (``as_of`` = when the data was read, default now).

    A footer already at the end and any lookalike inside are removed first, so the claimed time of the data is
    never trusted: the age shown is the age we computed.
    """
    body = _TRAILING_FOOTER.sub("", str(text or "")).rstrip()
    return f"{neutralise(body)}\n{footer(as_of, now, max_age_min)}"


def max_age_from(raw: dict | None) -> float:
    try:
        value = float(((raw or {}).get("freshness") or {}).get("max_age_minutes", DEFAULT_MAX_AGE_MIN))
    except (TypeError, ValueError, AttributeError):
        return float(DEFAULT_MAX_AGE_MIN)
    return value if value > 0 else float(DEFAULT_MAX_AGE_MIN)


def rule_line(max_age_min: float | None = None) -> str:
    """One short line for the system prompt (next to the date and time line); the limit is the configured one."""
    limit = int(_limit(max_age_min))
    return (f"Tool results end with a '[Data as of ...]' line. If that data is older than {limit} minutes, "
            "say how old it is when you use it (for example 'as of 40 minutes ago'); never present old "
            "weather, news or notes as live.")
