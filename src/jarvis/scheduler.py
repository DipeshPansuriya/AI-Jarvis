"""Scheduled and continuous agents: jobs, persistent state, run/cancel.

A job is a prompt plus a schedule and a set of output channels. Schedules are
either 5-field cron (``0 7 * * *``), a simple interval (``every 30 minutes``)
or a daily time (``daily 07:30``). Jobs live in SQLite (default
``~/.jarvis/scheduler.db``, configurable with ``schedules.db_path``), so they
and their run history survive restarts; a daemon that is not running simply
has no due jobs when it comes back and never replays a burst: every job runs at
most once per tick and the next run is scheduled from completion time. A per-job
``missed`` policy (``skip`` | ``run_once`` | ``run_all:N``) says what to do with
slots that passed while the daemon was down.

Row 2399 (lane K3): cron and ``daily HH:MM`` run on the wall clock of the job's
time zone (``Job.tz``: ``''`` = UTC like before, ``local`` = this Mac, or an IANA
name); next runs are stored in UTC. DST is safe: a spring-forward gap runs the job
once at the shifted time, a fall-back repeat runs a fixed-time job once (an
every-hour job runs in both). A job never overlaps itself (a database lock that
works across the daemon, the CLI and the UI), a clock set backwards cannot strand
a job, and a failed run is retried with exponential back-off before one calm notice.

Per-job ``quiet_hours`` (row B-11/P3-04): a daily window such as ``22:00-07:00``
(the window may wrap midnight, several windows may be comma-separated) read on
the job's own wall clock (``Job.tz``). A scheduled run that comes due inside the
window is skipped: one ``skipped`` history row saying ``skipped: quiet hours``,
no runner call, no ``run_count`` bump, and the next scheduled slot is kept. A
person's manual run (``run_job(..., manual=True)``) is never blocked.

The agent runner is injected: tests pass a fake/clock-visible callable, the CLI
passes an LLM runner (local configured profile) or the read-only digest
runner. Memory reuse is via the ``memory`` channel, which writes the output
through the same ``MemoryService`` the voice loop uses (``remember`` appends
to MEMORY.md and the FTS5 index). ``runner: routine`` (P3-14, C-FF-10) replays
a saved routine through the local tool registry with no LLM call at all; its
``prompt`` is a routine id, never an import path.

Persistent state per job: enabled flag, next_run_at, last_run_at, last
status/error, run_count. History: one row per run in ``runs`` (status, output,
error, duration, timestamps). ``cancel`` disables a job (kept for audit) and
``enable`` resumes it; nothing is deleted implicitly.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Callable
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from .config import JarvisConfig

log = logging.getLogger(__name__)

DEFAULT_DB = "~/.jarvis/scheduler.db"
DEFAULT_OUTBOX = "~/.jarvis/scheduler/outbox"
CHANNELS = frozenset({"console", "file", "memory", "tts"})
RUNNERS = frozenset({"llm", "digest", "callable", "routine"})
#: ``runner: callable`` runs ONE of these ``module:function`` targets (carried in the job's prompt). A fixed
#: allowlist: a schedule row can never make the daemon import or run anything else (row 2405).
CALLABLE_TARGETS = frozenset({
    "jarvis.learning:consolidate_job",
    "jarvis.builtin_jobs:daily_summary",  # C-OJ-16: local reads only, no model
    "jarvis.builtin_jobs:week_ahead",
    "jarvis.builtin_jobs:weekly_health",
})
#: ``runner: routine`` carries a saved routine id in ``prompt`` and replays it through the local tool
#: registry with no LLM (P3-14, C-FF-10). The id is data, never an import path.
ROUTINE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


class ScheduleError(RuntimeError):
    """Invalid schedule/job, unknown job id, or a store operation failed."""


# ---------------------------------------------------------------------------
# schedules
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IntervalSchedule:
    seconds: int
    label: str

    def next_run(self, after: datetime, tz: tzinfo | None = None) -> datetime:
        if after.tzinfo is None:
            after = after.replace(tzinfo=timezone.utc)
        return after.astimezone(timezone.utc) + timedelta(seconds=self.seconds)  # elapsed time: the zone is irrelevant


@dataclass(frozen=True)
class CronSchedule:
    """A 5-field cron (minute hour day-of-month month day-of-week).

    Standard cron semantics: when both day-of-month and day-of-week are
    restricted, either one matching is enough (OR).
    """

    expression: str
    minutes: frozenset[int]
    hours: frozenset[int]
    days: frozenset[int]
    months: frozenset[int]
    dows: frozenset[int]  # cron 0-7, normalised to Python weekday 0-6 (Mon=0)
    dom_restricted: bool
    dow_restricted: bool

    def _day_matches(self, day: date) -> bool:
        dom_ok = day.day in self.days
        dow_ok = day.weekday() in self.dows
        if self.dom_restricted and self.dow_restricted:
            return dom_ok or dow_ok
        if self.dom_restricted:
            return dom_ok
        if self.dow_restricted:
            return dow_ok
        return True

    def next_run(self, after: datetime, tz: tzinfo | None = None) -> datetime:
        """The first slot strictly after ``after`` (returned in UTC), read on the wall clock of ``tz`` (None = UTC)."""
        if after.tzinfo is None:
            after = after.replace(tzinfo=timezone.utc)
        zone = tz or timezone.utc
        after_utc = after.astimezone(timezone.utc).replace(microsecond=0)
        first_day = after_utc.astimezone(zone).date() - timedelta(days=1)  # a day back: offsets can shift the date
        hours, minutes = sorted(self.hours), sorted(self.minutes)
        every_hour = len(self.hours) == 24  # an hourly job also runs in the repeated hour of a fall-back
        for offset in range(0, 402):
            day = first_day + timedelta(days=offset)
            if day.month not in self.months or not self._day_matches(day):
                continue
            found: list[datetime] = []
            for hour in hours:
                for minute in minutes:
                    found.extend(_slot_instants(datetime(day.year, day.month, day.day, hour, minute), zone, every_hour))
            later = [moment for moment in found if moment > after_utc]
            if later:
                return min(later)
        raise ScheduleError(f"no next run within 400 days for schedule {self.expression!r}")


def _slot_instants(naive: datetime, zone: tzinfo, every_hour: bool) -> list[datetime]:
    """UTC instants for one wall-clock slot: normally one; a DST gap shifts it forward; a repeat uses the first."""
    utc = timezone.utc
    first = naive.replace(tzinfo=zone, fold=0).astimezone(utc)
    second = naive.replace(tzinfo=zone, fold=1).astimezone(utc)
    if first == second:
        return [first]
    exists_first = first.astimezone(zone).replace(tzinfo=None) == naive
    exists_second = second.astimezone(zone).replace(tzinfo=None) == naive
    if exists_first and exists_second:  # the hour repeats (fall back)
        return [first, second] if every_hour else [first]
    return [first]  # the hour is skipped (spring forward): run once, shifted by the gap


def _parse_field(field: str, low: int, high: int, name: str) -> tuple[set[int], bool]:
    values: set[int] = set()
    restricted = field.strip() != "*"
    for part in field.split(","):
        part = part.strip()
        if not part:
            raise ScheduleError(f"empty value in cron {name} field {field!r}")
        step = 1
        if "/" in part:
            base, _, step_text = part.partition("/")
            try:
                step = int(step_text)
            except ValueError as exc:
                raise ScheduleError(f"bad step in cron {name} field {field!r}") from exc
            if step <= 0:
                raise ScheduleError(f"cron step must be positive ({field!r})")
        else:
            base = part
        if base in ("*", ""):
            start, end = low, high
        elif "-" in base:
            bounds = base.split("-")
            if len(bounds) != 2:
                raise ScheduleError(f"bad range in cron {name} field {field!r}")
            try:
                start, end = int(bounds[0]), int(bounds[1])
            except ValueError as exc:
                raise ScheduleError(f"bad range in cron {name} field {field!r}") from exc
        else:
            try:
                start = end = int(base)
            except ValueError as exc:
                raise ScheduleError(f"bad number in cron {name} field {field!r}") from exc
        if not (low <= start <= high and low <= end <= high):
            raise ScheduleError(f"{name} value out of range in {field!r}")
        for value in range(start, end + 1, step):
            values.add(value)
    return values, restricted


def parse_cron(expression: str) -> CronSchedule:
    parts = expression.split()
    if len(parts) != 5:
        raise ScheduleError(
            f"cron schedule needs 5 fields (minute hour day-of-month month day-of-week), got {len(parts)}: {expression!r}"
        )
    minute_field, hour_field, dom_field, month_field, dow_field = parts
    minutes, _ = _parse_field(minute_field, 0, 59, "minute")
    hours, _ = _parse_field(hour_field, 0, 23, "hour")
    days, dom_restricted = _parse_field(dom_field, 1, 31, "day-of-month")
    months, _ = _parse_field(month_field, 1, 12, "month")
    dows_raw, dow_restricted = _parse_field(dow_field, 0, 7, "day-of-week")
    dows = {(value + 6) % 7 for value in dows_raw}  # 0/7 = Sunday -> weekday 6
    return CronSchedule(
        expression=expression.strip(),
        minutes=frozenset(minutes),
        hours=frozenset(hours),
        days=frozenset(days),
        months=frozenset(months),
        dows=frozenset(dows),
        dom_restricted=dom_restricted,
        dow_restricted=dow_restricted,
    )


_UNIT_SECONDS = {
    "second": 1, "seconds": 1, "sec": 1, "secs": 1,
    "min": 60, "minute": 60, "minutes": 60,
    "hour": 3600, "hours": 3600,
    "day": 86400, "days": 86400,
}


@dataclass(frozen=True)
class StartupSchedule:
    """``on startup``: runs once each time the scheduler daemon starts (config-gated)."""

    label: str = "on startup"

    def next_run(self, after: datetime, tz: tzinfo | None = None) -> None:
        return None  # event-driven, never due by the clock


@dataclass(frozen=True)
class IdleSchedule:
    """``when idle N minutes``: runs once per idle stretch of at least N (config-gated)."""

    seconds: int
    label: str

    def next_run(self, after: datetime, tz: tzinfo | None = None) -> None:
        return None  # event-driven, never due by the clock


def is_trigger(schedule: object) -> bool:
    return isinstance(schedule, (StartupSchedule, IdleSchedule))


def parse_schedule(expression: str) -> object:
    """Parse ``every N units``, ``daily HH:MM``, a 5-field cron, ``on startup`` or ``when idle N units``."""
    text = (expression or "").strip()
    if not text:
        raise ScheduleError("empty schedule")
    lowered = text.lower()
    if lowered == "on startup":
        return StartupSchedule()
    if lowered.startswith("when idle"):
        match = re.fullmatch(
            r"when\s+idle\s+(\d+(?:\.\d+)?)\s*(second|seconds|sec|secs|min|minute|minutes|hour|hours)\s*", lowered
        )
        if not match or int(float(match.group(1)) * _UNIT_SECONDS[match.group(2)]) <= 0:
            raise ScheduleError(f"bad idle schedule {expression!r} (try 'when idle 10 minutes')")
        seconds = int(float(match.group(1)) * _UNIT_SECONDS[match.group(2)])
        return IdleSchedule(seconds=seconds, label=f"when idle {float(match.group(1)):g} {match.group(2)}")
    if lowered.startswith("every "):
        match = re.fullmatch(
            r"every\s+(\d+(?:\.\d+)?)\s*(second|seconds|sec|secs|min|minute|minutes|hour|hours|day|days)\s*",
            lowered,
        )
        if not match:
            raise ScheduleError(f"bad interval schedule {expression!r} (try 'every 30 minutes')")
        amount = float(match.group(1))
        unit = match.group(2)
        per_unit = {
            "second": 1, "seconds": 1, "sec": 1, "secs": 1,
            "min": 60, "minute": 60, "minutes": 60,
            "hour": 3600, "hours": 3600,
            "day": 86400, "days": 86400,
        }[unit]
        seconds = int(amount * per_unit)
        if seconds <= 0:
            raise ScheduleError(f"interval must be positive: {expression!r}")
        return IntervalSchedule(seconds=seconds, label=f"every {amount:g} {unit}")
    if lowered == "daily" or lowered.startswith("daily "):
        time_text = text[6:].strip() if lowered.startswith("daily ") else "07:00"
        match = re.fullmatch(r"(\d{1,2}):(\d{2})", time_text)
        if not match:
            raise ScheduleError(f"bad daily time {time_text!r} (use HH:MM)")
        hour, minute = int(match.group(1)), int(match.group(2))
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            raise ScheduleError(f"daily time out of range: {time_text!r}")
        return parse_cron(f"{minute} {hour} * * *")
    aliases = {
        "@hourly": "0 * * * *",
        "@daily": "0 0 * * *",
        "@weekly": "0 0 * * 0",
        "@monthly": "0 0 1 * *",
    }
    if lowered in aliases:
        return parse_cron(aliases[lowered])
    if re.fullmatch(r"[\d*/,-]+\s+[\d*/,-]+\s+[\d*/,-]+\s+[\d*/,-]+\s+[\d*/,-]+", text):
        return parse_cron(text)
    raise ScheduleError(
        f"unrecognised schedule {expression!r} (use cron '0 7 * * *', 'every 30 minutes' or 'daily 07:30')"
    )


def schedule_label(schedule: object) -> str:
    return getattr(schedule, "label", None) or getattr(schedule, "expression", str(schedule))


# ---------------------------------------------------------------------------
# time zones
# ---------------------------------------------------------------------------

_ZONE_NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_+\-]*(/[A-Za-z0-9_+\-]+){0,2}$")


def local_zone_name() -> str:
    """The IANA name of this Mac's zone (TZ env, then /etc/localtime), else ``UTC``."""
    name = (os.environ.get("TZ") or "").strip().lstrip(":")
    if name and _ZONE_NAME.match(name):
        try:
            ZoneInfo(name)
            return name
        except (ZoneInfoNotFoundError, ValueError, OSError):
            pass
    try:
        target = os.path.realpath("/etc/localtime")
        marker = "zoneinfo/"
        if marker in target:
            candidate = target.split(marker, 1)[1]
            ZoneInfo(candidate)
            return candidate
    except (ZoneInfoNotFoundError, ValueError, OSError):
        pass  # not a usable zone name; fall back to UTC
    return "UTC"


def resolve_tz(name: str | None) -> tzinfo:
    """``''`` = UTC (what jobs did before zones existed), ``local`` = this Mac now, else an IANA name."""
    text = (name or "").strip()
    if not text or text.upper() == "UTC":
        return timezone.utc
    if text.lower() == "local":
        text = local_zone_name()
        if text == "UTC":
            return timezone.utc
    if not _ZONE_NAME.match(text):
        raise ScheduleError(f"unknown time zone {name!r} (use a name like 'Asia/Kolkata', 'local' or 'UTC')")
    try:
        return ZoneInfo(text)
    except (ZoneInfoNotFoundError, ValueError, OSError) as exc:
        raise ScheduleError(f"unknown time zone {name!r} (use a name like 'Asia/Kolkata', 'local' or 'UTC')") from exc


# ---------------------------------------------------------------------------
# quiet hours (row B-11, P3-04)
# ---------------------------------------------------------------------------

_HHMM = re.compile(r"\s*(\d{1,2}):(\d{2})\s*")


def _parse_hhmm(value: object, label: str) -> int:
    """Minutes since midnight for a strict ``HH:MM`` (24 hour)."""
    match = _HHMM.fullmatch(str(value if value is not None else ""))
    if not match or int(match.group(1)) > 23 or int(match.group(2)) > 59:
        raise ScheduleError(f"{label} must be HH:MM (24 hour), got {value!r}")
    return int(match.group(1)) * 60 + int(match.group(2))


@dataclass(frozen=True)
class QuietWindow:
    """One daily window on a wall clock: ``[start, end)`` in minutes, midnight may wrap."""

    start: int
    end: int
    label: str

    def contains(self, moment: datetime, zone: tzinfo) -> bool:
        local = (moment if moment.tzinfo else moment.replace(tzinfo=timezone.utc)).astimezone(zone)
        minute = local.hour * 60 + local.minute
        if self.start < self.end:
            return self.start <= minute < self.end
        return minute >= self.start or minute < self.end  # 22:00-07:00: quiet on both sides of midnight


@dataclass(frozen=True)
class QuietHours:
    """A job's quiet hours: one or more daily windows read on that job's wall clock."""

    windows: tuple[QuietWindow, ...]
    label: str

    def contains(self, moment: datetime, zone: tzinfo) -> bool:
        return any(window.contains(moment, zone) for window in self.windows)


def parse_quiet_hours(value: str) -> QuietHours | None:
    """``''`` = no quiet hours; otherwise ``HH:MM-HH:MM``, several windows comma-separated.

    The window may wrap midnight (``22:00-07:00``). ``start == end`` is refused: an
    empty window is almost certainly a typo, and "all day quiet" would silently
    turn the job off — leave ``quiet_hours`` unset to mean no window.
    """
    text = str(value or "").strip()
    if not text:
        return None
    windows: list[QuietWindow] = []
    for part in text.split(","):
        chunk = part.strip()
        if not chunk:
            raise ScheduleError(f"empty window in quiet_hours {value!r}")
        start_text, separator, end_text = chunk.partition("-")
        if not separator:
            raise ScheduleError(f"quiet_hours window {chunk!r} must be HH:MM-HH:MM")
        start = _parse_hhmm(start_text, "quiet_hours start")
        end = _parse_hhmm(end_text, "quiet_hours end")
        if start == end:
            raise ScheduleError(f"quiet_hours window {chunk!r} is empty; leave quiet_hours unset for no window")
        label = f"{start // 60:02d}:{start % 60:02d}-{end // 60:02d}:{end % 60:02d}"
        windows.append(QuietWindow(start=start, end=end, label=label))
    return QuietHours(windows=tuple(windows), label=", ".join(window.label for window in windows))


# ---------------------------------------------------------------------------
# clock
# ---------------------------------------------------------------------------


class Clock:
    """Real clock (UTC). Inject a FakeClock in tests."""

    def now(self) -> datetime:
        return datetime.now(timezone.utc)


class FakeClock(Clock):
    """A manual UTC clock; ``advance`` moves time without sleeping."""

    def __init__(self, start: datetime | str | None = None):
        if isinstance(start, str):
            start = datetime.fromisoformat(start.replace("Z", "+00:00"))
        if start is None:
            start = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
        if start.tzinfo is None:
            start = start.replace(tzinfo=timezone.utc)
        self._now = start.astimezone(timezone.utc)

    def now(self) -> datetime:
        return self._now

    def advance(self, seconds: float) -> datetime:
        self._now = self._now + timedelta(seconds=seconds)
        return self._now

    def set(self, moment: datetime | str) -> datetime:
        if isinstance(moment, str):
            moment = datetime.fromisoformat(moment.replace("Z", "+00:00"))
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        self._now = moment.astimezone(timezone.utc)
        return self._now


# ---------------------------------------------------------------------------
# jobs / store
# ---------------------------------------------------------------------------


def _iso(moment: datetime | None) -> str | None:
    if moment is None:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc).isoformat(timespec="seconds")


def _parse_iso(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ScheduleError(f"stored timestamp is not ISO-8601: {value!r}") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


@dataclass
class Job:
    id: str
    name: str
    prompt: str
    schedule: str
    enabled: bool = True
    channels: tuple[str, ...] = ("console",)
    runner: str = "llm"
    model_profile: str = ""
    created_at: str = ""
    updated_at: str = ""
    next_run_at: str = ""
    last_run_at: str = ""
    last_status: str = ""
    last_error: str = ""
    run_count: int = 0
    #: Time zone of the wall clock: '' = UTC (legacy), 'local' = this Mac, or an IANA name.
    tz: str = ""
    #: What to do with slots that passed while nothing was running: skip | run_once | run_all:N. '' = legacy (run once).
    missed: str = ""
    #: Tries per scheduled slot (1 = no retry); delay doubles from ``backoff_s`` (no jitter), capped at an hour.
    max_attempts: int = 1
    backoff_s: int = 60
    attempts: int = 0  # failed tries so far for the current slot
    running_since: str = ""  # database lock: set while a run is in flight
    #: Who made the job: '' = a person or the config, 'model' = the assistant's add_schedule tool (row 2417, R1).
    #: Model jobs get a 15 minute floor, a daily run cap, a run limit and a local model only.
    source: str = ""
    max_runs: int = 0  # 0 = no limit; the job turns itself off after this many runs
    daily_cap: int = 0  # 0 = the default cap for model jobs; runs per rolling 24 hours (model jobs only)
    #: Daily window(s) in which the job never runs, on its own wall clock: '' = none, '22:00-07:00' may wrap midnight.
    quiet_hours: str = ""

    @property
    def schedule_object(self) -> IntervalSchedule | CronSchedule:
        return parse_schedule(self.schedule)

    @property
    def zone(self) -> tzinfo:
        return resolve_tz(self.tz)

    @property
    def quiet_hours_object(self) -> QuietHours | None:
        return parse_quiet_hours(self.quiet_hours)

    def in_quiet_hours(self, moment: datetime) -> bool:
        """True when ``moment`` falls inside this job's quiet hours, read on the job's wall clock."""
        window = self.quiet_hours_object
        return bool(window is not None and window.contains(moment, self.zone))

    def next_after(self, moment: datetime) -> datetime | None:
        """The next slot strictly after ``moment`` on this job's wall clock (None for event-driven jobs)."""
        return self.schedule_object.next_run(moment, self.zone)

    @property
    def next_run(self) -> datetime | None:
        try:
            return _parse_iso(self.next_run_at)
        except ScheduleError:
            return None  # a corrupt row must not break a listing or a tick (the heal resets it)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "prompt": self.prompt,
            "schedule": self.schedule,
            "schedule_label": schedule_label(self.schedule_object),
            "enabled": self.enabled,
            "channels": list(self.channels),
            "runner": self.runner,
            "model_profile": self.model_profile,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "next_run_at": self.next_run_at,
            "next_run_in_s": _seconds_until(self.next_run),
            "last_run_at": self.last_run_at,
            "last_status": self.last_status,
            "last_error": self.last_error,
            "run_count": self.run_count,
            "tz": self.tz,
            "missed": self.missed,
            "max_attempts": self.max_attempts,
            "backoff_s": self.backoff_s,
            "attempts": self.attempts,
            "running": bool(self.running_since),
            "source": self.source,
            "max_runs": self.max_runs,
            "daily_cap": self.daily_cap,
            "quiet_hours": self.quiet_hours,
        }

    def public_dict(self) -> dict:
        """Without the prompt (the UI/CLI list should not dump job text)."""
        data = self.to_dict()
        data.pop("prompt")
        return data


def _seconds_until(moment: datetime | None) -> int | None:
    if moment is None:
        return None
    return max(0, int((moment - datetime.now(timezone.utc)).total_seconds()))


def _validate_job(job: Job) -> None:
    if not job.id or len(job.id) > 128 or any(ch in job.id for ch in '\x00/\\'):
        raise ScheduleError("job id must be 1-128 chars without slashes or NUL")
    if not job.name.strip():
        raise ScheduleError("job name must not be empty")
    if not job.prompt.strip():
        raise ScheduleError(f"job {job.id!r} needs a non-empty prompt")
    unknown = set(job.channels) - CHANNELS
    if unknown:
        raise ScheduleError(f"job {job.id!r} has unknown channels {sorted(unknown)}; allowed: {sorted(CHANNELS)}")
    if job.runner not in RUNNERS:
        raise ScheduleError(f"job {job.id!r} has unknown runner {job.runner!r}; allowed: {sorted(RUNNERS)}")
    if job.runner == "callable" and job.prompt.strip() not in CALLABLE_TARGETS:
        raise ScheduleError(f"job {job.id!r}: callable target {job.prompt.strip()!r} is not allowed; "
                            f"allowed: {sorted(CALLABLE_TARGETS)}")
    if job.runner == "routine" and not ROUTINE_ID_RE.match(job.prompt.strip()):
        raise ScheduleError(f"job {job.id!r}: routine id {job.prompt.strip()!r} is not valid")
    parse_schedule(job.schedule)  # fail early with a clear message
    resolve_tz(job.tz)
    parse_missed(job.missed)
    parse_quiet_hours(job.quiet_hours)
    if not (1 <= int(job.max_attempts) <= 10):
        raise ScheduleError("max_attempts must be between 1 and 10")
    if not (1 <= int(job.backoff_s) <= 3600):
        raise ScheduleError("backoff_s must be between 1 and 3600 seconds")
    if job.source not in ("", MODEL_SOURCE):
        raise ScheduleError(f"job {job.id!r} has an unknown source {job.source!r}")
    if int(job.max_runs) < 0 or int(job.daily_cap) < 0:
        raise ScheduleError("max_runs and daily_cap cannot be negative")
    if job.source == MODEL_SOURCE:
        check_model_job(job)


def _row_to_job(row: sqlite3.Row) -> Job:
    return Job(
        id=row["id"],
        name=row["name"],
        prompt=row["prompt"],
        schedule=row["schedule"],
        enabled=bool(row["enabled"]),
        channels=tuple(json.loads(row["channels"] or '["console"]')),
        runner=row["runner"] or "llm",
        model_profile=row["model_profile"] or "",
        created_at=row["created_at"] or "",
        updated_at=row["updated_at"] or "",
        next_run_at=row["next_run_at"] or "",
        last_run_at=row["last_run_at"] or "",
        last_status=row["last_status"] or "",
        last_error=row["last_error"] or "",
        run_count=int(row["run_count"] or 0),
        tz=row["tz"] or "",
        missed=row["missed"] or "",
        max_attempts=int(row["max_attempts"] or 1),
        backoff_s=int(row["backoff_s"] or 60),
        attempts=int(row["attempts"] or 0),
        running_since=row["running_since"] or "",
        source=row["source"] or "",
        max_runs=int(row["max_runs"] or 0),
        daily_cap=int(row["daily_cap"] or 0),
        quiet_hours=row["quiet_hours"] or "",
    )


MISSED_MODES = ("skip", "run_once", "run_all")
MISSED_GRACE_S = 300
MAX_SLOT_SCAN = 1000
BACKOFF_CAP_S = 3600  # a tick that is a few minutes late is still on time
DEFAULT_MAX_ATTEMPTS = 3  # new jobs: three tries per slot (the first run plus two retries)
DEFAULT_BACKOFF_S = 60
MAX_RUN_ALL = 20


def parse_missed(value: str) -> tuple[str, int]:
    """``''`` (legacy, same as run_once), ``skip``, ``run_once`` or ``run_all[:N]`` -> (mode, N)."""
    text = (value or "").strip().lower().replace(" ", "")
    if text == "":
        return "run_once", 1
    if text in ("skip", "run_once"):
        return text, 1
    match = re.fullmatch(r"run_all(?::(\d{1,3}))?|run_all\((?:max)?(\d{1,3})\)", text)
    if match:
        count = int(match.group(1) or match.group(2) or 3)
        if not 1 <= count <= MAX_RUN_ALL:
            raise ScheduleError(f"run_all needs a count between 1 and {MAX_RUN_ALL}")
        return "run_all", count
    raise ScheduleError(f"unknown catch-up policy {value!r} (use skip, run_once or run_all:3)")


def default_missed(runner: str) -> str:
    """New jobs: digest-type jobs catch up once (a late briefing still helps), the rest skip."""
    return "run_once" if runner == "digest" else "skip"


MODEL_SOURCE = "model"
MODEL_MIN_INTERVAL_S = 15 * 60  # a job the assistant made never runs more often than this (row 2417, R1)
DEFAULT_MODEL_DAILY_CAP = 24
DEFAULT_MODEL_MAX_RUNS = 100
_GAP_SCAN_SLOTS = 400
_GAP_SCAN_DAYS = 400


def min_gap_seconds(schedule_text: str, *, anchor: datetime | None = None) -> float | None:
    """The shortest time between two runs of a clock schedule, or None for event-driven ones.

    Cron is scanned over its next slots (``0,1 * * * *`` has a 1 minute gap even though it is hourly on average).
    """
    schedule = parse_schedule(schedule_text)
    if is_trigger(schedule):
        return None
    if isinstance(schedule, IntervalSchedule):
        return float(schedule.seconds)
    moment = anchor or datetime(2026, 1, 5, 0, 0, tzinfo=timezone.utc)
    limit = moment + timedelta(days=_GAP_SCAN_DAYS)
    previous = schedule.next_run(moment, timezone.utc)
    best: float | None = None
    for _ in range(_GAP_SCAN_SLOTS):
        if previous is None or previous > limit:
            break
        nxt = schedule.next_run(previous, timezone.utc)
        if nxt is None:
            break
        gap = (nxt - previous).total_seconds()
        best = gap if best is None else min(best, gap)
        previous = nxt
    return best


def runs_per_day(schedule_text: str, *, anchor: datetime | None = None) -> int | None:
    """Estimated runs in a day (rounded up); None for event-driven schedules."""
    schedule = parse_schedule(schedule_text)
    if is_trigger(schedule):
        return None
    if isinstance(schedule, IntervalSchedule):
        return max(1, -(-86400 // max(1, schedule.seconds)))
    moment = anchor or datetime(2026, 1, 5, 0, 0, tzinfo=timezone.utc)
    end = moment + timedelta(days=7)
    count, at = 0, moment
    while count < 20000:
        at = schedule.next_run(at, timezone.utc)
        if at is None or at > end:
            break
        count += 1
    return max(1, -(-count // 7))


def check_model_job(job: Job) -> None:
    """Rules for a job the assistant made: refuse a schedule that is too frequent or not a clock schedule."""
    if job.runner != "llm":
        raise ScheduleError("a job made by the assistant can only run the local model (runner llm)")
    gap = min_gap_seconds(job.schedule)
    if gap is None:
        raise ScheduleError("a job made by the assistant cannot run on startup or when idle")
    if gap < MODEL_MIN_INTERVAL_S:
        raise ScheduleError(
            f"a job made by the assistant must run at most once every {MODEL_MIN_INTERVAL_S // 60} minutes "
            f"(this one can run every {max(1, int(gap // 60))} minute(s))"
        )


SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    prompt TEXT NOT NULL,
    schedule TEXT NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 1,
    channels TEXT NOT NULL DEFAULT '["console"]',
    runner TEXT NOT NULL DEFAULT 'llm',
    model_profile TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    next_run_at TEXT NOT NULL DEFAULT '',
    last_run_at TEXT NOT NULL DEFAULT '',
    last_status TEXT NOT NULL DEFAULT '',
    last_error TEXT NOT NULL DEFAULT '',
    run_count INTEGER NOT NULL DEFAULT 0,
    tz TEXT NOT NULL DEFAULT '',
    missed TEXT NOT NULL DEFAULT '',
    max_attempts INTEGER NOT NULL DEFAULT 1,
    backoff_s INTEGER NOT NULL DEFAULT 60,
    attempts INTEGER NOT NULL DEFAULT 0,
    running_since TEXT NOT NULL DEFAULT '',
    source TEXT NOT NULL DEFAULT '',
    max_runs INTEGER NOT NULL DEFAULT 0,
    daily_cap INTEGER NOT NULL DEFAULT 0,
    quiet_hours TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    manual INTEGER NOT NULL DEFAULT 0,
    started_at TEXT NOT NULL,
    finished_at TEXT NOT NULL,
    status TEXT NOT NULL,
    output TEXT NOT NULL DEFAULT '',
    error TEXT NOT NULL DEFAULT '',
    duration_ms INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_runs_job ON runs(job_id, id);
CREATE INDEX IF NOT EXISTS idx_jobs_enabled ON jobs(enabled);
"""

#: Columns added after the first release: an old database gets them on first open.
_NEW_COLUMNS = (
    ("tz", "TEXT NOT NULL DEFAULT ''"),
    ("missed", "TEXT NOT NULL DEFAULT ''"),
    ("max_attempts", "INTEGER NOT NULL DEFAULT 1"),
    ("backoff_s", "INTEGER NOT NULL DEFAULT 60"),
    ("attempts", "INTEGER NOT NULL DEFAULT 0"),
    ("running_since", "TEXT NOT NULL DEFAULT ''"),
    ("source", "TEXT NOT NULL DEFAULT ''"),
    ("max_runs", "INTEGER NOT NULL DEFAULT 0"),
    ("daily_cap", "INTEGER NOT NULL DEFAULT 0"),
    ("quiet_hours", "TEXT NOT NULL DEFAULT ''"),
)
LOCK_STALE_S = 3600  # a run that never released its lock (crash) is considered dead after an hour


@dataclass
class Run:
    id: int
    job_id: str
    manual: bool
    started_at: str
    finished_at: str
    status: str
    output: str
    error: str
    duration_ms: int

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "job_id": self.job_id,
            "manual": bool(self.manual),
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "status": self.status,
            "duration_ms": self.duration_ms,
            "output": self.output,
            "error": self.error,
        }


class ScheduleStore:
    """SQLite persistence for jobs and run history (stdlib sqlite3)."""

    def __init__(self, db_path: str | Path = DEFAULT_DB, clock: Clock | None = None):
        self.path = Path(db_path).expanduser()
        self.clock = clock or Clock()

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        conn.executescript(SCHEMA)
        have = {row["name"] for row in conn.execute("PRAGMA table_info(jobs)")}
        for name, ddl in _NEW_COLUMNS:
            if name not in have:
                try:
                    conn.execute(f"ALTER TABLE jobs ADD COLUMN {name} {ddl}")
                except sqlite3.OperationalError:  # another process added it first
                    pass
        return conn

    # -- jobs -------------------------------------------------------------

    def list_jobs(self) -> list[Job]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM jobs ORDER BY name").fetchall()
        return [_row_to_job(row) for row in rows]

    def get(self, job_id: str) -> Job | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return _row_to_job(row) if row else None

    def save(self, job: Job) -> Job:
        """Insert or update a job; keeps next_run_at unless it is empty."""
        _validate_job(job)
        now = _iso(self.clock.now()) or ""
        existed = self.get(job.id) is not None
        anchor = self.clock.now()
        next_run = job.next_run_at or _iso(job.next_after(anchor)) or ""
        trigger = is_trigger(job.schedule_object)
        if trigger:
            next_run = ""  # event-driven: a stale clock time must never survive
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (id, name, prompt, schedule, enabled, channels, runner,
                                  model_profile, created_at, updated_at, next_run_at,
                                  last_run_at, last_status, last_error, run_count,
                                  tz, missed, max_attempts, backoff_s, attempts, source, max_runs, daily_cap,
                                  quiet_hours)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    name = excluded.name, prompt = excluded.prompt, schedule = excluded.schedule,
                    enabled = excluded.enabled, channels = excluded.channels, runner = excluded.runner,
                    model_profile = excluded.model_profile, updated_at = excluded.updated_at,
                    last_status = excluded.last_status, last_error = excluded.last_error,
                    tz = excluded.tz, missed = excluded.missed, max_attempts = excluded.max_attempts,
                    backoff_s = excluded.backoff_s, attempts = excluded.attempts,
                    source = excluded.source, max_runs = excluded.max_runs, daily_cap = excluded.daily_cap,
                    quiet_hours = excluded.quiet_hours,
                    next_run_at = CASE WHEN ? THEN ''
                                      WHEN jobs.next_run_at = '' THEN excluded.next_run_at
                                      ELSE jobs.next_run_at END
                """,
                (
                    job.id, job.name, job.prompt, job.schedule, int(job.enabled),
                    json.dumps(list(job.channels)), job.runner, job.model_profile,
                    job.created_at or now, now, next_run, job.last_run_at, job.last_status,
                    job.last_error, job.run_count, job.tz, job.missed, int(job.max_attempts),
                    int(job.backoff_s), int(job.attempts), job.source, int(job.max_runs), int(job.daily_cap),
                    job.quiet_hours, int(trigger),
                ),
            )
        saved = self.get(job.id)
        assert saved is not None
        if not existed and not job.next_run_at:
            pass  # next_run was computed above
        return saved

    def set_enabled(self, job_id: str, enabled: bool) -> Job | None:
        job = self.get(job_id)
        if job is None:
            return None
        job.enabled = enabled
        job.last_status = "enabled" if enabled else "cancelled"
        job.last_error = ""
        job.updated_at = _iso(self.clock.now()) or ""
        saved = self.save(job)
        if enabled and not is_trigger(saved.schedule_object):
            # Resuming starts from now: a long pause must not look like a missed slot.
            self.set_next_run(saved.id, saved.next_after(self.clock.now()))
            saved = self.get(saved.id) or saved
        return saved

    def cancel(self, job_id: str) -> Job | None:
        """Disable a job (kept in the DB and in history)."""
        return self.set_enabled(job_id, False)

    def enable(self, job_id: str) -> Job | None:
        return self.set_enabled(job_id, True)

    def due_jobs(self, now: datetime) -> list[Job]:
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        now_iso = _iso(now.astimezone(timezone.utc)) or ""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM jobs WHERE enabled = 1 AND next_run_at != '' AND next_run_at <= ? ORDER BY next_run_at",
                (now_iso,),
            ).fetchall()
        jobs = [_row_to_job(row) for row in rows]
        due = []
        for job in jobs:
            try:
                trigger = is_trigger(job.schedule_object)
            except ScheduleError:
                # One damaged row must never stop every other job (row 2416): skip it, say so, keep going.
                log.warning("job %s: unreadable schedule %r; skipped until it is fixed", job.id, job.schedule)
                continue
            if not trigger:
                due.append(job)
        return due

    def set_next_run(self, job_id: str, moment: datetime, *, attempts: int | None = None) -> None:
        with self._connect() as conn:
            if attempts is None:
                conn.execute(
                    "UPDATE jobs SET next_run_at = ?, updated_at = ? WHERE id = ?",
                    (_iso(moment), _iso(self.clock.now()), job_id),
                )
            else:
                conn.execute(
                    "UPDATE jobs SET next_run_at = ?, attempts = ?, updated_at = ? WHERE id = ?",
                    (_iso(moment), int(attempts), _iso(self.clock.now()), job_id),
                )

    def delete(self, job_id: str) -> tuple[Job, list[Run]] | None:
        """Remove a job and its history; returns what was removed so the caller can ``restore`` it (undo)."""
        job = self.get(job_id)
        if job is None:
            return None
        history = self.runs(job_id, 500)
        with self._connect() as conn:
            conn.execute("DELETE FROM runs WHERE job_id = ?", (job_id,))
            conn.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
        return job, history

    def restore(self, snapshot: tuple[Job, list[Run]]) -> Job:
        """Put back a job removed by ``delete`` (same id, state and history)."""
        job, history = snapshot
        saved = self.save(job)
        with self._connect() as conn:
            conn.execute(
                "UPDATE jobs SET last_run_at = ?, run_count = ?, last_status = ?, last_error = ?, "
                "next_run_at = ?, created_at = ?, attempts = 0, running_since = '' WHERE id = ?",
                (job.last_run_at, job.run_count, job.last_status, job.last_error,
                 job.next_run_at, job.created_at or saved.created_at, job.id),
            )
            for run in reversed(history):
                conn.execute(
                    "INSERT INTO runs (job_id, manual, started_at, finished_at, status, output, error, duration_ms) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (run.job_id, int(run.manual), run.started_at, run.finished_at, run.status,
                     run.output, run.error, run.duration_ms),
                )
        restored = self.get(job.id)
        assert restored is not None
        return restored

    # -- one run at a time ------------------------------------------------

    def acquire(self, job_id: str, now: datetime) -> bool:
        """Take the run lock for a job (atomic in SQLite, so it works across the daemon, the CLI and the UI)."""
        stale = _iso(now - timedelta(seconds=LOCK_STALE_S)) or ""
        with self._connect() as conn:
            cursor = conn.execute(
                "UPDATE jobs SET running_since = ? WHERE id = ? AND (running_since = '' OR running_since < ?)",
                (_iso(now), job_id, stale),
            )
            return cursor.rowcount == 1

    def release(self, job_id: str) -> None:
        with self._connect() as conn:
            conn.execute("UPDATE jobs SET running_since = '' WHERE id = ?", (job_id,))

    def count_runs_since(self, job_id: str, since: datetime) -> int:
        """Real runs (ok or failed) after ``since``; a ``missed``/``skipped`` note is not a run."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM runs WHERE job_id = ? AND status NOT IN ('missed', 'skipped') AND started_at > ?",
                (job_id, _iso(since)),
            ).fetchone()
        return int(row[0])

    def stop_job(self, job_id: str, *, reason: str) -> None:
        """Turn a job off for good without touching its last run status (run limit reached)."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE jobs SET enabled = 0, next_run_at = '', last_error = ?, updated_at = ? WHERE id = ?",
                (reason, _iso(self.clock.now()), job_id),
            )

    def record_missed(self, job_id: str, *, when: datetime, note: str) -> None:
        """A slot that passed with nobody running: shown in history as ``missed``; does not count as a run."""
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO runs (job_id, manual, started_at, finished_at, status, output, error, duration_ms) "
                "VALUES (?, 0, ?, ?, 'missed', '', ?, 0)",
                (job_id, _iso(when), _iso(when), note),
            )

    def record_skipped(self, job_id: str, *, when: datetime, note: str) -> None:
        """A slot deliberately not run (quiet hours): a history row, never a run (``run_count``/last status stay)."""
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO runs (job_id, manual, started_at, finished_at, status, output, error, duration_ms) "
                "VALUES (?, 0, ?, ?, 'skipped', ?, '', 0)",
                (job_id, _iso(when), _iso(when), note),
            )

    # -- runs -------------------------------------------------------------

    def record_run(
        self,
        job_id: str,
        *,
        status: str,
        output: str = "",
        error: str = "",
        duration_ms: int = 0,
        started_at: datetime,
        finished_at: datetime,
        manual: bool = False,
    ) -> Run:
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO runs (job_id, manual, started_at, finished_at, status, output, error, duration_ms)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id, int(manual), _iso(started_at), _iso(finished_at), status, output, error, duration_ms,
                ),
            )
            run_id = int(cursor.lastrowid or 0)
            conn.execute(
                "UPDATE jobs SET last_run_at = ?, last_status = ?, last_error = ?, run_count = run_count + 1, updated_at = ? WHERE id = ?",
                (_iso(finished_at), status, error, _iso(self.clock.now()), job_id),
            )
        run = self.get_run(run_id)
        assert run is not None
        return run

    def get_run(self, run_id: int) -> Run | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        return _row_to_run(row) if row else None

    def runs(self, job_id: str | None = None, limit: int = 20) -> list[Run]:
        limit = max(1, min(int(limit), 500))
        with self._connect() as conn:
            if job_id is None:
                rows = conn.execute(
                    "SELECT * FROM runs ORDER BY id DESC LIMIT ?", (limit,)
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM runs WHERE job_id = ? ORDER BY id DESC LIMIT ?",
                    (job_id, limit),
                ).fetchall()
        return [_row_to_run(row) for row in rows]

    def history(self, limit: int = 50) -> list[Run]:
        return self.runs(None, limit)


def _row_to_run(row: sqlite3.Row) -> Run:
    return Run(
        id=int(row["id"]),
        job_id=row["job_id"],
        manual=bool(row["manual"]),
        started_at=row["started_at"] or "",
        finished_at=row["finished_at"] or "",
        status=row["status"] or "",
        output=row["output"] or "",
        error=row["error"] or "",
        duration_ms=int(row["duration_ms"] or 0),
    )


def _quiet_hours_from_spec(value: object, index: int, name: str) -> str:
    """A config job's ``quiet_hours``: a window string, a list of them, or ``{start: HH:MM, end: HH:MM}``.

    Returns the canonical string stored on the job (``''`` = none). The global
    ``proactive.quiet_hours`` uses the mapping shape, so the per-job spec accepts
    it too.
    """
    if value is None or value == "":
        return ""
    try:
        if isinstance(value, dict):
            start, end = value.get("start"), value.get("end")
            if start in (None, "") or end in (None, ""):
                raise ScheduleError("quiet_hours needs both start and end")
            text = f"{start}-{end}"
        elif isinstance(value, (list, tuple)):
            text = ",".join(str(part) for part in value)
        else:
            text = str(value)
        if not text.strip():
            return ""
        parsed = parse_quiet_hours(text)
    except ScheduleError as exc:
        raise ScheduleError(f"schedules.jobs[{index}] ({name}): {exc}") from exc
    if parsed is None:  # not reachable: empty text returned above
        return ""
    return parsed.label


def _declared(raw: dict) -> list[tuple[Job, set[str]]]:
    """Config-declared jobs plus the set of K3 keys the config set explicitly (the rest keep stored state)."""
    cfg = raw.get("schedules") or {}
    if not isinstance(cfg, dict) or not cfg.get("enabled", False):
        return []
    rows = cfg.get("jobs") or []
    if not isinstance(rows, list):
        raise ScheduleError("schedules.jobs must be a list")
    default_tz = str(cfg.get("timezone") or "")
    out: list[tuple[Job, set[str]]] = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ScheduleError(f"schedules.jobs[{index}] must be a mapping")
        name = str(row.get("name") or f"job-{index + 1}")
        schedule = str(row.get("schedule") or "")
        prompt = str(row.get("prompt") or "")
        if not prompt.strip():
            raise ScheduleError(f"schedules.jobs[{index}] ({name}) needs a prompt")
        explicit = {key for key in ("tz", "missed", "max_attempts", "backoff_s", "quiet_hours") if key in row}
        if "retries" in row:
            explicit.add("max_attempts")
        if "tz" not in row and default_tz:
            explicit.add("tz")
        runner = str(row.get("runner") or "llm")
        try:
            attempts = int(row["max_attempts"]) if "max_attempts" in row else (
                int(row["retries"]) + 1 if "retries" in row else DEFAULT_MAX_ATTEMPTS
            )
            backoff = int(row.get("backoff_s", DEFAULT_BACKOFF_S))
        except (TypeError, ValueError) as exc:
            raise ScheduleError(f"schedules.jobs[{index}] ({name}): retries/backoff_s must be whole numbers") from exc
        job = Job(
            id=str(row.get("id") or name),
            name=name,
            prompt=prompt,
            schedule=schedule,
            enabled=bool(row.get("enabled", True)),
            channels=tuple(str(c) for c in (row.get("channels") or ["console"])),
            runner=runner,
            model_profile=str(row.get("model_profile") or ""),
            tz=str(row.get("tz") or default_tz or "local"),
            missed=str(row.get("missed") or default_missed(runner)),
            max_attempts=attempts,
            backoff_s=backoff,
            quiet_hours=_quiet_hours_from_spec(row.get("quiet_hours"), index, name),
        )
        _validate_job(job)
        out.append((job, explicit))
    return out


def declared_jobs_from_config(raw: dict) -> list[Job]:
    """Jobs declared in a config's ``schedules.jobs`` (presets use this)."""
    return [job for job, _ in _declared(raw)]


def ensure_declared(store: ScheduleStore, raw: dict) -> list[Job]:
    """Upsert config-declared jobs, preserving runtime state (and K3 settings the config does not name)."""
    by_id = {job.id: job for job in store.list_jobs()}
    saved: list[Job] = []
    for job, explicit in _declared(raw):
        existing = by_id.get(job.id)
        if existing is None:
            saved.append(store.save(job))
            continue
        merged = Job(
            id=job.id,
            name=job.name,
            prompt=job.prompt,
            schedule=job.schedule,
            enabled=job.enabled,
            channels=job.channels,
            runner=job.runner,
            model_profile=job.model_profile,
            created_at=existing.created_at,
            updated_at="",
            next_run_at=existing.next_run_at,
            last_run_at=existing.last_run_at,
            last_status=existing.last_status,
            last_error=existing.last_error,
            run_count=existing.run_count,
            tz=job.tz if "tz" in explicit else existing.tz,
            missed=job.missed if "missed" in explicit else existing.missed,
            max_attempts=job.max_attempts if "max_attempts" in explicit else existing.max_attempts,
            backoff_s=job.backoff_s if "backoff_s" in explicit else existing.backoff_s,
            quiet_hours=job.quiet_hours if "quiet_hours" in explicit else existing.quiet_hours,
        )
        # A changed schedule or zone gets a fresh next_run_at; otherwise keep it.
        if existing.schedule != job.schedule or merged.tz != existing.tz or not existing.next_run_at:
            merged.next_run_at = ""
        saved.append(store.save(merged))
    return saved


# ---------------------------------------------------------------------------
# runner + scheduler
# ---------------------------------------------------------------------------


Runner = Callable[[Job], str]


@dataclass
class RunOutcome:
    job: Job
    status: str  # ok | failed | skipped
    output: str = ""
    error: str = ""
    duration_ms: int = 0
    started_at: str = ""
    finished_at: str = ""
    skipped_reason: str = ""
    channels: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "job": self.job.public_dict(),
            "status": self.status,
            "output": self.output,
            "error": self.error,
            "duration_ms": self.duration_ms,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "skipped_reason": self.skipped_reason,
            "channels": self.channels,
        }


def _append_outbox(outbox_dir: Path, job: Job, output: str) -> None:
    outbox_dir.mkdir(parents=True, exist_ok=True)
    path = outbox_dir / f"{job.id}.jsonl"
    record = {
        "at": _iso(datetime.now(timezone.utc)),
        "job_id": job.id,
        "job": job.name,
        "output": output,
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


class Scheduler:
    """Tick-driven runner with persistent jobs/history and pluggable channels."""

    def __init__(
        self,
        store: ScheduleStore,
        runner: Runner,
        clock: Clock | None = None,
        *,
        memory=None,
        outbox_dir: str | Path = DEFAULT_OUTBOX,
        speaker: Callable[[str], None] | None = None,
        triggers_enabled: bool = False,
        proactive=None,
        grace_s: float = MISSED_GRACE_S,
    ):
        self.grace_s = float(grace_s)  # a slot later than this counts as "missed" (daemon down, Mac asleep)
        self.store = store
        self.runner = runner
        self.clock = clock or Clock()
        self.memory = memory
        self.outbox_dir = Path(outbox_dir).expanduser()
        self.speaker = speaker
        # Config gate (schedules.triggers.enabled, default false): startup/idle jobs never fire
        # on their own unless this is on. A manual `run_job(..., manual=True)` always works.
        self.triggers_enabled = bool(triggers_enabled)
        self._startup_done = False
        self._idle_fired: set[str] = set()
        # Proactive layer (row 2364, ``jarvis.proactive.ProactiveEngine`` or None = off). It has its own
        # config gates (proactive.enabled and per-feature), independent of ``triggers_enabled``.
        self.proactive = proactive
        self.proactive_events: list = []  # recent proactive events (capped), newest last

    # -- execution --------------------------------------------------------

    def run_job(self, job_id: str, *, now: datetime | None = None, manual: bool = False) -> RunOutcome:
        job = self.store.get(job_id)
        if job is None:
            raise ScheduleError(f"unknown job {job_id!r}")
        if not job.enabled and not manual:
            return RunOutcome(
                job=job,
                status="skipped",
                skipped_reason="disabled",
                started_at=_iso(now or self.clock.now()) or "",
                finished_at=_iso(now or self.clock.now()) or "",
            )
        started = self.clock.now() if now is None else now
        started_iso = _iso(started) or ""
        if not self.store.acquire(job.id, started):
            log.info("job %s skipped: already running (one run at a time)", job.id)
            return RunOutcome(
                job=job, status="skipped", skipped_reason="already running",
                started_at=started_iso, finished_at=started_iso,
            )
        try:
            if not manual:
                quiet = job.quiet_hours_object
                if quiet is not None and quiet.contains(started, job.zone):
                    return self._quiet_skip(job, started, quiet)
            capped = self._model_cap_hit(job, started, manual)
            if capped:
                return capped
            return self._run_locked(job, started, started_iso, now, manual)
        finally:
            self.store.release(job.id)

    def _quiet_skip(self, job: Job, started: datetime, quiet: QuietHours) -> RunOutcome:
        """A due slot inside the job's quiet hours: note it in history, run nothing, keep the next slot.

        The lock is already held, so two daemons cannot write two skip rows for one slot.
        A manual run never reaches here (a person asking for a run outranks the window).
        """
        note = f"skipped: quiet hours ({quiet.label})"
        self.store.record_skipped(job.id, when=started, note=note)
        if job.enabled and not is_trigger(job.schedule_object):
            try:
                next_at = job.next_after(started)
            except ScheduleError:
                next_at = None
            self.store.set_next_run(job.id, next_at or started + timedelta(minutes=1), attempts=0)
        log.info("job %s: %s", job.id, note)
        iso = _iso(started) or ""
        return RunOutcome(
            job=self.store.get(job.id) or job,
            status="skipped",
            output=note,
            skipped_reason="quiet hours",
            started_at=iso,
            finished_at=iso,
        )

    def _model_cap_hit(self, job: Job, started: datetime, manual: bool) -> RunOutcome | None:
        """A job the assistant made may run only ``daily_cap`` times per rolling day (a person's manual run is exempt)."""
        if job.source != MODEL_SOURCE or manual:
            return None
        cap = int(job.daily_cap) or DEFAULT_MODEL_DAILY_CAP
        if self.store.count_runs_since(job.id, started - timedelta(days=1)) < cap:
            return None
        note = f"daily run cap reached ({cap} runs in 24 hours); this run was skipped"
        self.store.record_missed(job.id, when=started, note=note)
        if job.enabled and not is_trigger(job.schedule_object):
            self.store.set_next_run(job.id, job.next_after(started) or started + timedelta(hours=1))
        log.warning("job %s: %s", job.id, note)
        iso = _iso(started) or ""
        return RunOutcome(
            job=self.store.get(job.id) or job, status="skipped", skipped_reason="daily cap",
            started_at=iso, finished_at=iso,
        )

    def _run_locked(self, job: Job, started: datetime, started_iso: str, now: datetime | None, manual: bool) -> RunOutcome:
        try:
            output = self.runner(job)
            status, error = "ok", ""
        except Exception as exc:  # noqa: BLE001 - one bad job must not stop the tick
            output, status, error = "", "failed", _scrub(f"{type(exc).__name__}: {exc}")
        finished = self.clock.now() if now is None else now
        duration_ms = int((finished - started).total_seconds() * 1000)
        channel_notes: dict[str, str] = {}
        if status == "ok":
            channel_notes = self._dispatch(job, output)
        self.store.record_run(
            job.id,
            status=status,
            output=output,
            error=error,
            duration_ms=duration_ms,
            started_at=started,
            finished_at=finished,
            manual=manual,
        )
        failed_for_good = False
        tried = job.attempts + 1
        if job.enabled and not is_trigger(job.schedule_object):
            try:
                next_at = job.next_after(finished)
            except ScheduleError:
                next_at = finished + timedelta(minutes=1)
            attempts_after = 0
            if status == "failed" and not manual:
                if tried < job.max_attempts:
                    delay = min(job.backoff_s * 2 ** (tried - 1), BACKOFF_CAP_S)  # 60, 120, 240 ... no jitter
                    retry_at = finished + timedelta(seconds=delay)
                    if retry_at < next_at:
                        next_at, attempts_after = retry_at, tried
                failed_for_good = attempts_after == 0
            self.store.set_next_run(job.id, next_at, attempts=attempts_after)
        elif status == "failed" and not manual:
            failed_for_good = True
        if job.max_runs and job.run_count + 1 >= int(job.max_runs) and job.enabled:
            self.store.stop_job(job.id, reason=f"stopped after {job.max_runs} runs (run limit)")
        if failed_for_good:
            self._notify_job_failure(job, error, tried, finished)
        # Return the persisted row so callers see the new run_count/status/next run.
        refreshed = self.store.get(job.id)
        if refreshed is not None:
            job = refreshed
        return RunOutcome(
            job=job,
            status=status,
            output=output,
            error=error,
            duration_ms=duration_ms,
            started_at=started_iso,
            finished_at=_iso(finished) or "",
            channels=channel_notes,
        )

    def tick(self, now: datetime | None = None, idle_seconds: float | None = None) -> list[RunOutcome]:
        """Run every due job (once each); returns outcomes in due order.

        ``idle_seconds`` (seconds since the last keyboard/mouse input; None = unknown) drives the
        ``when idle`` jobs: each fires once per idle stretch and re-arms when the user returns.
        """
        moment = (now or self.clock.now()).astimezone(timezone.utc)
        self._heal_clock_jumps(moment)
        outcomes: list[RunOutcome] = []
        for job in self.store.due_jobs(moment):
            try:
                outcomes += self._run_due(job, moment)
            except ScheduleError as exc:
                # A schedule with no next slot inside the scan window must not take the whole tick down.
                log.warning("job %s: schedule error (%s); skipped this tick", job.id, exc)
        outcomes += self._idle_tick(moment, idle_seconds)
        self._proactive_call("tick", moment)
        return outcomes

    def _run_due(self, job: Job, moment: datetime) -> list[RunOutcome]:
        """Run one due job, applying its catch-up policy when the slot is old (never a burst)."""
        due_at = job.next_run
        late = (moment - due_at).total_seconds() if due_at else 0.0
        mode, count = parse_missed(job.missed)
        if late <= self.grace_s or job.attempts or mode == "run_once":
            return [self.run_job(job.id, now=moment)]  # on time, a retry, or run_once (also the legacy default)
        if mode == "skip":
            note = f"daemon was not running at the scheduled time (late by {_human_late(late)}); slot skipped"
            self.store.record_missed(job.id, when=due_at, note=note)
            self.store.set_next_run(job.id, job.next_after(moment))
            log.info("job %s: %s", job.id, note)
            return [RunOutcome(
                job=self.store.get(job.id) or job, status="skipped", skipped_reason="missed",
                started_at=_iso(moment) or "", finished_at=_iso(moment) or "",
            )]
        # run_all:N - the most recent N missed slots, one after the other; older ones are only noted
        slots: list[datetime] = []
        slot = due_at
        while slot is not None and slot <= moment and len(slots) < MAX_SLOT_SCAN:
            slots.append(slot)
            slot = job.next_after(slot)
        dropped = max(0, len(slots) - count)
        if dropped:
            self.store.record_missed(
                job.id, when=slots[0], note=f"{dropped} older missed slot(s) not replayed (limit {count})"
            )
        outcomes: list[RunOutcome] = []
        for _ in slots[dropped:]:
            outcome = self.run_job(job.id, now=moment)
            outcomes.append(outcome)
            if outcome.status != "ok":
                break  # a failing job is not hammered N times in a row
        return outcomes

    def _heal_clock_jumps(self, moment: datetime) -> None:
        """A stored next run later than the legitimate next slot means the clock was set back: pull it in.

        Without this a job whose clock jumped five hours back would wait five extra hours. A job that is
        merely late (stored time in the past) is left alone: ``tick`` runs it once, never a burst.
        """
        for job in self.store.list_jobs():
            if not job.enabled or job.attempts:
                continue  # a retry in progress has its own (earlier) time
            try:
                if is_trigger(job.schedule_object):
                    continue
            except ScheduleError:
                log.warning("job %s: unreadable schedule %r; left alone", job.id, job.schedule)
                continue
            try:
                legit = job.next_after(moment)
            except ScheduleError:
                continue
            stored = job.next_run
            if stored is None:
                if job.next_run_at:
                    # A damaged timestamp would strand the job (the due query compares it as text): reset it.
                    log.warning("job %s: unreadable next run %r; reset to %s", job.id, job.next_run_at, legit)
                    if legit is not None:
                        self.store.set_next_run(job.id, legit)
                continue
            if legit is not None and stored > legit:
                log.warning("job %s: next run %s is later than %s (clock set back?); pulled in", job.id, stored, legit)
                self.store.set_next_run(job.id, legit)

    def _proactive_call(self, method: str, moment: datetime) -> None:
        """Run a proactive engine step and deliver its events; a failure here never breaks the tick."""
        if self.proactive is None:
            return
        try:
            events = getattr(self.proactive, method)(moment) or []
        except Exception as exc:  # noqa: BLE001 - proactive output is a bonus, never fatal
            logging.getLogger(__name__).warning("proactive %s failed (%s)", method, type(exc).__name__)
            return
        self._deliver_events(events)

    def _deliver_events(self, events: list) -> None:
        for event in events:
            self.proactive_events.append(event)
            del self.proactive_events[:-50]
            if self.speaker is not None and getattr(event, "speak", True):
                try:
                    self.speaker(event.text)
                except Exception as exc:  # noqa: BLE001 - a dead speaker must not loop or raise
                    logging.getLogger(__name__).warning("proactive speaker failed (%s)", type(exc).__name__)

    def _notify_job_failure(self, job: Job, error: str, tries: int, moment: datetime) -> None:
        """One calm notice after the last try failed (the engine adds cool-down, daily cap, quiet hours, no sound)."""
        log.warning("job %s failed after %d attempt(s): %s", job.id, tries, error.split(":", 1)[0])
        notify = getattr(self.proactive, "job_failed", None)
        if notify is None:
            return
        try:
            events = notify(job.id, job.name, error, moment, tries) or []
        except Exception as exc:  # noqa: BLE001 - a notice is a bonus, never fatal
            log.warning("job failure notice failed (%s)", type(exc).__name__)
            return
        self._deliver_events(events)

    def run_startup(self, now: datetime | None = None) -> list[RunOutcome]:
        """Run every enabled ``on startup`` job, once per Scheduler (when triggers are enabled)."""
        if self._startup_done:
            return []
        self._startup_done = True
        moment = (now or self.clock.now()).astimezone(timezone.utc)
        self._proactive_call("on_startup", moment)
        if not self.triggers_enabled:
            return []
        return [
            self.run_job(job.id, now=moment)
            for job in self.store.list_jobs()
            if job.enabled and isinstance(job.schedule_object, StartupSchedule)
        ]

    def _idle_tick(self, moment: datetime, idle_seconds: float | None) -> list[RunOutcome]:
        if not self.triggers_enabled or idle_seconds is None:
            return []
        outcomes: list[RunOutcome] = []
        for job in self.store.list_jobs():
            schedule = job.schedule_object
            if not job.enabled or not isinstance(schedule, IdleSchedule):
                continue
            if idle_seconds < schedule.seconds:
                self._idle_fired.discard(job.id)  # user is active again: re-arm
            elif job.id not in self._idle_fired:
                self._idle_fired.add(job.id)
                outcomes.append(self.run_job(job.id, now=moment))
        return outcomes

    def _tts_muted(self) -> bool:
        cfg = getattr(self.proactive, "config", None)
        if cfg is None or not getattr(cfg, "silence_scheduled_tts", False):
            return False
        return bool(self.proactive.quiet_now(self.clock.now()))

    def _dispatch(self, job: Job, output: str) -> dict[str, str]:
        notes: dict[str, str] = {}
        for channel in job.channels:
            try:
                if channel == "console":
                    print(output)
                    notes[channel] = "printed"
                elif channel == "file":
                    _append_outbox(self.outbox_dir, job, output)
                    notes[channel] = f"appended to {self.outbox_dir / (job.id + '.jsonl')}"
                elif channel == "memory" and self.memory is not None:
                    self.memory.remember(f"[scheduled:{job.name}] {output}")
                    notes[channel] = "remembered"
                elif channel == "memory":
                    notes[channel] = "skipped: memory disabled"
                elif channel == "tts" and self._tts_muted():
                    notes[channel] = "skipped: quiet hours"
                elif channel == "tts" and self.speaker is not None:
                    self.speaker(output)
                    notes[channel] = "spoken"
                elif channel == "tts":
                    notes[channel] = "skipped: no speaker configured"
            except Exception as exc:  # noqa: BLE001 - channel failure is recorded, not fatal
                notes[channel] = _scrub(f"error: {type(exc).__name__}: {exc}")
        return notes


def _scrub(text: str) -> str:
    """Failure text is stored and notified: no secret value or token shape may ride along (row 2417, R23)."""
    from . import secrets

    return secrets.scrub_text(text)


def _human_late(seconds: float) -> str:
    if seconds >= 86400:
        return f"{seconds / 86400:.1f} days"
    if seconds >= 3600:
        return f"{seconds / 3600:.1f} hours"
    return f"{max(1, round(seconds / 60))} minutes"


def system_idle_seconds(run: Callable[..., object] | None = None) -> float | None:
    """Seconds since the last keyboard/mouse input on macOS (``ioreg`` HIDIdleTime), else None."""
    import subprocess

    runner = run or subprocess.run
    try:
        proc = runner(["ioreg", "-c", "IOHIDSystem"], capture_output=True, text=True, timeout=3, check=False)
        match = re.search(r'"HIDIdleTime"\s*=\s*(\d+)', getattr(proc, "stdout", "") or "")
        return int(match.group(1)) / 1e9 if match else None
    except Exception:  # noqa: BLE001 - unknown idle time just means idle jobs do not fire
        return None


# ---------------------------------------------------------------------------
# runners for the CLI
# ---------------------------------------------------------------------------


def _is_cloud_model(profile: dict) -> bool:
    """An Ollama ``name:cloud`` / ``name-cloud`` tag is served from a local port but runs (and bills) in the cloud."""
    model = str((profile or {}).get("model") or "").strip().lower()
    return model.endswith(":cloud") or model.endswith("-cloud")


class LLMJobRunner:
    """Run a job prompt through the configured local LLM profile."""

    def __init__(self, config_path: str | Path):
        self.config_path = Path(config_path).expanduser()

    def __call__(self, job: Job) -> str:
        from .stages import build_llm
        from .stages.base import ChatMessage

        cfg = JarvisConfig.load(self.config_path, user_config=False)
        profile_name = job.model_profile or cfg.raw["llm"].get("active_profile")
        profiles = cfg.raw["llm"].get("profiles") or {}
        if profile_name not in profiles:
            raise ScheduleError(f"unknown LLM profile {profile_name!r}")
        if job.source == MODEL_SOURCE:  # an unattended job the assistant made never reaches a paid or remote model
            from .agent_eval import EvalError, assert_profile_is_local

            try:
                assert_profile_is_local(profiles[profile_name])
            except EvalError as exc:
                raise ScheduleError(f"profile {profile_name!r} is not a local model; job refused ({exc})") from exc
            if _is_cloud_model(profiles[profile_name]):
                raise ScheduleError(f"profile {profile_name!r} uses a cloud-hosted model; job refused")
        llm = build_llm(profiles[profile_name])
        reply = llm.complete([ChatMessage(role="user", content=job.prompt)])
        text = (reply.text or "").strip()
        if not text:
            raise ScheduleError("LLM returned an empty reply")
        return text


class DigestRunner:
    """Assemble the morning digest from read-only email/calendar + local notes.

    No sending, no writes to mail/calendar; health/news are local text files
    (missing files are reported as "not configured"), so the preset works
    offline with the fake fixtures.
    """

    def __init__(self, config_path: str | Path, *, now: Callable[[], datetime] | None = None):
        self.config_path = Path(config_path).expanduser()
        self._now = now or (lambda: datetime.now(timezone.utc))

    def __call__(self, job: Job) -> str:
        from .calendar import CalendarQuery, build_calendar_backend
        from .mail import build_email_backend

        cfg = JarvisConfig.load(self.config_path, user_config=False)
        raw = cfg.raw
        now = self._now().astimezone(timezone.utc)
        lines = [f"Morning digest - {now.astimezone().strftime('%A, %d %B %Y')}", ""]

        email_cfg = raw.get("email") or {}
        if email_cfg.get("enabled"):
            backend = build_email_backend(email_cfg)
            if backend is None:
                lines.append("Email: not configured.")
            else:
                try:
                    unread = backend.unread_count()
                    recent = backend.list_recent(5)
                    lines.append(f"Email: {unread} unread, {len(recent)} recent.")
                    for message in recent:
                        lines.append(f"  - [{getattr(message, 'sender', '?')}] {getattr(message, 'subject', '(no subject)')}")
                except Exception as exc:  # noqa: BLE001 - a dead mailbox must not kill the digest
                    lines.append(f"Email: unavailable ({type(exc).__name__}: {exc})")
        else:
            lines.append("Email: disabled in config.")

        calendar_cfg = raw.get("calendar") or {}
        if calendar_cfg.get("enabled"):
            backend = build_calendar_backend(calendar_cfg)
            if backend is None:
                lines.append("Calendar: not configured.")
            else:
                try:
                    # From local midnight today (so a later-morning event still
                    # shows when the digest runs early) through the next 7 days.
                    local_now = now.astimezone()
                    start_day = datetime.combine(local_now.date(), datetime.min.time(), tzinfo=local_now.tzinfo)
                    events = backend.list_events(
                        CalendarQuery(start=start_day, end=start_day + timedelta(days=7))
                    )
                    lines.append(f"Calendar: {len(events)} event(s) in the next 7 days.")
                    for event in events[:8]:
                        start = getattr(event, "start", None)
                        start_text = start.isoformat(timespec="minutes") if hasattr(start, "isoformat") else str(start)
                        lines.append(f"  - {getattr(event, 'title', '(untitled)')} at {start_text}")
                except Exception as exc:  # noqa: BLE001
                    lines.append(f"Calendar: unavailable ({type(exc).__name__}: {exc})")
        else:
            lines.append("Calendar: disabled in config.")

        digest_cfg = raw.get("digest") or {}
        for key, label in (("health_file", "Health"), ("news_file", "News")):
            path_value = str(digest_cfg.get(key) or "")
            if not path_value:
                lines.append(f"{label}: not configured.")
                continue
            path = Path(path_value).expanduser()
            if path.is_file():
                body = path.read_text(encoding="utf-8", errors="replace").strip()
                lines.append(f"{label}:")
                lines.extend(f"  {line}" for line in body.splitlines()[:20] or [""])
            else:
                lines.append(f"{label}: not configured (expected {path}).")

        prompt = str(digest_cfg.get("prompt") or job.prompt)
        lines.append("")
        lines.append(f"Brief: {prompt}")
        return "\n".join(lines)


def build_sinks(
    raw: dict,
    *,
    memory=None,
    outbox_dir: str | Path = DEFAULT_OUTBOX,
    speaker: Callable[[str], None] | None = None,
) -> dict[str, Callable[[Job, str], None]]:
    """Channel handlers used by the CLI (console/file always, memory/tts when wired)."""
    outbox = Path(outbox_dir).expanduser()

    def console(_job: Job, output: str) -> None:
        print(output)

    def file(_job: Job, output: str) -> None:
        _append_outbox(outbox, _job, output)

    def memory_channel(job: Job, output: str) -> None:
        if memory is None:
            raise ScheduleError("memory channel requested but memory is disabled")
        memory.remember(f"[scheduled:{job.name}] {output}")

    def tts(job: Job, output: str) -> None:
        if speaker is None:
            raise ScheduleError("tts channel requested but no speaker is configured")
        speaker(output)

    return {"console": console, "file": file, "memory": memory_channel, "tts": tts}


def builtin_jobs() -> dict[str, dict]:
    """Ready-made job specs shipped with Jarvis, by id. Never saved on their own (row 2405)."""
    from . import builtin_jobs as presets
    from . import learning

    return {str(spec["id"]): dict(spec) for spec in (learning.CONSOLIDATE_JOB, *presets.PRESETS)}


def builtin_job(job_id: str, *, enabled: bool = False) -> Job:
    """A built-in spec as a ``Job``; DISABLED unless asked, so adding it never starts anything by itself."""
    spec = builtin_jobs().get(job_id)
    if spec is None:
        raise ScheduleError(f"unknown built-in job {job_id!r}; known: {', '.join(sorted(builtin_jobs())) or '-'}")
    job = Job(
        id=str(spec["id"]),
        name=str(spec.get("name") or spec["id"]),
        prompt=str(spec.get("target") or ""),
        schedule=str(spec["schedule"]),
        enabled=bool(enabled),
        channels=tuple(spec.get("channels") or ("console",)),
        runner=str(spec.get("runner") or "callable"),
        tz="local",
        missed=str(spec.get("missed") or "skip"),
        max_attempts=1,
        quiet_hours=str(spec.get("quiet_hours") or ""),
    )
    _validate_job(job)
    return job


class CallableJobRunner:
    """Run one allowlisted ``module:function`` target (see ``CALLABLE_TARGETS``) with the config as a dict."""

    def __init__(self, config_path: str | Path):
        self.config_path = str(config_path)

    def __call__(self, job: Job) -> str:
        import importlib

        target = job.prompt.strip()
        if target not in CALLABLE_TARGETS:
            raise ScheduleError(f"callable target {target!r} is not allowed")
        module_name, _, func_name = target.partition(":")
        func = getattr(importlib.import_module(module_name), func_name)
        from .cli_update import load_raw

        return str(func(load_raw(self.config_path)) or "").strip() or "done"


class RoutineJobRunner:
    """Replay one saved routine (``runner: routine``) through the local tools, with no LLM call.

    The routine module owns every rule (allowlist, secret refusal, stop at the
    first failure); this class only hands it the job's routine id and the
    config. A refusal raises, so the scheduler records the run as failed with
    that plain reason in the history.
    """

    def __init__(self, config_path: str | Path):
        self.config_path = str(config_path)

    def __call__(self, job: Job) -> str:
        from .cli_update import load_raw
        from .routines import run_job

        return str(run_job(job.prompt.strip(), load_raw(self.config_path)) or "").strip() or "done"


def make_runner(
    config_path: str | Path,
    *,
    clock: Clock | None = None,
) -> Runner:
    """The CLI runner: per-job ``runner: llm`` (local profile), ``digest``, ``callable`` (allowlisted) or
    ``routine`` (a saved routine replayed without the LLM).

    The clock only affects the digest's timestamp; the LLM runner is stateless
    per job.
    """

    def run(job: Job) -> str:
        if job.runner == "digest":
            return DigestRunner(config_path, now=(clock.now if clock else None))(job)
        if job.runner == "callable":
            return CallableJobRunner(config_path)(job)
        if job.runner == "routine":
            return RoutineJobRunner(config_path)(job)
        return LLMJobRunner(config_path)(job)

    return run