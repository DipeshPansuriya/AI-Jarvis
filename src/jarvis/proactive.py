"""Proactive layer (row 2364): quiet hours, opening briefing, system alerts. All default OFF.

The assistant only speaks unprompted when ``proactive.enabled`` is true AND the
specific feature is on. Three safety rules shape the code:

* Quiet hours: nothing proactive is produced inside the window. A briefing or
  alert held back by the window is not consumed; it is delivered once after it.
* Alerts never loop: every alert key has a cool-down (floor
  ``MIN_COOLDOWN_MINUTES`` no matter the config), a per-day cap, and the state
  is persisted so a restart does not repeat it. A clock that goes backwards
  stays quiet. Several alerts in one check are one event (one sound, not three).
* Connector text is untrusted: the briefing keeps a plain, scrubbed ``text`` for
  speech and a ``marked`` copy wrapped as UNTRUSTED DATA for any model context.

stdlib only. Idea source: OpenJarvis proactive agent (Apache-2.0), re-implemented.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import shutil
import tempfile
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Callable

from .connectors.common import clean_text, mark_untrusted, strip_marker

log = logging.getLogger(__name__)

DEFAULT_STATE = "~/.jarvis/proactive_state.json"
MIN_COOLDOWN_MINUTES = 5
DEFAULT_COOLDOWN_MINUTES = 60.0
MAX_ALERTS_PER_DAY = 20
MAX_CLOCK_SKEW = timedelta(days=1)  # a stored "last" further ahead than this came from a bad clock
MAX_BRIEFING_ATTEMPTS = 3


# ---------- quiet hours ----------


def _parse_hhmm(value: str, label: str) -> int:
    match = re.fullmatch(r"\s*(\d{1,2}):(\d{2})\s*", str(value or ""))
    if not match or int(match.group(1)) > 23 or int(match.group(2)) > 59:
        raise ValueError(f"{label} must be HH:MM (24 hour), got {value!r}")
    return int(match.group(1)) * 60 + int(match.group(2))


class QuietHours:
    """A daily window (may wrap midnight) in which nothing proactive is produced."""

    def __init__(self, start: str, end: str, tz: tzinfo | None = None):
        self.start = _parse_hhmm(start, "quiet_hours.start")
        self.end = _parse_hhmm(end, "quiet_hours.end")
        self.tz = tz

    def contains(self, moment: datetime) -> bool:
        if self.start == self.end:
            return False
        local = moment.astimezone(self.tz) if self.tz else moment.astimezone()
        minute = local.hour * 60 + local.minute
        if self.start < self.end:
            return self.start <= minute < self.end
        return minute >= self.start or minute < self.end


# ---------- persisted state / cool-down ----------


class StateStore:
    """Tiny JSON state file (0600, atomic writes). Read fresh each time so two users of one file do not clobber."""

    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser()
        self._lock = threading.Lock()

    def load(self) -> dict:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def update(self, mutate: Callable[[dict], None]) -> dict:
        with self._lock:
            data = self.load()
            mutate(data)
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".proactive-")
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    json.dump(data, handle)
                os.chmod(tmp, 0o600)
                os.replace(tmp, self.path)
            except OSError:
                pass  # a read-only home must not crash the app; worst case the cool-down is in-memory only
            return data


def _finite(value, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _int(value, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _parse_last(entry: dict) -> datetime | None:
    """The stored ``last`` as an aware UTC datetime (naive = UTC); None when missing or unreadable."""
    try:
        last = datetime.fromisoformat(str(entry["last"]))
    except (KeyError, ValueError, TypeError):
        return None
    return last.replace(tzinfo=timezone.utc) if last.tzinfo is None else last.astimezone(timezone.utc)


class AlertCooldown:
    def __init__(self, path: "str | Path | StateStore", cooldown_minutes: float = DEFAULT_COOLDOWN_MINUTES, max_per_day: int = 3):
        self.store = path if isinstance(path, StateStore) else StateStore(path)
        minutes = _finite(cooldown_minutes, DEFAULT_COOLDOWN_MINUTES)  # NaN/inf must never disable the floor
        self.cooldown_s = max(minutes, MIN_COOLDOWN_MINUTES) * 60
        self.max_per_day = max(1, min(_int(max_per_day, 3), MAX_ALERTS_PER_DAY))
        self._memory: dict[str, dict] = {}  # fallback when the file cannot be written

    def _entry(self, key: str) -> dict:
        disk = (self.store.load().get("alerts") or {}).get(key) or {}
        mem = self._memory.get(key) or {}
        disk = disk if isinstance(disk, dict) else {}
        floor = datetime.min.replace(tzinfo=timezone.utc)
        return max((disk, mem), key=lambda e: _parse_last(e) or floor)

    def allow(self, key: str, now: datetime) -> bool:
        entry = self._entry(key)
        if not entry:
            return True
        last = _parse_last(entry)
        if last is None:
            return True
        now_u = now.astimezone(timezone.utc)
        if last - now_u > MAX_CLOCK_SKEW:
            return True  # written by a clock that was far ahead: stale, do not block for weeks
        if now_u < last or (now_u - last).total_seconds() < self.cooldown_s:
            return False  # inside the cool-down, or the clock went backwards a little
        day = now_u.date().isoformat()
        if entry.get("day") == day and _int(entry.get("count", 0)) >= self.max_per_day:
            return False
        return True

    def record(self, key: str, now: datetime) -> None:
        now_u = now.astimezone(timezone.utc)
        day = now_u.date().isoformat()
        prev = self._entry(key)
        count = _int(prev.get("count", 0)) + 1 if prev.get("day") == day else 1
        entry = {"last": now_u.isoformat(), "day": day, "count": count}
        self._memory[key] = entry

        def mutate(data: dict) -> None:
            alerts = data.get("alerts")
            if not isinstance(alerts, dict):
                alerts = data["alerts"] = {}
            alerts[key] = entry

        self.store.update(mutate)


# ---------- system checks ----------


@dataclass(frozen=True)
class Alert:
    key: str
    message: str


def parse_pmset(text: str) -> tuple[int, bool] | None:
    """(percent, on_ac_or_charging) from ``pmset -g batt`` output, None when there is no battery."""
    match = re.search(r"(\d{1,3})%;\s*([A-Za-z ]+?);", text or "")
    if not match:
        return None
    on_ac = "ac power" in (text or "").lower() or match.group(2).strip().lower() in ("charging", "charged", "finishing charge")
    return int(match.group(1)), bool(on_ac)


def check_battery(low_percent: float, run: Callable | None = None) -> Alert | None:
    import subprocess

    runner = run or subprocess.run
    try:
        proc = runner(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=5, check=False)
        if int(getattr(proc, "returncode", 0) or 0) != 0:
            return None
        parsed = parse_pmset(getattr(proc, "stdout", "") or "")
    except Exception:  # noqa: BLE001 - an unreadable battery is just no alert
        return None
    if parsed is None:
        return None
    percent, on_ac = parsed
    if on_ac or percent > low_percent:
        return None
    return Alert("battery", f"Battery is at {percent} percent and not charging. Please plug in the charger.")


def check_disk(path: str, low_gb: float, disk_usage: Callable | None = None) -> Alert | None:
    try:
        free_gb = (disk_usage or shutil.disk_usage)(os.path.expanduser(path)).free / 1e9
    except OSError:
        return None
    if free_gb >= low_gb:
        return None
    return Alert("disk", f"Disk space is low: only {free_gb:.1f} GB free.")


def check_load(factor: float, loadavg: Callable | None = None, cpu_count: Callable | None = None) -> Alert | None:
    try:
        one_minute = (loadavg or os.getloadavg)()[0]
    except (OSError, AttributeError):
        return None
    cores = max(1, int((cpu_count or os.cpu_count)() or 1))
    if one_minute / cores < factor:
        return None
    return Alert("load", f"The system load is high: {one_minute:.1f} on {cores} cores.")


# ---------- engine ----------


@dataclass
class ProactiveEvent:
    kind: str  # "briefing" | "alert"
    text: str  # plain and scrubbed: safe to speak or show
    marked: str  # the same content wrapped as UNTRUSTED DATA for any model context
    at: datetime
    speak: bool = True


@dataclass
class ProactiveConfig:
    state_path: str = DEFAULT_STATE
    quiet: QuietHours | None = None
    silence_scheduled_tts: bool = False
    briefing_enabled: bool = False
    briefing_include: tuple[str, ...] = ("weather", "calendar", "news")
    briefing_speak: bool = True
    alerts_enabled: bool = False
    check_interval_s: float = 120.0
    cooldown_minutes: float = 60.0
    max_per_day: int = 3
    low_battery_percent: float = 15.0
    low_disk_gb: float = 5.0
    disk_path: str = "/"
    high_load_factor: float = 2.0
    job_failure_notices: bool = True  # a scheduled job that failed on its last try (row 2399)


MAX_PENDING_FAILURES = 5


class ProactiveEngine:
    def __init__(
        self,
        config: ProactiveConfig,
        *,
        notify: Callable[[ProactiveEvent], None] | None = None,
        banner: Callable[[str], None] | None = None,
        providers: dict[str, Callable[[], str]] | None = None,
        tz: tzinfo | None = None,
        run: Callable | None = None,
        disk_usage: Callable | None = None,
        loadavg: Callable | None = None,
        cpu_count: Callable | None = None,
    ):
        self.config = config
        self.notify = notify
        self.banner = banner
        self.providers = dict(providers or {})
        self.tz = tz
        self.run = run
        self.disk_usage = disk_usage
        self.loadavg = loadavg
        self.cpu_count = cpu_count
        self.state = StateStore(config.state_path)  # ONE store: briefing and alerts never lose each other's update
        self.cooldown = AlertCooldown(self.state, config.cooldown_minutes, config.max_per_day)
        self._launch_pending = False
        self._briefed_date = ""
        self._briefing_attempts = 0
        self._last_check: datetime | None = None
        self._pending_failures: dict[str, tuple[str, str, int]] = {}  # job id -> (name, reason, tries)

    # -- helpers --

    def quiet_now(self, now: datetime) -> bool:
        return bool(self.config.quiet and self.config.quiet.contains(now))

    def _today(self, now: datetime) -> str:
        return (now.astimezone(self.tz) if self.tz else now.astimezone()).date().isoformat()

    def _emit(self, events: list[ProactiveEvent]) -> list[ProactiveEvent]:
        for event in events:
            delivered = True
            if self.notify is not None:
                try:
                    self.notify(event)
                except Exception as exc:  # noqa: BLE001 - a failing speaker must not break the tick
                    delivered = False
                    log.warning("proactive %s delivery failed (%s)", event.kind, type(exc).__name__)
            if event.kind == "briefing":
                self._briefing_after_delivery(event, delivered)
        return events

    def _briefing_after_delivery(self, event: ProactiveEvent, delivered: bool) -> None:
        """Mark the day's briefing done only once it was delivered; a dead speaker gets a few retries, not a loop."""
        today = self._today(event.at)
        if not delivered:
            self._briefing_attempts += 1
            if self._briefing_attempts < MAX_BRIEFING_ATTEMPTS:
                self._launch_pending = True  # try again on the next tick
                self._briefed_date = ""
                return
            log.warning("proactive briefing given up after %d failed deliveries", self._briefing_attempts)
        self._briefed_date = today
        self.state.update(lambda data: data.__setitem__("briefing_date", today))

    # -- entry points --

    def on_startup(self, now: datetime) -> list[ProactiveEvent]:
        """First launch of the app: arm the opening briefing (delivered now, or after quiet hours)."""
        if not self.config.briefing_enabled:
            return []
        self._launch_pending = True
        return self._emit(self._maybe_briefing(now))

    def job_failed(self, job_id: str, job_name: str, error: str, now: datetime, tries: int = 1) -> list[ProactiveEvent]:
        """A scheduled job failed on its last try: one calm, silent notice, with the alert cool-down rules.

        Quiet hours hold it until they end (the latest failure per job); a job already announced within its
        cool-down, or past the daily cap, is not announced again. The text is scrubbed and never spoken.
        """
        if not self.config.job_failure_notices:
            return []
        reason = clean_text(str(error).replace("\n", " "), 120)
        self._pending_failures[str(job_id)] = (clean_text(job_name, 60), reason, int(tries))
        while len(self._pending_failures) > MAX_PENDING_FAILURES:
            self._pending_failures.pop(next(iter(self._pending_failures)))
        return self._emit(self._maybe_failure_notices(now))

    def _maybe_failure_notices(self, now: datetime) -> list[ProactiveEvent]:
        if not self._pending_failures or self.quiet_now(now):
            return []
        pending, self._pending_failures = self._pending_failures, {}
        fresh = [(jid, item) for jid, item in pending.items() if self.cooldown.allow(f"job-failed:{jid}", now)]
        if not fresh:
            return []
        for jid, _ in fresh:
            self.cooldown.record(f"job-failed:{jid}", now)
        parts = [
            f'The scheduled job "{name}" did not finish after {tries} {"try" if tries == 1 else "tries"} ({reason}).'
            for _, (name, reason, tries) in fresh
        ]
        text = clean_text(" ".join(parts) + " It will try again at its next scheduled time.", 600)
        return [ProactiveEvent("alert", text, mark_untrusted("scheduler", text, 600), now, speak=False)]

    def tick(self, now: datetime) -> list[ProactiveEvent]:
        events = self._maybe_briefing(now)
        events += self._maybe_failure_notices(now)
        events += self._maybe_alerts(now)
        return self._emit(events)

    # -- briefing --

    def _maybe_briefing(self, now: datetime) -> list[ProactiveEvent]:
        if not (self.config.briefing_enabled and self._launch_pending) or self.quiet_now(now):
            return []
        today = self._today(now)
        done = self._briefed_date or self.state.load().get("briefing_date", "")
        self._launch_pending = False
        if done == today:
            self._briefed_date = today
            return []
        text = self._compose_briefing(now)
        return [ProactiveEvent("briefing", text, mark_untrusted("proactive briefing", text, 6000), now,
                               speak=self.config.briefing_speak)]

    def _compose_briefing(self, now: datetime) -> str:
        local = now.astimezone(self.tz) if self.tz else now.astimezone()
        lines = [f"Good day. Here is your briefing for {local.strftime('%A, %d %B')}."]
        for name in self.config.briefing_include:
            provider = self.providers.get(name)
            if provider is None:
                continue
            try:
                body = strip_marker(provider())
            except Exception as exc:  # noqa: BLE001 - one dead source must not cancel the briefing
                lines.append(f"{name.capitalize()} is unavailable right now ({type(exc).__name__}).")
                continue
            if body:
                lines.append(body)
        return clean_text("\n".join(lines), 6000)

    # -- alerts --

    def _maybe_alerts(self, now: datetime) -> list[ProactiveEvent]:
        cfg = self.config
        if not cfg.alerts_enabled or self.quiet_now(now):
            return []
        if self._last_check is not None and 0 <= (now - self._last_check).total_seconds() < cfg.check_interval_s:
            return []
        self._last_check = now
        found = [
            check_battery(cfg.low_battery_percent, self.run),
            check_disk(cfg.disk_path, cfg.low_disk_gb, self.disk_usage),
            check_load(cfg.high_load_factor, self.loadavg, self.cpu_count),
        ]
        fresh = [a for a in found if a is not None and self.cooldown.allow(a.key, now)]
        if not fresh:
            return []
        for alert in fresh:
            self.cooldown.record(alert.key, now)
        text = " ".join(a.message for a in fresh)
        if self.banner is not None:
            try:
                self.banner(text)
            except Exception as exc:  # noqa: BLE001 - a banner is extra, never fatal
                log.warning("proactive alert banner failed (%s)", type(exc).__name__)
        return [ProactiveEvent("alert", text, mark_untrusted("system alert", text, 1000), now, speak=False)]


def default_providers(raw: dict, *, fetcher=None) -> dict[str, Callable[[], str]]:
    """Briefing sources built from config: weather/news (connectors) and the read-only calendar."""
    from .connectors import build_connectors

    providers: dict[str, Callable[[], str]] = {}
    built, _problems = build_connectors(raw, fetcher=fetcher)
    if "weather" in built:
        providers["weather"] = built["weather"].report
    if "news" in built:
        providers["news"] = lambda: built["news"].headlines(3, summaries=False)
    cal_cfg = raw.get("calendar") or {}
    if cal_cfg.get("enabled"):
        def calendar() -> str:
            from .calendar import CalendarQuery, build_calendar_backend

            backend = build_calendar_backend(cal_cfg)
            if backend is None:
                return ""
            local = datetime.now().astimezone()
            start = datetime.combine(local.date(), datetime.min.time(), tzinfo=local.tzinfo)
            events = backend.list_events(CalendarQuery(start=start, end=start + timedelta(days=1)))
            if not events:
                return "Calendar: nothing scheduled today."
            parts = []
            for ev in events[:6]:
                when = getattr(ev, "start", None)
                stamp = when.astimezone().strftime("%H:%M") if hasattr(when, "astimezone") else str(when)
                parts.append(f"{getattr(ev, 'title', '(untitled)')} at {stamp}")
            return f"Calendar: {len(events)} event(s) today: " + "; ".join(parts) + "."

        providers["calendar"] = calendar
    return providers


def silent_banner(raw: dict) -> Callable[[str], None]:
    """A system alert as a macOS notification without sound (the timers' notification path)."""
    from .config import assistant_name
    from .reminders import notify

    title = f"{assistant_name(raw)} alert"
    return lambda text: notify(title, text, sound=False)


def from_config(
    raw: dict,
    *,
    banner: Callable[[str], None] | None = None,
    notify: Callable[[ProactiveEvent], None] | None = None,
    providers: dict | None = None,
    tz: tzinfo | None = None,
    fetcher=None,
    **injected,
) -> ProactiveEngine | None:
    """Build the engine from ``proactive:``; None when the master switch is off. Raises ValueError on a bad value."""
    section = (raw or {}).get("proactive")
    if not isinstance(section, dict) or not section.get("enabled", False):
        return None
    qh = section.get("quiet_hours") or {}
    al = section.get("alerts") or {}
    br = section.get("briefing") or {}
    quiet = None
    if qh.get("enabled", False):
        try:
            quiet = QuietHours(qh.get("start", "22:00"), qh.get("end", "07:00"), tz)
        except ValueError as exc:
            raise ValueError(f"proactive.quiet_hours: {exc}") from None
    for label, value in (
        ("check_interval_s", al.get("check_interval_s", 120)), ("cooldown_minutes", al.get("cooldown_minutes", 60)),
        ("low_battery_percent", al.get("low_battery_percent", 15)), ("low_disk_gb", al.get("low_disk_gb", 5)),
        ("high_load_factor", al.get("high_load_factor", 2.0)),
    ):
        try:
            finite = math.isfinite(float(value))
        except (TypeError, ValueError):
            finite = True  # the ProactiveConfig conversion below reports a non-number
        if not finite:
            raise ValueError(f"proactive.alerts.{label} must be a finite number, got {value!r}")
    try:
        config = ProactiveConfig(
            state_path=str(section.get("state_path") or DEFAULT_STATE),
            quiet=quiet,
            silence_scheduled_tts=bool(qh.get("silence_scheduled_tts", False)),
            briefing_enabled=bool(br.get("enabled", False)),
            briefing_include=tuple(str(x) for x in (br.get("include") or ("weather", "calendar", "news"))),
            briefing_speak=bool(br.get("speak", True)),
            alerts_enabled=bool(al.get("enabled", False)),
            check_interval_s=max(float(al.get("check_interval_s", 120)), 30.0),
            cooldown_minutes=float(al.get("cooldown_minutes", 60)),
            max_per_day=int(al.get("max_per_day", 3)),
            low_battery_percent=float(al.get("low_battery_percent", 15)),
            low_disk_gb=float(al.get("low_disk_gb", 5)),
            disk_path=str(al.get("disk_path", "/")),
            high_load_factor=float(al.get("high_load_factor", 2.0)),
            job_failure_notices=bool(al.get("job_failures", True)),
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"proactive config is invalid: {exc}") from None
    if providers is None:
        providers = default_providers(raw, fetcher=fetcher) if config.briefing_enabled else {}
    return ProactiveEngine(config, notify=notify, banner=banner, providers=providers, tz=tz, **injected)
