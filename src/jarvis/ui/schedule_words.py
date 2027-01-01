"""A stored schedule in plain words ("Every day at 9:00 am"), never cron text.

Anything this cannot phrase reads "Custom schedule". ``tz`` is the job's zone
(``""`` = UTC, ``local`` = this Mac): a clock time that is not this Mac's says so.
"""

from __future__ import annotations

from .. import i18n, scheduler

_DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


def _clock(hour: int, minute: int) -> str:
    return f"{hour % 12 or 12}:{minute:02d} {'am' if hour < 12 else 'pm'}"


def _every(language: str, seconds: int) -> str:
    for size, unit in ((86400, "day"), (3600, "hour"), (60, "minute"), (1, "second")):
        if seconds % size == 0:
            count = seconds // size
            if count == 1:
                return i18n.t(f"sched.every_{unit}", language)
            return i18n.t(f"sched.every_{unit}s", language).format(n=count)
    return i18n.t("sched.custom", language)


def _at(language: str, key: str, hour: int, minute: int, tz: str, **values) -> str:
    text = i18n.t(key, language).format(time=_clock(hour, minute), **values)
    zone = (tz or "").strip()
    if zone.lower() == "local":
        return text
    if not zone or zone.upper() == "UTC":
        return f"{text} (UTC)"
    return f"{text} ({zone.rsplit('/', 1)[-1].replace('_', ' ')} time)"


def _cron(plan, expression: str, tz: str, language: str) -> str:
    custom = i18n.t("sched.custom", language)
    minute_f, hour_f, day_f, month_f, dow_f = expression.split()
    if month_f != "*":
        return custom
    if day_f == hour_f == dow_f == "*":
        if minute_f.startswith("*/") and minute_f[2:].isdigit():
            return _every(language, int(minute_f[2:]) * 60)
        if minute_f == "*":
            return _every(language, 60)
        return _every(language, 3600) if minute_f.isdigit() else custom
    if day_f == dow_f == "*" and hour_f.startswith("*/") and minute_f.isdigit() and hour_f[2:].isdigit():
        return _every(language, int(hour_f[2:]) * 3600)
    if len(plan.minutes) != 1 or len(plan.hours) != 1:
        return custom
    hour, minute = next(iter(plan.hours)), next(iter(plan.minutes))
    if day_f == "*":
        days = sorted(plan.dows) if dow_f != "*" else list(range(7))
        if len(days) == 7:
            return _at(language, "sched.daily", hour, minute, tz)
        if days == [0, 1, 2, 3, 4]:
            return _at(language, "sched.weekdays", hour, minute, tz)
        if days == [5, 6]:
            return _at(language, "sched.weekends", hour, minute, tz)
        names = [_DAYS[day] for day in days]
        joined = names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"
        return _at(language, "sched.weekly", hour, minute, tz, days=joined)
    if dow_f == "*" and day_f.isdigit():
        return _at(language, "sched.monthly", hour, minute, tz, day=int(day_f))
    return custom


def schedule_words(expression: str, tz: str = "", language: str = "en") -> str:
    text = " ".join(str(expression or "").split())
    if not text:
        return ""
    try:
        plan = scheduler.parse_schedule(text)
        if isinstance(plan, scheduler.StartupSchedule):
            return i18n.t("sched.startup", language)
        if isinstance(plan, scheduler.IdleSchedule):
            return i18n.t("sched.idle", language).format(n=f"{plan.seconds // 60 or 1}")
        if isinstance(plan, scheduler.IntervalSchedule):
            return _every(language, int(plan.seconds))
        if isinstance(plan, scheduler.CronSchedule):
            if text.lower().startswith("daily"):
                return _at(language, "sched.daily", min(plan.hours), min(plan.minutes), tz)
            return _cron(plan, text, tz, language)
    except (scheduler.ScheduleError, ValueError):
        pass  # unreadable schedule: use the generic wording
    return i18n.t("sched.custom", language)
