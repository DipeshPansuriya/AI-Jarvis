"""Natural-language schedules: words in, one canonical schedule plus a plain echo out (row 2399, lane K3).

``parse_when("every weekday at 9")`` returns a ``ParsedWhen`` with

* ``schedule``: a string the scheduler already accepts (``0 9 * * 1-5``, ``daily 07:30``, ``every 2 hours``),
* ``echo``: the sentence to show the person so they confirm what will really run (it is built FROM the
  canonical schedule, never from the input words, so it cannot disagree with what is saved),
* ``assumptions``: anything we filled in ("no time given: using 9:00 AM"), shown next to the echo,
* ``error``: when we are not sure. Ambiguous or invalid input is refused with a hint, never guessed.

Understands English, Hinglish in Latin letters (``roz subah 8 baje``, ``har somvar``) and a little
Devanagari. Pure text work: no model, no network, no clock. ``describe_schedule`` turns any stored schedule
(including old cron jobs) into the same plain sentence for lists.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .scheduler import CronSchedule, IdleSchedule, IntervalSchedule, ScheduleError, StartupSchedule, parse_schedule

MAX_TEXT = 200
MIN_INTERVAL_S = 60
MAX_INTERVAL_S = 366 * 86400
DEFAULT_TIME = (9, 0)
DAYPART_DEFAULT = {"morning": (8, 0), "afternoon": (14, 0), "evening": (18, 0), "night": (21, 0)}

HINT = "Try 'every weekday at 9', 'daily 07:30', 'every 2 hours' or 'on the 1st of every month'."


@dataclass(frozen=True)
class ParsedWhen:
    ok: bool
    schedule: str = ""
    echo: str = ""
    assumptions: tuple[str, ...] = ()
    error: str = ""


def _fail(message: str) -> ParsedWhen:
    return ParsedWhen(False, error=f"{message} {HINT}" if "Try '" not in message else message)


# ---------------------------------------------------------------------------
# vocabulary
# ---------------------------------------------------------------------------

_DEVANAGARI = (
    ("रोज़ाना", " roz "), ("रोजाना", " roz "), ("रोज़", " roz "), ("रोज", " roz "), ("हर", " har "),
    ("सुबह", " subah "), ("शाम", " shaam "), ("रात", " raat "), ("दोपहर", " dopahar "), ("बजे", " baje "),
    ("सोमवार", " somvar "), ("मंगलवार", " mangalvar "), ("बुधवार", " budhvar "), ("गुरुवार", " guruvar "),
    ("शुक्रवार", " shukravar "), ("शनिवार", " shanivar "), ("रविवार", " ravivar "), ("घंटे", " ghante "),
    ("घण्टे", " ghante "), ("मिनट", " minute "), ("महीने", " mahine "), ("तारीख़", " tarikh "), ("तारीख", " tarikh "),
    ("दिन", " din "),
)

_DAY_WORDS = {
    0: r"mon(?:day)?s?|somvar|somwar",
    1: r"tue(?:s|sday)?s?|mangalvar|mangalwar|mangal",
    2: r"wed(?:nesday)?s?|budhvar|budhwar|budh",
    3: r"thu(?:r|rs|rsday)?s?|guruvar|guruwar|brihaspativar|veervar|brihaspatiwar",
    4: r"fri(?:day)?s?|shukravar|shukrawar|shukra",
    5: r"sat(?:urday)?s?|shanivar|shaniwar|shani",
    6: r"sun(?:day)?s?|ravivar|raviwar|itwar|itvar|ravi",
}
_DAY_RE = {index: re.compile(rf"\b(?:{words})\b") for index, words in _DAY_WORDS.items()}
_ANY_DAY = re.compile(r"\b(?:" + "|".join(_DAY_WORDS.values()) + r")\b")
_RANGE_WORD = r"(?:to|through|thru|se|-)"

_MONTHS = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t|tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_ONE_OFF = re.compile(
    rf"\b(?:tomorrow|today|tonight|yesterday|next|kal|aaj|parso|in\s+\d+\s*(?:min|minute|hour|hr|day|week)s?)\b"
    rf"|\b{_MONTHS}\s+\d{{1,2}}\b|\b\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTHS}\b"
)
_FILLER = {
    "at", "the", "of", "on", "in", "every", "each", "and", "aur", "ko", "ki", "ka", "ke", "mein", "hai", "a", "an",
    "from", "to", "through", "thru", "se", "oclock", "clock", "only", "please", "run", "time", "day", "baje",
    "month", "mahine", "mahina", "tarikh", "date", "har", "roz", "rozana", "din", "daily", "everyday", "monthly",
    "weekly", "hourly", "weekdays", "weekday", "weekends", "weekend", "workdays", "morning", "afternoon", "evening",
    "night", "subah", "shaam", "raat", "dopahar", "noon", "midnight",
}


def _clean(text: str) -> str | None:
    if any(ord(ch) < 32 and ch not in "\t\n" for ch in text):
        return None
    out = text.lower().strip()
    for word, repl in _DEVANAGARI:
        out = out.replace(word, repl)
    out = out.replace("a.m.", "am").replace("p.m.", "pm").replace("o'clock", " oclock ").replace("’", "'")
    out = re.sub(r"[,.;!?()\"]", " ", out)
    out = re.sub(r"\s+", " ", out).strip()
    return out


def _take(pattern: str | re.Pattern, text: str) -> tuple[re.Match | None, str]:
    """First match of ``pattern`` and ``text`` with that match blanked out."""
    match = re.search(pattern, text)
    if not match:
        return None, text
    return match, text[: match.start()] + " " + text[match.end():]


# ---------------------------------------------------------------------------
# parse
# ---------------------------------------------------------------------------


def parse_when(text: str, *, lang: str = "en", tz: str | None = None) -> ParsedWhen:
    """Turn a phrase into a canonical schedule + echo; refuse (``ok=False``) rather than guess."""
    raw = text if isinstance(text, str) else ""
    if not raw.strip():
        return _fail("Tell me when it should run.")
    if len(raw) > MAX_TEXT:
        return _fail("That is too long for a schedule.")
    cleaned = _clean(raw)
    if cleaned is None:
        return _fail("I could not read that.")
    # Forms the scheduler already knows (cron, 'daily 07:30', 'every 30 minutes', '@hourly', 'on startup').
    try:
        known = parse_schedule(raw.strip())
    except ScheduleError:
        known = None
    if known is not None:
        if isinstance(known, IntervalSchedule) and not MIN_INTERVAL_S <= known.seconds <= MAX_INTERVAL_S:
            return _fail("Run more often than once a minute, or less than once a year, is not allowed.")
        return _done(raw.strip(), (), lang, tz)
    return _parse_words(cleaned, lang, tz)


def _done(schedule: str, assumptions: tuple[str, ...], lang: str, tz: str | None) -> ParsedWhen:
    return ParsedWhen(True, schedule, describe_schedule(schedule, lang=lang, tz=tz), assumptions)


def _parse_words(text: str, lang: str, tz: str | None) -> ParsedWhen:
    assumptions: list[str] = []
    rest = f" {text} "
    if _ONE_OFF.search(rest):
        return _fail("That sounds like a one-time reminder; a schedule must repeat.")
    if re.search(r"\b(?:year|yearly|annual|annually)\b", rest):
        return _fail("Yearly schedules are not supported.")
    if re.search(r"\blast\s+day\b", rest):
        return _fail("'Last day of the month' is not supported; pick a day from 1 to 28.")

    # -- how often: an interval ("every 2 hours", "har ghante", "hourly") --
    interval = None
    match, rest = _take(r"\b(?:every|each|har)\s+(half\s+an?\s+hour|half\s+hour|other\s+hour)\b", rest)
    if match:
        interval = (30 * 60) if "half" in match.group(1) else (2 * 3600)
    if interval is None:
        match, rest = _take(r"\bhourly\b", rest)
        if match:
            interval = 3600
    if interval is None:
        pattern = (
            r"\b(?:every|each|har)\s+(?:(\d+(?:\.\d+)?)\s*)?"
            r"(second|sec|minute|min|hour|hr|ghante|ghanta|ghantey|week|hafte|hafta|day|din)s?\b"
        )
        match, rest = _take(pattern, rest)
        if match:
            number = float(match.group(1)) if match.group(1) else None
            unit = match.group(2)
            if unit in ("day", "din") and number in (None, 1.0):
                rest += " roz "  # "every day" is a daily schedule, handled below
            elif unit in ("week", "hafte", "hafta") and number in (None, 1.0):
                return _fail("Which day of the week? For example 'every Monday at 9'.")
            else:
                per = {"second": 1, "sec": 1, "minute": 60, "min": 60, "hour": 3600, "hr": 3600, "ghante": 3600,
                       "ghanta": 3600, "ghantey": 3600, "day": 86400, "din": 86400, "week": 604800,
                       "hafte": 604800, "hafta": 604800}[unit]
                interval = int((number if number is not None else 1) * per)
    if interval is not None:
        if re.search(r"\d|:|\b(?:am|pm|baje)\b", rest) or _ANY_DAY.search(rest) or re.search(
            r"\b(?:weekdays?|weekends?|monthly|noon|midnight|morning|evening|night|subah|shaam|raat)\b", rest
        ):
            return _fail("An 'every N hours/minutes/days' schedule cannot also have a time of day or weekday.")
        left = _leftover(rest)
        if left:
            return _fail(f"I did not understand '{left}'.")
        if not MIN_INTERVAL_S <= interval <= MAX_INTERVAL_S:
            return _fail("Run more often than once a minute, or less than once a year, is not allowed.")
        return _done(_interval_text(interval), tuple(assumptions), lang, tz)

    # -- time of day --
    hour_minute, rest, daypart, error = _time_of_day(rest, assumptions)
    if error:
        return _fail(error)

    # -- which days --
    days = _weekdays(rest)
    if days is not None:
        day_set, rest = days
    else:
        day_set = None
    monthly = re.search(r"\b(?:monthly|(?:every|each|har)\s+(?:month|mahine|mahina))\b|\bmahine\b", rest)
    daily = re.search(r"\b(?:daily|everyday|roz|rozana|(?:every|each|har)\s+(?:day|din))\b", rest) or (
        re.search(r"\b(?:every|each|har)\s+(?:morning|afternoon|evening|night|subah|shaam|raat|dopahar)\b", rest)
        or (daypart and re.search(r"\b(?:every|each|har|roz|rozana)\b", rest))
    )

    dom = None
    if monthly:
        _, rest = _take(r"\b(?:monthly|(?:every|each|har)\s+(?:month|mahine|mahina)|mahine)\b", rest)
        number = _day_of_month(rest)
        if number is None:
            dom = (1, True)
        elif isinstance(number, str):
            return _fail(number)
        else:
            dom = (number[0], False)
            rest = number[1]
    if dom is not None and day_set is not None:
        return _fail("Pick either days of the week or a day of the month, not both.")
    if daily and (dom is not None or day_set is not None):
        # "every day" plus a weekday list: the weekdays win only if it was a daypart ("every monday morning")
        _, rest = _take(r"\b(?:daily|everyday|roz|rozana|(?:every|each|har)\s+(?:day|din))\b", rest)
    left = _leftover(rest)
    if left:
        return _fail(f"I did not understand '{left}'.")

    if hour_minute is None:
        if daypart:
            hour_minute = DAYPART_DEFAULT[daypart]
            assumptions.append(f"No exact time given: using {_time12(*hour_minute)} for the {daypart}.")
        else:
            hour_minute = DEFAULT_TIME
            assumptions.append(f"No time given: using {_time12(*hour_minute)}.")
    hour, minute = hour_minute

    if dom is not None:
        day, assumed = dom
        if assumed:
            assumptions.append("No day given: using the 1st of the month.")
        if day > 28:
            assumptions.append(f"Months without a {_ordinal(day)} are skipped.")
        return _done(f"{minute} {hour} {day} * *", tuple(assumptions), lang, tz)
    if day_set is not None:
        return _done(f"{minute} {hour} * * {_cron_days(day_set)}", tuple(assumptions), lang, tz)
    if daily:
        return _done(f"daily {hour:02d}:{minute:02d}", tuple(assumptions), lang, tz)
    return _fail("How often? Say 'every day', a weekday, or 'every N hours'.")


def _leftover(rest: str) -> str:
    words = [w for w in re.findall(r"[^\s]+", rest) if w.strip("-:") and w not in _FILLER]
    return " ".join(words)[:40]


def _time12(hour: int, minute: int) -> str:
    suffix = "AM" if hour < 12 else "PM"
    return f"{hour % 12 or 12}:{minute:02d} {suffix}"


_TIME_PATTERNS = (
    re.compile(r"(?<![\d:])(\d{1,2}):(\d{2})\s*(am|pm)?(?![\d:])"),
    re.compile(r"(?<![\d:.])(\d{1,2})\s*(am|pm)\b"),
    re.compile(r"\b(?:at|@|ko)\s*(\d{1,2})(?![\d:])(?:\s+oclock)?"),
    re.compile(r"(?<![\d:.])(\d{1,2})\s*baje\b"),
    re.compile(r"(?<![\d:.])(\d{1,2})\s+oclock\b"),
)


def _time_of_day(rest: str, assumptions: list[str]):
    """-> ((hour, minute) | None, rest, daypart | None, error | None)."""
    found: list[tuple[int, int, str | None]] = []
    for index, pattern in enumerate(_TIME_PATTERNS):
        while True:
            match = pattern.search(rest)
            if not match:
                break
            groups = match.groups()
            if index == 0:
                hour, minute, meridiem = int(groups[0]), int(groups[1]), groups[2]
            elif index == 1:
                hour, minute, meridiem = int(groups[0]), 0, groups[1]
            else:
                hour, minute, meridiem = int(groups[0]), 0, None
            found.append((hour, minute, meridiem))
            rest = rest[: match.start()] + " " + rest[match.end():]
    if re.search(r"\bnoon\b", rest):
        found.append((12, 0, "pm"))
        rest = re.sub(r"\bnoon\b", " ", rest, count=1)
    if re.search(r"\bmidnight\b", rest):
        found.append((12, 0, "am"))
        rest = re.sub(r"\bmidnight\b", " ", rest, count=1)
    daypart = None
    for names, key in (
        ((r"morning", r"subah"), "morning"), ((r"afternoon", r"dopahar"), "afternoon"),
        ((r"evening", r"shaam"), "evening"), ((r"night", r"raat"), "night"),
    ):
        for name in names:
            if re.search(rf"\b{name}\b", rest):
                daypart = daypart or key
    if len(found) > 1:
        return None, rest, daypart, "Only one time of day per schedule. Add a second schedule for another time."
    if not found:
        return None, rest, daypart, None
    hour, minute, meridiem = found[0]
    if minute > 59 or hour > 23 or (meridiem and not 1 <= hour <= 12):
        return None, rest, daypart, f"{hour}:{minute:02d} is not a valid time."
    if meridiem:
        hour = hour % 12 + (12 if meridiem == "pm" else 0)
    elif daypart and hour <= 12:
        hour = _apply_daypart(hour, daypart)
    elif hour <= 12:
        assumptions.append(f"No AM/PM given: read as {_time12(hour % 24, minute)}.") if hour not in (0, 12) else None
    return (hour, minute), rest, daypart, None


def _apply_daypart(hour: int, daypart: str) -> int:
    if daypart == "morning":
        return hour % 12 if hour == 12 else hour
    if daypart == "afternoon":
        return 12 if hour == 12 else (hour + 12 if hour <= 6 else hour)
    if daypart == "evening":
        return 12 if hour == 12 else hour + 12
    # night: 12 = midnight, 1-5 = small hours, 6-11 = evening
    if hour == 12:
        return 0
    return hour if hour <= 5 else hour + 12


def _weekdays(rest: str) -> tuple[set[int], str] | None:
    """Day names, ranges ('monday to friday') and the words weekday(s)/weekend(s) -> (set of 0=Mon..6=Sun, rest)."""
    chosen: set[int] = set()
    seen = False
    for pattern, days in (
        (r"\b(?:weekdays?|workdays?|working\s+days?)\b", {0, 1, 2, 3, 4}), (r"\bweekends?\b", {5, 6}),
    ):
        match, rest = _take(pattern, rest)
        if match:
            chosen |= days
            seen = True
    names = r"|".join(_DAY_WORDS.values())
    range_match = re.search(rf"\b({names})\s*{_RANGE_WORD}\s*({names})\b", rest)
    if range_match:
        first = _day_index(range_match.group(1))
        last = _day_index(range_match.group(2))
        if first is not None and last is not None:
            span = range(first, last + 1) if first <= last else list(range(first, 7)) + list(range(0, last + 1))
            chosen |= set(span)
            seen = True
            rest = rest[: range_match.start()] + " " + rest[range_match.end():]
    for index, pattern in _DAY_RE.items():
        match, rest = _take(pattern, rest)
        if match:
            chosen.add(index)
            seen = True
    return (chosen, rest) if seen else None


def _day_index(word: str) -> int | None:
    for index, pattern in _DAY_RE.items():
        if pattern.fullmatch(word):
            return index
    return None


def _day_of_month(rest: str):
    """-> None (none given), an error string, or (day, rest)."""
    if re.search(r"\b(?:pehli|pehla|first)\b", rest) and not re.search(r"\d", rest):
        return 1, re.sub(r"\b(?:pehli|pehla|first)\b", " ", rest, count=1)
    numbers = list(re.finditer(r"(?<![\d:])(\d{1,2})(?:st|nd|rd|th)?\b", rest))
    if not numbers:
        return None
    if len(numbers) > 1:
        return "Give one day of the month."
    day = int(numbers[0].group(1))
    if not 1 <= day <= 31:
        return f"{day} is not a day of the month."
    return day, rest[: numbers[0].start()] + " " + rest[numbers[0].end():]


def _cron_days(days: set[int]) -> str:
    """Python weekday numbers (Mon=0) -> cron (Sun=0): ``1-5`` for Mon-Fri, else a comma list."""
    cron = sorted({(day + 1) % 7 for day in days})
    if cron == [1, 2, 3, 4, 5]:
        return "1-5"
    return ",".join(str(day) for day in cron)


def _interval_text(seconds: int) -> str:
    for size, unit in ((86400, "day"), (3600, "hour"), (60, "minute")):
        if seconds % size == 0:
            count = seconds // size
            return f"every {count} {unit}{'' if count == 1 else 's'}"
    return f"every {seconds} seconds"


# ---------------------------------------------------------------------------
# describe (schedule -> plain sentence)
# ---------------------------------------------------------------------------

_EN_DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_HI_DAYS = ("सोमवार", "मंगलवार", "बुधवार", "गुरुवार", "शुक्रवार", "शनिवार", "रविवार")


def _ordinal(number: int) -> str:
    if 10 <= number % 100 <= 20:
        return f"{number}th"
    return f"{number}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(number % 10, 'th') }"


def _join(items: list[str], word: str = "and") -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + f" {word} " + items[-1]


def describe_schedule(schedule: str, *, lang: str = "en", tz: str | None = None) -> str:
    """A plain sentence for any stored schedule. ``tz`` adds the zone note (``local``, ``''`` = UTC, or a name)."""
    try:
        obj = parse_schedule(schedule)
    except ScheduleError:
        return f"Unrecognised schedule ({schedule})"
    en, hi = _describe_object(obj, schedule)
    zone = ""
    if tz is not None:
        zone = " (your local time)" if tz.lower() == "local" else f" ({tz or 'UTC'})"
    if lang == "hi_en" and hi:
        return f"{hi} ({en}){zone}"
    return f"{en}{zone}"


def _describe_object(obj, original: str) -> tuple[str, str]:
    if isinstance(obj, StartupSchedule):
        return "Each time the scheduler starts", "scheduler शुरू होने पर हर बार"
    if isinstance(obj, IdleSchedule):
        minutes = max(1, obj.seconds // 60)
        return f"When the Mac has been idle for {minutes} minutes", f"Mac {minutes} मिनट खाली रहने पर"
    if isinstance(obj, IntervalSchedule):
        return _describe_interval(obj.seconds)
    if isinstance(obj, CronSchedule):
        return _describe_cron(obj)
    return original, ""


def _describe_interval(seconds: int) -> tuple[str, str]:
    for size, unit, hi_unit in ((86400, "day", "दिन"), (3600, "hour", "घंटे"), (60, "minute", "मिनट")):
        if seconds % size == 0:
            count = seconds // size
            if count == 1:
                return f"Every {unit}", ("हर दिन" if unit == "day" else f"हर {'घंटे' if unit == 'hour' else 'मिनट'}")
            return f"Every {count} {unit}s", f"हर {count} {hi_unit}"
    return f"Every {seconds} seconds", f"हर {seconds} सेकंड"


def _describe_cron(cron: CronSchedule) -> tuple[str, str]:
    expr = cron.expression
    fixed_time = len(cron.minutes) == 1 and len(cron.hours) == 1
    all_days = not cron.dom_restricted and not cron.dow_restricted and len(cron.months) == 12
    if len(cron.months) == 12 and len(cron.hours) == 24 and not cron.dom_restricted and not cron.dow_restricted:
        if len(cron.minutes) == 1 and 0 in cron.minutes:
            return "Every hour", "हर घंटे"
        steps = sorted(cron.minutes)
        if len(steps) > 1 and len({b - a for a, b in zip(steps, steps[1:])}) == 1 and steps[0] == 0 and 60 % steps[1] == 0:
            return f"Every {steps[1]} minutes", f"हर {steps[1]} मिनट"
        if len(cron.minutes) == 60:
            return "Every minute", "हर मिनट"
        if len(cron.minutes) == 1:
            return f"Every hour at {next(iter(cron.minutes))} minutes past", f"हर घंटे {next(iter(cron.minutes))} मिनट पर"
    if fixed_time and len(cron.months) == 12:
        hour, minute = next(iter(cron.hours)), next(iter(cron.minutes))
        at = _time12(hour, minute)
        if all_days:
            return f"Every day at {at}", f"हर दिन {at} बजे"
        if cron.dow_restricted and not cron.dom_restricted:
            days = sorted(cron.dows)
            if days == [0, 1, 2, 3, 4]:
                return f"Every weekday at {at}", f"हर कार्यदिवस (सोम से शुक्र) {at} बजे"
            if days == [5, 6]:
                return f"Every weekend at {at}", f"हर शनिवार और रविवार {at} बजे"
            names = [_EN_DAYS[d] for d in days]
            return f"Every {_join(names)} at {at}", f"हर {' और '.join(_HI_DAYS[d] for d in days)} {at} बजे"
        if cron.dom_restricted and not cron.dow_restricted:
            days = sorted(cron.days)
            if len(days) == 1 and len(cron.days) < 31:
                return f"On the {_ordinal(days[0])} of every month at {at}", f"हर महीने की {days[0]} तारीख़ को {at} बजे"
            return (f"On days {', '.join(str(d) for d in days)} of every month at {at}",
                    f"हर महीने की {', '.join(str(d) for d in days)} तारीख़ को {at} बजे")
    return f"On a custom schedule (cron: {expr})", ""
