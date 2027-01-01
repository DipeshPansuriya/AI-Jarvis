"""Instant phrases for the to-do list (row 2398), for the fast path to call.

``match(text) -> TaskAction | None`` is pure: it reads words and returns what the user asked for, or
None when the sentence is ordinary speech (then the normal LLM tools handle it). ``execute`` runs an
action against a ``TaskService`` and returns one short spoken sentence, never a table.

Only clear, anchored phrases match ("add task ...", "what are my tasks", "mark ... done"). Deleting is
deliberately NOT here: a delete needs a yes from the user, which the delete_task tool asks for.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from .tasks import TaskError, TaskNotFoundError, TaskService, format_due, local_zone

_PREFIX = re.compile(
    r"^\s*(?:(?:hey|hi|ok|okay)\s+jarvis\b[,.!]?\s*|jarvis\b[,.!]?\s*)?(?:please\s+|can you\s+|could you\s+)?",
    re.I,
)
_PRIORITY = r"(?:(?P<prio>high|low|normal|urgent)[\s-]+priority\s+)?"
_ADD = [
    re.compile(r"^(?:add|create|make)\s+(?:me\s+)?(?:an?\s+)?(?:new\s+)?" + _PRIORITY + r"task\b\s*(?:to\s+|:|-|,)?\s*(?P<t>.+)$", re.I),
    re.compile(r"^new\s+" + _PRIORITY + r"task\b\s*(?:to\s+|:|-|,)?\s*(?P<t>.+)$", re.I),
    re.compile(r"^(?:to-?do|todo)\s*[:\-,]\s*(?P<t>.+)$", re.I),
    re.compile(r"^(?:add|put)\s+(?P<t>.+?)\s+(?:to|on|in|onto)\s+(?:my\s+)?(?:task|to-?do|todo)\s+list$", re.I),
]
_LIST = [
    re.compile(r"^(?:what(?:'s|\s+is|\s+are)|show|list|tell\s+me|read(?:\s+out)?|give\s+me)\s+(?:me\s+)?(?:all\s+)?"
               r"(?:(?:on\s+)?(?:my|the)\s+)(?:open\s+|pending\s+)?(?:tasks?|to-?dos?(?:\s+list)?|todos?(?:\s+list)?)\b(?P<tail>.*)$", re.I),
    re.compile(r"^what\s+tasks\s+(?P<tail>(?:do\s+i\s+have|are\s+(?:due|there|left|pending|open|overdue))\b.*)$", re.I),
    re.compile(r"^what\s+do\s+i\s+have\s+to\s+do\b(?P<tail>.*)$", re.I),
    re.compile(r"^(?:do\s+i\s+have\s+)?any\s+(?P<tail>overdue|late)\s+tasks?$", re.I),
    re.compile(r"^(?:mere|mera|meri)\s+(?:tasks?|kaam|to-?do)\s+(?:dikhao|batao|bolo|padho)\b(?P<tail>.*)$", re.I),
    re.compile(r"^(?:my\s+)?tasks?\s+(?:dikhao|batao)\b(?P<tail>.*)$", re.I),
]
_DONE = [
    re.compile(r"^mark\s+(?:the\s+)?(?:task\s+)?(?P<t>.+?)\s+(?:as\s+)?(?:done|complete|completed|finished)$", re.I),
    re.compile(r"^(?:complete|finish)\s+(?:the\s+)?task\s+(?P<t>.+)$", re.I),
    re.compile(r"^done\s+with\s+(?:the\s+)?task\s+(?P<t>.+)$", re.I),
    re.compile(r"^(?:tick|check|cross)\s+off\s+(?:the\s+)?(?:task\s+)?(?P<t>.+)$", re.I),
]
_SNOOZE = re.compile(
    r"^snooze\s+(?:the\s+)?(?:task\s+)?(?P<t>.+?)\s+(?:for|by)\s+"
    r"(?:(?P<n>\d+)\s*(?P<u>minutes?|mins?|hours?|hrs?)|(?:an?|one)\s+(?P<u2>hour|minute))$",
    re.I,
)

_DAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_DAY_RE = r"(?P<day>today|tonight|tomorrow|" + "|".join(_DAYS) + r")"
_TAIL_DAY = re.compile(r"\s+(?:(?:on|by|due|for)\s+)?" + _DAY_RE + r"$", re.I)
_TAIL_TIME = re.compile(
    r"\s+(?:(?:at|by)\s+)?(?:(?P<h>\d{1,2})(?::(?P<m>\d{2}))?\s*(?P<ap>am|pm)|(?:at\s+)(?P<h24>\d{1,2}):(?P<m24>\d{2}))$",
    re.I,
)
_TRAIL_WORD = re.compile(r"\s+(?:on|by|due|for|at)$", re.I)


@dataclass(frozen=True)
class TaskAction:
    kind: str  # add | list | done | snooze
    title: str = ""  # task title (add) or the task reference (done, snooze)
    due: str | None = None  # ISO date or date-time (add)
    priority: str = "normal"
    scope: str = "open"  # list: open | today | overdue
    minutes: float | None = None


def _clean(text: str) -> str:
    text = text.strip().strip("\"'").strip()
    return re.sub(r"[\s.!?,;:]+$", "", text).strip()


def _ref(text: str) -> str:
    ref = _clean(text)
    m = re.fullmatch(r"(?:number\s+|no\.?\s*|#)?(\d+)", ref, re.I)
    return f"#{m.group(1)}" if m else ref


def _split_due(text: str, now: datetime) -> tuple[str, str | None]:
    """Peel a trailing day and/or time off the title; return (title, due iso or None)."""
    title = text
    day = hour = minute = None
    for _ in range(2):
        m = _TAIL_TIME.search(title) if hour is None else None
        if m and len(title[: m.start()].strip()) > 0:
            if m.group("ap"):
                hour = int(m.group("h")) % 12 + (12 if m.group("ap").lower() == "pm" else 0)
                minute = int(m.group("m") or 0)
            else:
                hour, minute = int(m.group("h24")), int(m.group("m24"))
            if not (0 <= hour < 24 and 0 <= minute < 60):
                return text, None
            title = title[: m.start()]
            continue
        m = _TAIL_DAY.search(title) if day is None else None
        if m and len(title[: m.start()].strip()) > 0:
            day = m.group("day").lower()
            title = title[: m.start()]
    title = _TRAIL_WORD.sub("", title).strip()
    if not title or (day is None and hour is None):
        return text, None
    zone = local_zone()
    today = now.astimezone(zone).date()
    if day == "tonight" and hour is None:
        hour, minute = 20, 0
    if day in ("today", "tonight") or (day is None):
        target = today
    elif day == "tomorrow":
        target = today + timedelta(days=1)
    else:
        ahead = (_DAYS.index(day) - today.weekday()) % 7 or 7
        target = today + timedelta(days=ahead)
    if hour is None:
        return title, target.isoformat()
    if day is None:  # only a time: next time it happens
        if datetime(target.year, target.month, target.day, hour, minute, tzinfo=zone) <= now:
            target += timedelta(days=1)
    return title, f"{target.isoformat()}T{hour:02d}:{minute:02d}"


def split_due(text: str, now: datetime | None = None) -> tuple[str, str | None]:
    """(title, due) from typed text like "call mum tomorrow at 5pm"; due is None when no day or time is said."""
    return _split_due(_clean(text), now or datetime.now(timezone.utc))


def _is_real_task(ref: str, service) -> bool:
    """True when ``ref`` points at a task that exists (an ambiguous match counts: Jarvis then asks which one)."""
    try:
        service.store.find(ref)
    except TaskNotFoundError:
        return False
    except TaskError:
        return True  # "more than one task matches ...": still our phrase
    return True


def match(text: str, now: datetime | None = None, service: TaskService | None = None) -> TaskAction | None:
    """The task action for ``text``, or None when it is ordinary speech.

    Pass ``service`` from the fast path: "mark the email as done" or "check off the list" is then claimed only when
    the words name a real task (``find()`` resolves it); otherwise None and the model handles the sentence.
    """
    if not isinstance(text, str) or not text.strip():
        return None
    now = now or datetime.now(timezone.utc)
    body = _PREFIX.sub("", text, count=1).strip()
    body = re.sub(r"[\s.!?]+$", "", body)
    if not body:
        return None
    for pat in _ADD:
        m = pat.match(body)
        if m:
            rest = _clean(m.group("t"))
            if not rest:
                return None
            title, due = _split_due(rest, now)
            prio = (m.groupdict().get("prio") or "normal").lower()
            return TaskAction("add", title=title, due=due, priority="high" if prio == "urgent" else prio)
    for pat in _LIST:
        m = pat.match(body)
        if m:
            tail = (m.groupdict().get("tail") or "").lower()
            scope = "overdue" if re.search(r"\b(overdue|late)\b", tail) else (
                "today" if re.search(r"\b(today|aaj)\b", tail) else "open")
            return TaskAction("list", scope=scope)
    m = _SNOOZE.match(body)
    if m:
        unit = (m.group("u") or m.group("u2") or "").lower()
        n = float(m.group("n") or 1)
        ref = _ref(m.group("t"))
        if service is not None and not _is_real_task(ref, service):
            return None
        return TaskAction("snooze", title=ref, minutes=n * (60 if unit.startswith(("h")) else 1))
    for pat in _DONE:
        m = pat.match(body)
        if m:
            ref = _ref(m.group("t"))
            if ref and ref.lower() not in ("it", "that", "this", "them"):
                if service is not None and not _is_real_task(ref, service):
                    return None
                return TaskAction("done", title=ref)
    return None


def _say_list(items, scope: str) -> str:
    if not items:
        return {"today": "Nothing is due today.", "overdue": "You have no overdue tasks."}.get(
            scope, "You have no tasks.")
    n = len(items)
    names = [t.title for t in items[:5]]
    more = f", and {n - 5} more" if n > 5 else ""
    kind = {"overdue": "overdue ", "today": "due today, "}.get(scope, "")
    noun = "task" if n == 1 else "tasks"
    return f"You have {n} {kind}{noun}: " + "; ".join(names) + more + "."


def execute(action: TaskAction, service: TaskService, now: datetime | None = None) -> str:
    """Run ``action``; return one short sentence to speak. Never raises for user mistakes."""
    try:
        if action.kind == "add":
            task = service.add(action.title, due=action.due, priority=action.priority, source="voice", now=now)
            when = f", due {format_due(task.due, now, all_day=task.due_all_day)}" if task.due else ""
            remind = " I will remind you." if task.linked_reminder_id is not None else ""
            return f"Added task: {task.title}{when}.{remind}"
        if action.kind == "list":
            store = service.store
            if action.scope == "today":
                items = store.overdue(now) + store.due_today(now)
            elif action.scope == "overdue":
                items = store.overdue(now)
            else:
                items = store.list()
            return _say_list(items, action.scope)
        if action.kind == "done":
            found = service.store.find(action.title)
            done, nxt = service.complete(found.id, now=now)
            extra = f" The next one is due {format_due(nxt.due, now, all_day=nxt.due_all_day)}." if nxt else ""
            return f"Done. Marked {done.title} as complete.{extra}"
        if action.kind == "snooze":
            found = service.store.find(action.title)
            service.snooze(found.id, minutes=action.minutes, now=now)
            return f"Snoozed {found.title}."
    except TaskError as exc:
        text = str(exc)
        return text if text.endswith((".", "?")) else text + "."
    return "I did not understand that task request."
