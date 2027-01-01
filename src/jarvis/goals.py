"""Goals: a one-line goal becomes a roadmap of milestones (row 2486, F-01).

A goal is bigger than a task: "launch the beta by March" has steps, a deadline and a
percentage done. This module turns the sentence into 4-8 concrete milestones, keeps
them in one small JSON file, tracks progress and can hand the open milestones to the
task list through an injected adapter.

Safety rules this file keeps:

* Planning is local and deterministic (``HeuristicPlanner``): simple templates only,
  no model call, no network. A caller may inject another ``GoalPlanner``; the store
  never imports an LLM.
* The JSON file is written atomically: a unique ``mkstemp`` file in the same folder
  (0600), ``fsync``, then ``os.replace``. A failed write leaves the old file exactly
  as it was and rolls the in-memory change back. A file from a newer Jarvis, or a
  damaged one, is refused untouched.
* Caps keep the file readable: at most 50 goals and 12 milestones per goal. Empty
  titles are refused.
* ``create_tasks`` is pure wiring: it changes nothing in the goal store, does nothing
  when no adapter is given, and refuses an unknown goal. The caller owns the adapter
  (normally ``jarvis.tasks.TaskStore.add`` behind a tiny wrapper).
"""

from __future__ import annotations

import calendar
import copy
import json
import os
import re
import tempfile
import threading
from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Protocol

__all__ = [
    "DEFAULT_PATH",
    "FORMAT_VERSION",
    "GOAL_STATUSES",
    "MAX_GOALS",
    "MAX_MILESTONES",
    "Goal",
    "GoalError",
    "GoalNotFoundError",
    "GoalPlanner",
    "GoalStore",
    "HeuristicPlanner",
    "Milestone",
    "Progress",
    "default_path",
    "extract_due",
]

FORMAT_VERSION = 1
DEFAULT_PATH = "~/.jarvis/goals.json"
MAX_GOALS = 50
MAX_MILESTONES = 12
GOAL_STATUSES = ("active", "done")


class GoalError(ValueError):
    """A request the user can fix (empty title, unknown goal, bad date). Safe to show."""


class GoalNotFoundError(GoalError):
    """No goal (or milestone) with that id."""


# ------------------------------------------------------------------ dataclasses


@dataclass
class Milestone:
    id: int
    title: str
    done: bool = False
    order: int = 0
    note: str = ""

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "done": bool(self.done),
            "order": int(self.order),
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, raw: dict) -> Milestone:
        if not isinstance(raw, dict):
            raise GoalError("goals file is damaged: a milestone is not an object")
        try:
            milestone_id = int(raw["id"])
            title = str(raw["title"])
        except (KeyError, TypeError, ValueError) as exc:
            raise GoalError("goals file is damaged: a milestone has no usable id/title") from exc
        try:
            order = int(raw.get("order", milestone_id))
        except (TypeError, ValueError):
            order = milestone_id
        return cls(
            id=milestone_id,
            title=title,
            done=bool(raw.get("done", False)),
            order=order,
            note=str(raw.get("note") or ""),
        )


@dataclass
class Goal:
    id: int
    title: str
    created: str = ""
    due: str | None = None
    milestones: list[Milestone] = field(default_factory=list)
    status: str = "active"

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "title": self.title,
            "created": self.created,
            "due": self.due,
            "milestones": [m.to_dict() for m in sorted(self.milestones, key=lambda m: (m.order, m.id))],
            "status": self.status,
        }

    @classmethod
    def from_dict(cls, raw: dict) -> Goal:
        if not isinstance(raw, dict):
            raise GoalError("goals file is damaged: a goal is not an object")
        try:
            goal_id = int(raw["id"])
            title = str(raw["title"])
        except (KeyError, TypeError, ValueError) as exc:
            raise GoalError("goals file is damaged: a goal has no usable id/title") from exc
        status = str(raw.get("status") or "active")
        if status not in GOAL_STATUSES:
            raise GoalError(f"goals file is damaged: unknown goal status {status!r}")
        raw_milestones = raw.get("milestones") or []
        if not isinstance(raw_milestones, list):
            raise GoalError("goals file is damaged: milestones is not a list")
        milestones = sorted(
            (Milestone.from_dict(item) for item in raw_milestones), key=lambda m: (m.order, m.id)
        )
        return cls(
            id=goal_id,
            title=title,
            created=str(raw.get("created") or ""),
            due=str(raw["due"]) if raw.get("due") else None,
            milestones=milestones,
            status=status,
        )


@dataclass(frozen=True)
class Progress:
    """How far a goal is: ``pct`` and the next open milestone (``next_step``)."""

    pct: int
    next_step: str | None
    done: int = 0
    total: int = 0

    def __iter__(self):
        # convenience: ``pct, next_step = store.progress(goal_id)``
        yield self.pct
        yield self.next_step


# ------------------------------------------------------------------ date parsing

_MONTH_ABBR = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_MONTHS: dict[str, int] = {}
for _index, _name in enumerate(calendar.month_name):
    if _name:
        _MONTHS[_name.lower()] = _index
        _MONTHS[_name[:3].lower()] = _index
_MONTHS["sept"] = 9
_MONTH_RE = "|".join(sorted((re.escape(name) for name in _MONTHS), key=len, reverse=True))

_ISO_DATE = re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)")
_DAY_MONTH = re.compile(
    rf"\b(\d{{1,2}})(?:st|nd|rd|th)?(?:\s+of)?\s+({_MONTH_RE})\b(?:\s*,?\s*(\d{{4}}))?",
    re.IGNORECASE,
)
_MONTH_DAY = re.compile(
    rf"\b({_MONTH_RE})(?:\s+the)?\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?:\s*,?\s*(\d{{4}}))?",
    re.IGNORECASE,
)
_REL_WORDS = re.compile(
    r"\b(?:by|due(?:\s+on)?|before|on)\s+"
    r"(today|tomorrow|next week|next month|end of (?:the )?month|end of (?:the )?year)\b",
    re.IGNORECASE,
)
_REL_IN = re.compile(
    r"\b(?:by|due(?:\s+on)?|before|on)\s+in\s+(\d{1,3})\s+(days?|weeks?|months?)\b",
    re.IGNORECASE,
)


def _safe_date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _add_months(day: date, months: int) -> date:
    index = day.year * 12 + (day.month - 1) + months
    year, month0 = divmod(index, 12)
    month = month0 + 1
    last = calendar.monthrange(year, month)[1]
    return date(year, month, min(day.day, last))


def _relative_date(text: str, today: date) -> date | None:
    match = _REL_WORDS.search(text)
    if match:
        word = " ".join(match.group(1).lower().split())
        if word == "today":
            return today
        if word == "tomorrow":
            return today + timedelta(days=1)
        if word == "next week":
            return today + timedelta(days=7)
        if word == "next month":
            return _add_months(today, 1)
        if word.startswith("end of"):
            if "year" in word:
                return date(today.year, 12, 31)
            return date(today.year, today.month, calendar.monthrange(today.year, today.month)[1])
    match = _REL_IN.search(text)
    if match:
        amount = int(match.group(1))
        unit = match.group(2).lower()
        if unit.startswith("day"):
            return today + timedelta(days=amount)
        if unit.startswith("week"):
            return today + timedelta(days=7 * amount)
        return _add_months(today, amount)
    return None


def extract_due(text: str, *, today: date | None = None) -> str | None:
    """The date a goal sentence mentions, as ``YYYY-MM-DD``; ``None`` when it names none.

    Understands ISO dates (``2027-03-15``), ``15 March 2027`` / ``March 15, 2027``
    (a missing year means the next such day), and a few relative forms after
    by/due/before/on (``tomorrow``, ``next week``, ``end of month``, ``in 3 weeks``).
    Deterministic for a given text and ``today``; never calls a model.
    """
    text = str(text or "")
    for match in _ISO_DATE.finditer(text):
        found = _safe_date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
        if found is not None:
            return found.isoformat()

    base = today or date.today()
    for pattern in (_DAY_MONTH, _MONTH_DAY):
        for match in pattern.finditer(text):
            if pattern is _DAY_MONTH:
                day_text, month_text, year_text = match.group(1), match.group(2), match.group(3)
            else:
                month_text, day_text, year_text = match.group(1), match.group(2), match.group(3)
            month = _MONTHS.get(month_text.lower())
            if month is None:
                continue
            if year_text:
                found = _safe_date(int(year_text), month, int(day_text))
                if found is not None:
                    return found.isoformat()
                continue
            found = _safe_date(base.year, month, int(day_text))
            if found is not None and found < base:
                found = _safe_date(base.year + 1, month, int(day_text))
            if found is not None:
                return found.isoformat()

    found = _relative_date(text, base)
    return found.isoformat() if found is not None else None


def _normalize_due(value) -> str:
    """A caller-supplied due (date, datetime or text) as ``YYYY-MM-DD``."""
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    text = " ".join(str(value or "").split())
    if not text:
        raise GoalError("the due date is empty")
    match = _ISO_DATE.fullmatch(text)
    if match:
        found = _safe_date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
        if found is None:
            raise GoalError(f"there is no such date: {text[:40]!r}")
        return found.isoformat()
    try:
        return datetime.fromisoformat(text).date().isoformat()
    except ValueError:
        pass
    found = extract_due(text) or extract_due(f"by {text}")
    if found:
        return found
    raise GoalError(f"I could not read the due date {text[:40]!r}; use a form like 2027-03-15")


def _pretty_due(due: str | None) -> str:
    if not due:
        return ""
    try:
        day = date.fromisoformat(str(due)[:10])
    except ValueError:
        return str(due)
    return f"{day.day} {_MONTH_ABBR[day.month - 1]} {day.year}"


# --------------------------------------------------------------------- planning


class GoalPlanner(Protocol):
    """Turns a goal sentence and an optional due date into concrete milestone titles."""

    def plan(self, goal_text: str, due: str | None) -> list[str]:
        """Milestone titles for ``goal_text``."""


def _topic(goal_text: str) -> str:
    text = " ".join(str(goal_text or "").split()).rstrip(" .!?")
    if len(text) > 80:
        text = text[:77].rstrip() + "..."
    return text or "the goal"


class HeuristicPlanner:
    """Deterministic local planner: research, break down, first draft, review, ship.

    No model, no network, no clock beyond an explicitly named date. The same goal and
    due always produce the same steps.
    """

    def plan(self, goal_text: str, due: str | None) -> list[str]:
        topic = _topic(goal_text)
        deadline = _pretty_due(due or extract_due(goal_text))
        steps = [
            f"Research {topic}: gather 3 references and list the constraints",
            f"Break {topic} into milestones and give each one a date",
            f"First draft: build the smallest end-to-end version of {topic}",
            "Review the draft against the goal and list what is missing",
        ]
        if deadline:
            steps.append(f"Block calendar time and confirm the deadline ({deadline})")
        ship = f"Ship {topic}: share the result and ask one person for feedback"
        if deadline:
            ship = f"Ship {topic} by {deadline}: share the result and ask one person for feedback"
        steps.append(ship)
        return steps


# ------------------------------------------------------------------------ store


def default_path() -> Path:
    return Path(os.environ.get("JARVIS_GOALS_PATH") or DEFAULT_PATH).expanduser()


class GoalStore:
    """One small JSON file of goals; every change is saved atomically before it returns."""

    def __init__(self, path: str | Path | None = None, planner: GoalPlanner | None = None):
        self.path = Path(path).expanduser() if path else default_path()
        self._planner: GoalPlanner = planner if planner is not None else HeuristicPlanner()
        self._lock = threading.RLock()
        self._goals: list[Goal] = []
        self._next_id = 1
        self.load()

    # -- disk -------------------------------------------------------------

    def load(self) -> list[Goal]:
        """Read the file (missing means empty). A damaged or newer file is refused untouched."""
        with self._lock:
            try:
                text = self.path.read_text(encoding="utf-8")
            except FileNotFoundError:
                self._goals, self._next_id = [], 1
                return []
            if not text.strip():
                self._goals, self._next_id = [], 1
                return []
            try:
                raw = json.loads(text)
            except ValueError as exc:
                raise GoalError("the goals file is damaged (not valid JSON); nothing was changed") from exc
            if not isinstance(raw, dict):
                raise GoalError("the goals file is damaged (not an object); nothing was changed")
            version = raw.get("version", FORMAT_VERSION)
            try:
                version = int(version)
            except (TypeError, ValueError) as exc:
                raise GoalError("the goals file is damaged (bad version); nothing was changed") from exc
            if version > FORMAT_VERSION:
                raise GoalError(
                    f"this goals file is from a newer Jarvis (version {version}); update Jarvis. "
                    "Nothing was changed."
                )
            raw_goals = raw.get("goals") or []
            if not isinstance(raw_goals, list):
                raise GoalError("the goals file is damaged (goals is not a list); nothing was changed")
            goals = [Goal.from_dict(item) for item in raw_goals]
            goals.sort(key=lambda g: g.id)
            ids = [goal.id for goal in goals]
            if len(ids) != len(set(ids)):
                raise GoalError("the goals file is damaged (duplicate goal ids); nothing was changed")
            if any(len({m.id for m in goal.milestones}) != len(goal.milestones) for goal in goals):
                raise GoalError("the goals file is damaged (duplicate milestone ids); nothing was changed")
            stored_next = raw.get("next_goal_id")
            try:
                next_id = int(stored_next) if stored_next is not None else 1
            except (TypeError, ValueError):
                next_id = 1
            next_id = max(next_id, (max((g.id for g in goals), default=0) + 1))
            self._goals, self._next_id = goals, next_id
            try:
                os.chmod(self.path, 0o600)
            except OSError:
                pass  # best effort: the filesystem may refuse the mode change
            return copy.deepcopy(goals)

    def save(self) -> None:
        """Write the whole store atomically (0600). A failure leaves the old file intact."""
        with self._lock:
            data = {
                "version": FORMAT_VERSION,
                "next_goal_id": self._next_id,
                "goals": [goal.to_dict() for goal in self._goals],
            }
            parent = self.path.parent
            parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=str(parent), prefix=".goals-", suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    json.dump(data, handle, ensure_ascii=False, indent=2)
                    handle.write("\n")
                    handle.flush()
                    os.fsync(handle.fileno())
                os.chmod(tmp, 0o600)
                os.replace(tmp, self.path)
                tmp = ""
                self._fsync_dir(parent)
            finally:
                if tmp:
                    try:
                        os.unlink(tmp)
                    except OSError:
                        pass  # best-effort cleanup of the temp file

    @staticmethod
    def _fsync_dir(parent: Path) -> None:
        try:
            dir_fd = os.open(parent, os.O_RDONLY)
        except OSError:
            return
        try:
            os.fsync(dir_fd)
        except OSError:
            pass  # not every filesystem can fsync a folder
        finally:
            os.close(dir_fd)

    @contextmanager
    def _change(self):
        """Apply a mutation and save; on any failure restore memory and leave disk untouched."""
        with self._lock:
            backup = copy.deepcopy((self._goals, self._next_id))
            try:
                yield
            except BaseException:
                self._goals, self._next_id = backup
                raise
            try:
                self.save()
            except BaseException:
                self._goals, self._next_id = backup
                raise

    # -- reads ------------------------------------------------------------

    @staticmethod
    def _as_id(value) -> int:
        if isinstance(value, bool):
            raise GoalError("an id must be a whole number")
        try:
            return int(value)
        except (TypeError, ValueError) as exc:
            raise GoalError("an id must be a whole number") from exc

    def _require(self, goal_id) -> Goal:
        wanted = self._as_id(goal_id)
        for goal in self._goals:
            if goal.id == wanted:
                return goal
        raise GoalNotFoundError(f"there is no goal #{wanted}")

    def get(self, goal_id) -> Goal | None:
        try:
            wanted = self._as_id(goal_id)
        except GoalError:
            return None
        with self._lock:
            for goal in self._goals:
                if goal.id == wanted:
                    return copy.deepcopy(goal)
        return None

    def list_goals(self, *, status: str | None = None) -> list[Goal]:
        if status is not None and status not in GOAL_STATUSES:
            raise GoalError(f"status must be one of: {', '.join(GOAL_STATUSES)}")
        with self._lock:
            goals = [g for g in self._goals if status is None or g.status == status]
            return copy.deepcopy(sorted(goals, key=lambda g: g.id))

    def progress(self, goal_id) -> Progress:
        """Percentage done and the first open milestone, in order."""
        with self._lock:
            goal = self._require(goal_id)
            milestones = sorted(goal.milestones, key=lambda m: (m.order, m.id))
            total = len(milestones)
            done = sum(1 for milestone in milestones if milestone.done)
            pct = round(100 * done / total) if total else 0
            next_step = next((m.title for m in milestones if not m.done), None)
            return Progress(pct=pct, next_step=next_step, done=done, total=total)

    # -- writes -----------------------------------------------------------

    def add_goal(self, goal_text: str, due=None, planner: GoalPlanner | None = None, *,
                 now: datetime | None = None) -> Goal:
        """Add a goal and its roadmap; a date in the sentence becomes ``due``."""
        title = " ".join(str(goal_text or "").split())
        if not title:
            raise GoalError("a goal needs a title")
        chosen = self._planner if planner is None else planner
        if not callable(getattr(chosen, "plan", None)):
            raise GoalError("the planner needs a plan(goal_text, due) method")

        now_dt = now or datetime.now(timezone.utc)
        if now_dt.tzinfo is None:
            now_dt = now_dt.replace(tzinfo=timezone.utc)
        now_dt = now_dt.astimezone(timezone.utc).replace(microsecond=0)
        resolved_due = extract_due(title, today=now_dt.date()) if due in (None, "") else _normalize_due(due)

        raw_steps = chosen.plan(title, resolved_due)
        if isinstance(raw_steps, (str, bytes, dict)) or not isinstance(raw_steps, Iterable):
            raise GoalError("the planner must return a list of steps")
        steps = [" ".join(str(step).split()) for step in raw_steps]
        steps = [step for step in steps if step]
        if not steps:
            raise GoalError("the planner returned no steps")
        if len(steps) > MAX_MILESTONES:
            raise GoalError(f"a goal can have at most {MAX_MILESTONES} milestones")

        with self._change():
            if len(self._goals) >= MAX_GOALS:
                raise GoalError(f"there are already {MAX_GOALS} goals; delete one first")
            milestones = [
                Milestone(id=index, title=step, done=False, order=index, note="")
                for index, step in enumerate(steps, start=1)
            ]
            goal = Goal(
                id=self._next_id,
                title=title,
                created=now_dt.isoformat(),
                due=resolved_due,
                milestones=milestones,
                status="active",
            )
            self._next_id += 1
            self._goals.append(goal)
        return copy.deepcopy(goal)

    def complete(self, goal_id, milestone_id) -> Goal:
        """Mark one milestone done; the goal turns ``done`` when every milestone is."""
        wanted = self._as_id(milestone_id)
        with self._change():
            goal = self._require(goal_id)
            milestone = next((m for m in goal.milestones if m.id == wanted), None)
            if milestone is None:
                raise GoalNotFoundError(f"goal #{goal.id} has no milestone #{wanted}")
            milestone.done = True
            if goal.milestones and all(m.done for m in goal.milestones):
                goal.status = "done"
            result = copy.deepcopy(goal)
        return result

    def delete(self, goal_id) -> Goal:
        """Remove a goal and return it (the caller may keep it for undo)."""
        with self._change():
            goal = self._require(goal_id)
            self._goals = [g for g in self._goals if g.id != goal.id]
            removed = copy.deepcopy(goal)
        return removed

    # -- task wiring ------------------------------------------------------

    def create_tasks(self, goal_id, adapter) -> list:
        """Create one task per open milestone through ``adapter.add(title, note)``.

        The caller wires the adapter (normally ``jarvis.tasks``). Nothing is stored
        here: no adapter means no work and no file change, and the goal store is
        untouched. Completed milestones are skipped. Returns the adapter's ids.
        """
        with self._lock:
            goal = self._require(goal_id)
            if adapter is None:
                return []
            add = getattr(adapter, "add", None)
            if not callable(add):
                raise GoalError("the task adapter needs an add(title, note) method")
            pending = [m for m in sorted(goal.milestones, key=lambda m: (m.order, m.id)) if not m.done]
            note = f"Goal: {goal.title}"
        created = []
        for milestone in pending:
            result = add(milestone.title, note)
            created.append(getattr(result, "id", result))
        return created
