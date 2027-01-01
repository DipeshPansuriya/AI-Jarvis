"""The Projects & Team HUD page (rows 2492, 2501).

The page is a ledger-driven project
board, the team roster, the live agents and a recent-activity feed, all in the
HUD's navy cards. Colours come from :mod:`jarvis.ui.design` through
:func:`jarvis.ui.hud.hud_qss` plus a small block of role-built rules below; this
module names roles and never writes a colour value, so light parity stays a
design-module property.

Many projects, one calm board (row 2501): :func:`rank_projects` orders the
cards by importance (blocked, then review/in-progress by newest activity, then
not started, then done; ties to the newest update and then the name) and the
page draws only the first ``MAX_PROJECTS``. A ``More projects (N)`` button
reveals the next page of the same ranking and a ``Show less`` link collapses
back to it; the expanded page count lives in memory only, so it survives a
refresh in the session and never a restart.

The header's shared :class:`jarvis.ui.hud_search.SearchBar` (row 2504) filters
the board across a card's name, owner and chips through
:func:`jarvis.ui.hud_search.rank`. While a query is active every match draws -
the six-card cap and its ``More``/``Show less`` controls step aside - and
clearing the field restores the capped ranked view exactly where the user left
it, from the last snapshot, without reading a provider again.

Data arrives through injected, read-only providers (a plain callable each):

* ``rows_provider()`` - ledger rows (mappings or ``team_bridge.LedgerRow``
  objects with ``project``, ``state``, ``task``, ``owner``, ``updated``);
  default: ``TeamBridge().rows(include_closed=True)`` inside ``try/except``,
  empty on any failure;
* ``members_provider()`` - roster entries (``name``, ``role``, optional
  ``state``/``open``/``task``); default: the ``TeamsStore`` crews, empty when
  the store is missing or unreadable;
* ``agents_provider()`` - live agent rows (``name``, ``action``, ``detail``,
  ``elapsed``); default: empty, and the panel says so in plain language.

The providers are called synchronously and must be cheap and read-only; this
page does no network I/O of its own and bounds every collection it renders
(``MAX_ROWS``/``MAX_PROJECTS``/``MAX_MEMBERS``/``MAX_AGENTS``/``ACTIVITY_LIMIT``)
so one huge ledger cannot stall the window. A provider that raises paints a
plain "could not read ..." line for its own section only; the rest of the page
still renders. A refresh slower than ``SLOW_S`` is logged, never retried.

Language: the page keeps its keys here (both codes of ``i18n.LANGUAGES``) and
``set_language`` re-renders from the last snapshot without reading a provider.
``_bind_language`` registers the page on the window's own language switch
(``window._bind``, the same hook ``ui.page_text`` uses), so a live switch
re-renders the page in place; ``showEvent`` also re-syncs as a fallback.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime

from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .. import i18n
from . import a11y, details
from .hud import (
    DASH,
    HudCard,
    HudMeter,
    hud_qss,
    page_theme,
    paint_backdrop,
    paint_theme_of,
    qss_colour,
)
from .hud_search import SearchBar, rank
from .theme import finalize_qss

log = logging.getLogger(__name__)

PAGE_KEY = "hud-projects"
NAV_LABEL = "Projects"
NAV_SUBTITLE = "Ledger projects, roster, live agents and activity"

SEARCH_PLACEHOLDER = "Search projects\u2026"
SEARCH_NAME = "Search projects"
SEARCH_DESCRIPTION = "Filter projects by name, owner or status chip."
SEARCH_NO_MATCH = "No matches for {query}."

REFRESH_MS = 30_000  # re-read while the page is visible; providers are cheap
SLOW_S = 0.25  # a refresh slower than this is a provider bug, and is logged
HUB_TIMEOUT_S = 3.0  # the default ledger read is bounded, never the 15 s default

MAX_ROWS = 400  # ledger rows looked at per refresh
MAX_PROJECTS = 6  # cards on the first page of the board
MAX_MEMBERS = 12  # roster rows
MAX_AGENTS = 8  # live-agent rows
ACTIVITY_LIMIT = 8  # "last 8 rows" as in the mockup
MAX_CHIPS = 4
MAX_TEXT = 120
PROJECT_CARD_MIN_H = 132  # one card height on the board, with or without chips

#: Ledger states that mean the row is finished (mirrors ``team_bridge.CLOSED_STATES``).
CLOSED_STATES = frozenset({"Done", "Dropped"})
_CLOSED_LOWER = frozenset(state.lower() for state in CLOSED_STATES)

#: What the main view puts first (row 2501): blockers, then live work, then
#: work nobody has started, then finished projects. An unknown open state is
#: live work nobody labelled, so it ranks with the active bucket, nothing
#: guessed about it beyond that.
PHASE_BLOCKED = "blocked"
PHASE_ACTIVE = "active"
PHASE_NOT_STARTED = "not_started"
PHASE_DONE = "done"
_PHASE_RANK = {
    PHASE_BLOCKED: 0,
    PHASE_ACTIVE: 1,
    PHASE_NOT_STARTED: 2,
    PHASE_DONE: 3,
}

#: Lifecycle chips, in the mockup's reading order: blockers first, done last.
_CHIP_ORDER: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("blocked", ("blocked",), "warn"),
    ("in_progress", ("in progress", "in_progress", "inprogress", "doing", "started"), ""),
    ("not_started", ("not started", "not_started", "todo", "open", "queued"), ""),
    ("done", ("done", "dropped", "closed", "complete", "completed"), "ok"),
)
_STATE_KEYS = {word: key for key, words, _tone in _CHIP_ORDER for word in words}
_CHIP_TONE = {key: tone for key, _words, tone in _CHIP_ORDER}

_ROSTER_ORDER = ("working", "review", "idle")
_WORKING_WORDS = frozenset({"working", "busy", "active", "in progress", "on task"})
_REVIEW_WORDS = frozenset({"review", "reviewing", "verify", "verification", "qa"})
_IDLE_WORDS = frozenset({"idle", "free", "available", "waiting"})

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_CLOCK = re.compile(r"(\d{1,2}:\d{2})")


# ---------------------------------------------------------------------------
# page strings (en + hi_en, the app's two codes)
# ---------------------------------------------------------------------------

TEXT: dict[str, dict[str, str]] = {
    "en": {
        "title": "PROJECTS & TEAM",
        "subtitle": "LEDGER · ROSTER · AGENTS · ACTIVITY",
        "refresh": "Refresh",
        "updated": "● UPDATED {time}",
        "never": "● NOT LOADED YET",
        "projects": "PROJECT STATUS · LIVE FROM THE LEDGER",
        "projects_count": "{count} projects",
        "projects_count_one": "1 project",
        "projects_empty": "No ledger rows yet.",
        "more_projects": "More projects ({count})",
        "show_less": "Show less",
        "owner_line": "OWNER · {name}",
        "projects_error": "Could not read the ledger: {detail}",
        "open_done": "{open} open · {done} done",
        "general": "General",
        "chip_blocked": "BLOCKED {count}",
        "chip_in_progress": "IN PROGRESS {count}",
        "chip_not_started": "NOT STARTED {count}",
        "chip_done": "DONE {count}",
        "team": "TEAM STATUS",
        "team_count": "{count} members",
        "team_count_one": "1 member",
        "team_empty": "No team members yet.",
        "team_error": "Could not read the roster: {detail}",
        "member_open": "{count} open",
        "state_working": "WORKING",
        "state_idle": "IDLE",
        "state_review": "REVIEW",
        "agents": "LIVE AGENTS",
        "agents_count": "{count} running",
        "agents_empty": "No agents reported.",
        "agents_error": "Could not read the agents: {detail}",
        "activity": "ACTIVITY",
        "activity_empty": "No activity yet.",
        "activity_closed": "closed",
        "detail_owner": "Owner",
        "detail_progress": "Progress",
        "detail_tasks": "Tasks",
        "detail_now": "Now",
        "detail_role": "Role",
        "detail_status": "Status",
        "detail_working_on": "Working on",
        "detail_time": "Running for",
        "a11y_page": "Projects and team",
        "a11y_page_desc": "Project cards from the ledger, the team roster, live agents and recent activity.",
        "a11y_refresh": "Refresh projects and team",
        "a11y_refresh_desc": "Read the ledger, the roster and the agents again.",
        "a11y_projects": "Project status",
        "a11y_more": "More projects",
        "a11y_more_desc": "Reveal the next projects in the ranking.",
        "a11y_less": "Show less",
        "a11y_less_desc": "Collapse the board back to the top {count} projects.",
        "a11y_team": "Team status",
        "a11y_agents": "Live agents",
        "a11y_activity": "Activity",
        "a11y_updated": "Last updated",
    },
    "hi_en": {
        "title": "प्रोजेक्ट्स और टीम (Projects & Team)",
        "subtitle": "लेजर · रोस्टर · एजेंट · गतिविधि (Ledger · Roster · Agents · Activity)",
        "refresh": "रिफ्रेश (Refresh)",
        "updated": "● अपडेटेड {time} (Updated)",
        "never": "● अभी लोड नहीं हुआ (Not loaded yet)",
        "projects": "प्रोजेक्ट स्टेटस · लेजर से लाइव (Project status · live from the ledger)",
        "projects_count": "{count} प्रोजेक्ट्स (projects)",
        "projects_count_one": "1 प्रोजेक्ट (project)",
        "projects_empty": "अभी कोई लेजर पंक्ति नहीं (No ledger rows yet).",
        "more_projects": "{count} और प्रोजेक्ट्स (More projects)",
        "show_less": "कम दिखाएँ (Show less)",
        "owner_line": "मालिक · {name} (OWNER)",
        "projects_error": "लेजर नहीं पढ़ा गया (Could not read the ledger): {detail}",
        "open_done": "{open} खुले · {done} पूरे (open · done)",
        "general": "सामान्य (General)",
        "chip_blocked": "ब्लॉक्ड {count} (BLOCKED)",
        "chip_in_progress": "चालू {count} (IN PROGRESS)",
        "chip_not_started": "शुरू नहीं {count} (NOT STARTED)",
        "chip_done": "पूरे {count} (DONE)",
        "team": "टीम स्टेटस (Team status)",
        "team_count": "{count} सदस्य (members)",
        "team_count_one": "1 सदस्य (member)",
        "team_empty": "अभी कोई सदस्य नहीं (No team members yet).",
        "team_error": "रोस्टर नहीं पढ़ा गया (Could not read the roster): {detail}",
        "member_open": "{count} खुले (open)",
        "state_working": "काम में (WORKING)",
        "state_idle": "खाली (IDLE)",
        "state_review": "रिव्यू (REVIEW)",
        "agents": "लाइव एजेंट (Live agents)",
        "agents_count": "{count} चल रहे (running)",
        "agents_empty": "कोई एजेंट नहीं बताया गया (No agents reported).",
        "agents_error": "एजेंट नहीं पढ़े गए (Could not read the agents): {detail}",
        "activity": "गतिविधि (Activity)",
        "activity_empty": "अभी कोई गतिविधि नहीं (No activity yet).",
        "activity_closed": "बंद (closed)",
        "detail_owner": "ज़िम्मेदार (Owner)",
        "detail_progress": "प्रगति (Progress)",
        "detail_tasks": "काम (Tasks)",
        "detail_now": "अभी (Now)",
        "detail_role": "भूमिका (Role)",
        "detail_status": "स्थिति (Status)",
        "detail_working_on": "इस पर काम (Working on)",
        "detail_time": "कितनी देर से (Running for)",
        "a11y_page": "प्रोजेक्ट्स और टीम (Projects and team)",
        "a11y_page_desc": "लेजर से प्रोजेक्ट कार्ड, टीम रोस्टर, लाइव एजेंट और हाल की गतिविधि (Project cards, roster, agents, activity).",
        "a11y_refresh": "प्रोजेक्ट्स और टीम रिफ्रेश करें (Refresh projects and team)",
        "a11y_refresh_desc": "लेजर, रोस्टर और एजेंट फिर से पढ़ें (Read the ledger, roster and agents again).",
        "a11y_projects": "प्रोजेक्ट स्टेटस (Project status)",
        "a11y_more": "और प्रोजेक्ट्स (More projects)",
        "a11y_more_desc": "रैंकिंग में अगले प्रोजेक्ट्स दिखाएँ (Reveal the next projects).",
        "a11y_less": "कम दिखाएँ (Show less)",
        "a11y_less_desc": "बोर्ड को शीर्ष {count} प्रोजेक्ट्स पर लौटाएँ (Collapse to the top projects).",
        "a11y_team": "टीम स्टेटस (Team status)",
        "a11y_agents": "लाइव एजेंट (Live agents)",
        "a11y_activity": "गतिविधि (Activity)",
        "a11y_updated": "आखिरी अपडेट (Last updated)",
    },
}


def translate(key: str, language: str | None = None) -> str:
    """One page string; an unknown key falls back to English, then to the key."""
    return TEXT["en"].get(key, key)  # screen labels are English in every mode (UX 14)


# ---------------------------------------------------------------------------
# small readers (providers hand us dicts or ledger objects; both work)
# ---------------------------------------------------------------------------


def _text(value, limit: int = MAX_TEXT) -> str:
    if value is None:
        return ""
    text = _CONTROL.sub(" ", str(value))
    return " ".join(text.split())[:limit]


def _field(item, *names: str, default=None):
    """The first present value on a mapping or an object (never raises)."""
    if isinstance(item, Mapping):
        for name in names:
            if item.get(name) is not None:
                return item.get(name)
        return default
    for name in names:
        value = getattr(item, name, None)
        if value is not None:
            return value
    return default


def _optional_count(value) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return max(0, int(float(value)))
    except (TypeError, ValueError):
        return None


def _items(payload) -> list:
    """A provider payload as a bounded list; text and odd shapes are empty."""
    if payload is None:
        return []
    if isinstance(payload, Mapping):
        return [payload]
    if isinstance(payload, (str, bytes, bytearray)):
        return []  # a provider returning text is a bug, not a row worth iterating
    try:
        return list(payload)[:MAX_ROWS]
    except TypeError:
        return []


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.strip().lower()).strip("-")


def _detail(exc: BaseException) -> str:
    """A one-line reason for a plain error state (never a traceback)."""
    detail = _text(exc, 120)
    return detail or type(exc).__name__


def _state_key(state: str) -> str:
    return _STATE_KEYS.get(state.strip().lower(), "")


def _clock(stamp: str) -> str:
    match = _CLOCK.search(stamp or "")
    return match.group(1) if match else ""


_STAMP = re.compile(r"(\d{4})-(\d{2})-(\d{2})[ T](\d{1,2}):(\d{2})")


def _stamp_key(value) -> int:
    """An ISO-ish ledger stamp as a comparable number (0 when unreadable).

    ``YYYY-MM-DD HH:MM`` is what the ledger writes; the arithmetic keeps the
    order without a timezone (a match is all the ranking needs).
    """
    match = _STAMP.search(_text(value, 40))
    if not match:
        return 0
    year, month, day, hour, minute = (int(part) for part in match.groups())
    return (((year * 12 + month) * 31 + day) * 24 + hour) * 60 + minute


def _is_review(state: str) -> bool:
    """A state word that means "someone is reviewing this" (any position)."""
    return bool(set(state.split()) & _REVIEW_WORDS)


def _elapsed(value) -> str:
    """A short duration for an agent row; numbers are seconds, text is kept."""
    if value is None or isinstance(value, bool):
        return ""
    if isinstance(value, (int, float)):
        seconds = max(0, int(value))
        if seconds < 60:
            return f"{seconds}s"
        minutes = seconds // 60
        if minutes < 60:
            return f"{minutes}m"
        return f"{minutes // 60}h {minutes % 60:02d}m"
    return _text(value, 12)


# ---------------------------------------------------------------------------
# the model the page renders (pure functions, no Qt)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProjectSummary:
    """One project card: open/done counts, progress, phase and owner.

    ``phase`` is the ranking bucket (:data:`PHASE_BLOCKED` ... :data:`PHASE_DONE`,
    ``""`` when every open row carries a state the page does not know) and
    ``updated`` is the project's newest ledger stamp, both feeding
    :func:`rank_projects`. ``owner`` is the busiest open owner (alphabetical on
    a tie), and ``""`` when the ledger names nobody.
    """

    name: str  # "" means the ledger has no project cell; the page says "General"
    open: int
    done: int
    fraction: float
    chips: tuple[tuple[str, int, str], ...]  # (key, count, tone)
    phase: str = ""
    updated: str = ""
    owner: str = ""

    @property
    def total(self) -> int:
        return self.open + self.done


@dataclass(frozen=True)
class RosterEntry:
    name: str
    role: str  # display role, upper case ("ORCHESTRATOR"), may be ""
    state: str  # working | review | idle
    open: int
    task: str = ""


@dataclass(frozen=True)
class AgentEntry:
    name: str
    action: str
    detail: str
    elapsed: str

    @property
    def title(self) -> str:
        return f"{self.name} · {self.action}" if self.action else self.name


@dataclass(frozen=True)
class ActivityEntry:
    time: str  # HH:MM from the ledger's updated cell, or ""
    owner: str
    text: str
    closed: bool = False


@dataclass(frozen=True)
class Snapshot:
    """Everything one refresh produced; ``set_language`` re-renders from this."""

    projects: tuple[ProjectSummary, ...] = ()
    roster: tuple[RosterEntry, ...] = ()
    agents: tuple[AgentEntry, ...] = ()
    activity: tuple[ActivityEntry, ...] = ()
    errors: dict[str, str] = field(default_factory=dict)
    updated: datetime | None = None


def _project_phase(bucket: Mapping) -> str:
    """The ranking bucket for one grouped project (see :data:`PHASE_BLOCKED`)."""
    states = bucket["states"]
    if states.get(PHASE_BLOCKED):
        return PHASE_BLOCKED
    if not bucket["open"]:
        return PHASE_DONE  # every row is closed
    if states.get("in_progress") or any(_is_review(word) for word in bucket["words"]):
        return PHASE_ACTIVE
    if states.get(PHASE_NOT_STARTED):
        return PHASE_NOT_STARTED
    return ""  # open, but in a state the page does not know


def _primary_owner(bucket: Mapping) -> str:
    """The owner with the most open rows, then the most rows, then A-Z."""
    for key in ("owners_open", "owners_all"):
        counts = bucket[key]
        if counts:
            return sorted(counts.items(), key=lambda pair: (-pair[1], pair[0].lower()))[0][0]
    return ""


def group_projects(rows: Sequence) -> list[ProjectSummary]:
    """Group ledger rows by project: open/done counts, progress and chips.

    A row is finished when its state is in :data:`CLOSED_STATES`; every other
    state is open. Unknown open states still count as open but get no chip
    (nothing is guessed). Order: :func:`rank_projects`, the main view's own
    importance order.
    """
    buckets: dict[str, dict] = {}
    for row in _items(rows):
        name = _text(_field(row, "project"), 80)
        if name in ("-", DASH):
            name = ""
        bucket = buckets.setdefault(
            name,
            {
                "open": 0,
                "done": 0,
                "states": {},
                "words": set(),
                "owners_open": {},
                "owners_all": {},
                "latest": "",
            },
        )
        state = _text(_field(row, "state"), 40)
        word = state.strip().lower()
        stamp = _text(_field(row, "updated", "at", "time"), 40)
        if _stamp_key(stamp) > _stamp_key(bucket["latest"]):
            bucket["latest"] = stamp
        owner = _text(_field(row, "owner"), 40)
        if owner:
            counts = bucket["owners_all"]
            counts[owner] = counts.get(owner, 0) + 1
        if word in _CLOSED_LOWER:
            bucket["done"] += 1
            bucket["states"]["done"] = bucket["states"].get("done", 0) + 1
            continue
        bucket["open"] += 1
        if owner:
            counts = bucket["owners_open"]
            counts[owner] = counts.get(owner, 0) + 1
        if word:
            bucket["words"].add(word)
        key = _state_key(state)
        if key and key != "done":
            bucket["states"][key] = bucket["states"].get(key, 0) + 1

    summaries: list[ProjectSummary] = []
    for name, bucket in buckets.items():
        total = bucket["open"] + bucket["done"]
        chips = tuple(
            (key, bucket["states"][key], tone)
            for key, _words, tone in _CHIP_ORDER
            if bucket["states"].get(key)
        )[:MAX_CHIPS]
        summaries.append(
            ProjectSummary(
                name=name,
                open=bucket["open"],
                done=bucket["done"],
                fraction=(bucket["done"] / total) if total else 0.0,
                chips=chips,
                phase=_project_phase(bucket),
                updated=bucket["latest"],
                owner=_primary_owner(bucket),
            )
        )
    return rank_projects(summaries)


def rank_projects(cards: Sequence[ProjectSummary]) -> list[ProjectSummary]:
    """The main view's order: blocked first, then live work, then the rest.

    Buckets: blocked, then review/in-progress work by its newest activity, then
    not started, then done. Inside a bucket the newest update wins and the name
    settles a tie, so the same input always draws the same six cards and the
    ledger's row order never decides what the page shows first.
    """
    return sorted(
        cards,
        key=lambda card: (
            _PHASE_RANK.get(card.phase, 1),  # an unknown open state is live work
            -_stamp_key(card.updated),
            card.name.lower(),
        ),
    )


def _owner_counts(rows: Sequence) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in _items(rows):
        if _text(_field(row, "state"), 40).strip().lower() in _CLOSED_LOWER:
            continue
        key = _slug(_text(_field(row, "owner"), 64))
        if key:
            counts[key] = counts.get(key, 0) + 1
    return counts


def _roster_state(raw: str, open_count: int) -> str:
    word = raw.strip().lower()
    if word in _WORKING_WORDS:
        return "working"
    if word in _REVIEW_WORDS:
        return "review"
    if word in _IDLE_WORDS:
        return "idle"
    return "working" if open_count else "idle"  # no explicit state: follow the load


def build_roster(members: Sequence, rows: Sequence = ()) -> list[RosterEntry]:
    """Roster entries sorted busy-first; a missing ``open`` is counted from rows."""
    counts = _owner_counts(rows)
    entries: dict[str, RosterEntry] = {}
    for member in _items(members):
        name = _text(_field(member, "name", "id", "agent"), 60)
        if not name:
            continue
        key = _slug(name) or name.lower()
        if key in entries:  # the same person in two crews is one roster row
            continue
        counted = _optional_count(_field(member, "open", "open_count", "tasks"))
        open_count = counts.get(key, 0) if counted is None else counted
        entries[key] = RosterEntry(
            name=name,
            role=_text(_field(member, "role", "title"), 40).upper(),
            state=_roster_state(_text(_field(member, "state", "status"), 40), open_count),
            open=open_count,
            task=_text(_field(member, "task", "current", "note"), 60),
        )
    ordered = sorted(
        entries.values(),
        key=lambda item: (_ROSTER_ORDER.index(item.state), -item.open, item.name.lower()),
    )
    return ordered[:MAX_MEMBERS]


def build_agents(agents: Sequence) -> list[AgentEntry]:
    """Live-agent rows; an entry without a name is skipped (nothing is invented)."""
    entries: list[AgentEntry] = []
    for agent in _items(agents)[:MAX_AGENTS]:
        name = _text(_field(agent, "name", "agent", "id"), 60)
        if not name:
            continue
        entries.append(
            AgentEntry(
                name=name,
                action=_text(_field(agent, "action", "task", "verb"), 60),
                detail=_text(_field(agent, "detail", "scope", "branch", "note"), 80),
                elapsed=_elapsed(_field(agent, "elapsed", "runtime", "seconds")),
            )
        )
    return entries[:MAX_AGENTS]


def recent_activity(rows: Sequence, limit: int = ACTIVITY_LIMIT) -> list[ActivityEntry]:
    """The newest rows as activity lines (time + owner + text), capped."""
    keyed: list[tuple[tuple[str, int, int], ActivityEntry]] = []
    for index, row in enumerate(_items(rows)):
        owner = _text(_field(row, "owner", "agent"), 60)
        task = _text(_field(row, "task", "text", "title"))
        if not (owner or task):
            continue
        stamp = _text(_field(row, "updated", "at", "time"), 40)
        row_id = _optional_count(_field(row, "row", "id")) or 0
        closed = _text(_field(row, "state"), 40).strip().lower() in _CLOSED_LOWER
        keyed.append(
            (
                (stamp, row_id, -index),
                ActivityEntry(time=_clock(stamp), owner=owner, text=task, closed=closed),
            )
        )
    keyed.sort(key=lambda pair: pair[0], reverse=True)
    return [entry for _key, entry in keyed[: max(0, int(limit))]]


# ---------------------------------------------------------------------------
# default providers (each bounded, each guarded by the page's try/except)
# ---------------------------------------------------------------------------


def _default_rows_provider() -> Callable[[], Sequence]:
    """Ledger rows from the team hub, through the bridge's own bounded read.

    No hub on the machine is the normal case on a fresh install, so a failed
    read is an empty board, not an error banner; the bridge's own timeout keeps
    the call bounded.
    """

    def collect():
        try:
            from ..team_bridge import TeamBridge

            bridge = TeamBridge(timeout_s=HUB_TIMEOUT_S)
            if not bridge.hub_path.is_dir():  # no checkout: no reason to spawn the CLI
                return []
            return bridge.rows(include_closed=True)
        except Exception as exc:  # noqa: BLE001 - no hub is not a page error
            log.info("hud projects/team: no ledger to read (%s)", _detail(exc))
            return []

    return collect


def _default_members_provider() -> Callable[[], Sequence]:
    """The teams config's crews; empty when there is no store or no file."""

    def collect():
        try:
            from ..teams import TeamsStore

            entries = []
            for team in TeamsStore().teams():
                for member in team.members:
                    entries.append({"name": member.name, "role": member.role, "team": team.name})
            return entries
        except Exception as exc:  # noqa: BLE001 - no teams file is not a page error
            log.info("hud projects/team: no roster to read (%s)", _detail(exc))
            return []

    return collect


def _no_agents() -> Sequence:
    return []


# ---------------------------------------------------------------------------
# the page sheet (the HUD's own rules plus this page's chip/roster units)
# ---------------------------------------------------------------------------


def page_qss(theme: str | None = None, *, scale: float = 1.0) -> str:
    """``hud_qss`` plus the page's units, every value named by role."""
    c = lambda role: qss_colour(role, theme)  # noqa: E731 - terse by design
    extra = f"""
    QWidget#hudPageBody {{ background: transparent; }}
    QWidget#hudGrid {{ background: transparent; }}
    QScrollArea#hudScroll {{ background: transparent; border: none; }}
    QScrollArea#hudScroll > QWidget > QWidget {{ background: transparent; }}
    QLabel#hudProjectName {{ color: {c('text_hi')}; font-size: 13px; font-weight: 600; }}
    QLabel#hudProjectOwner {{ color: {c('dim')}; font-size: 12px; letter-spacing: 1px; }}
    QPushButton#hudMore {{
        color: {c('cyan')}; background: transparent; border: 1px solid {c('line')};
        border-radius: 12px; padding: 4px 12px; font-size: 12px; letter-spacing: 1px;
    }}
    QPushButton#hudMore:hover {{ background: {c('teal_soft')}; }}
    QPushButton#hudLess {{
        color: {c('dim')}; background: transparent; border: none;
        padding: 4px 6px; font-size: 12px; letter-spacing: 1px;
    }}
    QPushButton#hudLess:hover {{ color: {c('cyan')}; }}
    QLabel#hudAvatar {{
        color: {c('cyan')}; background: {c('teal_soft')};
        border: 1px solid {c('line')}; border-radius: 7px; padding: 0px;
        font-size: 12px; font-weight: 700;
    }}
    QLabel#hudChip {{
        color: {c('dim')}; border: 1px solid {c('line')};
        border-radius: 999px; padding: 2px 8px; font-size: 12px; letter-spacing: 1px;
    }}
    QLabel#hudChip[tone="ok"] {{ color: {c('teal')}; border-color: {c('teal')}; }}
    QLabel#hudChip[tone="warn"] {{ color: {c('amber')}; border-color: {c('amber')}; }}
    QLabel#hudState {{
        color: {c('dim')}; border: 1px solid {c('line_soft')};
        border-radius: 999px; padding: 2px 8px; font-size: 12px; letter-spacing: 2px;
    }}
    QLabel#hudState[state="working"] {{ color: {c('teal')}; border-color: {c('teal')}; }}
    QLabel#hudState[state="review"] {{ color: {c('amber')}; border-color: {c('amber')}; }}
    QLabel#hudState[state="idle"] {{ color: {c('dim')}; }}
    QLabel#hudAgentDot {{ color: {c('teal')}; font-size: 12px; }}
    QLabel#hudActivityTime {{ color: {c('dim')}; font-size: 12px; }}
    """
    return hud_qss(theme, scale=scale) + finalize_qss(extra, scale=scale)


# ---------------------------------------------------------------------------
# rows held by the page (one record per drawn widget, for tests and a11y)
# ---------------------------------------------------------------------------


@dataclass
class ProjectCard:
    summary: ProjectSummary
    frame: QFrame
    name: QLabel
    owner: QLabel
    sub: QLabel
    percent: QLabel
    meter: HudMeter
    chips: list[QLabel]


@dataclass
class RosterRow:
    entry: RosterEntry
    frame: QWidget
    name: QLabel
    role: QLabel
    task: QLabel
    open: QLabel
    state: QLabel


@dataclass
class AgentRow:
    entry: AgentEntry
    frame: QFrame
    name: QLabel
    detail: QLabel
    elapsed: QLabel


@dataclass
class ActivityRow:
    entry: ActivityEntry
    frame: QWidget
    time: QLabel
    text: QLabel


class _LanguageWatcher:
    """Joins the window's language switch without touching the window.

    ``window._bind`` is the documented page hook (see ``ui.page_text``): the
    window calls ``setText`` on every bound object after a language change.
    This page owns its key table, so the watcher re-renders from the window's
    current language instead of taking the translated string.
    """

    def __init__(self, page: "HudProjectsTeamPage", window):
        self._page = page
        self._window = window

    def setText(self, _text: str) -> None:  # noqa: N802 - the window's loop calls this name
        try:
            self._page.set_language(getattr(self._window, "language", None))
        except RuntimeError:  # the page was deleted with its window
            pass


# ---------------------------------------------------------------------------
# the page
# ---------------------------------------------------------------------------


class HudProjectsTeamPage(QWidget):
    """Projects & Team: ledger board, roster, live agents, activity."""

    def __init__(
        self,
        window=None,
        *,
        rows_provider: Callable[[], Sequence] | None = None,
        members_provider: Callable[[], Sequence] | None = None,
        agents_provider: Callable[[], Sequence] | None = None,
    ):
        super().__init__()
        self.setObjectName("hudPage")
        self.window_ref = window
        self._theme = page_theme(window)
        self.language = i18n.normalize(getattr(window, "language", None))
        # None means "the default provider"; an injected callable always wins.
        self._rows_provider = (
            _default_rows_provider() if rows_provider is None else rows_provider
        )
        self._members_provider = (
            _default_members_provider() if members_provider is None else members_provider
        )
        self._agents_provider = _no_agents if agents_provider is None else agents_provider
        self._busy = False
        self._snapshot = Snapshot()
        self._query = ""  # the search field's current query ("" = show everything)
        self._visible_projects = MAX_PROJECTS  # in-memory only, page-sized grows
        self.project_cards: list[ProjectCard] = []
        self.roster_rows: list[RosterRow] = []
        self.agent_rows: list[AgentRow] = []
        self.activity_rows: list[ActivityRow] = []
        self._make_timer()
        self._build()
        self.apply_theme()
        self._render()
        self._bind_language(window)

    def _bind_language(self, window) -> None:
        """Join the window's language switch (``_bind`` is the pages' hook)."""
        bind = getattr(window, "_bind", None)
        if not callable(bind):
            return
        try:
            bind(_LanguageWatcher(self, window), PAGE_KEY)
        except Exception:  # noqa: BLE001 - a foreign host may reject the binding
            log.debug("hud projects/team: the window would not bind the language watcher")

    # -- layout ------------------------------------------------------------

    def _build(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(2, 0, 2, 2)
        outer.setSpacing(10)
        outer.addLayout(self._build_header())
        self.search_note = self._note("hudDetail")
        outer.addWidget(self.search_note)

        self.scroll = QScrollArea()
        self.scroll.setObjectName("hudScroll")
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QWidget()
        body.setObjectName("hudPageBody")
        self.body_layout = QVBoxLayout(body)
        self.body_layout.setContentsMargins(0, 0, 6, 0)
        self.body_layout.setSpacing(12)

        self.projects_card = self._build_projects_section()
        self.body_layout.addWidget(self.projects_card)

        lower = QHBoxLayout()
        lower.setSpacing(12)
        self.roster_card = self._build_roster_section()
        self.agents_card = self._build_agents_section()
        lower.addWidget(self.roster_card, 3)
        lower.addWidget(self.agents_card, 2)
        self.body_layout.addLayout(lower)

        self.activity_card = self._build_activity_section()
        self.body_layout.addWidget(self.activity_card)
        self.body_layout.addStretch(1)

        self.scroll.setWidget(body)
        outer.addWidget(self.scroll, 1)

    def _build_header(self) -> QHBoxLayout:
        strip = QHBoxLayout()
        strip.setSpacing(12)
        brand_box = QVBoxLayout()
        brand_box.setSpacing(1)
        self.brand = QLabel("")
        self.brand.setObjectName("hudBrand")
        self.brand_sub = QLabel("")
        self.brand_sub.setObjectName("hudBrandSub")
        brand_box.addWidget(self.brand)
        brand_box.addWidget(self.brand_sub)
        self.brand.setVisible(False)  # the window header already names the page
        self.brand_sub.setVisible(False)
        strip.addLayout(brand_box)
        strip.addStretch(1)
        self.search = SearchBar(
            self,
            placeholder=SEARCH_PLACEHOLDER,
            on_change=self._on_search,
            accessible_name=SEARCH_NAME,
            accessible_description=SEARCH_DESCRIPTION,
        )
        self.search.setMaximumWidth(260)
        self.search_bar = self.search  # a plain alias for hosts and tests
        strip.addWidget(self.search, 0)
        self.updated = QLabel(DASH)
        self.updated.setObjectName("hudUpdated")
        self.updated.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        strip.addWidget(self.updated)
        self.refresh_button = QPushButton("")
        self.refresh_button.setObjectName("ghost")
        self.refresh_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.refresh_button.clicked.connect(self.refresh)
        strip.addWidget(self.refresh_button)
        return strip

    def _section_header(self) -> tuple[QHBoxLayout, QLabel, QLabel]:
        head = QHBoxLayout()
        head.setSpacing(8)
        kicker = QLabel("")
        kicker.setObjectName("hudSectionKicker")
        count = QLabel(DASH)
        count.setObjectName("hudLink")
        count.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        head.addWidget(kicker)
        head.addStretch(1)
        head.addWidget(count)
        return head, kicker, count

    def _note(self, name: str) -> QLabel:
        label = QLabel("")
        label.setObjectName(name)
        label.setWordWrap(True)
        label.setVisible(False)
        return label

    def _build_projects_section(self) -> HudCard:
        card = HudCard()
        head, self.projects_kicker, self.projects_count = self._section_header()
        card.body.addLayout(head)
        host = QWidget()
        host.setObjectName("hudGrid")
        self.projects_grid = QGridLayout(host)
        self.projects_grid.setContentsMargins(0, 4, 0, 0)
        self.projects_grid.setHorizontalSpacing(10)
        self.projects_grid.setVerticalSpacing(10)
        for column in range(3):
            self.projects_grid.setColumnStretch(column, 1)
        card.body.addWidget(host)
        self._build_projects_actions(card)
        self.projects_note = self._note("hudDetail")
        card.body.addWidget(self.projects_note)
        return card

    def _build_projects_actions(self, card: HudCard) -> None:
        """The paging controls under the grid: ``More projects (N)``, Show less."""
        row = QHBoxLayout()
        row.setContentsMargins(0, 2, 0, 0)
        row.setSpacing(10)
        self.more_button = QPushButton("")
        self.more_button.setObjectName("hudMore")
        self.more_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.more_button.clicked.connect(self.show_more)
        self.more_button.setVisible(False)
        self.less_button = QPushButton("")
        self.less_button.setObjectName("hudLess")
        self.less_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.less_button.clicked.connect(self.show_less)
        self.less_button.setVisible(False)
        row.addWidget(self.more_button)
        row.addWidget(self.less_button)
        row.addStretch(1)
        card.body.addLayout(row)

    def _build_roster_section(self) -> HudCard:
        card = HudCard()
        head, self.team_kicker, self.team_count = self._section_header()
        card.body.addLayout(head)
        self.roster_body = QVBoxLayout()
        self.roster_body.setContentsMargins(0, 2, 0, 0)
        self.roster_body.setSpacing(4)
        card.body.addLayout(self.roster_body)
        self.team_note = self._note("hudDetail")
        card.body.addWidget(self.team_note)
        card.body.addStretch(1)
        return card

    def _build_agents_section(self) -> HudCard:
        card = HudCard()
        head, self.agents_kicker, self.agents_count = self._section_header()
        card.body.addLayout(head)
        self.agents_body = QVBoxLayout()
        self.agents_body.setContentsMargins(0, 2, 0, 0)
        self.agents_body.setSpacing(6)
        card.body.addLayout(self.agents_body)
        self.agents_note = self._note("hudDetail")
        card.body.addWidget(self.agents_note)
        card.body.addStretch(1)
        return card

    def _build_activity_section(self) -> HudCard:
        card = HudCard()
        head, self.activity_kicker, self.activity_count = self._section_header()
        self.activity_count.setVisible(False)  # the mockup has no count here
        card.body.addLayout(head)
        self.activity_body = QVBoxLayout()
        self.activity_body.setContentsMargins(0, 4, 0, 0)
        self.activity_body.setSpacing(6)
        card.body.addLayout(self.activity_body)
        self.activity_note = self._note("hudDetail")
        card.body.addWidget(self.activity_note)
        return card

    # -- providers ---------------------------------------------------------

    def rows_provider(self) -> Callable[[], Sequence]:
        return self._rows_provider

    def set_rows_provider(self, provider: Callable[[], Sequence]) -> None:
        self._rows_provider = provider

    def members_provider(self) -> Callable[[], Sequence]:
        return self._members_provider

    def set_members_provider(self, provider: Callable[[], Sequence]) -> None:
        self._members_provider = provider

    def agents_provider(self) -> Callable[[], Sequence]:
        return self._agents_provider

    def set_agents_provider(self, provider: Callable[[], Sequence]) -> None:
        self._agents_provider = provider

    def _read(self, provider, name: str) -> tuple[list, str]:
        """One provider read: (rows, "") or ([], plain reason). Never raises."""
        if provider is None:
            return [], ""
        try:
            payload = provider()
            return _items(payload), ""
        except Exception as exc:  # noqa: BLE001 - one section fails, the page stands
            reason = _detail(exc)
            log.warning("hud projects/team %s provider failed: %s", name, reason)
            return [], reason

    def refresh(self) -> None:
        """Re-read every provider once and re-render (re-entrant calls are no-ops)."""
        if self._busy:
            return
        self._busy = True
        started = time.monotonic()
        try:
            rows, rows_error = self._read(self._rows_provider, "rows")
            members, members_error = self._read(self._members_provider, "members")
            agents, agents_error = self._read(self._agents_provider, "agents")
        finally:
            self._busy = False
        errors = {
            key: reason
            for key, reason in (
                ("rows", rows_error),
                ("members", members_error),
                ("agents", agents_error),
            )
            if reason
        }
        self._snapshot = Snapshot(
            projects=tuple(group_projects(rows)),
            roster=tuple(build_roster(members, rows)),
            agents=tuple(build_agents(agents)),
            activity=tuple(recent_activity(rows)),
            errors=errors,
            updated=datetime.now().astimezone(),
        )
        self._render()
        elapsed = time.monotonic() - started
        if elapsed > SLOW_S:
            log.warning("hud projects/team refresh took %.2fs; a provider is slow", elapsed)

    def snapshot(self) -> Snapshot:
        return self._snapshot

    # -- language ----------------------------------------------------------

    def _t(self, key: str, **kwargs) -> str:
        text = translate(key, self.language)
        if not kwargs:
            return text
        try:
            return text.format(**kwargs)
        except (KeyError, IndexError, ValueError):
            return text

    def _count_text(self, key: str, count: int) -> str:
        one = f"{key}_one"
        if count == 1 and one in TEXT["en"]:
            return self._t(one)
        return self._t(key, count=count)

    def set_language(self, language: str | None) -> None:
        """Re-render in ``language`` from the last snapshot; providers untouched."""
        self.language = i18n.normalize(language)
        self._render()

    # -- rendering ---------------------------------------------------------

    def _render(self) -> None:
        self._apply_texts()
        self._render_projects()
        self._render_roster()
        self._render_agents()
        self._render_activity()
        self._apply_a11y()

    def _apply_texts(self) -> None:
        self.brand.setText(self._t("title"))
        self.brand_sub.setText(self._t("subtitle"))
        self.refresh_button.setText(self._t("refresh"))
        self.refresh_button.setToolTip(self._t("a11y_refresh_desc"))
        self.projects_kicker.setText(self._t("projects"))
        self.team_kicker.setText(self._t("team"))
        self.agents_kicker.setText(self._t("agents"))
        self.activity_kicker.setText(self._t("activity"))
        snapshot = self._snapshot
        if snapshot.updated is None:
            self.updated.setText(self._t("never"))
        else:
            self.updated.setText(self._t("updated", time=snapshot.updated.strftime("%H:%M")))

    def _apply_a11y(self) -> None:
        a11y.describe(self, self._t("a11y_page"), self._t("a11y_page_desc"), focus=False)
        a11y.describe(
            self.refresh_button, self._t("a11y_refresh"), self._t("a11y_refresh_desc")
        )
        self.projects_card.setAccessibleName(self._t("a11y_projects"))
        self.roster_card.setAccessibleName(self._t("a11y_team"))
        self.agents_card.setAccessibleName(self._t("a11y_agents"))
        self.activity_card.setAccessibleName(self._t("a11y_activity"))
        self.updated.setAccessibleName(self._t("a11y_updated"))

    @staticmethod
    def _clear(layout) -> None:
        """Drop every widget/sub-layout in a layout (refresh rebuilds the rows)."""
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
                continue
            child = item.layout()
            if child is not None:
                HudProjectsTeamPage._clear(child)
                child.deleteLater()

    @staticmethod
    def _show_note(label: QLabel, text: str) -> None:
        label.setText(text)
        label.setVisible(bool(text))

    @staticmethod
    def _show_count(label: QLabel, count: int, text: str) -> None:
        """A section count; nothing to count is said by the note, not by "0"."""
        label.setText(text)
        label.setVisible(count > 0)

    def _project_card(self, summary: ProjectSummary) -> ProjectCard:
        frame = QFrame()
        frame.setObjectName("hudCell")
        frame.setMinimumHeight(PROJECT_CARD_MIN_H)  # one calm height, chips or not
        frame.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        body = QVBoxLayout(frame)
        body.setContentsMargins(10, 8, 10, 8)
        body.setSpacing(3)
        name = QLabel(summary.name or self._t("general"))
        name.setObjectName("hudProjectName")
        owner = QLabel(self._t("owner_line", name=summary.owner) if summary.owner else "")
        owner.setObjectName("hudProjectOwner")
        owner.setVisible(bool(summary.owner))
        sub = QLabel(self._t("open_done", open=summary.open, done=summary.done))
        sub.setObjectName("hudDetail")
        percent = QLabel(f"{round(summary.fraction * 100)}%")
        percent.setObjectName("hudTileValue")
        meter = HudMeter()
        meter.set_fraction(summary.fraction)
        body.addWidget(name)
        body.addWidget(owner)
        body.addWidget(sub)
        body.addWidget(percent)
        body.addWidget(meter)
        body.addStretch(1)  # chips sit on the card's floor, every card the same
        chips: list[QLabel] = []
        if summary.chips:
            row = QHBoxLayout()
            row.setSpacing(6)
            for key, count, tone in summary.chips:
                chip = QLabel(self._t(f"chip_{key}", count=count))
                chip.setObjectName("hudChip")
                if tone:
                    chip.setProperty("tone", tone)
                chips.append(chip)
                row.addWidget(chip)
            row.addStretch(1)
            body.addLayout(row)
        details.clickable(frame, lambda: self.open_project(summary), name.text())
        return ProjectCard(summary, frame, name, owner, sub, percent, meter, chips)

    def _render_projects(self) -> None:
        self._clear(self.projects_grid)
        self.project_cards = []
        snapshot = self._snapshot
        error = snapshot.errors.get("rows", "")
        query = self._query
        if error:
            self.projects_count.setVisible(False)
            self.projects_count.setText(DASH)
            self.more_button.setVisible(False)
            self.less_button.setVisible(False)
            self._show_note(self.search_note, "")
            self._show_note(self.projects_note, self._t("projects_error", detail=error))
            return
        projects = snapshot.projects
        matched = self._matching_projects(projects)
        searching = bool(query)
        self._show_count(
            self.projects_count, len(projects), self._count_text("projects_count", len(projects))
        )
        visible = len(matched) if searching else min(self._visible_projects, len(matched))
        for index, summary in enumerate(matched[:visible]):
            card = self._project_card(summary)
            self.projects_grid.addWidget(card.frame, index // 3, index % 3)
            self.project_cards.append(card)
        self._render_projects_actions(matched, visible, searching=searching)
        if searching and projects and not matched:
            self._show_note(self.search_note, SEARCH_NO_MATCH.format(query=query))
        else:
            self._show_note(self.search_note, "")
        if not projects:
            self._show_note(self.projects_note, self._t("projects_empty"))
        else:
            self._show_note(self.projects_note, "")

    def _matching_projects(self, projects: Sequence[ProjectSummary]) -> list[ProjectSummary]:
        """Every project matching the current query, best first (all when empty).

        The fields are the card's visible ones: its name (``General`` when the
        ledger has none), its owner and its chip labels, so a search for
        "blocked" finds the project showing a blocked chip.
        """
        if not self._query:
            return list(projects)
        return rank(projects, self._query, key=self._project_key)

    def _project_key(self, summary: ProjectSummary) -> tuple[str, ...]:
        name = summary.name or self._t("general")
        chips = tuple(self._t(f"chip_{key}", count=count) for key, count, _tone in summary.chips)
        return (name, summary.owner, *chips)

    def _on_search(self, text: str) -> None:
        """Filter the board from the last snapshot; never read a provider."""
        query = " ".join(str(text or "").split())
        if query == self._query:
            return
        self._query = query
        self._render_projects()

    def _render_projects_actions(
        self, projects: Sequence[ProjectSummary], visible: int, *, searching: bool = False
    ) -> None:
        """The paging controls: ``More projects (N)`` with N still hidden.

        A search shows every match at once, so the cap's two controls are not
        part of that view; clearing the field brings them back unchanged.
        """
        if searching:
            self.more_button.setVisible(False)
            self.less_button.setVisible(False)
            return
        hidden = max(0, len(projects) - visible)
        self.more_button.setText(self._t("more_projects", count=hidden))
        self.more_button.setVisible(hidden > 0)
        self.more_button.setAccessibleName(self._t("a11y_more"))
        self.more_button.setToolTip(self._t("a11y_more_desc"))
        self.less_button.setText(self._t("show_less"))
        self.less_button.setVisible(visible > MAX_PROJECTS)
        self.less_button.setAccessibleName(self._t("a11y_less"))
        self.less_button.setToolTip(self._t("a11y_less_desc", count=MAX_PROJECTS))

    def show_more(self) -> None:
        """Reveal the next page of the same ranking; the providers are untouched."""
        if self._visible_projects >= len(self._snapshot.projects):
            return
        self._visible_projects += MAX_PROJECTS
        self._render_projects()

    def show_less(self) -> None:
        """Collapse the board back to the first page of the ranking."""
        if self._visible_projects == MAX_PROJECTS:
            return
        self._visible_projects = MAX_PROJECTS
        self._render_projects()

    def _roster_row(self, entry: RosterEntry) -> RosterRow:
        frame = QFrame()
        frame.setObjectName("hudRow")
        row = QHBoxLayout(frame)
        row.setContentsMargins(4, 2, 4, 2)
        row.setSpacing(8)
        avatar = QLabel(entry.name[:2].upper())
        avatar.setObjectName("hudAvatar")
        avatar.setFixedSize(28, 26)
        avatar.setAlignment(Qt.AlignmentFlag.AlignCenter)
        who_host = QWidget()
        who_host.setMinimumWidth(120)  # one column for names, as the mockup grid
        who = QVBoxLayout(who_host)
        who.setContentsMargins(0, 0, 0, 0)
        who.setSpacing(0)
        name = QLabel(entry.name)
        name.setObjectName("hudRowValue")
        role = QLabel(entry.role)
        role.setObjectName("hudDetail")
        who.addWidget(name)
        who.addWidget(role)
        task = QLabel(entry.task)
        task.setObjectName("hudDetail")
        open_label = QLabel(self._t("member_open", count=entry.open))
        open_label.setObjectName("hudRowCaption")
        state = QLabel(self._t(f"state_{entry.state}"))
        state.setObjectName("hudState")
        state.setProperty("state", entry.state)
        row.addWidget(avatar)
        row.addWidget(who_host)
        row.addWidget(task, 1)
        row.addWidget(open_label)
        row.addWidget(state)
        for label in (role, task):
            if not label.text():
                label.setVisible(False)  # no value: no placeholder dash
        if not entry.task:
            row.setStretchFactor(who_host, 1)
        details.clickable(frame, lambda: self.open_member(entry), entry.name)
        return RosterRow(entry, frame, name, role, task, open_label, state)

    def _render_roster(self) -> None:
        self._clear(self.roster_body)
        self.roster_rows = []
        snapshot = self._snapshot
        error = snapshot.errors.get("members", "")
        if error:
            self.team_count.setText(DASH)
            self.team_count.setVisible(False)
            self._show_note(self.team_note, self._t("team_error", detail=error))
            return
        roster = snapshot.roster
        self._show_count(self.team_count, len(roster), self._count_text("team_count", len(roster)))
        for entry in roster:
            item = self._roster_row(entry)
            self.roster_body.addWidget(item.frame)
            self.roster_rows.append(item)
        if roster:
            self._show_note(self.team_note, "")
        else:
            self._show_note(self.team_note, self._t("team_empty"))

    def _agent_row(self, entry: AgentEntry) -> AgentRow:
        frame = QFrame()
        frame.setObjectName("hudCell")
        row = QHBoxLayout(frame)
        row.setContentsMargins(8, 6, 8, 6)
        row.setSpacing(8)
        dot = QLabel("●")
        dot.setObjectName("hudAgentDot")
        box = QVBoxLayout()
        box.setSpacing(0)
        name = QLabel(entry.title)
        name.setObjectName("hudRowValue")
        detail = QLabel(entry.detail)
        detail.setObjectName("hudDetail")
        box.addWidget(name)
        box.addWidget(detail)
        elapsed = QLabel(entry.elapsed)
        elapsed.setObjectName("hudRowCaption")
        row.addWidget(dot)
        row.addLayout(box, 1)
        row.addWidget(elapsed)
        for label in (detail, elapsed):
            if not label.text():
                label.setVisible(False)
        details.clickable(frame, lambda: self.open_agent(entry), entry.title)
        return AgentRow(entry, frame, name, detail, elapsed)

    def _render_agents(self) -> None:
        self._clear(self.agents_body)
        self.agent_rows = []
        snapshot = self._snapshot
        # Nothing reports live agents in this build: an empty card reading
        # "0 running" would claim to know that none are.
        self.agents_card.setVisible(self._agents_provider is not _no_agents)
        error = snapshot.errors.get("agents", "")
        if error:
            self.agents_count.setText(DASH)
            self.agents_count.setVisible(False)
            self._show_note(self.agents_note, self._t("agents_error", detail=error))
            return
        agents = snapshot.agents
        self._show_count(self.agents_count, len(agents), self._t("agents_count", count=len(agents)))
        for entry in agents:
            item = self._agent_row(entry)
            self.agents_body.addWidget(item.frame)
            self.agent_rows.append(item)
        if agents:
            self._show_note(self.agents_note, "")
        else:
            self._show_note(self.agents_note, self._t("agents_empty"))

    def _activity_row(self, entry: ActivityEntry) -> ActivityRow:
        frame = QWidget()
        row = QHBoxLayout(frame)
        row.setContentsMargins(0, 1, 0, 1)
        row.setSpacing(8)
        time_label = QLabel(entry.time)
        time_label.setObjectName("hudActivityTime")
        time_label.setFixedWidth(44)
        parts = [part for part in (entry.owner, self._t("activity_closed") if entry.closed else "", entry.text) if part]
        text = QLabel(" · ".join(parts) or DASH)
        text.setObjectName("hudRowValue")
        text.setWordWrap(True)
        row.addWidget(time_label, 0, Qt.AlignmentFlag.AlignTop)
        row.addWidget(text, 1)
        return ActivityRow(entry, frame, time_label, text)

    def _render_activity(self) -> None:
        self._clear(self.activity_body)
        self.activity_rows = []
        snapshot = self._snapshot
        # Activity is the ledger's own feed: no separate provider, no second read.
        if snapshot.errors.get("rows"):
            self._show_note(self.activity_note, "")
            return
        for entry in snapshot.activity:
            item = self._activity_row(entry)
            self.activity_body.addWidget(item.frame)
            self.activity_rows.append(item)
        if snapshot.activity:
            self._show_note(self.activity_note, "")
        else:
            self._show_note(self.activity_note, self._t("activity_empty"))

    # -- details (read only: the ledger has no action to offer) ------------

    def open_project(self, summary: ProjectSummary):
        name = summary.name or self._t("general")
        chips = ", ".join(self._t(f"chip_{key}", count=count) for key, count, _tone in summary.chips)
        rows = [
            (self._t("detail_owner"), summary.owner),
            (self._t("detail_progress"), f"{round(summary.fraction * 100)}%"),
            (self._t("detail_tasks"), self._t("open_done", open=summary.open, done=summary.done)),
            (self._t("detail_now"), chips),
        ]
        return details.open_details(
            self, name, rows, language=self.language,
            fallback=lambda: next((c.frame for c in self.project_cards if c.summary.name == summary.name), None),
        )

    def open_member(self, entry: RosterEntry):
        rows = [
            (self._t("detail_role"), entry.role.capitalize()),
            (self._t("detail_status"), self._t(f"state_{entry.state}").capitalize()),
            (self._t("detail_tasks"), self._t("member_open", count=entry.open)),
            (self._t("detail_working_on"), entry.task),
        ]
        return details.open_details(
            self, entry.name, rows, language=self.language,
            fallback=lambda: next((r.frame for r in self.roster_rows if r.entry.name == entry.name), None),
        )

    def open_agent(self, entry: AgentEntry):
        rows = [
            (self._t("detail_working_on"), entry.action),
            (self._t("detail_now"), entry.detail),
            (self._t("detail_time"), entry.elapsed),
        ]
        return details.open_details(self, entry.name, rows, language=self.language)

    # -- timers, theme, backdrop -------------------------------------------

    def _make_timer(self) -> None:
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setInterval(REFRESH_MS)
        self._refresh_timer.timeout.connect(self.refresh)

    def showEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().showEvent(event)
        self._sync_theme()
        language = getattr(self.window_ref, "language", None)
        if language and i18n.normalize(language) != self.language:
            self.set_language(language)
        if not self._refresh_timer.isActive():
            self._refresh_timer.start()
        # Paint first, then read: the provider contract is cheap, but the window
        # still opens on an empty-but-correct page if one is momentarily slow.
        QTimer.singleShot(0, self, self.refresh)

    def hideEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._refresh_timer.stop()
        super().hideEvent(event)

    def _sync_theme(self) -> None:
        """Follow a live theme switch (the host updates its name first)."""
        active = page_theme(self.window_ref)
        if active != self._theme:
            self.apply_theme(active)

    def apply_theme(self, theme: str | None = None) -> None:
        """Rebuild the page sheet for a theme (painted backdrop follows live)."""
        self._theme = page_theme(self.window_ref, theme)
        self.setStyleSheet(page_qss(self._theme))
        search = getattr(self, "search", None)
        if search is not None:
            search.apply_theme(self._theme)
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        painter = QPainter(self)
        try:
            paint_backdrop(painter, QRectF(self.rect()), paint_theme_of(self))
        except Exception as exc:  # noqa: BLE001 - a HUD must not crash the app
            key = f"{type(exc).__name__}: {exc}"
            errors = getattr(self, "_paint_errors", None)
            if errors is None:
                errors = self._paint_errors = set()
            if key not in errors:
                errors.add(key)
                log.warning("hud projects/team paint error: %s", key)
        finally:
            painter.end()


def build_page(
    window,
    *,
    rows_provider: Callable[[], Sequence] | None = None,
    members_provider: Callable[[], Sequence] | None = None,
    agents_provider: Callable[[], Sequence] | None = None,
) -> HudProjectsTeamPage:
    """Build the page for ``window`` (``desktop_qt``'s HUD extension registry)."""
    return HudProjectsTeamPage(
        window,
        rows_provider=rows_provider,
        members_provider=members_provider,
        agents_provider=agents_provider,
    )
