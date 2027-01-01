"""The Team page: roster, open assignments and a one-click hand-off (row 2476).

The page is a *view* over the team hub: it never talks to the network itself.
It is handed a bridge (``jarvis.team_bridge.TeamBridge``) and uses three
methods, all optional except ``assign``:

  * ``status()`` -> mapping with some of
    ``{"members": [...], "owners": [...], "assignments": [...], "updated": ...,
    "error": "..."}``.
    A member entry is a mapping (``id``/``agent``/``name``, ``role``, ``team``,
    ``state``/``status``) or a plain name. An assignment entry is a mapping
    (``id``, ``agent``/``assignee``/``member``, ``task``/``title``/``summary``,
    ``state``/``status``); a plain string is a task title.
  * ``tasks()`` -> a list of assignment entries (same shape as above). When it
    exists it is the assignment source; otherwise ``status()["assignments"]``
    is used.
  * ``assign(agent, task)`` -> called once per click, with the member key and
    the trimmed task text.

Nothing here guesses a bridge: ``window._team_bridge()`` returns one or
``None``. With no bridge the page says so in plain language and disables the
roster, quick assign and refresh instead of failing.

The roster is the teams config (``TeamsStore.teams()``) plus hub owners, so a
fresh install with no hub still shows who exists.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from .. import i18n
from .hud_search import SearchBar, matches
from .page_text import bind_accessible

ALL_MEMBERS = ""  # roster row that shows every member's assignments

CHIP_KEYS = {
    "open": "team.chip.open",
    "waiting": "team.chip.waiting",
    "blocked": "team.chip.waiting",
    "done": "team.chip.done",
}
STATE_KEYS = {
    "free": "team.state.free",
    "busy": "team.state.busy",
    "offline": "team.state.offline",
}
_OPEN_STATES = ("open", "waiting", "blocked")


@dataclass(frozen=True)
class Member:
    """One row of the roster."""

    key: str
    name: str
    role: str = ""
    team: str = ""
    state: str = "free"
    hub: bool = False
    open_count: int = 0


@dataclass(frozen=True)
class Assignment:
    """One open task, already attributed to a member key."""

    key: str
    task: str
    state: str = "open"
    agent: str = ""
    agent_name: str = ""


@dataclass
class Snapshot:
    """What the page last read, so a language switch can re-render without a call."""

    members: list[Member] = field(default_factory=list)
    assignments: list[Assignment] = field(default_factory=list)
    updated: float | None = None
    error: str = ""


# ---------------------------------------------------------------------------
# normalising the bridge payload
# ---------------------------------------------------------------------------


def _text(value: Any) -> str:
    return str(value).strip() if value is not None else ""


def _sequence(value: Any) -> list[Any]:
    if value is None or isinstance(value, (str, bytes, Mapping)):
        return []
    if isinstance(value, Sequence):
        return list(value)
    return []


def _state_of(entry: Mapping[str, Any], default: str) -> str:
    raw = _text(entry.get("state") or entry.get("status")).lower()
    if raw in ("waiting", "blocked", "pending", "queued"):
        return "waiting"
    if raw in ("done", "closed", "complete", "completed"):
        return "done"
    if raw in ("open", "active", "running", "claimed", "in_progress", "in progress"):
        return "open"
    if raw in ("free", "idle", "available"):
        return "free"
    if raw in ("busy", "working"):
        return "busy"
    if raw in ("offline", "away", "disconnected", "down"):
        return "offline"
    return default


def _member_key(entry: Mapping[str, Any], index: int) -> str:
    for name in ("id", "agent", "member_id", "key", "name"):
        value = _text(entry.get(name))
        if value:
            return value
    return f"member-{index}"


def _assignment_task(entry: Mapping[str, Any]) -> str:
    for name in ("task", "title", "summary", "request", "detail"):
        value = _text(entry.get(name))
        if value:
            return value
    return ""


def _assignment_agent(entry: Mapping[str, Any]) -> str:
    for name in ("agent", "assignee", "member", "owner", "who"):
        value = _text(entry.get(name))
        if value:
            return value
    return ""


def parse_members(raw: Any) -> list[Member]:
    """Members from a bridge ``status()`` payload (never raises)."""
    members: list[Member] = []
    for index, entry in enumerate(_sequence(raw)):
        if isinstance(entry, Mapping):
            key = _member_key(entry, index)
            members.append(
                Member(
                    key=key,
                    name=_text(entry.get("name") or entry.get("label") or key),
                    role=_text(entry.get("role")),
                    team=_text(entry.get("team")),
                    state=_state_of(entry, "free"),
                    hub=True,
                )
            )
        else:
            name = _text(entry)
            if name:
                members.append(Member(key=name, name=name, hub=True))
    return members


def parse_assignments(raw: Any) -> list[Assignment]:
    """Assignments from ``tasks()`` or ``status()["assignments"]`` (never raises)."""
    rows: list[Assignment] = []
    for index, entry in enumerate(_sequence(raw)):
        if isinstance(entry, Mapping):
            task = _assignment_task(entry)
            if not task:
                continue
            rows.append(
                Assignment(
                    key=_text(entry.get("id")) or f"task-{index}",
                    task=task,
                    state=_state_of(entry, "open"),
                    agent=_assignment_agent(entry),
                )
            )
        else:
            task = _text(entry)
            if task:
                rows.append(Assignment(key=f"task-{index}", task=task))
    return rows


def _updated_at(raw: Mapping[str, Any] | None) -> float | None:
    """Epoch seconds from ``updated``/``updated_at`` (number or ISO-ish string)."""
    if not isinstance(raw, Mapping):
        return None
    value = raw.get("updated") if "updated" in raw else raw.get("updated_at")
    if isinstance(value, (int, float)):
        return float(value)
    text = _text(value)
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        pass
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S.%f"):
        try:
            return time.mktime(time.strptime(text[: len("2026-01-01T00:00:00")], fmt))
        except ValueError:
            continue
    return None


def config_members(window) -> tuple[list[Member], str]:
    """Members from the teams config, and a plain-language error if it is broken."""
    store = getattr(window, "_teams_store", None)
    if not callable(store):
        return [], ""
    try:
        teams = store().teams()
    except Exception as exc:  # noqa: BLE001 - an unreadable file is a state, not a crash
        return [], _text(exc) or type(exc).__name__
    members: list[Member] = []
    for team in teams:
        for person in getattr(team, "members", ()) or ():
            members.append(
                Member(
                    key=_text(getattr(person, "id", "")) or _text(getattr(person, "name", "")),
                    name=_text(getattr(person, "name", "")) or _text(getattr(person, "id", "")),
                    role=_text(getattr(person, "role", "")),
                    team=_text(getattr(team, "name", "")),
                )
            )
    return members, ""


def merge_members(configured: list[Member], hub: list[Member]) -> list[Member]:
    """Config first, then hub owners that are not already there (by key or name)."""
    seen = {member.key.lower() for member in configured}
    seen |= {member.name.lower() for member in configured}
    merged = list(configured)
    for member in hub:
        if member.key.lower() in seen or member.name.lower() in seen:
            continue
        seen.add(member.key.lower())
        seen.add(member.name.lower())
        merged.append(member)
    return merged


# ---------------------------------------------------------------------------
# the page
# ---------------------------------------------------------------------------


class TeamPage(QWidget):
    """Roster + open assignments + quick assign, over an injected bridge."""

    def __init__(self, window, bridge=None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.window = window
        self._bridge = bridge
        self._language = getattr(window, "language", i18n.DEFAULT_LANGUAGE)
        self._snapshot = Snapshot()
        self._available = True
        self._search_query = ""
        self._build()

    # -- construction ------------------------------------------------------

    def _t(self, key: str, **kwargs) -> str:
        text = i18n.t(key, self._language)
        if not kwargs:
            return text
        try:
            return text.format(**kwargs)
        except (KeyError, IndexError, ValueError):
            return text

    def _bind(self, widget, key: str, prop: str = "text") -> None:
        bind = getattr(self.window, "_bind", None)
        if callable(bind):
            bind(widget, key, prop)

    def _build(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        self.header = QLabel(self._t("team.header", name=getattr(self.window, "name", "")))
        self.header.setObjectName("panelTitle")
        layout.addWidget(self.header)
        self.header.setVisible(False)  # the window header already names the page

        self.intro = QLabel(self._t("team.intro"))
        self.intro.setObjectName("muted")
        self.intro.setWordWrap(True)
        layout.addWidget(self.intro)

        bar = QHBoxLayout()
        bar.setSpacing(8)
        self.refresh_button = QPushButton(self._t("team.refresh"))
        self.refresh_button.clicked.connect(self.refresh)
        bar.addWidget(self.refresh_button)
        self.search_bar = SearchBar(
            self,
            placeholder="Search team…",
            on_change=self._on_search,
            accessible_name="Search team",
            accessible_description="Filters the roster and assignments by member or task.",
        )
        self.search_bar.setMaximumWidth(320)
        bar.addWidget(self.search_bar)
        self.updated = QLabel(self._t("team.never"))
        self.updated.setObjectName("muted")
        bar.addWidget(self.updated)
        bar.addStretch(1)
        self.summary = QLabel("")
        self.summary.setObjectName("muted")
        bar.addWidget(self.summary)
        layout.addLayout(bar)

        self.error = QLabel("")
        self.error.setObjectName("error")
        self.error.setWordWrap(True)
        self.error.setVisible(False)
        layout.addWidget(self.error)

        self.no_bridge = QLabel(self._t("team.no_bridge"))
        self.no_bridge.setObjectName("muted")
        self.no_bridge.setWordWrap(True)
        self.no_bridge.setVisible(False)
        layout.addWidget(self.no_bridge)

        splitter = QSplitter()
        splitter.setOrientation(Qt.Orientation.Horizontal)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        left_layout.setSpacing(6)
        self.roster_label = QLabel(self._t("team.roster"))
        self.roster_label.setObjectName("fieldLabel")
        left_layout.addWidget(self.roster_label)
        self.roster = QListWidget()
        self.roster.currentItemChanged.connect(self._selection_changed)
        left_layout.addWidget(self.roster, 1)
        self.roster_empty = QLabel(self._t("team.empty_roster"))
        self.roster_empty.setObjectName("muted")
        self.roster_empty.setWordWrap(True)
        self.roster_empty.setVisible(False)
        left_layout.addWidget(self.roster_empty)
        splitter.addWidget(left)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(6)
        self.assignments_label = QLabel(self._t("team.assignments"))
        self.assignments_label.setObjectName("fieldLabel")
        right_layout.addWidget(self.assignments_label)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.rows_host = QWidget()
        self.rows = QVBoxLayout(self.rows_host)
        self.rows.setContentsMargins(0, 0, 0, 0)
        self.rows.setSpacing(6)
        scroll.setWidget(self.rows_host)
        right_layout.addWidget(scroll, 1)
        self.empty = QLabel(self._t("team.empty"))
        self.empty.setObjectName("muted")
        self.empty.setWordWrap(True)
        right_layout.addWidget(self.empty)
        splitter.addWidget(right)
        splitter.setSizes([300, 760])
        layout.addWidget(splitter, 1)

        self.search_empty = QLabel("")
        self.search_empty.setObjectName("muted")
        self.search_empty.setWordWrap(True)
        self.search_empty.setVisible(False)
        layout.addWidget(self.search_empty)

        box = QFrame()
        box.setObjectName("card")
        box_layout = QVBoxLayout(box)
        box_layout.setContentsMargins(12, 10, 12, 10)
        box_layout.setSpacing(6)
        self.assign_label = QLabel(self._t("team.quick_assign"))
        self.assign_label.setObjectName("fieldLabel")
        box_layout.addWidget(self.assign_label)
        row = QHBoxLayout()
        row.setSpacing(8)
        who = QLabel(self._t("team.agent"))
        who.setObjectName("muted")
        row.addWidget(who)
        self.agent = QComboBox()
        row.addWidget(self.agent, 1)
        self.task = QLineEdit()
        self.task.setPlaceholderText(self._t("team.task_placeholder"))
        self.task.returnPressed.connect(self.assign)
        row.addWidget(self.task, 2)
        self.assign_button = QPushButton(self._t("team.assign"))
        self.assign_button.setObjectName("accent")
        self.assign_button.clicked.connect(self.assign)
        row.addWidget(self.assign_button)
        box_layout.addLayout(row)
        self.note = QLabel("")
        self.note.setObjectName("statusMuted")
        self.note.setWordWrap(True)
        box_layout.addWidget(self.note)
        layout.addWidget(box)

        # Accessible names follow the app language, like every other page.
        bind_accessible(self.window, self.roster, "team.name.roster", "team.desc.roster")
        bind_accessible(self.window, self.agent, "team.name.agent")
        bind_accessible(self.window, self.task, "team.name.task", "team.desc.task")
        bind_accessible(self.window, self.assign_button, "team.name.assign")
        bind_accessible(self.window, self.refresh_button, "team.name.refresh")

        self._bind(self.intro, "team.intro")
        self._bind(self.refresh_button, "team.refresh")
        self._bind(self.roster_label, "team.roster")
        self._bind(self.assignments_label, "team.assignments")
        self._bind(self.empty, "team.empty")
        self._bind(self.roster_empty, "team.empty_roster")
        self._bind(self.no_bridge, "team.no_bridge")
        self._bind(self.assign_label, "team.quick_assign")
        self._bind(self.assign_button, "team.assign")
        self._bind(self.task, "team.task_placeholder", "placeholder")

    # -- bridge ------------------------------------------------------------

    @property
    def bridge(self):
        """The injected bridge, else the window's, else ``None`` (never raises)."""
        if self._bridge is not None:
            return self._bridge
        getter = getattr(self.window, "_team_bridge", None)
        if callable(getter):
            try:
                return getter()
            except Exception:  # noqa: BLE001 - a broken bridge is "not available"
                return None
        return None

    def set_bridge(self, bridge) -> None:
        self._bridge = bridge

    # -- loading -----------------------------------------------------------

    def refresh(self) -> None:
        """Read the bridge and the teams config, then render. Never raises."""
        bridge = self.bridge
        if bridge is None:
            self._available = False
            self._snapshot = Snapshot()
            self._apply_availability()
            self._render()
            return
        self._available = True
        self._apply_availability()

        error = ""
        raw_status: Any = None
        try:
            raw_status = bridge.status() if callable(getattr(bridge, "status", None)) else {}
        except Exception as exc:  # noqa: BLE001 - shown, not raised
            error = _text(exc) or type(exc).__name__
        if not isinstance(raw_status, Mapping):
            raw_status = {}
        error = error or _text(raw_status.get("error"))

        configured, config_error = config_members(self.window)
        error = error or config_error

        hub_members = parse_members(
            list(_sequence(raw_status.get("members"))) + list(_sequence(raw_status.get("owners")))
        )
        members = merge_members(configured, hub_members)

        assignments: list[Assignment] = []
        tasks_reader = getattr(bridge, "tasks", None)
        if callable(tasks_reader):
            try:
                assignments = parse_assignments(tasks_reader())
            except Exception as exc:  # noqa: BLE001
                error = error or _text(exc) or type(exc).__name__
        if not assignments:
            assignments = parse_assignments(
                raw_status.get("assignments") or raw_status.get("tasks") or raw_status.get("open")
            )

        members = self._with_counts(members, assignments)
        updated = _updated_at(raw_status)
        if updated is None:
            # Never claim a failed read is "Updated": keep the last good stamp.
            updated = self._snapshot.updated if error else time.time()
        self._snapshot = Snapshot(
            members=members,
            assignments=assignments,
            updated=updated,
            error=error,
        )
        self._render()

    @staticmethod
    def _with_counts(members: list[Member], assignments: list[Assignment]) -> list[Member]:
        counts: dict[str, int] = {}
        for row in assignments:
            if row.state in _OPEN_STATES and row.agent:
                counts[row.agent.lower()] = counts.get(row.agent.lower(), 0) + 1
        filled: list[Member] = []
        for member in members:
            # A hub may file a task under the member id or the display name.
            lookup = {name.lower() for name in (member.key, member.name) if name}
            count = sum(counts.get(name, 0) for name in lookup)
            state = member.state
            if state == "free" and count:
                state = "busy"
            filled.append(
                Member(
                    key=member.key,
                    name=member.name,
                    role=member.role,
                    team=member.team,
                    state=state,
                    hub=member.hub,
                    open_count=count,
                )
            )
        return filled

    def _apply_availability(self) -> None:
        for widget in (self.refresh_button, self.agent, self.task, self.assign_button):
            widget.setEnabled(self._available)
        self.no_bridge.setVisible(not self._available)

    # -- rendering ---------------------------------------------------------

    def _selected_key(self) -> str:
        item = self.roster.currentItem()
        return str(item.data(Qt.ItemDataRole.UserRole)) if item is not None else ALL_MEMBERS

    def set_language(self, language: str | None) -> None:
        """Re-render the dynamic text in a new language without calling the bridge."""
        self._language = language or i18n.DEFAULT_LANGUAGE
        self._render()

    def _on_search(self, text: str) -> None:
        """Filter the roster and assignments from the snapshot already on screen."""
        self._search_query = " ".join(str(text or "").split())
        self._render()

    def search_query(self) -> str:
        """The text the roster is filtered by (``""`` means full)."""
        return self._search_query

    def _send_names(self, members: list[Member]) -> None:
        self.agent.clear()
        for member in members:
            self.agent.addItem(member.name, member.key)

    def _member_matches(self, member: Member) -> bool:
        return matches(
            self._search_query, member.name, member.key, member.role, member.team
        )

    def _assignment_matches(self, row: Assignment, names: dict[str, str]) -> bool:
        agent_name = names.get(row.agent.lower(), row.agent)
        return matches(self._search_query, row.task, row.agent, agent_name)

    def _visible_members(self) -> list[Member]:
        """Roster rows for the current query; the selected member stays pinned.

        Pinning keeps the assignment pane stable while the user types a task
        name that does not match the selected member's own text.
        """
        snapshot = self._snapshot
        if not self._search_query:
            return list(snapshot.members)
        visible = [member for member in snapshot.members if self._member_matches(member)]
        selected = self._selected_key()
        if selected != ALL_MEMBERS:
            pinned = next((member for member in snapshot.members if member.key == selected), None)
            if pinned is not None and all(member.key != selected for member in visible):
                visible.append(pinned)
        return visible

    def _render(self) -> None:
        snapshot = self._snapshot
        query = self._search_query
        selected = self._selected_key()
        agent_key = _text(self.agent.currentData())
        names = {member.key.lower(): member.name for member in snapshot.members}

        self._send_names(snapshot.members)
        for index in range(self.agent.count()):
            if _text(self.agent.itemData(index)) == agent_key:
                self.agent.setCurrentIndex(index)
                break

        self.roster.blockSignals(True)
        self.roster.clear()
        total = QListWidgetItem(self._t("team.all_members"))
        total.setData(Qt.ItemDataRole.UserRole, ALL_MEMBERS)
        self.roster.addItem(total)
        for member in self._visible_members():
            item = QListWidgetItem(self._member_text(member))
            item.setData(Qt.ItemDataRole.UserRole, member.key)
            self.roster.addItem(item)
        for index in range(self.roster.count()):
            if self.roster.item(index).data(Qt.ItemDataRole.UserRole) == selected:
                self.roster.setCurrentRow(index)
                break
        if self.roster.currentRow() < 0:
            self.roster.setCurrentRow(0)
        self.roster.blockSignals(False)
        self.roster_empty.setVisible(self._available and not snapshot.members)

        self._clear_rows()
        if query:
            # A search is explicit and global: it looks across every
            # assignment, not only the member currently selected on the roster.
            visible = [
                row for row in snapshot.assignments if self._assignment_matches(row, names)
            ]
        else:
            visible = self._visible_assignments()
        for row in visible:
            self.rows.addWidget(self._assignment_row(row))
        self.rows.addStretch(1)
        self.empty.setVisible(
            self._available and not visible and not snapshot.error and not query
        )
        member_hit = bool(query) and any(
            self._member_matches(member) for member in snapshot.members
        )
        assignment_hit = bool(query) and any(
            self._assignment_matches(row, names) for row in snapshot.assignments
        )
        no_match = bool(query) and not member_hit and not assignment_hit
        self.search_empty.setText(self._t("hud.memory.ask.empty") if no_match else "")
        self.search_empty.setVisible(no_match and self._available)
        self.error.setText(
            "" if not snapshot.error else self._t("team.error", detail=snapshot.error)
        )
        self.error.setVisible(bool(snapshot.error))

        self.summary.setText(
            ""
            if not self._available
            else self._t(
                "team.summary",
                members=len(snapshot.members),
                open=sum(1 for row in snapshot.assignments if row.state == "open"),
                waiting=sum(1 for row in snapshot.assignments if row.state == "waiting"),
            )
        )
        self.updated.setText(self._updated_text())

    def _updated_text(self) -> str:
        if self._snapshot.updated is None:
            return self._t("team.never")
        stamp = time.strftime("%H:%M", time.localtime(self._snapshot.updated))
        return self._t("team.updated", time=stamp)

    def _member_text(self, member: Member) -> str:
        parts = [member.name]
        if member.role:
            parts.append(member.role)
        if member.team:
            parts.append(member.team)
        elif member.hub:
            parts.append(self._t("team.owner"))
        if member.open_count:
            parts.append(self._t("team.open_count", count=member.open_count))
        else:
            parts.append(self._t(STATE_KEYS.get(member.state, "team.state.free")))
        return "  ·  ".join(part for part in parts if part)

    def _visible_assignments(self) -> list[Assignment]:
        key = self._selected_key().lower()
        if not key:
            return list(self._snapshot.assignments)
        return [row for row in self._snapshot.assignments if row.agent.lower() == key]

    def _clear_rows(self) -> None:
        while self.rows.count():
            item = self.rows.takeAt(0)
            widget = item.widget()
            if widget is not None:
                # Detach now so the next render never sees the old rows; deleteLater
                # alone leaves them as children until the event loop runs.
                widget.setParent(None)
                widget.deleteLater()

    def _assignment_row(self, assignment: Assignment) -> QWidget:
        frame = QFrame()
        frame.setObjectName("agentRow")
        outer = QHBoxLayout(frame)
        outer.setContentsMargins(10, 6, 10, 6)
        outer.setSpacing(8)
        text = QVBoxLayout()
        text.setSpacing(1)
        title = QLabel(assignment.task)
        title.setObjectName("agentRowTitle")
        title.setWordWrap(True)
        text.addWidget(title)
        who = self._agent_name(assignment)
        if who:
            detail = QLabel(who)
            detail.setObjectName("agentRowDetail")
            text.addWidget(detail)
        outer.addLayout(text, 1)
        outer.addWidget(self._chip(assignment.state), 0, Qt.AlignmentFlag.AlignTop)
        return frame

    def _agent_name(self, assignment: Assignment) -> str:
        if assignment.agent_name:
            return assignment.agent_name
        for member in self._snapshot.members:
            if member.key.lower() == assignment.agent.lower():
                return member.name
        return assignment.agent

    def _chip(self, state: str) -> QFrame:
        chip = QFrame()
        chip.setObjectName("chip")
        chip.setProperty("state", state)
        layout = QVBoxLayout(chip)
        layout.setContentsMargins(9, 3, 9, 3)
        layout.setSpacing(0)
        label = QLabel(self._t(CHIP_KEYS.get(state, "team.chip.open")))
        label.setObjectName("chipValue")
        layout.addWidget(label)
        return chip

    # -- actions -----------------------------------------------------------

    def _selection_changed(self, _current=None, _previous=None) -> None:
        self._render()

    def assign(self) -> bool:
        """Hand the typed task to the selected member: exactly one bridge call."""
        bridge = self.bridge
        if bridge is None or not self._available:
            return False
        agent = _text(self.agent.currentData()) or _text(self.agent.currentText())
        task = _text(self.task.text())
        if not agent or not task:
            self._set_note(self._t("team.assign_empty"), bad=True)
            return False
        try:
            result = bridge.assign(agent, task)
        except Exception as exc:  # noqa: BLE001 - shown, not raised
            detail = _text(exc) or type(exc).__name__
            self._set_note(self._t("team.assign_failed", detail=detail), bad=True)
            return False
        if isinstance(result, Mapping) and result.get("ok") is False:
            detail = _text(result.get("error") or result.get("detail")) or type(result).__name__
            self._set_note(self._t("team.assign_failed", detail=detail), bad=True)
            return False
        self.task.clear()
        self._set_note(self._t("team.assign_ok", name=self.agent.currentText()), bad=False)
        self.refresh()
        return True

    def _set_note(self, text: str, *, bad: bool) -> None:
        self.note.setText(text)
        self.note.setObjectName("statusBad" if bad else "statusOk")
        style = self.note.style()
        style.unpolish(self.note)
        style.polish(self.note)


def build_team_page(window, bridge=None) -> QWidget:
    """Build the Team page and keep its widgets on the window (row 2476)."""
    page = TeamPage(window, bridge=bridge)
    window.team_page = page
    window.team_header = page.header
    window.team_intro = page.intro
    window.team_refresh = page.refresh_button
    window.team_updated = page.updated
    window.team_summary = page.summary
    window.team_error = page.error
    window.team_roster = page.roster
    window.team_assignments = page.assignments_label
    window.team_empty = page.empty
    window.team_no_bridge = page.no_bridge
    window.team_agent = page.agent
    window.team_task = page.task
    window.team_assign = page.assign_button
    window.team_note = page.note
    page.refresh()
    return page
