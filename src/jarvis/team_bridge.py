"""TeamBridge: the voice agent's link to the team hub ledger (row 2475).

The hub checkout (found through ``~/.agents/hub``) is the team's source of
truth: ``hub ledger add "<task>" --owner <slug>`` writes one row per task and
``hub ledger show --full`` prints them. This module lets the voice agent

* ``assign(agent, task, project?)`` - put a task on the ledger for one persona
  and return the row id, and
* ``status(agent?)`` / ``tasks(agent?)`` - read the open rows back.

Three rules shape it:

* **The owner is checked here first.** A configured roster/allowlist (the
  Teams panel's members, ``JARVIS_TEAM_ROSTER``, or the hub's own personas)
  must contain the owner. A typo fails in the spoken answer, not in a hub
  traceback; the hub checks again on its side.
* **User text is never a command.** Every hub call is ``subprocess.run`` with
  a list of arguments (never ``shell=True``), a timeout and captured output.
  The task is one argument after ``--``, so ``; rm -rf``, ``$(whoami)``,
  backticks or a leading ``-`` stay inert text in a ledger cell.
* **Writes are reversible and small.** An assignment is one ledger row (the
  hub's own reversible write); it runs nothing. When the app wires a
  confirmation dialog (``registry.confirm``) and the config asks for it, the
  person still approves the row first - the model never can.

Reads fall back to ``WORK-LEDGER.md`` when the hub CLI cannot run, so a broken
wrapper does not blind the agent to a ledger file that is right there.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

__all__ = [
    "Assignment",
    "CLOSED_STATES",
    "DEFAULT_HUB_PATH",
    "DEFAULT_TIMEOUT_S",
    "LedgerRow",
    "TeamBridge",
    "TeamBridgeError",
    "build_team_tools",
    "parse_ledger",
    "register_tools",
]

HUB_ENV = "JARVIS_TEAM_HUB"
ROSTER_ENV = "JARVIS_TEAM_ROSTER"
TIMEOUT_ENV = "JARVIS_TEAM_HUB_TIMEOUT"

DEFAULT_TIMEOUT_S = 15.0
MIN_TIMEOUT_S = 1.0
MAX_TIMEOUT_S = 120.0

MAX_TASK_CHARS = 2000
MAX_PROJECT_CHARS = 80
MAX_OWNER_LIST = 12
MAX_STATUS_OWNERS = 10
MAX_ERROR_CHARS = 300


def default_hub_path() -> str:
    """The checkout whose ``.agents`` folder ``~/.agents/hub`` links to."""
    return str(Path("~/.agents/hub").expanduser().resolve().parent)


#: The hub checkout. Override with ``team_bridge.hub_path`` or ``JARVIS_TEAM_HUB``.
DEFAULT_HUB_PATH = default_hub_path()

#: Ledger states that mean the row is finished (archived from the active table).
CLOSED_STATES = frozenset({"Done", "Dropped"})
_STATE_ORDER = ("Not started", "In progress", "Blocked")

OWNER_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_STATE_RE = re.compile(r"^\*\*(?P<state>[^*]+)\*\*\s*(?:-\s*(?P<note>.*))?$", re.S)
_ROW_ID_RE = re.compile(r"added row (\d+)")
_ROW_WORD_RE = re.compile(r"\brow (\d+)\b")
_MALFORMED_RE = re.compile(r"^\s*(\d+)\s*\|\s*\(malformed row: (\d+) cells\)")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class TeamBridgeError(Exception):
    """A refused or failed bridge call. The message is safe to speak aloud."""


@dataclass(frozen=True)
class LedgerRow:
    """One row of the hub work ledger."""

    row: int
    task: str
    project: str
    owner: str
    state: str
    note: str = ""
    blocked_on: str = "-"
    updated: str = ""

    @property
    def closed(self) -> bool:
        return self.state in CLOSED_STATES

    def line(self) -> str:
        """One spoken/printed line: ``#2475 [In progress] task (owner, date)``."""
        return (
            f"#{self.row} [{self.state}] {self.task} "
            f"({self.owner}, {self.updated or 'no date'})"
        )


@dataclass(frozen=True)
class Assignment:
    """The ledger row a successful ``assign`` wrote."""

    row: int
    owner: str
    project: str
    task: str

    def spoken(self) -> str:
        where = f" in {self.project}" if self.project not in ("", "-") else ""
        return f"row {self.row}: assigned to {self.owner}{where} - {self.task}"


# ---------------------------------------------------------------------------
# parsing
# ---------------------------------------------------------------------------


def _split_row(line: str) -> list[str] | None:
    """Split one ``| a | b |`` table line on unescaped pipes, undoing ``\\|``.

    Returns None for anything that is not a pipe row (prose, headings). The
    full format escapes ``\\`` and ``|`` inside a cell (``ledger.py esc()``),
    so a task that contains a pipe survives the round trip.
    """
    text = str(line or "").strip()
    if not text.startswith("|"):
        return None
    body = text[1:]
    if body.endswith("|"):
        body = body[:-1]
    cells: list[str] = []
    buf: list[str] = []
    index = 0
    while index < len(body):
        char = body[index]
        if char == "\\" and index + 1 < len(body) and body[index + 1] in "|\\":
            buf.append(body[index + 1])
            index += 2
            continue
        if char == "|":
            cells.append("".join(buf).strip())
            buf = []
        else:
            buf.append(char)
        index += 1
    cells.append("".join(buf).strip())
    return cells


def _split_state(cell: str) -> tuple[str, str]:
    """``**Done** - commit abc`` -> ``("Done", "commit abc")``; note optional."""
    text = str(cell or "").strip()
    match = _STATE_RE.match(text)
    if match is None:
        return text.strip("* "), ""
    return match.group("state").strip(), (match.group("note") or "").strip()


def parse_ledger(text: str) -> list[LedgerRow]:
    """Parse ``hub ledger show --full`` output (or WORK-LEDGER.md) into rows.

    Header, separator and malformed lines are skipped: nothing is guessed.
    Order is the ledger's own (newest first in the active table).
    """
    rows: list[LedgerRow] = []
    for line in str(text or "").splitlines():
        cells = _split_row(line)
        if cells is None or len(cells) != 7 or not cells[0].isdigit():
            continue
        state, note = _split_state(cells[4])
        rows.append(
            LedgerRow(
                row=int(cells[0]),
                task=cells[1],
                project=cells[2] or "-",
                owner=cells[3],
                state=state or "Unknown",
                note=note,
                blocked_on=cells[5] or "-",
                updated=cells[6],
            )
        )
    return rows


def malformed_rows(text: str) -> int:
    """How many rows the hub itself flagged as unreadable (never guessed at)."""
    return sum(1 for line in str(text or "").splitlines() if _MALFORMED_RE.match(line))


# ---------------------------------------------------------------------------
# small cleaners
# ---------------------------------------------------------------------------


def _first_line(text: str, limit: int = MAX_ERROR_CHARS) -> str:
    for line in _CONTROL_RE.sub(" ", str(text or "")).splitlines():
        line = line.strip()
        if line:
            return line[:limit]
    return ""


def _clean_label(value: str, limit: int = 80) -> str:
    """A short safe label for an error message (never a command, never long)."""
    return " ".join(_CONTROL_RE.sub(" ", str(value or "")).split())[:limit]


def _clean_task(value: str) -> str:
    text = _CONTROL_RE.sub(" ", str(value or ""))
    text = " ".join(text.split())  # one line: a ledger row is one table line
    if not text:
        raise TeamBridgeError("what should the team do? The task is empty.")
    if len(text) > MAX_TASK_CHARS:
        raise TeamBridgeError(
            f"that task is too long ({len(text)} characters; the limit is {MAX_TASK_CHARS})."
        )
    return text


def _clean_project(value: str | None) -> str:
    text = " ".join(_CONTROL_RE.sub(" ", str(value or "")).split())
    if not text:
        return ""
    if len(text) > MAX_PROJECT_CHARS:
        raise TeamBridgeError(f"that project name is too long (limit {MAX_PROJECT_CHARS} characters).")
    if text.startswith("-") or not re.match(r"^[\w][\w ._/-]*$", text, re.UNICODE):
        raise TeamBridgeError(
            f"{text!r} is not a project name I can use; letters, digits, spaces and . _ / - only."
        )
    return text


def _timeout(value) -> float:
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return DEFAULT_TIMEOUT_S
    if math.isnan(seconds) or seconds <= 0:  # NaN or non-positive
        return DEFAULT_TIMEOUT_S
    return min(max(seconds, MIN_TIMEOUT_S), MAX_TIMEOUT_S)


def _roster_from_text(value) -> tuple[str, ...]:
    """A comma/space separated roster string -> validated slugs, order kept."""
    if isinstance(value, (list, tuple, set, frozenset)):
        items = [str(item) for item in value]
    else:
        items = re.split(r"[,\s]+", str(value or ""))
    seen: dict[str, str] = {}
    for item in items:
        slug = str(item or "").strip().lower()
        if slug and OWNER_RE.match(slug) and slug not in seen:
            seen[slug] = slug
    return tuple(seen)


class TeamBridge:
    """Assign ledger tasks to team personas and read the team's status."""

    def __init__(
        self,
        hub_path: str | Path | None = None,
        *,
        roster: Sequence[str] | str | None = None,
        runner: Callable[..., subprocess.CompletedProcess] | None = None,
        timeout_s: float | None = None,
        confirm: Callable[[str, str], bool] | None = None,
        require_confirm: bool = False,
    ) -> None:
        self.hub_path = Path(
            hub_path or os.environ.get(HUB_ENV) or DEFAULT_HUB_PATH
        ).expanduser()
        self._runner = runner
        self.timeout_s = _timeout(
            timeout_s if timeout_s is not None else os.environ.get(TIMEOUT_ENV)
        )
        self.confirm = confirm
        self.require_confirm = bool(require_confirm)
        #: An explicit roster (even an empty one) wins: empty means "assign nobody".
        self._roster_set = roster is not None
        self._explicit_roster = _roster_from_text(roster) if roster is not None else ()

    # -- roster -----------------------------------------------------------

    def roster(self) -> tuple[str, ...]:
        """The owners an assignment may name; empty means nothing may be assigned.

        Precedence: explicit ``roster`` -> ``JARVIS_TEAM_ROSTER`` -> the Teams
        panel's members (``~/.jarvis/teams.yaml``) -> the hub's own personas
        (``.agents/agents/*.md``). Fail closed: no roster, no assignment.
        """
        if self._roster_set:
            return self._explicit_roster
        from_env = _roster_from_text(os.environ.get(ROSTER_ENV))
        if from_env:
            return from_env
        from_teams = self._teams_roster()
        if from_teams:
            return from_teams
        return self._hub_roster()

    def _teams_roster(self) -> tuple[str, ...]:
        """Members of the teams the person built in the Teams panel."""
        try:
            from . import teams

            store = teams.TeamsStore()
            names = [
                member.id
                for team in store.teams()
                for member in team.members
            ]
        except Exception:  # a missing/corrupt teams file means "not configured"
            return ()
        return _roster_from_text(names)

    def _hub_roster(self) -> tuple[str, ...]:
        """The hub's personas: one markdown file per agent under .agents/agents."""
        try:
            return _roster_from_text(
                sorted(path.stem for path in (self.hub_path / ".agents" / "agents").glob("*.md"))
            )
        except OSError:
            return ()

    def validate_owner(self, agent: str) -> str:
        """The canonical roster spelling of ``agent``, or a spoken refusal."""
        wanted = str(agent or "").strip().lower()
        if not wanted:
            raise TeamBridgeError(
                "which team member should take it? Name the owner, for example 'arjun-fullstack'."
            )
        if not OWNER_RE.match(wanted):
            raise TeamBridgeError(
                f"{_clean_label(agent)!r} is not an owner name; use letters, digits, '-' or '_'."
            )
        roster = self.roster()
        for name in roster:
            if name.lower() == wanted:
                return name
        if not roster:
            raise TeamBridgeError(
                "no team roster is configured, so I cannot assign tasks. "
                f"Set team_bridge.roster or {ROSTER_ENV} to the team's personas."
            )
        shown = ", ".join(roster[:MAX_OWNER_LIST])
        more = f" (and {len(roster) - MAX_OWNER_LIST} more)" if len(roster) > MAX_OWNER_LIST else ""
        raise TeamBridgeError(f"{_clean_label(agent)!r} is not on the team roster; owners: {shown}{more}.")

    # -- subprocess -------------------------------------------------------

    def _hub_command(self) -> list[str]:
        """How to run the hub: its own script through this Python, else the CLI.

        No shell and no PATH guessing for the normal case: ``hub.py`` is a
        stdlib script, so ``sys.executable`` runs it deterministically.
        """
        script = self.hub_path / ".agents" / "scripts" / "hub.py"
        if script.is_file():
            return [sys.executable, str(script)]
        found = shutil.which("hub")
        return [found or "hub"]

    def _run(self, args: Sequence[str]) -> subprocess.CompletedProcess:
        argv = [*self._hub_command(), *[str(item) for item in args]]
        run = self._runner or subprocess.run
        try:
            return run(
                argv,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                check=False,
                cwd=str(self.hub_path),
                stdin=subprocess.DEVNULL,
            )
        except subprocess.TimeoutExpired:
            raise TeamBridgeError(
                f"the team hub did not answer within {self.timeout_s:g}s; nothing was changed."
            ) from None
        except FileNotFoundError:
            raise TeamBridgeError(
                f"I could not find the team hub at {self.hub_path}; set team_bridge.hub_path."
            ) from None
        except OSError as exc:
            raise TeamBridgeError(
                f"I could not run the team hub ({type(exc).__name__})."
            ) from None

    # -- write ------------------------------------------------------------

    def assign(self, agent: str, task: str, project: str | None = None) -> Assignment:
        """Add one ledger row for ``agent`` and return it (with the new row id)."""
        owner = self.validate_owner(agent)
        text = _clean_task(task)
        where = _clean_project(project)
        self._ask_confirm(owner, text, where)

        args = ["ledger", "add", "--owner", owner]
        if where:
            args += ["--project", where]
        args += ["--", text]  # `--` ends options: even "-x ; rm -rf" is text
        proc = self._run(args)
        if proc.returncode != 0:
            detail = _first_line(proc.stderr) or _first_line(proc.stdout) or f"exit {proc.returncode}"
            raise TeamBridgeError(f"the team hub refused it: {detail}")
        row = self._parse_row_id(proc.stdout)
        if row is None:
            output = _first_line(proc.stdout) or "no output"
            raise TeamBridgeError(f"the row was written but the hub did not report its id ({output}).")
        return Assignment(row=row, owner=owner, project=where or "-", task=text)

    @staticmethod
    def _parse_row_id(stdout: str) -> int | None:
        match = _ROW_ID_RE.search(str(stdout or "")) or _ROW_WORD_RE.search(str(stdout or ""))
        return int(match.group(1)) if match else None

    def _ask_confirm(self, owner: str, task: str, project: str) -> None:
        """Optional UI dialog (never a model argument); off unless configured."""
        if not self.require_confirm:
            return
        confirm = self.confirm
        if not callable(confirm):
            raise TeamBridgeError(
                "there is no confirmation window connected, so nothing was assigned."
            )
        detail = f"assign to {owner}: {task}" + (f" (project {project})" if project else "")
        try:
            approved = confirm("team_assign_task", detail) is True
        except Exception:  # a broken dialog must assign nothing
            approved = False
        if not approved:
            raise TeamBridgeError("the person did not approve it, so nothing was assigned.")

    # -- reads ------------------------------------------------------------

    def _reader_owner(self, agent: str) -> str:
        """A filter owner for reads: any well-formed slug, checked when known."""
        wanted = str(agent or "").strip().lower()
        if not wanted:
            return ""
        if not OWNER_RE.match(wanted):
            raise TeamBridgeError(
                f"{_clean_label(agent)!r} is not an owner name; use letters, digits, '-' or '_'."
            )
        roster = self.roster()
        if roster and wanted not in {name.lower() for name in roster}:
            return self.validate_owner(wanted)  # raises with the roster list
        return wanted

    def _read_ledger(self, *, include_closed: bool = False) -> tuple[str, int]:
        """``(ledger text, malformed rows)`` from the hub, else from WORK-LEDGER.md."""
        args = ["ledger", "show", "--full"]
        if include_closed:
            args.append("--all")
        cli_error: TeamBridgeError | None = None
        try:
            proc = self._run(args)
        except TeamBridgeError as exc:
            cli_error = exc
        else:
            if proc.returncode == 0:
                text = str(proc.stdout or "")
                return text, malformed_rows(text)
            detail = _first_line(proc.stderr) or f"exit {proc.returncode}"
            cli_error = TeamBridgeError(f"the team hub could not list the ledger: {detail}")
        try:
            text = (self.hub_path / "WORK-LEDGER.md").read_text(encoding="utf-8", errors="replace")
        except OSError:
            raise cli_error
        return text, malformed_rows(text)

    def _ledger_rows(
        self, agent: str = "", *, include_closed: bool = False
    ) -> tuple[list[LedgerRow], int]:
        owner = self._reader_owner(agent)
        text, malformed = self._read_ledger(include_closed=include_closed)
        rows = [
            row
            for row in parse_ledger(text)
            if (include_closed or not row.closed)
            and (not owner or row.owner.lower() == owner)
        ]
        return rows, malformed

    def rows(self, agent: str = "", *, include_closed: bool = False) -> list[LedgerRow]:
        """Open ledger rows (optionally only ``agent``'s), newest first."""
        return self._ledger_rows(agent, include_closed=include_closed)[0]

    def status(self, agent: str = "") -> str:
        """A short spoken summary of the open work, for one agent or the team."""
        owner = self._reader_owner(agent)
        rows, malformed = self._ledger_rows(owner, include_closed=False)
        suffix = f" ({malformed} unreadable row(s) skipped)" if malformed else ""
        who = owner or "the team"
        if not rows:
            return f"{who}: no open tasks" + suffix

        counts = _state_counts(rows)
        summary = ", ".join(f"{count} {state.lower()}" for state, count in counts)
        if owner:
            blocked = [row for row in rows if row.state == "Blocked"]
            oldest = min((row.updated for row in rows if row.updated), default="")
            extra = ""
            if blocked:
                extra = "; blocked: " + ", ".join(f"#{row.row}" for row in blocked[:3])
            when = f"; oldest {oldest}" if oldest else ""
            return f"{owner}: {len(rows)} open ({summary}){when}{extra}" + suffix

        lines = [f"team: {len(rows)} open rows ({summary})" + suffix]
        grouped: dict[str, list[LedgerRow]] = {}
        for row in rows:
            grouped.setdefault(row.owner, []).append(row)
        ordered = sorted(grouped.items(), key=lambda item: (-len(item[1]), item[0]))
        for name, owned in ordered[:MAX_STATUS_OWNERS]:
            blocked = sum(1 for row in owned if row.state == "Blocked")
            marker = f", {blocked} blocked" if blocked else ""
            lines.append(f"  {name}: {len(owned)} open{marker}")
        if len(ordered) > MAX_STATUS_OWNERS:
            lines.append(f"  ... and {len(ordered) - MAX_STATUS_OWNERS} more owners")
        return "\n".join(lines)

    def tasks(self, agent: str = "", limit: int = 20) -> str:
        """The open rows as short lines, newest first, capped at ``limit``."""
        owner = self._reader_owner(agent)
        rows, malformed = self._ledger_rows(owner, include_closed=False)
        suffix = f" ({malformed} unreadable row(s) skipped)" if malformed else ""
        who = owner or "the team"
        if not rows:
            return f"{who}: no open tasks" + suffix
        try:
            cap = int(limit)
        except (TypeError, ValueError):
            cap = 20
        cap = min(max(cap, 1), 50)
        shown = rows[:cap]
        lines = [row.line() for row in shown]
        if len(rows) > len(shown):
            lines.append(f"... {len(rows) - len(shown)} more")
        if malformed:
            lines.append(f"({malformed} unreadable row(s) skipped)")
        return "\n".join(lines)


def _state_counts(rows: Sequence[LedgerRow]) -> list[tuple[str, int]]:
    """Counts by state in a stable order; unknown states last, alphabetical."""
    counts: dict[str, int] = {}
    for row in rows:
        counts[row.state] = counts.get(row.state, 0) + 1
    ordered = [(state, counts.pop(state)) for state in _STATE_ORDER if state in counts]
    ordered.extend(sorted(counts.items()))
    return ordered


# ---------------------------------------------------------------------------
# tools
# ---------------------------------------------------------------------------


def build_team_tools(bridge: TeamBridge) -> list:
    """The three tools, bound to one bridge (imported here to avoid a cycle)."""
    from .tool_spec import ToolSpec

    def team_assign_task(agent: str, task: str, project: str = "") -> str:
        try:
            return bridge.assign(agent, task, project or None).spoken()
        except TeamBridgeError as exc:
            return f"error: {exc}"

    def team_status(agent: str = "") -> str:
        try:
            return bridge.status(agent)
        except TeamBridgeError as exc:
            return f"error: {exc}"

    def team_tasks(agent: str = "", limit: int = 20) -> str:
        try:
            return bridge.tasks(agent, limit)
        except TeamBridgeError as exc:
            return f"error: {exc}"

    return [
        ToolSpec(
            name="team_assign_task",
            description=(
                "Put a task on the TEAM's shared work ledger (the hub ledger, not the user's personal "
                "to-do list) and assign it to one agent (a persona slug such as 'arjun-fullstack'). "
                "Use when the user says what the team should do. project is an optional project folder "
                "name. Returns the new ledger row id; it only writes the row, it does not run anything."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "agent": {"type": "string", "description": "team persona slug (the owner)"},
                    "task": {"type": "string", "description": "what the team should do"},
                    "project": {"type": "string", "description": "optional project folder name"},
                },
                "required": ["agent", "task"],
            },
            handler=team_assign_task,
            read_only=False,
        ),
        ToolSpec(
            name="team_status",
            description=(
                "Read the team's open work from the hub ledger: how many tasks each agent has and "
                "which are blocked. Optionally for one agent."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "agent": {"type": "string", "description": "optional owner slug to narrow to one agent"},
                },
            },
            handler=team_status,
            read_only=True,
        ),
        ToolSpec(
            name="team_tasks",
            description=(
                "List the team's open ledger tasks (row id, state, task, owner, updated), optionally "
                "for one agent. Use when the user asks what the team is working on."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "agent": {"type": "string", "description": "optional owner slug"},
                    "limit": {"type": "integer", "description": "max rows (default 20, max 50)"},
                },
            },
            handler=team_tasks,
            read_only=True,
        ),
    ]


def register_tools(registry, app_cfg: dict | None = None) -> None:
    """Plugin entry point (``tools.DEFAULT_PLUGIN_PROVIDERS``).

    Config (all optional) under ``team_bridge``: ``hub_path``, ``roster``
    (list or comma string), ``timeout_s``, ``confirm_assign`` (ask the UI
    dialog before a row is written; default off - a ledger row is reversible).
    """
    cfg = (app_cfg or {}).get("team_bridge") or {}
    bridge = TeamBridge(
        cfg.get("hub_path"),
        roster=cfg.get("roster"),
        timeout_s=cfg.get("timeout_s"),
        confirm=getattr(registry, "confirm", None),
        require_confirm=bool(cfg.get("confirm_assign", False)),
    )
    for spec in build_team_tools(bridge):
        registry.register(spec)
