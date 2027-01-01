"""AI-agent teams: crews of personas with roles and a scoped action allowlist.

A team is a named group of AI agent profiles ("members"). Each member has a
persona prompt and its own action allowlist; the team adds a team-level
allowlist and a role (lead / member / viewer). A task runs *as* one member and
may take only the intersection of the team's and the member's actions, with
viewers restricted to the read-only actions (``agent.ALLOWED`` entries whose
``read_only`` is true).

Design rules (all enforced by tests):

* Fail closed. An unknown team, an unknown member, an unknown action or a
  corrupt teams file never executes anything: the caller gets a denied result
  and an audit entry is attempted.
* Roles constrain the AI persona that acts, not people. This is a single-user
  app with no login, so there is no human authentication and no per-human
  permissions. That limitation is documented in the UI; roles are not a
  security boundary around the machine, only a scope around the allowlisted
  actions a persona may run.
* Team mutations (edit, add/remove members, change roles, delete) require the
  acting member to be a lead. The last lead cannot be removed or demoted, so
  a team cannot lock itself out of administration.
* Audit is append-only JSONL. Every mutation and every task attempt (started,
  executed, denied, failed) is recorded with a UTC timestamp, team, member,
  actor and action. Execution is refused if the audit log cannot be written,
  so an action never runs unlogged.
* The config is YAML with no secrets: prompts and scopes are local config,
  not credentials. It lives outside the tracked repo
  (``~/.jarvis/teams.yaml``, override with ``JARVIS_TEAMS_CONFIG``) and is
  written mode 0600 with an atomic replace.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import yaml

from . import agent
from . import audit_chain
from .team_plan import (
    MAX_PLAN_STEPS,
    PlanTooLong,
    first_url,
    placeholder_missing,
    plan_clauses,
    resolve_placeholders,
    split_clauses,
)

__all__ = [
    "ROLE_LEAD",
    "ROLE_MEMBER",
    "ROLE_VIEWER",
    "ROLES",
    "TaskResult",
    "Team",
    "TeamError",
    "TeamMember",
    "TeamsConfigError",
    "TeamsStore",
    "slugify",
    "teams_audit_path",
    "teams_config_path",
]

ROLE_LEAD = "lead"
ROLE_MEMBER = "member"
ROLE_VIEWER = "viewer"
ROLES: tuple[str, ...] = (ROLE_LEAD, ROLE_MEMBER, ROLE_VIEWER)

CONFIG_VERSION = 1
DEFAULT_CONFIG_PATH = "~/.jarvis/teams.yaml"
DEFAULT_AUDIT_PATH = "~/.jarvis/teams-audit.jsonl"
CONFIG_ENV = "JARVIS_TEAMS_CONFIG"
AUDIT_ENV = "JARVIS_TEAMS_AUDIT"

MAX_TEAMS = 100
MAX_MEMBERS_PER_TEAM = 50
MAX_NAME = 80
MAX_MEMBER_NAME = 60
MAX_DESCRIPTION = 500
MAX_PROMPT = 4000
MAX_ID = 64

ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_SLUG_RE = re.compile(r"[^a-z0-9]+")

#: Actions a viewer may run: the allowlist entries flagged read-only.
READ_ONLY_ACTIONS = frozenset(action.id for action in agent.ALLOWED if action.read_only)

HEADER = (
    "# AI-agent teams: personas, roles and a scoped action allowlist.\n"
    "# Managed by the Teams panel (Settings > Teams or the Teams tab). Hand\n"
    "# edits are validated on every load; an unknown action id or a team with\n"
    "# no lead makes the whole file unreadable rather than silently dropping\n"
    "# data. No secrets belong here - prompts and scopes are local config.\n"
    f"# version: {CONFIG_VERSION}\n"
)


class TeamError(Exception):
    """A refused operation. The message is safe to show in the UI."""


class TeamsConfigError(TeamError):
    """The teams file is missing, malformed or fails validation."""


@dataclass(frozen=True)
class TeamMember:
    """An AI agent persona: name, prompt and the actions it may run."""

    id: str
    name: str
    prompt: str
    role: str
    actions: tuple[str, ...] = ()

    @property
    def is_read_only(self) -> bool:
        return self.role == ROLE_VIEWER


@dataclass(frozen=True)
class Team:
    """A crew: team-level actions plus members with roles and their own scopes."""

    id: str
    name: str
    description: str = ""
    actions: tuple[str, ...] = ()
    members: tuple[TeamMember, ...] = ()

    def member(self, member_id: str) -> TeamMember | None:
        return next((member for member in self.members if member.id == member_id), None)

    def leads(self) -> tuple[TeamMember, ...]:
        return tuple(member for member in self.members if member.role == ROLE_LEAD)

    def effective_actions(self, member: TeamMember) -> frozenset[str]:
        """Actions this member may actually run: team ∩ member, viewer read-only."""
        scope = set(self.actions) & set(member.actions)
        if member.role == ROLE_VIEWER:
            scope &= READ_ONLY_ACTIONS
        return frozenset(scope)

    def can_manage(self, actor_id: str) -> bool:
        member = self.member(actor_id)
        return member is not None and member.role == ROLE_LEAD


@dataclass(frozen=True)
class TaskResult:
    """Outcome of one team task. ``reason`` is an i18n key when set."""

    ok: bool
    team_id: str = ""
    member_id: str = ""
    member_name: str = ""
    role: str = ""
    action_id: str = ""
    detail: str = ""
    reason: str = ""
    params: dict = field(default_factory=dict)
    lines: tuple[str, ...] = ()
    audit_error: str = ""
    steps: tuple[dict[str, Any], ...] = ()


# ---------------------------------------------------------------------------
# paths
# ---------------------------------------------------------------------------


def teams_config_path(explicit: str | Path | None = None) -> Path:
    """Teams YAML: ``JARVIS_TEAMS_CONFIG`` or ~/.jarvis/teams.yaml."""
    raw = explicit or os.environ.get(CONFIG_ENV) or DEFAULT_CONFIG_PATH
    return Path(raw).expanduser()


def teams_audit_path(explicit: str | None = None) -> Path:
    """Append-only audit JSONL: ``JARVIS_TEAMS_AUDIT`` or ~/.jarvis/."""
    raw = explicit or os.environ.get(AUDIT_ENV) or DEFAULT_AUDIT_PATH
    return Path(raw).expanduser()


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------


def _check_id(value: str, label: str) -> tuple[bool, str]:
    text = "" if value is None else str(value)
    if text != text.strip():
        return False, f"{label}: remove leading or trailing spaces"
    if not text:
        return False, f"{label}: cannot be empty"
    if not ID_RE.match(text):
        return (
            False,
            f"{label}: use lowercase letters, digits, '-' or '_' and start with "
            f"a letter or digit (max {MAX_ID} characters)",
        )
    return True, ""


def _need_text(
    value: Any,
    label: str,
    max_length: int,
    *,
    single_line: bool = False,
) -> tuple[str, str]:
    text = "" if value is None else str(value)
    if text != text.strip():
        return "", f"{label}: remove leading or trailing spaces"
    if not text:
        return "", f"{label}: cannot be empty"
    if "\x00" in text:
        return "", f"{label}: contains a NUL byte"
    if single_line and any(char in text for char in "\r\n\t"):
        return "", f"{label}: one line only"
    if len(text) > max_length:
        return "", f"{label}: at most {max_length} characters (got {len(text)})"
    return text, ""


def _optional_text(
    value: Any,
    label: str,
    max_length: int,
    *,
    single_line: bool = False,
) -> tuple[str, str]:
    text = "" if value is None else str(value)
    if text != text.strip():
        return "", f"{label}: remove leading or trailing spaces"
    if "\x00" in text:
        return "", f"{label}: contains a NUL byte"
    if single_line and any(char in text for char in "\r\n\t"):
        return "", f"{label}: one line only"
    if len(text) > max_length:
        return "", f"{label}: at most {max_length} characters (got {len(text)})"
    return text, ""


def _parse_actions(raw: Any, label: str) -> tuple[list[str], str]:
    """Validate/clean an action list. Unknown ids are refused (fail closed)."""
    if raw is None:
        return [], ""
    if isinstance(raw, str):
        return [], f"{label}: expected a list of action names, got a string"
    if not isinstance(raw, (list, tuple)):
        return [], f"{label}: expected a list of action names"
    actions: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            return [], f"{label}: every action must be a string"
        action_id = item.strip()
        if action_id not in agent.ALLOWED_BY_ID:
            return (
                [],
                f"{label}: unknown action {item!r}. Enabled actions: "
                f"{', '.join(agent.ALLOWED_BY_ID)}",
            )
        if action_id not in actions:
            actions.append(action_id)
    return actions, ""


def _parse_member(raw: Any, where: str) -> TeamMember:
    if not isinstance(raw, dict):
        raise TeamError(f"{where} must be a mapping")
    unknown = sorted(set(raw) - {"id", "name", "prompt", "role", "actions"})
    if unknown:
        raise TeamError(f"{where} has unknown key(s): {', '.join(unknown)}")
    member_id_ok, error = _check_id(raw.get("id"), f"{where}.id")
    if not member_id_ok:
        raise TeamError(error)
    name, error = _need_text(raw.get("name"), f"{where}.name", MAX_MEMBER_NAME, single_line=True)
    if error:
        raise TeamError(error)
    prompt, error = _need_text(raw.get("prompt"), f"{where}.prompt", MAX_PROMPT)
    if error:
        raise TeamError(error)
    role = raw.get("role")
    if role not in ROLES:
        raise TeamError(
            f"{where}.role must be one of {', '.join(ROLES)}, got {role!r}"
        )
    actions, error = _parse_actions(raw.get("actions"), f"{where}.actions")
    if error:
        raise TeamError(error)
    return TeamMember(
        id=str(raw.get("id")),
        name=name,
        prompt=prompt,
        role=str(role),
        actions=tuple(actions),
    )


def _parse_team(raw: Any, where: str) -> Team:
    if not isinstance(raw, dict):
        raise TeamError(f"{where} must be a mapping")
    unknown = sorted(set(raw) - {"id", "name", "description", "actions", "members"})
    if unknown:
        raise TeamError(f"{where} has unknown key(s): {', '.join(unknown)}")
    team_id_ok, error = _check_id(raw.get("id"), f"{where}.id")
    if not team_id_ok:
        raise TeamError(error)
    team_id = str(raw.get("id"))
    name, error = _need_text(
        raw.get("name"), f"{where}.name", MAX_NAME, single_line=True
    )
    if error:
        raise TeamError(error)
    description, error = _optional_text(
        raw.get("description", ""),
        f"{where}.description",
        MAX_DESCRIPTION,
        single_line=True,
    )
    if error:
        raise TeamError(error)
    actions, error = _parse_actions(raw.get("actions"), f"{where}.actions")
    if error:
        raise TeamError(error)
    members_raw = raw.get("members")
    if not isinstance(members_raw, list) or not members_raw:
        raise TeamError(f"{where}.members must be a non-empty list")
    if len(members_raw) > MAX_MEMBERS_PER_TEAM:
        raise TeamError(f"{where}.members holds at most {MAX_MEMBERS_PER_TEAM} entries")
    members: list[TeamMember] = []
    seen: set[str] = set()
    for index, entry in enumerate(members_raw):
        member = _parse_member(entry, f"{where}.members[{index}]")
        if member.id in seen:
            raise TeamError(
                f"{where}.members[{index}].id duplicates {member.id!r} in this team"
            )
        seen.add(member.id)
        members.append(member)
    if not any(member.role == ROLE_LEAD for member in members):
        raise TeamError(f"{where} needs at least one lead member")
    return Team(
        id=team_id,
        name=name,
        description=description,
        actions=tuple(actions),
        members=tuple(members),
    )


def _validate_team(team: Team) -> None:
    """Re-check an in-memory team before it is written (belt and braces)."""
    if not isinstance(team, Team):
        raise TeamError("internal: team is not a Team")
    ok, error = _check_id(team.id, "Team id")
    if not ok:
        raise TeamError(error)
    if not team.name:
        raise TeamError("Team name: cannot be empty")
    if len(team.members) > MAX_MEMBERS_PER_TEAM:
        raise TeamError(f"A team holds at most {MAX_MEMBERS_PER_TEAM} members")
    if not any(member.role == ROLE_LEAD for member in team.members):
        raise TeamError("A team needs at least one lead member")
    seen: set[str] = set()
    for member in team.members:
        if member.id in seen:
            raise TeamError(f"Duplicate member id {member.id!r}")
        seen.add(member.id)
        if member.role not in ROLES:
            raise TeamError(f"Member {member.id!r} has invalid role {member.role!r}")
        for action_id in member.actions:
            if action_id not in agent.ALLOWED_BY_ID:
                raise TeamError(f"Member {member.id!r} has unknown action {action_id!r}")
    for action_id in team.actions:
        if action_id not in agent.ALLOWED_BY_ID:
            raise TeamError(f"Team has unknown action {action_id!r}")


def _slugify(text: str) -> str:
    slug = _SLUG_RE.sub("-", text.strip().lower()).strip("-")
    return slug[:MAX_ID]


def slugify(text: str) -> str:
    """Turn a display name into a safe team/member id (dialog convenience)."""
    return _slugify(text)


def _team_dict(team: Team) -> dict[str, Any]:
    return {
        "id": team.id,
        "name": team.name,
        "description": team.description,
        "actions": list(team.actions),
        "members": [
            {
                "id": member.id,
                "name": member.name,
                "prompt": member.prompt,
                "role": member.role,
                "actions": list(member.actions),
            }
            for member in team.members
        ],
    }


# ---------------------------------------------------------------------------
# store
# ---------------------------------------------------------------------------


class TeamsStore:
    """Load, validate, mutate and audit teams in a YAML file."""

    def __init__(
        self,
        config_path: str | Path | None = None,
        audit_path: str | Path | None = None,
        *,
        execution_config_path: str | Path = "config/jarvis.yaml",
    ) -> None:
        self.config_path = teams_config_path(config_path)
        self.audit_path = teams_audit_path(str(audit_path) if audit_path else None)
        self.execution_config_path = str(execution_config_path or "config/jarvis.yaml")

    # -- reads ------------------------------------------------------------

    def _read_text(self) -> str | None:
        try:
            return self.config_path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise TeamsConfigError(f"cannot read {self.config_path}: {exc}") from exc

    def _read(self) -> dict[str, Team]:
        text = self._read_text()
        if text is None or not text.strip():
            return {}
        try:
            raw = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise TeamsConfigError(f"{self.config_path} is not valid YAML: {exc}") from exc
        if raw is None:
            return {}
        if not isinstance(raw, dict):
            raise TeamsConfigError(f"{self.config_path}: the root must be a mapping")
        version = raw.get("version", CONFIG_VERSION)
        if version != CONFIG_VERSION:
            raise TeamsConfigError(
                f"{self.config_path}: unsupported teams version {version!r} "
                f"(this build reads version {CONFIG_VERSION})"
            )
        entries = raw.get("teams", [])
        if entries is None:
            entries = []
        if not isinstance(entries, list):
            raise TeamsConfigError(f"{self.config_path}: 'teams' must be a list")
        teams: dict[str, Team] = {}
        for index, entry in enumerate(entries):
            try:
                team = _parse_team(entry, f"teams[{index}]")
            except TeamError as exc:
                raise TeamsConfigError(f"{self.config_path}: {exc}") from exc
            if team.id in teams:
                raise TeamsConfigError(
                    f"{self.config_path}: duplicate team id {team.id!r}"
                )
            teams[team.id] = team
        if len(teams) > MAX_TEAMS:
            raise TeamsConfigError(f"{self.config_path}: at most {MAX_TEAMS} teams")
        return teams

    def teams(self) -> list[Team]:
        """All teams, sorted by name then id (never raises for an empty file)."""
        return sorted(self._read().values(), key=lambda team: (team.name.lower(), team.id))

    def get_team(self, team_id: str) -> Team | None:
        return self._read().get(str(team_id or ""))

    def read_audit(self, limit: int = 100) -> list[dict[str, Any]]:
        """Last ``limit`` audit entries, oldest first. Malformed lines are skipped."""
        if not self.audit_path.exists():
            return []
        entries: list[dict[str, Any]] = []
        try:
            with self.audit_path.open("r", encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        entry = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(entry, dict):
                        entries.append(entry)
        except OSError:
            return []
        return entries[-max(1, limit) :]

    # -- writes -----------------------------------------------------------

    def _write(self, teams: Mapping[str, Team]) -> None:
        payload = {
            "version": CONFIG_VERSION,
            "teams": [
                _team_dict(teams[key])
                for key in sorted(teams, key=lambda key: (teams[key].name.lower(), key))
            ],
        }
        body = HEADER + yaml.safe_dump(
            payload, sort_keys=False, allow_unicode=True, width=100
        )
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(
            prefix=".teams-", suffix=".yaml", dir=str(self.config_path.parent)
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(body)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(temporary, 0o600)
            os.replace(temporary, self.config_path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def _restore(self, previous: str | None) -> None:
        """Put the teams file back after a failed audit write (best effort)."""
        try:
            if previous is None:
                self.config_path.unlink(missing_ok=True)
            else:
                self.config_path.write_text(previous, encoding="utf-8")
        except OSError:
            pass  # best-effort restore of the previous file

    def _audit(
        self,
        event: str,
        *,
        team_id: str = "",
        member_id: str = "",
        actor_id: str = "",
        action_id: str = "",
        detail: str = "",
        outcome: str = "",
        params: Mapping[str, Any] | None = None,
    ) -> None:
        """Append one JSONL line. Raises OSError if the log cannot be written."""
        entry: dict[str, Any] = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "event": event,
            "team_id": team_id,
            "member_id": member_id,
            "actor_id": actor_id,
            "action_id": action_id,
            "outcome": outcome,
            "detail": detail,
        }
        if params:
            entry["params"] = dict(params)
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        # Hash-chained (P3-03): the new line points at the previous line's hash,
        # or at the raw bytes of a legacy line, so old logs stay readable.
        linked = audit_chain.chained(entry, audit_chain.last_link(self.audit_path))
        line = json.dumps(linked, ensure_ascii=False, sort_keys=True) + "\n"
        descriptor = os.open(
            self.audit_path,
            os.O_APPEND | os.O_CREAT | os.O_WRONLY,
            0o600,
        )
        try:
            os.write(descriptor, line.encode("utf-8"))
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def _audit_best_effort(self, event: str, **kwargs: Any) -> None:
        """Audit a denial even when the log is read-only; never mask the denial."""
        try:
            self._audit(event, **kwargs)
        except OSError:
            pass  # see the docstring: never mask the denial

    def _mutate(
        self,
        mutate: Callable[[dict[str, Team]], Team],
        *,
        event: str,
        team_id: str,
        actor_id: str = "",
        member_id: str = "",
        detail: str = "",
    ) -> Team:
        """Validate, write the teams file, then audit; roll back if audit fails.

        Order matters: the change is on disk before the audit line, and a
        failed audit restores the previous file so a mutation is never
        applied without a record.
        """
        teams = self._read()
        previous = self._read_text()
        updated = mutate(teams)
        _validate_team(updated)
        self._write(teams)
        try:
            self._audit(
                event,
                team_id=team_id,
                member_id=member_id,
                actor_id=actor_id,
                detail=detail,
                outcome="applied",
            )
        except OSError as exc:
            self._restore(previous)
            raise TeamError(
                f"could not write the audit log {self.audit_path}: {exc}; "
                f"the change was rolled back"
            ) from exc
        return updated

    # -- mutations ---------------------------------------------------------

    def create_team(
        self,
        *,
        name: str,
        actions: Sequence[str],
        members: Sequence[TeamMember | Mapping[str, Any]],
        description: str = "",
        team_id: str | None = None,
    ) -> Team:
        """Create a team. The roster must include at least one lead."""
        name_text, error = _need_text(name, "Team name", MAX_NAME, single_line=True)
        if error:
            raise TeamError(error)
        action_list, error = _parse_actions(actions, "Team actions")
        if error:
            raise TeamError(error)
        description_text, error = _optional_text(
            description, "Team description", MAX_DESCRIPTION, single_line=True
        )
        if error:
            raise TeamError(error)
        parsed_members: list[TeamMember] = []
        seen: set[str] = set()
        for index, member in enumerate(members):
            parsed = (
                member
                if isinstance(member, TeamMember)
                else _parse_member(member, f"members[{index}]")
            )
            if parsed.id in seen:
                raise TeamError(f"members[{index}].id duplicates {parsed.id!r}")
            seen.add(parsed.id)
            parsed_members.append(parsed)
        if not parsed_members:
            raise TeamError("A team needs at least one member (the lead)")
        if not any(member.role == ROLE_LEAD for member in parsed_members):
            raise TeamError("The new team needs at least one lead member")

        proposed_id = _slugify(name_text) if not team_id else str(team_id).strip()
        ok, error = _check_id(proposed_id, "Team id")
        if not ok:
            raise TeamError(error)
        teams = self._read()
        if proposed_id in teams:
            raise TeamError(f"A team with id {proposed_id!r} already exists")
        if len(teams) >= MAX_TEAMS:
            raise TeamError(f"At most {MAX_TEAMS} teams are supported")
        team = Team(
            id=proposed_id,
            name=name_text,
            description=description_text,
            actions=tuple(action_list),
            members=tuple(parsed_members),
        )
        _validate_team(team)

        def apply(current: dict[str, Team]) -> Team:
            current[team.id] = team
            return team

        return self._mutate(
            apply,
            event="team.created",
            team_id=team.id,
            detail=(
                f"created {team.name!r} with {len(team.members)} member(s); "
                f"actions={list(team.actions)}"
            ),
        )

    def update_team(
        self,
        team_id: str,
        *,
        actor_id: str,
        name: str | None = None,
        description: str | None = None,
        actions: Sequence[str] | None = None,
    ) -> Team:
        """Edit a team's name/description/actions. Lead only."""
        teams = self._read()
        team = teams.get(str(team_id or ""))
        if team is None:
            raise TeamError(f"Unknown team {team_id!r}")
        if not team.can_manage(actor_id):
            raise TeamError(f"Only the lead of {team.name!r} can edit it")
        changes: dict[str, Any] = {}
        if name is not None:
            name_text, error = _need_text(name, "Team name", MAX_NAME, single_line=True)
            if error:
                raise TeamError(error)
            changes["name"] = name_text
        if description is not None:
            description_text, error = _optional_text(
                description, "Team description", MAX_DESCRIPTION, single_line=True
            )
            if error:
                raise TeamError(error)
            changes["description"] = description_text
        if actions is not None:
            action_list, error = _parse_actions(actions, "Team actions")
            if error:
                raise TeamError(error)
            changes["actions"] = tuple(action_list)
        updated = replace(team, **changes) if changes else team
        _validate_team(updated)
        if updated == team:
            return team

        def apply(current: dict[str, Team]) -> Team:
            current[team.id] = updated
            return updated

        return self._mutate(
            apply,
            event="team.updated",
            team_id=team.id,
            actor_id=actor_id,
            detail=(
                f"updated {updated.name!r}: "
                f"{', '.join(sorted(changes)) or 'no changes'}; "
                f"actions={list(updated.actions)}"
            ),
        )

    def add_member(
        self,
        team_id: str,
        member: TeamMember | Mapping[str, Any],
        *,
        actor_id: str,
    ) -> Team:
        """Add a persona to a team. Lead only."""
        teams = self._read()
        team = teams.get(str(team_id or ""))
        if team is None:
            raise TeamError(f"Unknown team {team_id!r}")
        if not team.can_manage(actor_id):
            raise TeamError(f"Only the lead of {team.name!r} can add members")
        parsed = (
            member
            if isinstance(member, TeamMember)
            else _parse_member(member, "member")
        )
        if any(existing.id == parsed.id for existing in team.members):
            raise TeamError(f"A member with id {parsed.id!r} is already in {team.name!r}")
        if len(team.members) >= MAX_MEMBERS_PER_TEAM:
            raise TeamError(f"A team holds at most {MAX_MEMBERS_PER_TEAM} members")
        updated = replace(team, members=team.members + (parsed,))
        _validate_team(updated)

        def apply(current: dict[str, Team]) -> Team:
            current[team.id] = updated
            return updated

        return self._mutate(
            apply,
            event="member.added",
            team_id=team.id,
            actor_id=actor_id,
            member_id=parsed.id,
            detail=(
                f"added {parsed.name!r} as {parsed.role}; "
                f"actions={list(parsed.actions)}"
            ),
        )

    def remove_member(self, team_id: str, member_id: str, *, actor_id: str) -> Team:
        """Remove a persona. Lead only; the last lead cannot be removed."""
        teams = self._read()
        team = teams.get(str(team_id or ""))
        if team is None:
            raise TeamError(f"Unknown team {team_id!r}")
        if not team.can_manage(actor_id):
            raise TeamError(f"Only the lead of {team.name!r} can remove members")
        member = team.member(member_id)
        if member is None:
            raise TeamError(f"Unknown member {member_id!r} in {team.name!r}")
        remaining = tuple(existing for existing in team.members if existing.id != member_id)
        if member.role == ROLE_LEAD and not any(
            existing.role == ROLE_LEAD for existing in remaining
        ):
            raise TeamError(
                f"Cannot remove the last lead of {team.name!r}; promote another member first"
            )
        if not remaining:
            raise TeamError(f"Team {team.name!r} needs at least one member")
        updated = replace(team, members=remaining)
        _validate_team(updated)

        def apply(current: dict[str, Team]) -> Team:
            current[team.id] = updated
            return updated

        return self._mutate(
            apply,
            event="member.removed",
            team_id=team.id,
            actor_id=actor_id,
            member_id=member.id,
            detail=f"removed {member.name!r} ({member.role})",
        )

    def set_member_role(
        self,
        team_id: str,
        member_id: str,
        role: str,
        *,
        actor_id: str,
    ) -> Team:
        """Change a member's role. Lead only; the last lead cannot be demoted."""
        if role not in ROLES:
            raise TeamError(f"Role must be one of {', '.join(ROLES)}")
        teams = self._read()
        team = teams.get(str(team_id or ""))
        if team is None:
            raise TeamError(f"Unknown team {team_id!r}")
        if not team.can_manage(actor_id):
            raise TeamError(f"Only the lead of {team.name!r} can change roles")
        member = team.member(member_id)
        if member is None:
            raise TeamError(f"Unknown member {member_id!r} in {team.name!r}")
        if member.role == role:
            return team
        if member.role == ROLE_LEAD and role != ROLE_LEAD:
            keep_lead = any(
                existing.id != member_id and existing.role == ROLE_LEAD
                for existing in team.members
            )
            if not keep_lead:
                raise TeamError(
                    f"Cannot demote the last lead of {team.name!r}; "
                    f"promote another member first"
                )
        updated = replace(
            team,
            members=tuple(
                replace(member, role=role) if existing.id == member_id else existing
                for existing in team.members
            ),
        )
        _validate_team(updated)

        def apply(current: dict[str, Team]) -> Team:
            current[team.id] = updated
            return updated

        return self._mutate(
            apply,
            event="member.role_changed",
            team_id=team.id,
            actor_id=actor_id,
            member_id=member.id,
            detail=f"set {member.name!r} to {role}",
        )

    def delete_team(self, team_id: str, *, actor_id: str) -> Team:
        """Delete a team. Lead only. The audit keeps the record."""
        teams = self._read()
        team = teams.get(str(team_id or ""))
        if team is None:
            raise TeamError(f"Unknown team {team_id!r}")
        if not team.can_manage(actor_id):
            raise TeamError(f"Only the lead of {team.name!r} can delete it")
        removed = team

        def apply(current: dict[str, Team]) -> Team:
            current.pop(team.id, None)
            return removed

        return self._mutate(
            apply,
            event="team.deleted",
            team_id=team.id,
            actor_id=actor_id,
            detail=f"deleted {team.name!r} with {len(team.members)} member(s)",
        )

    # -- tasks -------------------------------------------------------------

    def _result(
        self,
        ok: bool,
        *,
        team_id: str,
        member_id: str,
        member_name: str = "",
        role: str = "",
        action_id: str = "",
        detail: str = "",
        reason: str = "",
        params: Mapping[str, Any] | None = None,
        lines: Sequence[str] = (),
        audit_error: str = "",
        steps: Sequence[dict[str, Any]] = (),
    ) -> TaskResult:
        return TaskResult(
            ok=ok,
            team_id=team_id,
            member_id=member_id,
            member_name=member_name,
            role=role,
            action_id=action_id,
            detail=detail,
            reason=reason,
            params=dict(params or {}),
            lines=tuple(lines),
            audit_error=audit_error,
            steps=tuple(steps),
        )

    def _load_actor(
        self, team_id: str, member_id: str
    ) -> tuple[Team, TeamMember] | TaskResult:
        """Resolve the team and acting member, auditing and denying on failure."""
        team_id = str(team_id or "")
        member_id = str(member_id or "")
        try:
            teams = self._read()
        except TeamError as exc:
            return self._result(
                False, team_id=team_id, member_id=member_id,
                reason="teams.error.file", params={"detail": str(exc)},
            )

        team = teams.get(team_id)
        if team is None:
            self._audit_best_effort(
                "task.denied", team_id=team_id, member_id=member_id,
                detail="unknown team", outcome="denied",
            )
            return self._result(
                False, team_id=team_id, member_id=member_id,
                reason="teams.error.unknown_team", params={"team_id": team_id},
            )

        member = team.member(member_id)
        if member is None:
            self._audit_best_effort(
                "task.denied", team_id=team_id, member_id=member_id,
                detail="unknown member", outcome="denied",
                params={"member_id": member_id},
            )
            return self._result(
                False, team_id=team_id, member_id=member_id,
                reason="teams.error.unknown_member",
                params={"member_id": member_id, "team_id": team_id},
            )
        return team, member

    def _precheck_intent(
        self,
        team: Team,
        member: TeamMember,
        text: str,
        *,
        step: Mapping[str, int] | None = None,
        audit: bool = True,
    ) -> tuple[TaskResult | None, agent.Intent]:
        """Run the route/scope/target gates for one request without executing.

        Returns ``(denial, intent)``; ``denial`` is ``None`` when the request
        may run. With ``audit=True`` (the executing path) it audits exactly
        like ``_execute_intent``; ``audit=False`` keeps the check side-effect
        free for ``check_request``/``--dry-run``.
        """
        step_audit = dict(step or {})

        def deny(
            reason: str,
            *,
            action_id: str = "",
            params: Mapping[str, Any] | None = None,
            detail: str = "",
        ) -> TaskResult:
            if audit:
                self._audit_best_effort(
                    "task.denied", team_id=team.id, member_id=member.id,
                    action_id=action_id, detail=detail or reason,
                    outcome="denied", params=step_audit or None,
                )
            return self._result(
                False, team_id=team.id, member_id=member.id,
                member_name=member.name, role=member.role,
                action_id=action_id, reason=reason,
                params=dict(params or step_audit or {}),
            )

        intent = agent.route(text)
        if intent.kind == agent.UNKNOWN:
            return deny(
                "teams.task.unknown", detail=f"not an allowlisted action: {text[:300]}",
                params=step_audit,
            ), intent
        if intent.kind == agent.DENIED:
            return deny(
                "teams.task.denied",
                params={"reason": intent.reason, **step_audit},
                detail=f"not enabled: {intent.reason}",
            ), intent

        allowed = team.effective_actions(member)
        if intent.action_id not in allowed:
            return deny(
                "teams.task.not_allowed", action_id=intent.action_id,
                params={"action": intent.action_id, **step_audit},
                detail="outside team/member scope",
            ), intent

        ok, detail = agent.check_target(intent.action_id, intent.params)
        if not ok:
            return deny(
                "teams.task.invalid_target", action_id=intent.action_id,
                params={"detail": detail, **step_audit},
                detail=f"invalid target: {detail}",
            ), intent
        return None, intent

    def check_request(
        self, team_id: str, member_id: str, request: str
    ) -> TaskResult:
        """Validate one request without executing it (used by ``--dry-run``).

        Returns the same denial result the non-dry path would produce for an
        empty, unroutable, disabled, out-of-scope or invalid-target request,
        so the CLI's exit code matches a real run. An allowlisted clause
        returns ``ok=True`` with ``action_id`` set; nothing is executed or
        audited as started.
        """
        text = " ".join(str(request or "").split())
        if not text:
            return self._result(
                False, team_id=str(team_id or ""), member_id=str(member_id or ""),
                reason="teams.task.empty",
            )
        loaded = self._load_actor(team_id, member_id)
        if isinstance(loaded, TaskResult):
            return loaded
        team, member = loaded
        denial, intent = self._precheck_intent(
            team, member, text, audit=False
        )
        if denial is not None:
            return denial
        return self._result(
            True, team_id=team.id, member_id=member.id,
            member_name=member.name, role=member.role,
            action_id=intent.action_id, detail="would run",
        )

    def _execute_intent(
        self,
        team: Team,
        member: TeamMember,
        text: str,
        *,
        step: Mapping[str, int] | None = None,
    ) -> TaskResult:
        """Route and run one request as ``member`` with every existing gate.

        ``step`` (multi-step runs only) is added to the audit line so each
        step is identifiable; the returned ``params`` still belong to the
        action, exactly as in the single-step path.
        """
        step_audit = dict(step or {})
        denial, intent = self._precheck_intent(team, member, text, step=step)
        if denial is not None:
            return denial

        try:
            self._audit(
                "task.started", team_id=team.id, member_id=member.id,
                actor_id=member.id, action_id=intent.action_id,
                detail=text[:500], outcome="started", params=step_audit or None,
            )
        except OSError as exc:
            return self._result(
                False, team_id=team.id, member_id=member.id,
                member_name=member.name, role=member.role,
                action_id=intent.action_id,
                reason="teams.error.audit",
                params={"detail": str(exc)},
                audit_error=str(exc),
            )

        try:
            result = agent.execute(
                intent.action_id,
                intent.params,
                config_path=self.execution_config_path,
            )
        except Exception as exc:  # noqa: BLE001 - a task must not crash the UI
            result = agent.Result(False, intent.action_id, (), f"{type(exc).__name__}: {exc}")

        outcome = "executed" if result.ok else "failed"
        try:
            self._audit(
                "task.executed", team_id=team.id, member_id=member.id,
                actor_id=member.id, action_id=intent.action_id,
                detail=result.detail or " ".join(result.lines), outcome=outcome,
                params=step_audit or None,
            )
        except OSError as exc:
            # The action may have run; say so instead of pretending it did not.
            return self._result(
                result.ok, team_id=team.id, member_id=member.id,
                member_name=member.name, role=member.role,
                action_id=intent.action_id,
                detail=("Done — " + " ".join(result.lines)) if result.ok else result.detail,
                audit_error=str(exc),
                lines=result.lines,
            )

        if result.ok:
            return self._result(
                True, team_id=team.id, member_id=member.id,
                member_name=member.name, role=member.role,
                action_id=intent.action_id,
                detail="Done — " + " ".join(result.lines),
                lines=result.lines,
            )
        return self._result(
            False, team_id=team.id, member_id=member.id,
            member_name=member.name, role=member.role,
            action_id=intent.action_id,
            detail=result.detail or "the action failed",
            lines=result.lines,
        )

    def run_task(self, team_id: str, member_id: str, request: str) -> TaskResult:
        """Run one natural-language task *as* ``member_id`` in ``team_id``.

        This is the single-step path: one routed allowlisted action, audited
        start to finish. It is also the exact path used for single-clause
        requests, so its behavior is unchanged.
        """
        text = " ".join(str(request or "").split())
        if not text:
            return self._result(
                False, team_id=str(team_id or ""), member_id=str(member_id or ""),
                reason="teams.task.empty",
            )
        loaded = self._load_actor(team_id, member_id)
        if isinstance(loaded, TaskResult):
            return loaded
        team, member = loaded
        return self._execute_intent(team, member, text)

    def run_task_plan(
        self,
        team_id: str,
        member_id: str,
        request: str,
        *,
        max_steps: int = MAX_PLAN_STEPS,
    ) -> TaskResult:
        """Run a team task as a bounded plan of allowlisted actions (max 3).

        The plan is a list of requests the existing router can already handle;
        each step runs through the same scope/target/audit gates as
        ``run_task``, results feed ``{prev}``/``{prev_url}`` placeholders, and
        the run stops at the first denial or failure. A single-clause request
        runs through the exact single-step path; a compound request with a
        clause the allowlist cannot act on is denied wholesale so nothing
        half-runs.
        """
        text = " ".join(str(request or "").split())
        if not text:
            return self.run_task(team_id, member_id, request)

        loaded = self._load_actor(team_id, member_id)
        if isinstance(loaded, TaskResult):
            return loaded
        team, member = loaded

        clauses = split_clauses(text)
        if len(clauses) < 2:
            # A single clause: today's exact single-step behavior.
            return self._execute_intent(team, member, text)

        try:
            plan = plan_clauses(text, max_steps)
        except PlanTooLong as exc:
            self._audit_best_effort(
                "task.denied", team_id=team.id, member_id=member.id,
                detail=f"plan too long: {exc}", outcome="denied",
                params={"steps": exc.steps, "max_steps": max_steps},
            )
            return self._result(
                False, team_id=team.id, member_id=member.id,
                member_name=member.name, role=member.role,
                reason="teams.task.plan_too_long",
                params={"steps": exc.steps, "max_steps": max_steps},
            )

        if plan is None:
            # Compound, but one clause is not an allowlisted action: refuse
            # the whole request instead of executing the first clause(s).
            self._audit_best_effort(
                "task.denied", team_id=team.id, member_id=member.id,
                detail=(
                    "compound request contains a step that is not an "
                    "allowlisted action"
                ),
                outcome="denied",
                params={"steps": len(clauses), "max_steps": max_steps},
            )
            return self._result(
                False, team_id=team.id, member_id=member.id,
                member_name=member.name, role=member.role,
                reason="teams.task.plan_invalid",
                detail=(
                    "the request has several steps but one is not an allowlisted "
                    "action; nothing was run"
                ),
                params={"steps": len(clauses), "max_steps": max_steps},
            )

        steps: list[dict[str, Any]] = []
        total = len(plan)
        prev_detail = ""
        prev_url = ""
        all_lines: list[str] = []

        for index, clause in enumerate(plan, 1):
            resolved = resolve_placeholders(
                clause, prev_detail=prev_detail, prev_url=prev_url
            )
            missing = placeholder_missing(
                clause, prev_detail=prev_detail, prev_url=prev_url
            )
            if missing:
                detail = (
                    f"step {index}/{total}: the previous step produced no value "
                    f"for {missing}"
                )
                steps.append({
                    "index": index,
                    "request": clause,
                    "resolved": resolved,
                    "action_id": "",
                    "ok": False,
                    "detail": detail,
                    "reason": "teams.task.step_failed",
                    "params": {},
                })
                return self._result(
                    False, team_id=team.id, member_id=member.id,
                    member_name=member.name, role=member.role,
                    reason="teams.task.step_failed",
                    detail=f"Stopped at step {index}/{total}: {detail}",
                    params={"steps": len(steps), "max_steps": total, "failed_step": index},
                    lines=tuple(all_lines),
                    steps=tuple(steps),
                )

            result = self._execute_intent(
                team, member, resolved, step={"step": index, "max_steps": total}
            )
            steps.append({
                "index": index,
                "request": clause,
                "resolved": resolved,
                "action_id": result.action_id,
                "ok": result.ok,
                "detail": result.detail,
                "reason": result.reason,
                "params": dict(result.params),
            })
            all_lines.extend(result.lines)
            if not result.ok:
                return self._result(
                    False, team_id=team.id, member_id=member.id,
                    member_name=member.name, role=member.role,
                    action_id=result.action_id,
                    reason=result.reason or "teams.task.step_failed",
                    detail=(
                        f"Stopped at step {index}/{total}: "
                        f"{result.detail or f'the step was denied ({result.reason})'}"
                    ),
                    params={
                        "steps": len(steps),
                        "max_steps": total,
                        "failed_step": index,
                        **result.params,
                    },
                    lines=tuple(all_lines),
                    steps=tuple(steps),
                )

            prev_detail = " ".join(result.lines) or result.detail
            prev_url = first_url(prev_detail)

        last = steps[-1]
        return self._result(
            True, team_id=team.id, member_id=member.id,
            member_name=member.name, role=member.role,
            action_id=last["action_id"],
            detail=(
                f"Done — {total}/{total} steps: "
                + " | ".join(step["detail"] for step in steps)
            ),
            params=dict(last.get("params") or {}),
            lines=tuple(all_lines),
            steps=tuple(steps),
        )
