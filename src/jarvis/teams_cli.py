"""`jarvis teams ...`: manage teams and run team tasks from the shell.

Same store and the same gates as the Teams panel: ``TeamsStore`` reads
``JARVIS_TEAMS_CONFIG`` (or ``~/.jarvis/teams.yaml``), audits to
``JARVIS_TEAMS_AUDIT`` and executes only through the existing allowlist.
Nothing here adds an action or a permission: a denied step stops the run.

Member spec (repeatable ``--member``)::

    id|name|role|actions[|prompt]

``role`` is lead/member/viewer, ``actions`` is a comma-separated list of
allowlisted ids, and ``prompt`` defaults to a generated persona. The pipe
keeps names readable; a name containing ``|`` is not supported.

Exit codes: 0 ok, 1 refused/failed (with a clear ``error:`` line), 2 usage.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Mapping, Sequence

from . import agent, teams, team_plan
from .team_plan import MAX_PLAN_STEPS

HELP_TEXT = """\
manage AI-agent teams and run team tasks

usage: jarvis teams [options] <command> [command options]

commands:
  list [--json]                         list teams (id, name, members, actions)
  create <name> --action A [--action ..]
                [--member SPEC ...]      create a team (needs at least one lead)
                [--description TEXT] [--id ID] [--json]
  show <team> [--json]                  show a team, its members and effective scopes
  add-member <team> --member SPEC [--actor ID] [--json]
  remove-member <team> <member> [--actor ID]
  set-role <team> <member> <role> [--actor ID]
  run-task <team> <task> [--member ID] [--max-steps N] [--dry-run] [--json]
  help                                  this help

options (before the command):
  --teams-config PATH   teams YAML (default: $JARVIS_TEAMS_CONFIG or ~/.jarvis/teams.yaml)
  --audit PATH          audit JSONL (default: $JARVIS_TEAMS_AUDIT or ~/.jarvis/teams-audit.jsonl)
  --config PATH         execution config for run-task (default: config/jarvis.yaml)

--member SPEC is id|name|role|actions[|prompt], e.g.
  --member "lead|Ops lead|lead|system_status,open_url|You coordinate the crew."
  --member "reader|Reader|member|system_status"

roles: lead (can change the team), member, viewer (read-only actions).
Mutations default to acting as the team's first lead; pass --actor to pick
another lead. The CLI has no login: in this single-user app the operator is
the user, and roles scope the AI persona, not people.

run-task plans at most --max-steps (default 3) allowlisted actions from the
request, executes each through the same gates as the Teams panel, feeds
{prev}/{prev_url} from the previous step, and stops at the first denial or
failure. A single-step request behaves exactly like `run_task` before this.
A request with several steps where one is not allowlisted is refused whole.

Exit codes: 0 ok, 1 refused/failed, 2 usage.
"""


class _Usage(Exception):
    """A command-line usage error (exit 2)."""


def _fail(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return 1


def _build_store(args: argparse.Namespace) -> teams.TeamsStore:
    return teams.TeamsStore(
        config_path=args.teams_config,
        audit_path=args.audit,
        execution_config_path=args.config or "config/jarvis.yaml",
    )


def _parse_member_spec(spec: str, where: str) -> dict[str, Any]:
    parts = spec.split("|")
    if len(parts) not in (4, 5):
        raise _Usage(
            f"{where}: expected id|name|role|actions[|prompt], got {spec!r}"
        )
    member_id, name, role, actions_raw = parts[0], parts[1], parts[2], parts[3]
    prompt = parts[4] if len(parts) == 5 else f"You are {name}, a {role} in this team."
    actions = [item.strip() for item in actions_raw.split(",") if item.strip()]
    if not member_id.strip():
        raise _Usage(f"{where}: member id cannot be empty")
    if not name.strip():
        raise _Usage(f"{where}: member name cannot be empty")
    if role not in teams.ROLES:
        raise _Usage(f"{where}: role must be one of {', '.join(teams.ROLES)}")
    if not actions:
        raise _Usage(f"{where}: actions cannot be empty")
    return {
        "id": member_id.strip(),
        "name": name.strip(),
        "role": role,
        "actions": actions,
        "prompt": prompt,
    }


def _default_member(team: teams.Team) -> str:
    """The member a run/mutation acts as when none is given: a lead, else first."""
    leads = team.leads()
    return (leads[0] if leads else team.members[0]).id


def _team_json(team: teams.Team, *, include_prompts: bool) -> dict[str, Any]:
    return {
        "id": team.id,
        "name": team.name,
        "description": team.description,
        "actions": list(team.actions),
        "members": [
            {
                "id": member.id,
                "name": member.name,
                "role": member.role,
                "actions": list(member.actions),
                "effective_actions": sorted(team.effective_actions(member)),
                **({"prompt": member.prompt} if include_prompts else {}),
            }
            for member in team.members
        ],
    }


def _result_json(result: teams.TaskResult) -> dict[str, Any]:
    return {
        "ok": result.ok,
        "team_id": result.team_id,
        "member_id": result.member_id,
        "member_name": result.member_name,
        "role": result.role,
        "action_id": result.action_id,
        "detail": result.detail,
        "reason": result.reason,
        "params": result.params,
        "audit_error": result.audit_error,
        "steps": list(result.steps),
    }


_REASON_TEXT = {
    "teams.task.empty": "the task is empty",
    "teams.task.unknown": "not an allowlisted action",
    "teams.task.denied": "that action is not enabled",
    "teams.task.not_allowed": "outside the team/member scope",
    "teams.task.invalid_target": "the target is not valid",
    "teams.task.step_failed": "a step failed",
    "teams.task.plan_too_long": "the plan has more steps than the maximum; nothing was run",
    "teams.task.plan_invalid": "the request has a step that is not allowlisted; nothing was run",
    "teams.error.unknown_team": "unknown team",
    "teams.error.unknown_member": "unknown member",
    "teams.error.file": "the teams file could not be read",
    "teams.error.audit": "the audit log could not be written",
}


def _human_result(result: teams.TaskResult) -> str:
    text = result.detail or _REASON_TEXT.get(result.reason, result.reason or "the task failed")
    for key, human in _REASON_TEXT.items():
        text = text.replace(key, human)
    return text


def _print_result(result: teams.TaskResult, as_json: bool) -> None:
    if as_json:
        print(json.dumps(_result_json(result), indent=2, ensure_ascii=False))
        return
    if result.steps:
        for step in result.steps:
            state = "ok  " if step["ok"] else "FAIL"
            detail = step["detail"] or _REASON_TEXT.get(
                step.get("reason") or "", step.get("reason") or "the step failed"
            )
            print(f"[{step['index']}] {state} {step['action_id'] or '-'}: {detail}")
    elif result.ok:
        print(result.detail or result.reason or "done")


def _cmd_list(args: argparse.Namespace, store: teams.TeamsStore) -> int:
    try:
        teams_list = store.teams()
    except teams.TeamError as exc:
        return _fail(str(exc))
    if args.json:
        print(json.dumps(
            {"count": len(teams_list), "teams": [_team_json(t, include_prompts=False) for t in teams_list]},
            indent=2, ensure_ascii=False,
        ))
        return 0
    if not teams_list:
        print("no teams yet; create one with: jarvis teams create <name> --action <action> --member <spec>")
        return 0
    for team in teams_list:
        leads = ", ".join(member.id for member in team.leads()) or "-"
        print(
            f"{team.id:<24} {team.name:<32} members={len(team.members)} "
            f"leads={leads} actions={', '.join(team.actions) or '-'}"
        )
    return 0


def _cmd_create(args: argparse.Namespace, store: teams.TeamsStore) -> int:
    try:
        if not args.action:
            raise _Usage("create needs at least one --action")
        if not args.member:
            raise _Usage("create needs at least one --member (the roster needs a lead)")
        members = [_parse_member_spec(spec, "--member") for spec in args.member]
        team = store.create_team(
            name=args.name,
            actions=args.action,
            members=members,
            description=args.description or "",
            team_id=args.id,
        )
    except _Usage as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except teams.TeamError as exc:
        return _fail(str(exc))
    if args.json:
        print(json.dumps(_team_json(team, include_prompts=True), indent=2, ensure_ascii=False))
    else:
        print(f"created {team.id}: {team.name} ({len(team.members)} member(s))")
    return 0


def _cmd_show(args: argparse.Namespace, store: teams.TeamsStore) -> int:
    try:
        team = store.get_team(args.team)
    except teams.TeamError as exc:
        return _fail(str(exc))
    if team is None:
        return _fail(f"unknown team {args.team!r}")
    if args.json:
        print(json.dumps(_team_json(team, include_prompts=True), indent=2, ensure_ascii=False))
        return 0
    print(f"team: {team.id} — {team.name}")
    if team.description:
        print(f"description: {team.description}")
    print(f"actions: {', '.join(team.actions) or '-'}")
    print(f"members ({len(team.members)}):")
    for member in team.members:
        effective = sorted(team.effective_actions(member))
        print(f"  {member.id:<20} {member.name:<24} {member.role:<7} actions: {', '.join(member.actions) or '-'}")
        print(f"  {'':<20} effective: {', '.join(effective) or '-'}")
        print(f"  {'':<20} prompt: {member.prompt}")
    return 0


def _cmd_add_member(args: argparse.Namespace, store: teams.TeamsStore) -> int:
    try:
        team = store.get_team(args.team)
        if team is None:
            return _fail(f"unknown team {args.team!r}")
        member = _parse_member_spec(args.member, "--member")
        updated = store.add_member(args.team, member, actor_id=args.actor or _default_member(team))
    except _Usage as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except teams.TeamError as exc:
        return _fail(str(exc))
    if args.json:
        print(json.dumps(_team_json(updated, include_prompts=True), indent=2, ensure_ascii=False))
    else:
        print(f"added {member['id']} to {updated.id} as {member['role']}")
    return 0


def _cmd_remove_member(args: argparse.Namespace, store: teams.TeamsStore) -> int:
    try:
        team = store.get_team(args.team)
        if team is None:
            return _fail(f"unknown team {args.team!r}")
        updated = store.remove_member(args.team, args.member, actor_id=args.actor or _default_member(team))
    except teams.TeamError as exc:
        return _fail(str(exc))
    print(f"removed {args.member} from {updated.id}")
    return 0


def _cmd_set_role(args: argparse.Namespace, store: teams.TeamsStore) -> int:
    if args.role not in teams.ROLES:
        print(f"error: role must be one of {', '.join(teams.ROLES)}", file=sys.stderr)
        return 2
    try:
        team = store.get_team(args.team)
        if team is None:
            return _fail(f"unknown team {args.team!r}")
        updated = store.set_member_role(
            args.team, args.member, args.role, actor_id=args.actor or _default_member(team)
        )
    except teams.TeamError as exc:
        return _fail(str(exc))
    print(f"{args.member} is now {args.role} in {updated.id}")
    return 0


def _dry_run(
    args: argparse.Namespace,
    store: teams.TeamsStore,
    team: teams.Team,
    member_id: str,
    task: str,
) -> int:
    try:
        plan = team_plan.plan_clauses(task, args.max_steps)
    except team_plan.PlanTooLong as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if plan is None:
        if len(team_plan.split_clauses(task)) < 2:
            # A single clause (or an empty request): run the same gates a real
            # run would, so --dry-run cannot report success for a denial.
            result = store.check_request(team.id, member_id, task)
            if not result.ok:
                print(f"error: {_human_result(result)}", file=sys.stderr)
                return 1
            print(f"single-step (no plan): {task}")
            return 0
        print(
            "error: the request has several steps but one is not an allowlisted "
            "action; nothing would be run",
            file=sys.stderr,
        )
        return 1
    print(f"team: {team.id}  member: {member_id}  max-steps: {args.max_steps}")
    print(team_plan.describe_plan(plan))
    print(f"({len(plan)} step(s); nothing was run)")
    return 0


def _cmd_run_task(args: argparse.Namespace, store: teams.TeamsStore) -> int:
    try:
        team = store.get_team(args.team)
    except teams.TeamError as exc:
        return _fail(str(exc))
    if team is None:
        return _fail(f"unknown team {args.team!r}")
    member_id = args.member or _default_member(team)
    if team.member(member_id) is None:
        return _fail(f"unknown member {member_id!r} in team {args.team!r}")

    if args.dry_run:
        return _dry_run(args, store, team, member_id, " ".join(args.task))

    try:
        result = store.run_task_plan(
            team.id, member_id, " ".join(args.task), max_steps=args.max_steps
        )
    except teams.TeamError as exc:
        return _fail(str(exc))
    _print_result(result, args.json)
    if not result.ok:
        print(f"error: {_human_result(result)}", file=sys.stderr)
        return 1
    return 0


def _add_json_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--json", action="store_true", help="machine-readable output")


def register(subparsers: argparse._SubParsersAction) -> None:
    """Add the ``teams`` command and its subcommands to the CLI parser."""
    parser = subparsers.add_parser(
        "teams",
        help="manage AI-agent teams and run team tasks (try: jarvis teams help)",
    )
    parser.add_argument(
        "--teams-config",
        default=None,
        help="teams YAML (default: $JARVIS_TEAMS_CONFIG or ~/.jarvis/teams.yaml)",
    )
    parser.add_argument(
        "--audit",
        default=None,
        help="audit JSONL (default: $JARVIS_TEAMS_AUDIT or ~/.jarvis/teams-audit.jsonl)",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="execution config for run-task (default: config/jarvis.yaml)",
    )
    sub = parser.add_subparsers(dest="teams_cmd", required=True)

    listing = sub.add_parser("list", help="list teams")
    _add_json_flags(listing)
    listing.set_defaults(func=_cmd_list)

    creating = sub.add_parser("create", help="create a team")
    creating.add_argument("name", help="team display name")
    creating.add_argument(
        "--action", action="append", default=[], metavar="ACTION",
        help=f"team-scoped allowlisted action (repeatable); enabled: {', '.join(agent.ALLOWED_BY_ID)}",
    )
    creating.add_argument(
        "--member", action="append", default=[], metavar="SPEC",
        help="member as id|name|role|actions[|prompt] (repeatable; one must be lead)",
    )
    creating.add_argument("--description", default="", help="optional team description")
    creating.add_argument("--id", default=None, help="explicit team id (default: slug of the name)")
    _add_json_flags(creating)
    creating.set_defaults(func=_cmd_create)

    showing = sub.add_parser("show", help="show one team")
    showing.add_argument("team")
    _add_json_flags(showing)
    showing.set_defaults(func=_cmd_show)

    adding = sub.add_parser("add-member", help="add a persona to a team")
    adding.add_argument("team")
    adding.add_argument("--member", required=True, metavar="SPEC", help="id|name|role|actions[|prompt]")
    adding.add_argument("--actor", default=None, help="lead id performing the change (default: first lead)")
    _add_json_flags(adding)
    adding.set_defaults(func=_cmd_add_member)

    removing = sub.add_parser("remove-member", help="remove a persona from a team")
    removing.add_argument("team")
    removing.add_argument("member")
    removing.add_argument("--actor", default=None, help="lead id performing the change (default: first lead)")
    removing.set_defaults(func=_cmd_remove_member)

    setting = sub.add_parser("set-role", help="change a member's role")
    setting.add_argument("team")
    setting.add_argument("member")
    setting.add_argument("role", choices=list(teams.ROLES))
    setting.add_argument("--actor", default=None, help="lead id performing the change (default: first lead)")
    setting.set_defaults(func=_cmd_set_role)

    running = sub.add_parser(
        "run-task", help="plan and run a team task as bounded allowlisted steps"
    )
    running.add_argument("team")
    running.add_argument("task", nargs="+", help="the task (quote it or pass the words separately)")
    running.add_argument("--member", default=None, help="member persona to act as (default: first lead)")
    running.add_argument(
        "--max-steps", type=int, default=MAX_PLAN_STEPS,
        choices=list(range(1, MAX_PLAN_STEPS + 1)),
        help=f"maximum plan steps (default: {MAX_PLAN_STEPS})",
    )
    running.add_argument("--dry-run", action="store_true", help="print the plan and run nothing")
    _add_json_flags(running)
    running.set_defaults(func=_cmd_run_task)

    sub.add_parser("help", help="show this help").set_defaults(func=lambda args, _store: _print_help())


def _print_help() -> int:
    print(HELP_TEXT)
    return 0


def run(args: argparse.Namespace) -> int:
    """Dispatch an already-parsed ``jarvis teams ...`` namespace."""
    handler = getattr(args, "func", None)
    if handler is None:
        print(HELP_TEXT, file=sys.stderr)
        return 2
    store = _build_store(args)
    return handler(args, store)