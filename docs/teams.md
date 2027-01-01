# AI-Agent Teams

Teams group AI agent personas into a crew with a shared action scope and
roles. A team is a set of members; each member is an AI agent profile with a
name, a persona prompt and its own allowlist of actions. A task runs *as* one
member and may only use actions that are allowed by both the team and that
member (viewers are additionally limited to read-only actions).

This is a local, single-user feature. There is no login, no accounts and no
permissions for human users — see [Limitations](#limitations).

## Data locations

| What | Default path | Override |
| --- | --- | --- |
| Teams (personas, roles, scopes) | `~/.jarvis/teams.yaml` | `JARVIS_TEAMS_CONFIG` |
| Append-only audit log | `~/.jarvis/teams-audit.jsonl` | `JARVIS_TEAMS_AUDIT` |

Both are plain text outside the tracked repository. The teams file is written
mode `0600` via a temp file + `os.replace`; the audit is appended with
`O_APPEND`. Nothing here is a secret: prompts and scopes are configuration, not
credentials. Do not put API keys or passwords in either file.

They are deliberately a separate file from the settings override
(`~/.jarvis/config.yaml`), so Settings → *Reset every override* does not delete
teams or their audit log.

Example (`~/.jarvis/teams.yaml`):

```yaml
version: 1
teams:
  - id: ops-crew
    name: Ops crew
    description: Runs the daily ops checks
    actions: [system_status, open_url]
    members:
      - id: lead
        name: Ops lead
        prompt: You coordinate the crew and confirm before anything irreversible.
        role: lead
        actions: [system_status, open_url]
      - id: researcher
        name: Researcher
        prompt: You research and summarise.
        role: member
        actions: [system_status]
```

The file is validated on every load. An unknown action id, an unknown role, a
duplicate member id, a team with no lead, or a YAML syntax error makes the
whole file unreadable (`TeamsConfigError`) rather than silently dropping
entries — fail closed.

## Roles and scope

| Role | Can run | Can change the team |
| --- | --- | --- |
| `lead` | every action in the team ∩ the lead's own list | yes (edit, add/remove members, change roles, delete) |
| `member` | every action in the team ∩ the member's own list | no |
| `viewer` | only `read_only` actions in the team ∩ the member's list | no |

* The effective scope is always the **intersection** of the team's action list
  and the member's action list. Widening one side alone does not widen the
  other.
* `viewer` is read-only even if its own list contains a write action
  (`launch_app`, `open_url`, `open_file` are writes; `system_status`,
  `calendar_today`, `email_unread` are read-only).
* A team must keep at least one lead. Removing or demoting the last lead is
  refused, so a team cannot lock itself out of administration.
* Every mutation requires the acting member to be a lead. In the UI the
  "Act as" selector picks which persona acts; there is no separate login.

## Running a task

`TeamsStore.run_task(team_id, member_id, request)` routes the request through
the same router as the AI Agent page (`jarvis.agent.route`), checks the target
the same way, then executes it with `jarvis.agent.execute`. Nothing new is
executed: teams add scoping and audit, not new capabilities. An unrecognised
request, a "not enabled" intent (send/buy/change permissions/delete) or an
action outside the scope produces a denied result and an audit entry — never
an execution.

The persona prompt is stored with the member; execution stays deterministic
(the allowlist decides, not the prompt). For multi-step requests,
`TeamsStore.run_task_plan(team_id, member_id, request, max_steps=3)` splits
the request into clauses on `;`, newlines and the word `then`, keeps only a
plan whose every clause is an allowlisted action with a valid target, and runs
the clauses in order through the same scope/target/audit gates. Defaults to
3 steps (a per-call maximum, never more); a denial or an action failure stops
the run and the remaining steps are not attempted. `{prev}` and `{prev_url}`
in a clause are replaced with the previous step's detail / first URL before
routing. A single-clause request takes the exact single-step path above; a
compound request with a clause the allowlist cannot act on is refused whole,
so nothing half-runs. Planning is pattern-based and local — no model call, no
new actions, no arbitrary code. The prompt does not decide anything.

Audit entries are JSON Lines, one object per line, UTC timestamps:

```json
{"action_id": "system_status", "actor_id": "lead", "detail": "show system status", "event": "task.started", "member_id": "lead", "outcome": "started", "team_id": "ops-crew", "ts": "2026-12-15T18:46:00+00:00"}
{"action_id": "system_status", "actor_id": "lead", "detail": "uptime: ...", "event": "task.executed", "member_id": "lead", "outcome": "executed", "team_id": "ops-crew", "ts": "2026-12-15T18:46:00+00:00"}
```

Events: `team.created`, `team.updated`, `team.deleted`, `member.added`,
`member.removed`, `member.role_changed`, `task.started`, `task.executed`
(outcome `executed`/`failed`), and `task.denied` (unknown team/member, out of
scope, not-enabled intent, unroutable request, invalid target). If the audit
log cannot be written, a task is refused before executing, and a team mutation
is rolled back, so nothing runs or changes unlogged.

## Command line

`jarvis teams ...` reads and writes the same store and runs through the same
gates as the Teams panel:

```
jarvis teams list [--json]
jarvis teams create <name> --action A [--action ...]
                --member id|name|role|actions[|prompt] [--member ...]
                [--description TEXT] [--id ID] [--json]
jarvis teams show <team> [--json]
jarvis teams add-member <team> --member SPEC [--actor ID]
jarvis teams remove-member <team> <member> [--actor ID]
jarvis teams set-role <team> <member> <lead|member|viewer> [--actor ID]
jarvis teams run-task <team> <task> [--member ID] [--max-steps N]
                [--dry-run] [--json]
jarvis teams help
```

`--teams-config` and `--audit` go before the command (or set
`JARVIS_TEAMS_CONFIG` / `JARVIS_TEAMS_AUDIT`); `--config` sets the execution
config for `run-task` (default `config/jarvis.yaml`). A member spec is
`id|name|role|actions[|prompt]`, e.g.
`--member "lead|Ops lead|lead|system_status,open_url|You coordinate the crew."`;
the prompt defaults to a generated persona. Mutations default to acting as the
first lead — pass `--actor` to name another lead; the last lead cannot be
removed or demoted. `run-task` prints one `[n] ok|FAIL action: detail` line
per step, stops at the first denial/failure, exits 0 on success, 1 when
refused/failed (with a one-line `error:` on stderr) and 2 on usage.
`--dry-run` prints the plan without executing; `--json` prints the result
including the per-step list. Nothing here prints secrets: prompts and scopes
are local config, not credentials.

## Python use

```python
from jarvis import teams

store = teams.TeamsStore()  # ~/.jarvis/teams.yaml + ~/.jarvis/teams-audit.jsonl
team = store.create_team(
    name="Ops crew",
    actions=["system_status", "open_url"],
    members=[{
        "id": "lead",
        "name": "Ops lead",
        "prompt": "You coordinate the crew.",
        "role": "lead",
        "actions": ["system_status", "open_url"],
    }],
)
result = store.run_task(team.id, "lead", "show system status")
print(result.ok, result.action_id, result.detail)
print(store.read_audit(10))
```

`TeamsStore(config_path=..., audit_path=..., execution_config_path=...)` points
the store elsewhere (tests use tmp files). `run_task` never raises for an
unknown team/member or a denied action: it returns a `TaskResult` with
`ok=False` and an i18n `reason` key.

## Limitations (deliberate, documented)

* **Single-user, no human authentication.** There is no login, no accounts, no
  per-human roles and no permissions for human users. Anyone who can run or
  open the app is the user. Roles constrain the AI persona that acts, not
  people, and they are not a security boundary around the machine: a process
  that can write `~/.jarvis/teams.yaml` can change scopes directly.
* **No multi-tenancy or provisioning.** Teams are local configuration; there
  is no server, no sync and no per-device rollout.
* **Planning is pattern-based, not LLM-driven.** A plan is only a sequence
  of requests the existing router can handle (default max 3 steps). There is
  no model call, no invented action and no arbitrary code; the persona prompt
  is stored but does not drive execution. A single-clause request runs as one
  step exactly as before; a compound request with a clause the allowlist
  cannot act on is refused whole rather than partially executed.
  `{prev}`/`{prev_url}` is the only data flow between steps.
* **No approvals workflow beyond the existing agent gate.** Team tasks do not
  add a second confirmation UI; execution still goes through the same
  allowlisted action set, and writes are limited to the actions that exist
  (launch/open/status/calendar/mail-count).
* **Audit is local and hash-chained.** Appends are append-only by convention
  and each new line carries the hash of the previous line plus its own hash
  (`tests/test_audit_chain.py`); `jarvis audit verify` reports the first
  broken line. Logs written before chaining still read and verify as legacy.
  There is no remote anchor, so replacing the whole file with a self-built
  chain is not detectable.

## Tests

`tests/test_teams.py` covers creation/validation, slug ids, duplicate ids,
last-lead protection, role gating, scope intersection (both directions), viewer
read-only, denied/unknown intents, invalid targets, audit failure refusing
execution, corrupt/invalid files, audit JSONL shape and file permissions.
`tests/test_team_orchestrator.py` covers plan splitting (including semicolons
inside URLs), the 3-step cap, ordering, chaining `{prev_url}`, stopping on a
scope denial or an action failure, the placeholder-without-value stop, wholesale
refusal of a compound request with a non-allowlisted step, the exact
single-step regression and audit-per-step entries.
`tests/test_teams_cli.py` drives `jarvis.cli.main` for every subcommand:
create/list/show/add-member/remove-member/set-role/run-task, exit codes 0/1/2,
lead-only mutations, last-lead protection, dry-run, JSON output, clean errors
without tracebacks, and audit entries per step.
`tests/test_desktop_qt.py` covers the Teams panel (empty state, add member,
run task, role-gated buttons, delete confirmation) and the create/edit dialog
validation, plus the existing AI Agent page tests.