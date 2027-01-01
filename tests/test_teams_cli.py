"""Tests for the `jarvis teams ...` CLI.

Drives the real argparse entry point (``jarvis.cli.main``) against temp
teams/audit files and a recorder in place of ``agent.execute``, so tests check
the actual command surface: output, exit codes, refusals and audit lines.
No desktop, no network, no real opens.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from jarvis import agent, cli, teams


CREATE_ARGS = (
    "create", "Ops crew",
    "--action", "system_status",
    "--action", "open_url",
    "--member", "lead|Ops lead|lead|system_status,open_url|You coordinate the crew.",
    "--member", "reader|Reader|member|system_status",
)


@pytest.fixture
def env(tmp_path, monkeypatch, capsys):
    teams_path = tmp_path / "teams.yaml"
    audit_path = tmp_path / "audit.jsonl"
    calls: list[tuple[str, dict]] = []

    def fake_execute(action_id, params=None, *, config_path="config/jarvis.yaml"):
        calls.append((action_id, dict(params or {})))
        if action_id == "open_url":
            return agent.Result(True, action_id, (f"Opened {params['url']}.",))
        return agent.Result(True, action_id, (f"ok {action_id}",))

    monkeypatch.setattr(teams.agent, "execute", fake_execute)

    def run(*args):
        rc = cli.main([
            "teams",
            "--teams-config", str(teams_path),
            "--audit", str(audit_path),
            *args,
        ])
        captured = capsys.readouterr()
        return rc, captured.out, captured.err

    def create():
        return run(*CREATE_ARGS)

    assert create()[0] == 0, create()
    return SimpleNamespace(run=run, calls=calls, teams=teams_path, audit=audit_path, create=create)


def audit_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def test_list_empty_prints_guidance(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(teams.agent, "execute", lambda *a, **k: agent.Result(True, a[0]))
    rc = cli.main([
        "teams",
        "--teams-config", str(tmp_path / "teams.yaml"),
        "--audit", str(tmp_path / "audit.jsonl"),
        "list",
    ])
    captured = capsys.readouterr()
    assert rc == 0
    assert "no teams yet" in captured.out


def test_create_then_list_json(env):
    rc, out, err = env.run("list", "--json")
    assert rc == 0, err
    payload = json.loads(out)
    assert payload["count"] == 1
    team = payload["teams"][0]
    assert team["id"] == "ops-crew"
    assert team["actions"] == ["system_status", "open_url"]
    assert [m["id"] for m in team["members"]] == ["lead", "reader"]
    assert team["members"][0]["effective_actions"] == ["open_url", "system_status"]
    # list does not dump personas
    assert "prompt" not in team["members"][0]

    rc, out, err = env.run("list")
    assert rc == 0
    assert "ops-crew" in out and "Ops crew" in out and "members=2" in out


def test_create_requires_actions_and_members(env):
    rc, out, err = env.run("create", "No actions", "--member", "lead|L|lead|system_status")
    assert rc == 2 and "at least one --action" in err

    rc, out, err = env.run("create", "No members", "--action", "system_status")
    assert rc == 2 and "--member" in err


def test_create_rejects_unknown_action_and_bad_spec(env):
    rc, out, err = env.run(
        "create", "Bad action", "--action", "delete_everything",
        "--member", "lead|L|lead|system_status",
    )
    assert rc == 1
    assert "unknown action" in err
    assert "Traceback" not in err

    rc, out, err = env.run(
        "create", "Bad spec", "--action", "system_status",
        "--member", "lead|L|lead",
    )
    assert rc == 2
    assert "id|name|role|actions" in err


def test_create_requires_a_lead_and_refuses_duplicate_ids(env):
    rc, out, err = env.run(
        "create", "No lead", "--action", "system_status",
        "--member", "reader|Reader|member|system_status",
    )
    assert rc == 1
    assert "at least one lead" in err

    rc, out, err = env.run(
        "create", "Duplicate", "--id", "ops-crew",
        "--action", "system_status",
        "--member", "lead|L|lead|system_status",
    )
    assert rc == 1 and "already exists" in err


def test_show_text_and_json(env):
    rc, out, err = env.run("show", "ops-crew")
    assert rc == 0, err
    assert "team: ops-crew" in out
    assert "lead" in out and "viewer" not in out
    assert "effective: open_url, system_status" in out
    assert "You coordinate the crew." in out  # persona shown in text

    rc, out, err = env.run("show", "ops-crew", "--json")
    assert rc == 0
    payload = json.loads(out)
    assert payload["id"] == "ops-crew"
    assert payload["members"][0]["prompt"] == "You coordinate the crew."
    assert payload["members"][1]["effective_actions"] == ["system_status"]

    rc, out, err = env.run("show", "nope")
    assert rc == 1 and "unknown team" in err


def test_add_member_set_role_and_remove(env):
    rc, out, err = env.run(
        "add-member", "ops-crew",
        "--member", "writer|Writer|member|open_url",
    )
    assert rc == 0, err
    assert "added writer" in out

    rc, out, err = env.run("set-role", "ops-crew", "writer", "viewer")
    assert rc == 0, err
    assert "is now viewer" in out

    rc, out, err = env.run("show", "ops-crew", "--json")
    member = {m["id"]: m for m in json.loads(out)["members"]}["writer"]
    assert member["role"] == "viewer"
    assert member["effective_actions"] == []  # viewer ∩ team, but open_url is a write

    rc, out, err = env.run("remove-member", "ops-crew", "writer")
    assert rc == 0, err
    assert "removed writer" in out
    rc, out, err = env.run("show", "ops-crew", "--json")
    assert "writer" not in json.dumps(json.loads(out))


def test_mutations_require_a_lead(env):
    rc, out, err = env.run(
        "add-member", "ops-crew",
        "--member", "x|X|member|system_status",
        "--actor", "reader",
    )
    assert rc == 1
    assert "Only the lead" in err

    rc, out, err = env.run("set-role", "ops-crew", "lead", "member", "--actor", "reader")
    assert rc == 1
    assert "Only the lead" in err


def test_last_lead_cannot_be_removed_or_demoted(env):
    rc, out, err = env.run("remove-member", "ops-crew", "lead")
    assert rc == 1
    assert "last lead" in err

    rc, out, err = env.run("set-role", "ops-crew", "lead", "member")
    assert rc == 1
    assert "last lead" in err


def test_run_task_single_step_is_audited_without_step_metadata(env):
    rc, out, err = env.run("run-task", "ops-crew", "show system status")
    assert rc == 0, err
    assert "ok system_status" in out
    assert "[" not in out  # no per-step lines for a single-step run

    entries = audit_lines(env.audit)
    task_entries = [entry for entry in entries if entry["event"].startswith("task.")]
    assert [entry["event"] for entry in task_entries] == ["task.started", "task.executed"]
    assert all("step" not in entry.get("params", {}) for entry in task_entries)
    assert task_entries[-1]["outcome"] == "executed"


def test_run_task_multi_step_happy_path(env):
    rc, out, err = env.run(
        "run-task", "ops-crew",
        "show system status; open https://example.com",
    )
    assert rc == 0, err
    assert "[1] ok   system_status" in out
    assert "[2] ok   open_url" in out
    assert env.calls == [("system_status", {}), ("open_url", {"url": "https://example.com"})]

    entries = [entry for entry in audit_lines(env.audit) if entry["event"].startswith("task.")]
    assert [entry["params"]["step"] for entry in entries if entry["event"] == "task.started"] == [1, 2]
    assert all(entry["params"]["max_steps"] == 2 for entry in entries)


def test_run_task_stops_on_denial_and_does_not_run_later_steps(env):
    rc, out, err = env.run(
        "run-task", "ops-crew", "--member", "reader",
        "show system status; open https://example.com; open https://example.org",
    )
    assert rc == 1
    assert "[1] ok   system_status" in out
    assert "[2] FAIL open_url" in out
    assert "[3]" not in out
    assert "outside the team/member scope" in err
    # Only the first step could run; the third was never attempted.
    assert [call[0] for call in env.calls] == ["system_status"]

    entries = [entry for entry in audit_lines(env.audit) if entry["event"].startswith("task.")]
    assert [entry["params"].get("step") for entry in entries if entry["event"] == "task.started"] == [1]
    denied = [entry for entry in entries if entry["event"] == "task.denied"]
    assert denied[-1]["params"]["step"] == 2


def test_run_task_refuses_too_many_steps_before_executing(env):
    rc, out, err = env.run(
        "run-task", "ops-crew",
        "show system status; show system status; show system status; show system status",
    )
    assert rc == 1
    assert "more steps than the maximum" in err
    assert env.calls == []
    entries = [entry for entry in audit_lines(env.audit) if entry["event"] == "task.denied"]
    assert entries[-1]["params"] == {"steps": 4, "max_steps": 3}


def test_run_task_refuses_a_compound_request_with_a_non_allowlisted_step(env):
    rc, out, err = env.run("run-task", "ops-crew", "show system status; dance")
    assert rc == 1
    assert "not an allowlisted action" in err
    assert env.calls == []


def test_run_task_unknown_team_and_member(env):
    rc, out, err = env.run("run-task", "nope", "show system status")
    assert rc == 1 and "unknown team" in err

    rc, out, err = env.run("run-task", "ops-crew", "--member", "ghost", "show system status")
    assert rc == 1 and "unknown member" in err
    assert env.calls == []


def test_run_task_dry_run_single_allowlisted_prints_no_plan(env):
    rc, out, err = env.run("run-task", "ops-crew", "show system status", "--dry-run")
    assert rc == 0, err
    assert "single-step (no plan): show system status" in out
    assert env.calls == []


@pytest.mark.parametrize("task,needle", [
    ("dance", "not an allowlisted action"),
    ("delete /tmp/x", "that action is not enabled"),
    ("buy a car", "that action is not enabled"),
])
def test_run_task_dry_run_single_denial_matches_real_run(env, task, needle):
    before = env.audit.read_text()
    rc, out, err = env.run("run-task", "ops-crew", task, "--dry-run")
    assert rc == 1, out
    assert needle in err
    assert "Traceback" not in err
    assert env.calls == []
    assert env.audit.read_text() == before  # dry-run leaves no audit trail


def test_run_task_dry_run_scope_denial_matches_real_run(env):
    before = env.audit.read_text()
    rc, out, err = env.run(
        "run-task", "ops-crew", "--member", "reader",
        "open https://example.com", "--dry-run",
    )
    assert rc == 1, out
    assert "outside the team/member scope" in err
    assert env.calls == []
    assert env.audit.read_text() == before


def test_run_task_dry_run_empty_task_is_refused(env):
    before = env.audit.read_text()
    rc, out, err = env.run("run-task", "ops-crew", "", "--dry-run")
    assert rc == 1, out
    assert "the task is empty" in err
    assert env.calls == []
    assert env.audit.read_text() == before  # dry-run leaves no audit trail


def test_run_task_dry_run_does_not_execute_or_audit(env):
    before = env.audit.read_text()
    rc, out, err = env.run("run-task", "ops-crew", "show system status", "--dry-run")
    assert rc == 0, err
    assert env.calls == []
    assert env.audit.read_text() == before

    rc, out, err = env.run(
        "run-task", "ops-crew",
        "show system status; open https://example.com", "--dry-run",
    )
    assert rc == 0, err
    assert "1. show system status" in out
    assert "2. open https://example.com" in out
    assert "nothing was run" in out
    assert env.calls == []
    assert env.audit.read_text() == before

    rc, out, err = env.run("run-task", "ops-crew", "show system status; dance", "--dry-run")
    assert rc == 1
    assert "not an allowlisted action" in err
    assert env.calls == []
    assert env.audit.read_text() == before


def test_run_task_json_output(env):
    rc, out, err = env.run(
        "run-task", "ops-crew",
        "show system status; open https://example.com", "--json",
    )
    assert rc == 0, err
    payload = json.loads(out)
    assert payload["ok"] is True
    assert [step["action_id"] for step in payload["steps"]] == ["system_status", "open_url"]
    assert payload["steps"][1]["resolved"] == "open https://example.com"


def test_run_task_max_steps_one_refuses_a_two_step_request(env):
    rc, out, err = env.run(
        "run-task", "ops-crew", "--max-steps", "1",
        "show system status; show system status",
    )
    assert rc == 1
    assert "more steps than the maximum" in err
    assert env.calls == []


def test_run_task_uses_the_lead_by_default(env):
    rc, out, err = env.run("run-task", "ops-crew", "show system status")
    assert rc == 0, err
    entries = [entry for entry in audit_lines(env.audit) if entry["event"] == "task.started"]
    assert entries[-1]["member_id"] == "lead"


@pytest.mark.parametrize(
    "args",
    [
        ("run-task", "nope", "show system status"),
        ("run-task", "ops-crew", "--member", "ghost", "show system status"),
        ("show", "nope"),
        ("remove-member", "ops-crew", "lead"),
        ("create", "Bad", "--action", "delete_everything", "--member", "lead|L|lead|system_status"),
    ],
)
def test_failure_paths_print_clean_errors_without_tracebacks(env, args):
    rc, out, err = env.run(*args)
    assert rc == 1
    assert err.startswith("error:")
    assert "Traceback" not in err
    assert out == "" or "Traceback" not in out


def test_help_subcommand_and_usage_exit(env):
    rc, out, err = env.run("help")
    assert rc == 0
    assert "run-task" in out and "--member" in out

    with pytest.raises(SystemExit) as excinfo:
        env.run("run-task", "ops-crew", "show system status", "--max-steps", "0")
    assert excinfo.value.code == 2


def test_help_flag_exits_zero(capsys):
    with pytest.raises(SystemExit) as excinfo:
        cli.main(["teams", "--help"])
    assert excinfo.value.code == 0
    assert "run-task" in capsys.readouterr().out