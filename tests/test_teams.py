"""Teams: crew validation, roles, scoped execution and audit.

The store is the security boundary here: tests drive it directly (no Qt) and
check that denied paths never execute an action and always leave an audit
line. ``agent.execute`` is replaced by a recorder so tests prove whether an
action ran without touching the desktop.
"""

from __future__ import annotations

import json

import pytest
import yaml

from jarvis import agent, teams


LEAD = {
    "id": "lead",
    "name": "Ops lead",
    "prompt": "You coordinate the ops crew and confirm before anything irreversible.",
    "role": "lead",
    "actions": ["system_status", "open_url"],
}

MEMBER = {
    "id": "researcher",
    "name": "Researcher",
    "prompt": "You research and summarise.",
    "role": "member",
    "actions": ["system_status"],
}

VIEWER = {
    "id": "observer",
    "name": "Observer",
    "prompt": "You watch and report.",
    "role": "viewer",
    "actions": ["system_status", "open_url"],
}


@pytest.fixture
def store(tmp_path):
    return teams.TeamsStore(
        config_path=tmp_path / "teams.yaml",
        audit_path=tmp_path / "audit.jsonl",
        execution_config_path=tmp_path / "config.yaml",
    )


def make_store(tmp_path):
    return teams.TeamsStore(
        config_path=tmp_path / "teams.yaml",
        audit_path=tmp_path / "audit.jsonl",
        execution_config_path=tmp_path / "config.yaml",
    )


def write_file(path, text):
    path.write_text(text, encoding="utf-8")


def base_yaml(teams_list):
    return yaml.safe_dump(
        {"version": 1, "teams": teams_list}, sort_keys=False, allow_unicode=True
    )


def audit_events(store):
    return [(entry["event"], entry["outcome"]) for entry in store.read_audit()]


def test_create_team_persists_and_reloads(store):
    created = store.create_team(
        name="Ops crew",
        actions=["system_status", "open_url"],
        members=[LEAD],
        description="Runs the daily ops checks",
    )
    assert created.id == "ops-crew"
    assert created.actions == ("system_status", "open_url")
    assert created.members[0].role == "lead"

    reloaded = make_store(store.config_path.parent)
    teams_list = reloaded.teams()
    assert [team.id for team in teams_list] == ["ops-crew"]
    assert teams_list[0].description == "Runs the daily ops checks"
    assert teams_list[0].effective_actions(reloaded.get_team("ops-crew").member("lead")) == {
        "system_status",
        "open_url",
    }

    raw = yaml.safe_load(store.config_path.read_text(encoding="utf-8"))
    assert raw["version"] == 1
    assert raw["teams"][0]["id"] == "ops-crew"
    assert raw["teams"][0]["members"][0]["prompt"].startswith("You coordinate")

    events = audit_events(store)
    assert ("team.created", "applied") in events
    entry = store.read_audit(1)[0]
    assert entry["team_id"] == "ops-crew"
    assert entry["actor_id"] == ""  # creation has no acting member yet


def test_create_team_generates_slug_id(store):
    created = store.create_team(
        name="Research  Crew!",
        actions=["system_status"],
        members=[LEAD],
    )
    assert created.id == "research-crew"


def test_create_team_without_lead_is_refused(store):
    before = store.config_path.exists()
    with pytest.raises(teams.TeamError, match="at least one lead"):
        store.create_team(
            name="No lead",
            actions=["system_status"],
            members=[VIEWER],
        )
    assert store.config_path.exists() == before
    assert store.teams() == []


def test_create_team_requires_a_member(store):
    with pytest.raises(teams.TeamError, match="at least one member"):
        store.create_team(name="Empty", actions=["system_status"], members=[])


@pytest.mark.parametrize(
    "actions",
    (
        ["delete_everything"],
        ["launch_app", "not_an_action"],
        "system_status",  # a string is not a list
        [1, 2],
    ),
)
def test_create_team_rejects_unknown_or_malformed_actions(store, actions):
    with pytest.raises(teams.TeamError):
        store.create_team(name="Bad", actions=actions, members=[LEAD])
    assert not store.config_path.exists()


@pytest.mark.parametrize(
    "name",
    ("", "   ", "x" * (teams.MAX_NAME + 1), "line\nbreak", "tab\there"),
)
def test_create_team_rejects_bad_names(store, name):
    with pytest.raises(teams.TeamError):
        store.create_team(name=name, actions=["system_status"], members=[LEAD])


@pytest.mark.parametrize("team_id", ("Bad Id", "-lead", "has.dot", "x" * 65))
def test_create_team_rejects_bad_ids(store, team_id):
    with pytest.raises(teams.TeamError):
        store.create_team(
            name="Bad id",
            team_id=team_id,
            actions=["system_status"],
            members=[LEAD],
        )


def test_duplicate_team_id_is_refused(store):
    store.create_team(name="One", actions=["system_status"], members=[LEAD], team_id="ops")
    with pytest.raises(teams.TeamError, match="already exists"):
        store.create_team(
            name="Two",
            team_id="ops",
            actions=["system_status"],
            members=[LEAD],
        )
    assert [team.id for team in store.teams()] == ["ops"]


def test_member_duplicate_id_and_unknown_action_are_refused(store):
    store.create_team(name="Ops", team_id="ops-crew", actions=["system_status"], members=[LEAD])
    with pytest.raises(teams.TeamError, match="already in"):
        store.add_member(
            "ops-crew",
            {**LEAD, "name": "Second lead"},
            actor_id="lead",
        )
    with pytest.raises(teams.TeamError, match="unknown action"):
        store.add_member(
            "ops-crew",
            {**MEMBER, "actions": ["system_status", "buy"]},
            actor_id="lead",
        )


def test_only_lead_can_change_the_team(store):
    store.create_team(name="Ops", team_id="ops-crew", actions=["system_status"], members=[LEAD])
    store.add_member("ops-crew", MEMBER, actor_id="lead")

    for call in (
        lambda: store.add_member("ops-crew", VIEWER, actor_id="researcher"),
        lambda: store.remove_member("ops-crew", "researcher", actor_id="researcher"),
        lambda: store.set_member_role("ops-crew", "researcher", "lead", actor_id="researcher"),
        lambda: store.update_team("ops-crew", actor_id="researcher", name="Hacked"),
        lambda: store.delete_team("ops-crew", actor_id="researcher"),
        lambda: store.update_team("ops-crew", actor_id="observer", name="Hacked"),
    ):
        with pytest.raises(teams.TeamError, match="lead"):
            call()

    team = store.get_team("ops-crew")
    assert team.name == "Ops"
    assert [member.id for member in team.members] == ["lead", "researcher"]


def test_last_lead_cannot_be_removed_or_demoted(store):
    store.create_team(name="Solo", actions=["system_status"], members=[LEAD])
    with pytest.raises(teams.TeamError, match="last lead"):
        store.remove_member("solo", "lead", actor_id="lead")
    with pytest.raises(teams.TeamError, match="last lead"):
        store.set_member_role("solo", "lead", "member", actor_id="lead")
    with pytest.raises(teams.TeamError, match="last lead"):
        store.set_member_role("solo", "lead", "viewer", actor_id="lead")

    # With a second lead, demotion is allowed.
    store.add_member("solo", {**LEAD, "id": "second", "name": "Second lead"}, actor_id="lead")
    updated = store.set_member_role("solo", "lead", "member", actor_id="lead")
    assert updated.member("lead").role == "member"
    assert updated.member("second").role == "lead"


def test_update_team_and_delete_require_lead_and_apply(store):
    store.create_team(name="Ops", team_id="ops-crew", actions=["system_status"], members=[LEAD])
    updated = store.update_team(
        "ops-crew", actor_id="lead", name="Ops 2", actions=["system_status", "open_file"]
    )
    assert updated.name == "Ops 2"
    assert updated.actions == ("system_status", "open_file")
    assert ("team.updated", "applied") in audit_events(store)

    store.delete_team("ops-crew", actor_id="lead")
    assert store.teams() == []
    assert ("team.deleted", "applied") in audit_events(store)


def test_unknown_team_and_member_never_execute(store, monkeypatch):
    calls = []
    monkeypatch.setattr(
        teams.agent, "execute", lambda *a, **k: calls.append((a, k)) or agent.Result(True, a[0])
    )

    result = store.run_task("missing", "lead", "show system status")
    assert result.ok is False
    assert result.reason == "teams.error.unknown_team"

    store.create_team(name="Ops", team_id="ops-crew", actions=["system_status"], members=[LEAD])
    result = store.run_task("ops-crew", "ghost", "show system status")
    assert result.ok is False
    assert result.reason == "teams.error.unknown_member"

    assert calls == []
    denied = [entry for entry in store.read_audit() if entry["event"] == "task.denied"]
    assert {entry["team_id"] for entry in denied} == {"missing", "ops-crew"}


def test_run_task_executes_and_audits(store, monkeypatch):
    calls = []

    def fake_execute(action_id, params=None, *, config_path="config/jarvis.yaml"):
        calls.append((action_id, dict(params or {}), config_path))
        return agent.Result(True, action_id, ("line one", "line two"))

    monkeypatch.setattr(teams.agent, "execute", fake_execute)
    store.create_team(name="Ops", team_id="ops-crew", actions=["system_status"], members=[LEAD])

    result = store.run_task("ops-crew", "lead", "show system status")
    assert result.ok is True
    assert result.action_id == "system_status"
    assert result.role == "lead"
    assert result.lines == ("line one", "line two")
    assert calls == [("system_status", {}, str(store.execution_config_path))]

    entries = store.read_audit()
    assert [entry["event"] for entry in entries][-2:] == ["task.started", "task.executed"]
    started, executed = entries[-2:]
    assert started["outcome"] == "started"
    assert started["team_id"] == "ops-crew"
    assert started["member_id"] == "lead"
    assert started["action_id"] == "system_status"
    assert "show system status" in started["detail"]
    assert executed["outcome"] == "executed"
    assert executed["action_id"] == "system_status"


def test_run_task_action_failure_is_audited_not_raised(store, monkeypatch):
    def failing_execute(action_id, params=None, *, config_path="config/jarvis.yaml"):
        return agent.Result(False, action_id, (), "no such app")

    monkeypatch.setattr(teams.agent, "execute", failing_execute)
    store.create_team(
        name="Ops",
        team_id="ops-crew",
        actions=["launch_app"],
        members=[{**LEAD, "actions": ["launch_app"]}],
    )

    result = store.run_task("ops-crew", "lead", "open Safari")
    assert result.ok is False
    assert result.action_id == "launch_app"
    assert "no such app" in result.detail
    assert store.read_audit()[-1]["outcome"] == "failed"


def test_scope_is_intersection_of_team_and_member(store, monkeypatch):
    calls = []
    monkeypatch.setattr(
        teams.agent,
        "execute",
        lambda *a, **k: calls.append(a) or agent.Result(True, a[0]),
    )
    store.create_team(
        name="Ops", team_id="ops-crew", actions=["system_status", "open_url"],
        members=[LEAD, MEMBER],
    )

    # Team has open_url but the member does not -> denied.
    denied = store.run_task("ops-crew", "researcher", "open https://example.com")
    assert denied.ok is False
    assert denied.reason == "teams.task.not_allowed"
    assert denied.params["action"] == "open_url"

    # Member has open_url but the team does not -> denied (rebuild the team).
    store.update_team("ops-crew", actor_id="lead", actions=["system_status"])
    denied = store.run_task("ops-crew", "researcher", "open https://example.com")
    assert denied.reason == "teams.task.not_allowed"

    # The lead has both and the team has both -> allowed.
    store.update_team("ops-crew", actor_id="lead", actions=["system_status", "open_url"])
    ok = store.run_task("ops-crew", "lead", "open https://example.com")
    assert ok.ok is True
    assert len(calls) == 1


def test_viewer_is_read_only(store, monkeypatch):
    monkeypatch.setattr(
        teams.agent,
        "execute",
        lambda *a, **k: agent.Result(True, a[0], ("status ok",)),
    )
    store.create_team(
        name="Ops",
        team_id="ops-crew",
        actions=["system_status", "open_url"],
        members=[LEAD, VIEWER],
    )

    # The viewer may read, but a write action is refused even though its own
    # allowlist includes open_url: the role narrows the scope.
    denied = store.run_task("ops-crew", "observer", "open https://example.com")
    assert denied.ok is False
    assert denied.reason == "teams.task.not_allowed"
    assert denied.params["action"] == "open_url"

    ok = store.run_task("ops-crew", "observer", "show system status")
    assert ok.ok is True
    assert ok.action_id == "system_status"

    # Pure helper: a viewer with a write action in its own list is still narrowed.
    viewer = teams.TeamMember(
        id="w", name="W", prompt="p", role="viewer", actions=("launch_app",)
    )
    team = store.get_team("ops-crew")
    assert "launch_app" not in team.effective_actions(viewer)


def test_run_task_denied_and_unknown_intents_never_execute(store, monkeypatch):
    calls = []
    monkeypatch.setattr(
        teams.agent,
        "execute",
        lambda *a, **k: calls.append(a) or agent.Result(True, a[0]),
    )
    store.create_team(name="Ops", team_id="ops-crew", actions=["system_status", "open_url"], members=[LEAD])

    denied = store.run_task("ops-crew", "lead", "send an email to Bob")
    assert denied.ok is False
    assert denied.reason == "teams.task.denied"
    assert denied.params["reason"] == "agent.disabled.send_message"

    unknown = store.run_task("ops-crew", "lead", "dance")
    assert unknown.ok is False
    assert unknown.reason == "teams.task.unknown"

    empty = store.run_task("ops-crew", "lead", "   ")
    assert empty.reason == "teams.task.empty"

    assert calls == []
    assert all(
        entry["event"] == "task.denied" for entry in store.read_audit() if entry["event"].startswith("task.")
    )


def test_run_task_invalid_target_is_not_executed(store, monkeypatch):
    calls = []
    monkeypatch.setattr(
        teams.agent,
        "execute",
        lambda *a, **k: calls.append(a) or agent.Result(True, a[0]),
    )
    store.create_team(
        name="Ops",
        team_id="ops-crew",
        actions=["open_file"],
        members=[{**LEAD, "actions": ["open_file"]}],
    )
    result = store.run_task("ops-crew", "lead", "open /no/such/file.txt")
    assert result.ok is False
    assert result.reason == "teams.task.invalid_target"
    assert calls == []


def test_run_task_refuses_when_audit_log_is_not_writable(store, monkeypatch):
    monkeypatch.setattr(
        teams.agent,
        "execute",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not run")),
    )
    store.create_team(name="Ops", team_id="ops-crew", actions=["system_status"], members=[LEAD])
    # Point the audit at a directory: every append fails, so the task must
    # refuse before executing.
    store.audit_path = store.audit_path.parent
    result = store.run_task("ops-crew", "lead", "show system status")
    assert result.ok is False
    assert result.reason == "teams.error.audit"
    assert result.audit_error


def test_corrupt_or_invalid_teams_file_fails_closed(tmp_path, monkeypatch):
    store = make_store(tmp_path)
    write_file(store.config_path, "teams: [\n  this: is: not: valid\n")
    with pytest.raises(teams.TeamsConfigError):
        store.teams()

    write_file(
        store.config_path,
        base_yaml(
            [
                {
                    "id": "ops",
                    "name": "Ops",
                    "actions": ["system_status"],
                    "members": [LEAD],
                }
            ]
        ),
    )
    # valid baseline
    assert [team.id for team in store.teams()] == ["ops"]

    write_file(
        store.config_path,
        base_yaml(
            [
                {
                    "id": "ops",
                    "name": "Ops",
                    "actions": ["system_status"],
                    "members": [{**LEAD, "actions": ["teleport"]}],
                }
            ]
        ),
    )
    with pytest.raises(teams.TeamsConfigError, match="unknown action"):
        store.teams()

    write_file(
        store.config_path,
        base_yaml(
            [
                {
                    "id": "ops",
                    "name": "Ops",
                    "actions": ["system_status"],
                    "members": [{**LEAD, "role": "admin"}],
                }
            ]
        ),
    )
    with pytest.raises(teams.TeamsConfigError, match="role"):
        store.teams()

    write_file(
        store.config_path,
        base_yaml(
            [
                {
                    "id": "ops",
                    "name": "Ops",
                    "actions": ["system_status"],
                    "members": [LEAD],
                    "extra": True,
                }
            ]
        ),
    )
    with pytest.raises(teams.TeamsConfigError, match="unknown key"):
        store.teams()

    # A task against an unreadable file is denied, not executed.
    calls = []
    monkeypatch.setattr(
        teams.agent,
        "execute",
        lambda *a, **k: calls.append(a) or agent.Result(True, a[0]),
    )
    result = store.run_task("ops", "lead", "show system status")
    assert result.ok is False
    assert result.reason == "teams.error.file"
    assert calls == []


def test_audit_lines_are_jsonl_and_have_required_fields(store, monkeypatch):
    monkeypatch.setattr(
        teams.agent,
        "execute",
        lambda *a, **k: agent.Result(True, a[0], ("done",)),
    )
    store.create_team(name="Ops", team_id="ops-crew", actions=["system_status"], members=[LEAD])
    store.run_task("ops-crew", "lead", "show system status")

    lines = [line for line in store.audit_path.read_text(encoding="utf-8").splitlines() if line]
    assert len(lines) >= 3
    required = {"ts", "event", "team_id", "member_id", "actor_id", "action_id", "outcome", "detail"}
    for line in lines:
        entry = json.loads(line)
        assert required <= set(entry)
        assert entry["ts"].endswith("+00:00") or entry["ts"].startswith("20")
    # Persona prompts are not written to the audit.
    assert "You coordinate the ops crew" not in store.audit_path.read_text(encoding="utf-8")


def test_teams_file_is_private_and_atomic_replace(store):
    store.create_team(name="Ops", team_id="ops-crew", actions=["system_status"], members=[LEAD])
    mode = store.config_path.stat().st_mode & 0o777
    assert mode == 0o600
    # No temp file is left behind.
    assert not list(store.config_path.parent.glob(".teams-*"))


def test_read_audit_skips_malformed_lines(store):
    store.audit_path.write_text(
        '{"event": "team.created", "outcome": "applied"}\nnot json\n'
        '{"event": "task.denied", "outcome": "denied"}\n',
        encoding="utf-8",
    )
    entries = store.read_audit(10)
    assert [entry["event"] for entry in entries] == ["team.created", "task.denied"]

def test_mutation_rolls_back_when_the_audit_write_fails(store, monkeypatch):
    monkeypatch.setattr(
        teams.agent, "execute", lambda *a, **k: agent.Result(True, a[0])
    )
    store.create_team(
        name="Ops", team_id="ops-crew", actions=["system_status"], members=[LEAD]
    )
    before = store.config_path.read_text(encoding="utf-8")

    # Make the audit unwritable after the teams file was written: the mutation
    # must be refused and the previous teams file restored.
    store.audit_path = store.audit_path.parent
    with pytest.raises(teams.TeamError, match="rolled back"):
        store.add_member("ops-crew", MEMBER, actor_id="lead")

    assert store.config_path.read_text(encoding="utf-8") == before
    assert [member.id for member in store.get_team("ops-crew").members] == ["lead"]
