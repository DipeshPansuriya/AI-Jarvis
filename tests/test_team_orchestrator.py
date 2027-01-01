"""Bounded multi-step orchestration for team tasks.

The planner is pattern based and the executor is the existing allowlist: tests
replace ``agent.execute`` with a recorder so nothing touches the desktop, then
prove that plans run in order, that a denial/error stops the run, that the step
cap refuses before executing, and that single-clause requests keep the exact
single-step behavior (including the audit shape).
"""

from __future__ import annotations

import json

import pytest

from jarvis import agent, team_plan, teams

LEAD = {
    "id": "lead",
    "name": "Ops lead",
    "prompt": "You coordinate the ops crew.",
    "role": "lead",
    "actions": ["system_status", "open_url"],
}
READER = {
    "id": "reader",
    "name": "Reader",
    "prompt": "You read status.",
    "role": "member",
    "actions": ["system_status"],
}
VIEWER = {
    "id": "observer",
    "name": "Observer",
    "prompt": "You watch.",
    "role": "viewer",
    "actions": ["system_status", "open_url"],
}


def make_store(tmp_path):
    return teams.TeamsStore(
        config_path=tmp_path / "teams.yaml",
        audit_path=tmp_path / "audit.jsonl",
        execution_config_path=tmp_path / "config.yaml",
    )


@pytest.fixture
def store(tmp_path):
    return make_store(tmp_path)


def record(monkeypatch, *, fail_action=None, echo_url=False):
    """Replace agent.execute with a recorder; returns the call list."""
    calls: list[tuple[str, dict]] = []

    def fake(action_id, params=None, *, config_path="config/jarvis.yaml"):
        calls.append((action_id, dict(params or {})))
        if action_id == fail_action:
            return agent.Result(False, action_id, (), f"{action_id} failed on purpose")
        if echo_url and action_id == "open_url":
            return agent.Result(True, action_id, (f"Opened {params['url']}.",))
        return agent.Result(True, action_id, (f"ok {action_id}",))

    monkeypatch.setattr(teams.agent, "execute", fake)
    return calls


def audit_entries(store):
    return [json.loads(line) for line in store.audit_path.read_text().splitlines() if line]


def task_events(store, event=None):
    return [
        entry for entry in audit_entries(store)
        if entry["event"].startswith("task.") and (event is None or entry["event"] == event)
    ]


def test_plan_clauses_splits_semicolon_then_and_newline():
    assert team_plan.plan_clauses("show system status; open https://example.com") == (
        "show system status",
        "open https://example.com",
    )
    assert team_plan.plan_clauses("show system status then open https://example.com") == (
        "show system status",
        "open https://example.com",
    )
    assert team_plan.plan_clauses("show system status\nopen https://example.com") == (
        "show system status",
        "open https://example.com",
    )


def test_plan_clauses_does_not_split_semicolon_inside_url():
    clauses = team_plan.split_clauses("open https://example.com/?a=1;b=2; show system status")
    assert clauses == [
        "open https://example.com/?a=1;b=2",
        "show system status",
    ]
    assert team_plan.plan_clauses("open https://example.com/?a=1;b=2; show system status") == (
        "open https://example.com/?a=1;b=2",
        "show system status",
    )


def test_plan_clauses_single_request_is_not_a_plan():
    assert team_plan.plan_clauses("show system status") is None
    assert team_plan.plan_clauses("   ") is None


def test_plan_clauses_refuses_unplannable_or_denied_clauses():
    # A clause the router cannot act on, or a disabled intent, means the whole
    # request is not a plan; the caller must not run the first clause(s).
    assert team_plan.plan_clauses("show system status; dance") is None
    assert team_plan.plan_clauses("show system status; send an email to Bob") is None
    assert team_plan.plan_clauses("open https://example.com; dance") is None


def test_plan_clauses_allows_placeholders_but_enforces_the_cap():
    assert team_plan.plan_clauses("open https://a.example.com then open {prev_url}") == (
        "open https://a.example.com",
        "open {prev_url}",
    )
    with pytest.raises(team_plan.PlanTooLong) as excinfo:
        team_plan.plan_clauses("a; b; c; d")
    assert (excinfo.value.steps, excinfo.value.max_steps) == (4, 3)
    with pytest.raises(team_plan.PlanTooLong):
        team_plan.plan_clauses("a; b; c", max_steps=2)


def test_resolve_placeholders_feeds_the_previous_result():
    resolved = team_plan.resolve_placeholders(
        "open {prev_url}",
        prev_detail="Opened https://a.example.com and https://b.example.com.",
        prev_url="https://a.example.com",
    )
    assert resolved == "open https://a.example.com"
    assert team_plan.resolve_placeholders("say {prev}", prev_detail="x" * 500) == "say " + "x" * 200
    assert team_plan.first_url("nothing here") == ""


def test_two_steps_run_in_order_and_audit_each_step(store, monkeypatch):
    calls = record(monkeypatch)
    store.create_team(
        name="Ops", team_id="ops-crew",
        actions=["system_status", "open_url"], members=[LEAD],
    )

    result = store.run_task_plan(
        "ops-crew", "lead", "show system status; open https://example.com"
    )

    assert result.ok is True
    assert [step["action_id"] for step in result.steps] == ["system_status", "open_url"]
    assert [step["ok"] for step in result.steps] == [True, True]
    assert [call[0] for call in calls] == ["system_status", "open_url"]
    assert calls[1][1] == {"url": "https://example.com"}
    assert result.action_id == "open_url"
    assert "2/2 steps" in result.detail

    started = [entry for entry in task_events(store, "task.started")]
    executed = [entry for entry in task_events(store, "task.executed")]
    assert [entry["params"]["step"] for entry in started] == [1, 2]
    assert [entry["params"]["step"] for entry in executed] == [1, 2]
    assert all(entry["params"]["max_steps"] == 2 for entry in started + executed)
    assert {entry["outcome"] for entry in executed} == {"executed"}


def test_three_steps_is_the_maximum_and_four_is_refused_before_execution(store, monkeypatch):
    calls = record(monkeypatch)
    store.create_team(
        name="Ops", team_id="ops-crew",
        actions=["system_status"], members=[LEAD],
    )
    request = "show system status; show system status; show system status; show system status"

    result = store.run_task_plan("ops-crew", "lead", request)

    assert result.ok is False
    assert result.reason == "teams.task.plan_too_long"
    assert result.params == {"steps": 4, "max_steps": 3}
    assert calls == []
    denied = [entry for entry in task_events(store) if entry["event"] == "task.denied"]
    assert denied[-1]["params"] == {"steps": 4, "max_steps": 3}
    assert result.steps == ()

    # Exactly three is allowed.
    calls.clear()
    ok = store.run_task_plan(
        "ops-crew", "lead",
        "show system status; show system status; show system status",
    )
    assert ok.ok is True
    assert len(ok.steps) == 3
    assert len(calls) == 3


def test_max_steps_one_refuses_a_two_step_request(store, monkeypatch):
    calls = record(monkeypatch)
    store.create_team(
        name="Ops", team_id="ops-crew",
        actions=["system_status"], members=[LEAD],
    )
    result = store.run_task_plan(
        "ops-crew", "lead", "show system status; show system status", max_steps=1
    )
    assert result.reason == "teams.task.plan_too_long"
    assert calls == []


def test_stops_on_scope_denial_and_needs_all_steps(store, monkeypatch):
    calls = record(monkeypatch)
    store.create_team(
        name="Ops", team_id="ops-crew",
        actions=["system_status", "open_url"],
        members=[LEAD, READER],
    )

    result = store.run_task_plan(
        "ops-crew", "reader",
        "show system status; open https://example.com; open https://example.org",
    )

    assert result.ok is False
    assert result.reason == "teams.task.not_allowed"
    assert len(result.steps) == 2
    assert result.steps[1]["ok"] is False
    assert result.steps[1]["action_id"] == "open_url"
    # Step 1 ran, step 2 was denied, step 3 was never attempted.
    assert [call[0] for call in calls] == ["system_status"]
    assert "Stopped at step 2/3" in result.detail
    denied = [entry for entry in task_events(store) if entry["event"] == "task.denied"]
    assert denied[-1]["params"]["step"] == 2
    assert all(entry["params"].get("step") != 3 for entry in task_events(store))


def test_stops_on_action_failure(store, monkeypatch):
    calls = record(monkeypatch, fail_action="open_url")
    store.create_team(
        name="Ops", team_id="ops-crew",
        actions=["system_status", "open_url"], members=[LEAD],
    )

    result = store.run_task_plan(
        "ops-crew", "lead",
        "show system status; open https://bad.example.com; open https://third.example.com",
    )

    assert result.ok is False
    assert result.reason == "teams.task.step_failed"
    assert len(result.steps) == 2
    assert [call[0] for call in calls] == ["system_status", "open_url"]
    assert result.steps[-1]["ok"] is False


def test_chains_prev_url_from_the_previous_result(store, monkeypatch):
    calls = record(monkeypatch, echo_url=True)
    store.create_team(
        name="Ops", team_id="ops-crew",
        actions=["open_url"], members=[LEAD],
    )

    result = store.run_task_plan(
        "ops-crew", "lead", "open https://a.example.com then open {prev_url}"
    )

    assert result.ok is True
    assert len(result.steps) == 2
    assert result.steps[1]["resolved"] == "open https://a.example.com"
    assert [call[1]["url"] for call in calls] == [
        "https://a.example.com",
        "https://a.example.com",
    ]
    assert result.steps[1]["ok"] is True


def test_placeholder_without_a_previous_value_stops_before_executing(store, monkeypatch):
    calls = record(monkeypatch)
    store.create_team(
        name="Ops", team_id="ops-crew",
        actions=["system_status", "open_url"], members=[LEAD],
    )

    result = store.run_task_plan(
        "ops-crew", "lead", "show system status; open {prev_url}"
    )

    assert result.ok is False
    assert result.reason == "teams.task.step_failed"
    assert len(result.steps) == 2
    assert result.steps[1]["action_id"] == ""
    assert "produced no value" in result.steps[1]["detail"]
    assert [call[0] for call in calls] == ["system_status"]


def test_compound_request_with_a_non_allowlisted_step_is_refused_wholesale(store, monkeypatch):
    calls = record(monkeypatch)
    store.create_team(
        name="Ops", team_id="ops-crew",
        actions=["system_status"], members=[LEAD],
    )

    result = store.run_task_plan("ops-crew", "lead", "show system status; dance")

    assert result.ok is False
    assert result.reason == "teams.task.plan_invalid"
    assert calls == []
    assert result.steps == ()
    denied = [entry for entry in task_events(store) if entry["event"] == "task.denied"]
    assert denied[-1]["params"]["steps"] == 2


def test_single_clause_keeps_exact_single_step_behaviour(store, monkeypatch):
    calls = record(monkeypatch)
    store.create_team(
        name="Ops", team_id="ops-crew",
        actions=["system_status", "open_url"], members=[LEAD],
    )
    request = "show system status"

    single = store.run_task("ops-crew", "lead", request)
    calls.clear()
    planned = store.run_task_plan("ops-crew", "lead", request)

    assert planned.ok == single.ok
    assert planned.action_id == single.action_id
    assert planned.detail == single.detail
    assert planned.lines == single.lines
    assert planned.steps == ()
    assert [call[0] for call in calls] == ["system_status"]
    # No step keys on the audit: it is the single-step audit shape.
    for entry in task_events(store):
        assert "step" not in entry.get("params", {})


def test_single_step_denials_are_unchanged(store, monkeypatch):
    record(monkeypatch)
    store.create_team(
        name="Ops", team_id="ops-crew",
        actions=["system_status"], members=[LEAD],
    )

    denied = store.run_task_plan("ops-crew", "lead", "send an email to Bob")
    assert denied.ok is False
    assert denied.reason == "teams.task.denied"
    assert denied.params["reason"] == "agent.disabled.send_message"

    unknown = store.run_task_plan("ops-crew", "lead", "dance")
    assert unknown.reason == "teams.task.unknown"

    empty = store.run_task_plan("ops-crew", "lead", "   ")
    assert empty.reason == "teams.task.empty"


def test_multi_step_viewer_is_narrowed_to_read_actions(store, monkeypatch):
    calls = record(monkeypatch)
    store.create_team(
        name="Ops", team_id="ops-crew",
        actions=["system_status", "open_url"],
        members=[LEAD, VIEWER],
    )

    result = store.run_task_plan(
        "ops-crew", "observer",
        "show system status; open https://example.com; show system status",
    )

    assert result.ok is False
    assert result.reason == "teams.task.not_allowed"
    assert [call[0] for call in calls] == ["system_status"]
    assert result.steps[-1]["action_id"] == "open_url"


def test_unknown_team_or_member_never_executes(store, monkeypatch):
    calls = record(monkeypatch)
    store.create_team(
        name="Ops", team_id="ops-crew",
        actions=["system_status"], members=[LEAD],
    )

    assert store.run_task_plan("nope", "lead", "show system status; show system status").reason == (
        "teams.error.unknown_team"
    )
    assert store.run_task_plan("ops-crew", "ghost", "show system status; show system status").reason == (
        "teams.error.unknown_member"
    )
    assert calls == []


def test_run_task_plan_does_not_mutate_the_team(store, monkeypatch):
    record(monkeypatch)
    store.create_team(
        name="Ops", team_id="ops-crew",
        actions=["system_status"], members=[LEAD],
    )
    before = store.get_team("ops-crew")
    store.run_task_plan("ops-crew", "lead", "show system status; show system status")
    assert store.get_team("ops-crew") == before


def test_unwritable_audit_refuses_before_executing(store, monkeypatch):
    calls = record(monkeypatch)
    store.create_team(
        name="Ops", team_id="ops-crew",
        actions=["system_status"], members=[LEAD],
    )
    # An audit path that is a directory: every audit write fails, so nothing
    # may run (the single-step gate, applied per step).
    store.audit_path = store.audit_path.parent / "audit-is-dir"
    store.audit_path.mkdir()

    result = store.run_task_plan("ops-crew", "lead", "show system status; show system status")

    assert result.ok is False
    assert result.reason == "teams.error.audit"
    assert calls == []