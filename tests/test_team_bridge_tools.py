"""Row 2475: the team tools - names, flags, config wiring and error strings.

The handlers are exercised through `build_team_tools` with a fake hub runner,
and the plugin path through `register_plugin_tools` with `subprocess.run`
patched, so no test ever calls the real hub.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from jarvis import team_bridge, tools
from jarvis.team_bridge import TeamBridge, build_team_tools, register_tools

ROSTER = ("arjun-fullstack", "anand-devops")

LEDGER = """\
| Row | Request | Project | Owner | State | Blocked on | Updated |
|-----|---------|---------|-------|-------|------------|---------|
| 2479 | Voice: capabilities + skill enable/disable tools | - | arjun-fullstack | **Not started** | - | 2026-12-18 |
| 2476 | UI+Team: team panel (roster/assign/status) | - | anand-devops | **Blocked** | waiting | 2026-12-17 |
"""


class Completed:
    def __init__(self, returncode=0, stdout="", stderr=""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


class FakeHub:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []
        self.last_reply = Completed()

    def __call__(self, argv, **kwargs):
        self.calls.append((list(argv), dict(kwargs)))
        reply = self.replies.pop(0) if self.replies else self.last_reply
        if isinstance(reply, BaseException):
            raise reply
        self.last_reply = reply
        return reply


@pytest.fixture(autouse=True)
def _no_ambient_config(monkeypatch, tmp_path):
    for name in ("JARVIS_TEAM_HUB", "JARVIS_TEAM_ROSTER", "JARVIS_TEAM_HUB_TIMEOUT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("JARVIS_TEAMS_CONFIG", str(tmp_path / "no-teams.yaml"))


@pytest.fixture
def hub(tmp_path):
    root = tmp_path / "hub"
    (root / ".agents" / "scripts").mkdir(parents=True)
    (root / ".agents" / "scripts" / "hub.py").write_text("# fake\n", encoding="utf-8")
    return root


def specs(hub: Path, *replies, **kwargs):
    fake = FakeHub(*replies)
    bridge = TeamBridge(hub, roster=list(ROSTER), runner=fake, **kwargs)
    return {spec.name: spec for spec in build_team_tools(bridge)}, fake


# ---------------------------------------------------------------------------
# names, flags, schemas
# ---------------------------------------------------------------------------


def test_three_tools_are_added_with_the_right_read_only_flags():
    registry = tools.ToolRegistry()
    register_tools(registry)

    assert set(registry.names()) == {"team_assign_task", "team_status", "team_tasks"}
    read_only = set(registry.read_only_view().names())
    assert read_only == {"team_status", "team_tasks"}  # the writer is never remote-safe
    assert "team_assign_task" not in read_only


def test_assignment_schema_has_no_model_settable_confirmation():
    registry = tools.ToolRegistry()
    register_tools(registry)
    spec = registry._specs["team_assign_task"]
    assert spec.parameters["required"] == ["agent", "task"]
    assert set(spec.parameters["properties"]) == {"agent", "task", "project"}
    assert "confirm" not in spec.parameters["properties"]
    assert spec.read_only is False


def test_team_bridge_is_a_default_plugin_provider():
    assert "jarvis.team_bridge:register_tools" in tools.DEFAULT_PLUGIN_PROVIDERS


def test_building_the_registry_registers_team_tools_and_calls_nothing(monkeypatch, hub):
    def bomb(*args, **kwargs):  # pragma: no cover - only on failure
        raise AssertionError("the hub was called while building the registry")

    monkeypatch.setattr(team_bridge.subprocess, "run", bomb)
    registry = tools.build_tool_registry(
        {"sandbox_dir": str(hub)}, app_cfg={"team_bridge": {"hub_path": str(hub), "roster": list(ROSTER)}}
    )
    assert {"team_assign_task", "team_status", "team_tasks"} <= set(registry.names())


# ---------------------------------------------------------------------------
# handlers through the tools
# ---------------------------------------------------------------------------


def test_assign_tool_returns_the_row_id(hub):
    built, fake = specs(hub, Completed(stdout="added row 2490\n"))
    text = built["team_assign_task"].handler(agent="arjun-fullstack", task="Fix the flicker")
    assert text == "row 2490: assigned to arjun-fullstack - Fix the flicker"
    assert fake.calls[0][0][2:6] == ["ledger", "add", "--owner", "arjun-fullstack"]


def test_assign_tool_passes_the_project(hub):
    built, fake = specs(hub, Completed(stdout="added row 2491\n"))
    built["team_assign_task"].handler(agent="anand-devops", task="Deploy", project="Social")
    assert "--project" in fake.calls[0][0] and "Social" in fake.calls[0][0]


def test_tool_errors_are_strings_not_exceptions(hub):
    built, fake = specs(hub)
    assert built["team_assign_task"].handler(agent="nobody", task="x").startswith("error: ")
    assert built["team_status"].handler(agent="nobody").startswith("error: ")
    assert built["team_tasks"].handler(agent="nobody").startswith("error: ")
    assert fake.calls == []


def test_status_and_tasks_tools_read_the_ledger(hub):
    built, fake = specs(hub, Completed(stdout=LEDGER), Completed(stdout=LEDGER))
    status = built["team_status"].handler(agent="arjun-fullstack")
    assert "arjun-fullstack: 1 open (1 not started)" in status
    listed = built["team_tasks"].handler()
    assert "#2476 [Blocked]" in listed
    for argv, kwargs in fake.calls:
        assert argv[2:4] == ["ledger", "show"]
        assert "shell" not in kwargs


def test_tasks_tool_forwards_the_limit(hub):
    built, fake = specs(hub, Completed(stdout=LEDGER))
    text = built["team_tasks"].handler(limit=-5)  # clamped to 1 row, never a crash
    assert "#2479" in text and "#2476" not in text
    assert "1 more" in text
    everything = built["team_tasks"].handler(limit=99)
    assert "#2479" in everything and "#2476" in everything
    assert fake.calls


def test_plugin_config_reaches_the_bridge(hub, monkeypatch):
    """register_plugin_tools -> register_tools -> TeamBridge(hub_path, roster, timeout)."""
    seen = []

    def fake_run(argv, **kwargs):
        seen.append((list(argv), dict(kwargs)))
        return Completed(stdout=LEDGER)

    monkeypatch.setattr(subprocess, "run", fake_run)
    registry = tools.ToolRegistry()
    registry.app_cfg = {
        "team_bridge": {
            "hub_path": str(hub),
            "roster": ["arjun-fullstack"],
            "timeout_s": 4,
        }
    }
    added = tools.register_plugin_tools(registry, "jarvis.team_bridge:register_tools")
    assert sorted(added) == ["team_assign_task", "team_status", "team_tasks"]

    text = registry.execute("team_status", {"agent": "arjun-fullstack"})
    assert text.startswith("arjun-fullstack: 1 open")
    argv, kwargs = seen[0]
    assert argv[1] == str(hub / ".agents" / "scripts" / "hub.py")
    assert kwargs["timeout"] == 4.0
    assert kwargs["cwd"] == str(hub)


def test_plugin_config_can_require_confirmation(hub):
    registry = tools.ToolRegistry()
    registry.app_cfg = {"team_bridge": {"hub_path": str(hub), "roster": ["arjun-fullstack"], "confirm_assign": True}}
    setattr(registry, "confirm", lambda action, detail: False)
    register_tools(registry, registry.app_cfg)
    text = registry.execute("team_assign_task", {"agent": "arjun-fullstack", "task": "Do it"})
    assert "did not approve" in text


def test_plugin_roster_is_validated_from_config(hub):
    registry = tools.ToolRegistry()
    registry.app_cfg = {"team_bridge": {"hub_path": str(hub), "roster": "arjun-fullstack"}}
    register_tools(registry, registry.app_cfg)
    text = registry.execute("team_assign_task", {"agent": "anand-devops", "task": "Do it"})
    assert text.startswith("error: ") and "not on the team roster" in text
