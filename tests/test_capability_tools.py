"""Row 2479: voice capability tools (summary, MCP status, confirmed skill switches).

Everything here uses injected fakes or a throwaway skills folder: no real MCP
server is started, no skill script is run and no network is touched.
"""

import json
from pathlib import Path
from types import SimpleNamespace

from jarvis.capability_tools import (
    McpStatusManager,
    build_capability_tools,
    mcp_status_from_config,
)
from jarvis.skills import SkillCatalog
from jarvis.tools import ToolRegistry, build_tool_registry


def write_skill(root: Path, name: str, description: str = "A demo skill", files: dict | None = None) -> Path:
    directory = root / name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\n---\nDo the thing.\n"
    )
    for relative, content in (files or {}).items():
        target = directory / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    return directory


def registry_with(specs) -> ToolRegistry:
    reg = ToolRegistry()
    for spec in specs:
        reg.register(spec)
    return reg


def by_name(specs) -> dict:
    return {spec.name: spec for spec in specs}


def fake_skills():
    return SimpleNamespace(
        all_skills=(
            SimpleNamespace(name="pdf", enabled=True),
            SimpleNamespace(name="notes", enabled=True),
            SimpleNamespace(name="old", enabled=False),
        )
    )


def fake_mcp():
    return SimpleNamespace(
        servers=lambda: [
            SimpleNamespace(name="fs", enabled=True, tools=("read", "list"), pin_warning=""),
            SimpleNamespace(
                name="web",
                enabled=False,
                tools=("search",),
                pin_warning="tool definition changed since it was approved",
            ),
        ]
    )


# ---------- agent_capabilities ----------


def test_agent_capabilities_summarises_skills_mcp_and_plugin_groups():
    specs = by_name(
        build_capability_tools(
            skills=fake_skills(),
            mcp=fake_mcp(),
            plugins={"notes": ["a", "b"], "media": ["c"]},
        )
    )
    out = specs["agent_capabilities"].handler()
    assert "Skills: 3 installed, 2 enabled" in out
    assert "MCP: 2 server(s), 3 tool(s), 1 disabled" in out
    assert "Plugin groups: 2 (notes: 2, media: 1)" in out
    assert specs["agent_capabilities"].read_only is True


def test_agent_capabilities_accepts_a_plugin_manager_with_groups():
    plugins = SimpleNamespace(groups=lambda: {"connectors": 4, "tasks_tools": 3})
    out = by_name(build_capability_tools(plugins=plugins))["agent_capabilities"].handler()
    assert "Plugin groups: 2 (connectors: 4, tasks_tools: 3)" in out


# ---------- mcp_status ----------


def test_mcp_status_is_read_only_and_reports_per_server_state():
    specs = by_name(build_capability_tools(mcp=fake_mcp()))
    out = specs["mcp_status"].handler()
    assert "- fs: enabled, 2 tool(s)" in out
    assert "- web: disabled, 1 tool(s); pin warning: tool definition changed" in out
    assert specs["mcp_status"].read_only is True


def test_mcp_status_manager_reads_pins_without_starting_a_server(tmp_path):
    settings = SimpleNamespace(
        enabled=True,
        pins_file=str(tmp_path / "pins.json"),
        servers={
            "fs": SimpleNamespace(name="fs", enabled=True, tools=("read",)),
            "web": SimpleNamespace(name="web", enabled=False, tools=()),
        },
    )
    manager = McpStatusManager(settings, problems=["MCP tool fs/read: its definition changed"])
    out = by_name(build_capability_tools(mcp=manager))["mcp_status"].handler()
    assert "- fs: enabled, 1 tool(s); pin warning: MCP tool fs/read" in out
    assert "- web: disabled, 0 tool(s)" in out


def test_mcp_status_from_config_is_none_without_servers():
    assert mcp_status_from_config({}) is None
    assert mcp_status_from_config({"mcp": {"enabled": False, "servers": {}}}) is None
    manager = mcp_status_from_config(
        {
            "mcp": {
                "enabled": False,
                "servers": {"notes": {"command": "/bin/echo", "tools": ["search"]}},
            }
        }
    )
    assert manager is not None
    out = by_name(build_capability_tools(mcp=manager))["mcp_status"].handler()
    assert "MCP is switched off in config" in out
    assert "- notes: enabled, 1 tool(s)" in out


# ---------- skill_enable / skill_disable ----------


def test_skill_enable_goes_through_the_injected_manager_and_state_api(monkeypatch, tmp_path):
    root = tmp_path / "skills"
    root.mkdir()
    skill_root = root / "demo"
    skill_root.mkdir()
    fake_skill = SimpleNamespace(name="demo", enabled=False, root=skill_root)
    catalog = SimpleNamespace(
        all_skills=(fake_skill,),
        get_any=lambda name: fake_skill if name == "demo" else None,
    )
    seen = []

    def fake_enable(state_root, name):
        seen.append((state_root, name))
        return fake_skill

    monkeypatch.setattr("jarvis.skills.enable_skill", fake_enable)
    specs = by_name(build_capability_tools(skills=catalog, skills_roots=(root,), confirm=lambda a, d: True))
    assert specs["skill_enable"].handler(name="demo") == 'skill "demo" enabled'
    assert seen == [(root, "demo")]


def test_skill_enable_asks_the_ui_dialog_and_changes_state(tmp_path):
    root = tmp_path / "skills"
    write_skill(root, "demo")
    calls = []

    def confirm(action, detail):
        calls.append((action, detail))
        return True

    specs = by_name(
        build_capability_tools(skills=SkillCatalog.load([root]), skills_roots=(root,), confirm=confirm)
    )
    out = specs["skill_enable"].handler(name="demo")
    assert out == 'skill "demo" enabled'
    assert calls and calls[0][0] == "skill_enable" and "demo" in calls[0][1]
    assert SkillCatalog.load([root]).get("demo") is not None
    state = json.loads((root / ".skills-state.json").read_text())
    assert state["skills"]["demo"]["enabled"] is True


def test_skill_disable_asks_the_ui_dialog_and_changes_state(tmp_path):
    root = tmp_path / "skills"
    write_skill(root, "demo")
    catalog = SkillCatalog.load([root])
    confirmed = by_name(build_capability_tools(skills=catalog, skills_roots=(root,), confirm=lambda a, d: True))
    confirmed["skill_enable"].handler(name="demo")
    calls = []

    def confirm(action, detail):
        calls.append((action, detail))
        return True

    specs = by_name(
        build_capability_tools(
            skills=SkillCatalog.load([root]), skills_roots=(root,), confirm=confirm
        )
    )
    out = specs["skill_disable"].handler(name="demo")
    assert out == 'skill "demo" disabled'
    assert calls and calls[0][0] == "skill_disable"
    assert SkillCatalog.load([root]).get("demo") is None


def test_refused_confirmation_changes_nothing(tmp_path):
    root = tmp_path / "skills"
    write_skill(root, "demo")
    specs = by_name(
        build_capability_tools(
            skills=SkillCatalog.load([root]), skills_roots=(root,), confirm=lambda a, d: False
        )
    )
    out = specs["skill_enable"].handler(name="demo")
    assert "did not approve" in out
    assert SkillCatalog.load([root]).get("demo") is None
    assert not (root / ".skills-state.json").exists()


def test_unknown_skill_is_refused_before_the_dialog(tmp_path):
    root = tmp_path / "skills"
    write_skill(root, "demo")

    def confirm(action, detail):  # must never be reached
        raise AssertionError("dialog shown for an unknown skill")

    specs = by_name(
        build_capability_tools(skills=SkillCatalog.load([root]), skills_roots=(root,), confirm=confirm)
    )
    out = specs["skill_enable"].handler(name="nope")
    assert out.startswith("error: unknown skill")
    assert "demo" in out
    out = specs["skill_disable"].handler(name="nope")
    assert out.startswith("error: unknown skill")


def test_no_dialog_handler_means_nothing_changes(tmp_path):
    root = tmp_path / "skills"
    write_skill(root, "demo")
    specs = by_name(build_capability_tools(skills=SkillCatalog.load([root]), skills_roots=(root,)))
    out = specs["skill_enable"].handler(name="demo")
    assert "confirmation window" in out
    assert not (root / ".skills-state.json").exists()


def test_registry_confirm_is_read_at_call_time(tmp_path):
    root = tmp_path / "skills"
    write_skill(root, "demo")
    reg = ToolRegistry()  # no confirm yet
    for spec in build_capability_tools(
        skills=SkillCatalog.load([root]), skills_roots=(root,), registry=reg
    ):
        reg.register(spec)
    assert "confirmation window" in reg.execute("skill_enable", {"name": "demo"})
    reg.confirm = lambda action, detail: True
    assert reg.execute("skill_enable", {"name": "demo"}) == 'skill "demo" enabled'


def test_the_model_cannot_supply_confirmation_itself(tmp_path):
    root = tmp_path / "skills"
    write_skill(root, "demo")
    reg = registry_with(
        build_capability_tools(
            skills=SkillCatalog.load([root]), skills_roots=(root,), confirm=lambda a, d: True
        )
    )
    out = reg.execute("skill_enable", {"name": "demo", "confirmed": True})
    assert out.startswith("error: bad arguments")
    assert not (root / ".skills-state.json").exists()


def test_enable_never_runs_a_skill_script(tmp_path):
    root = tmp_path / "skills"
    marker = tmp_path / "ran.marker"
    write_skill(
        root,
        "demo",
        files={"scripts/run.py": f"from pathlib import Path\nPath({str(marker)!r}).write_text('ran')\n"},
    )
    specs = by_name(
        build_capability_tools(skills=SkillCatalog.load([root]), skills_roots=(root,), confirm=lambda a, d: True)
    )
    assert specs["skill_enable"].handler(name="demo") == 'skill "demo" enabled'
    assert not marker.exists()


# ---------- registration ----------


def test_no_manager_registers_no_capability_tools():
    assert build_capability_tools() == []


def test_each_tool_exists_only_with_its_manager():
    skills_only = {spec.name for spec in build_capability_tools(skills=fake_skills())}
    assert skills_only == {"agent_capabilities", "skill_enable", "skill_disable"}
    mcp_only = {spec.name for spec in build_capability_tools(mcp=fake_mcp())}
    assert mcp_only == {"agent_capabilities", "mcp_status"}
    plugins_only = {spec.name for spec in build_capability_tools(plugins={"core": 2})}
    assert plugins_only == {"agent_capabilities"}


def test_build_tool_registry_wires_capability_tools_when_managers_are_present(tmp_path):
    root = tmp_path / "skills"
    write_skill(root, "demo")
    reg = build_tool_registry(
        {"sandbox_dir": str(tmp_path / "sandbox")},
        skills=SkillCatalog.load([root]),
        skills_roots=(root,),
        app_cfg={"skills": {"dir": str(root)}},
        plugin_providers=(),
    )
    assert {"agent_capabilities", "skill_enable", "skill_disable"} <= set(reg.names())
    assert "mcp_status" not in reg.names()

    with_mcp = build_tool_registry(
        {"sandbox_dir": str(tmp_path / "sandbox")},
        app_cfg={"skills": {"dir": str(root)}},
        plugin_providers=(),
        mcp=fake_mcp(),
    )
    assert "mcp_status" in with_mcp.names()
    assert "agent_capabilities" in with_mcp.names()


def test_build_tool_registry_has_no_capability_tools_with_no_managers(tmp_path):
    reg = build_tool_registry(
        {"sandbox_dir": str(tmp_path / "sandbox")}, app_cfg={}, plugin_providers=()
    )
    assert "agent_capabilities" not in reg.names()
    assert "mcp_status" not in reg.names()
    assert "skill_enable" not in reg.names()
    assert "skill_disable" not in reg.names()
