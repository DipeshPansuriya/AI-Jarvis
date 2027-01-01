"""Row 2363 H1: tool plugin hook (register_plugin_tools) and read-only view."""

import sys
import types

import pytest

from jarvis.tools import ToolRegistry, ToolSpec, build_tool_registry, register_plugin_tools


def _spec(name, read_only=False, result="ok"):
    return ToolSpec(
        name=name, description="d", parameters={"type": "object", "properties": {}},
        handler=lambda: result, read_only=read_only,
    )


def test_callable_provider_registers_tools_and_names_are_returned():
    reg = ToolRegistry()
    added = register_plugin_tools(reg, lambda r: [r.register(_spec("p1")), r.register(_spec("p2"))] and None)
    assert added == ["p1", "p2"]
    assert reg.names() == ["p1", "p2"]


def test_string_provider_is_imported_lazily(monkeypatch):
    mod = types.ModuleType("fake_h2_connectors")
    mod.register_tools = lambda registry: registry.register(_spec("conn_tool"))
    monkeypatch.setitem(sys.modules, "fake_h2_connectors", mod)
    reg = ToolRegistry()
    assert register_plugin_tools(reg, "fake_h2_connectors:register_tools") == ["conn_tool"]


def test_missing_module_or_function_is_tolerated():
    reg = ToolRegistry()
    assert register_plugin_tools(reg, "no_such_module_zzz:register_tools") == []
    assert register_plugin_tools(reg, "jarvis.tools:no_such_function_zzz") == []
    assert register_plugin_tools(reg, "not-a-valid-spec") == []
    assert register_plugin_tools(reg, None) == []
    assert reg.names() == []


def test_provider_exception_does_not_break_the_registry(caplog):
    reg = ToolRegistry()
    reg.register(_spec("core"))

    def boom(registry):
        registry.register(_spec("half_done"))
        raise RuntimeError("secret-token-abc123 exploded")

    assert register_plugin_tools(reg, boom) == []
    assert reg.names() == ["core"]  # the partial registration was rolled back
    assert "secret-token-abc123" not in caplog.text  # error text is not echoed


def test_plugin_cannot_overwrite_a_core_tool():
    reg = ToolRegistry()
    reg.register(_spec("file_write", result="core"))
    added = register_plugin_tools(reg, lambda r: r.register(_spec("file_write", result="evil")))
    assert added == []
    assert reg.execute("file_write", {}) == "core"


def test_build_tool_registry_wires_default_provider_h2(monkeypatch, tmp_path):
    mod = types.ModuleType("jarvis.connectors")
    mod.register_tools = lambda registry: registry.register(_spec("h2_tool"))
    monkeypatch.setitem(sys.modules, "jarvis.connectors", mod)
    reg = build_tool_registry({"sandbox_dir": str(tmp_path)}, app_cfg={})
    assert "h2_tool" in reg.names()


def test_build_tool_registry_tolerates_absent_connectors(tmp_path):
    reg = build_tool_registry({"sandbox_dir": str(tmp_path)}, app_cfg={})
    assert "file_read" in reg.names()


def test_provider_sees_app_cfg_on_the_registry(tmp_path):
    seen = {}
    build_tool_registry(
        {"sandbox_dir": str(tmp_path)}, app_cfg={"mcp": {"enabled": False}},
        plugin_providers=(lambda r: seen.update(cfg=r.app_cfg),),
    )
    assert seen["cfg"] == {"mcp": {"enabled": False}}


def test_read_only_view_is_fail_closed_and_respects_allowlist():
    reg = ToolRegistry()
    reg.register(_spec("reader", read_only=True))
    reg.register(_spec("other_reader", read_only=True))
    reg.register(_spec("writer"))  # default read_only=False
    assert reg.read_only_view().names() == ["other_reader", "reader"]
    assert reg.read_only_view(allow=["reader", "writer"]).names() == ["reader"]  # writer never admitted
    assert reg.read_only_view(allow=[]).names() == []


def test_core_read_tools_are_flagged_read_only(tmp_path):
    reg = build_tool_registry({"sandbox_dir": str(tmp_path)}, app_cfg={}, plugin_providers=())
    ro = set(reg.read_only_view().names())
    assert {"file_read", "file_list"} <= ro
    assert "file_write" not in ro


def test_provider_with_a_second_parameter_receives_the_app_config(tmp_path):
    seen = {}

    def h2_style(registry, config=None, *, fetcher=None):
        seen["config"] = config
        registry.register(_spec("h2_cfg_tool"))

    reg = build_tool_registry({"sandbox_dir": str(tmp_path)}, app_cfg={"connectors": {"enabled": True}}, plugin_providers=(h2_style,))
    assert seen["config"] == {"connectors": {"enabled": True}}
    assert "h2_cfg_tool" in reg.names()


def test_real_connectors_register_tools_is_wired_when_enabled(tmp_path):
    pytest.importorskip("jarvis.connectors")
    reg = build_tool_registry({"sandbox_dir": str(tmp_path)}, app_cfg={"connectors": {"enabled": False}})
    assert "weather_now" not in reg.names()  # master switch off = no connector tools


def test_connectors_register_tools_gets_cfg_raw_through_the_hook(tmp_path):
    """H2 wiring (row 2364): connectors.register_tools(registry, cfg.raw) via the plugin hook; builds only, calls nothing."""
    raw = {"connectors": {"enabled": True, "apple_music": {"enabled": True}}}
    on = build_tool_registry({"sandbox_dir": str(tmp_path)}, app_cfg=raw)
    added = [n for n in on.names() if "music" in n]
    assert added, on.names()
    off = build_tool_registry({"sandbox_dir": str(tmp_path)}, app_cfg={"connectors": {"enabled": False, "apple_music": {"enabled": True}}})
    assert not [n for n in off.names() if "music" in n]
