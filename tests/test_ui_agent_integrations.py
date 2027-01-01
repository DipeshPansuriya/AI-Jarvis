"""Row 2478 (lane U4): the Agent & Integrations page - skills, MCP and plugins.

Every test is offscreen and uses fakes: no real skills folder is read, no MCP
server is started, no socket is opened and no skill script runs. The one test
that builds a real ``SkillsManager`` points it at a ``tmp_path`` tree and
checks the script sentinel never appears.
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["JARVIS_NO_QSETTINGS"] = "1"

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QPushButton  # noqa: E402

from test_desktop_qt import win, qapp, pump, _fake_keychain, _fresh_mic_session  # noqa: E402,F401

from jarvis import i18n  # noqa: E402
from jarvis.ui import a11y  # noqa: E402
from jarvis.ui.agent_integrations import (  # noqa: E402
    AgentIntegrationsPage,
    McpManager,
    McpServerInfo,
    McpState,
    PluginGroupInfo,
    SkillInfo,
    SkillsManager,
    build_integrations_page,
    command_basename,
    unpinned_npx,
)


class FakeSkills:
    def __init__(self, skills=(), fail_list=None, fail_toggle=None):
        self.skills = list(skills)
        self.calls = []
        self.fail_list = fail_list
        self.fail_toggle = fail_toggle

    def list_skills(self):
        if self.fail_list:
            raise RuntimeError(self.fail_list)
        return list(self.skills)

    def set_enabled(self, name, enabled):
        self.calls.append((name, enabled))
        if self.fail_toggle:
            raise RuntimeError(self.fail_toggle)
        for index, info in enumerate(self.skills):
            if info.name == name:
                self.skills[index] = type(info)(info.name, info.description, enabled, "disabled" if not enabled else "enabled")


class FakeMcp:
    def __init__(self, state=None, fail=None):
        self._state = state or McpState()
        self.fail = fail
        self.calls = 0

    def state(self):
        self.calls += 1
        if self.fail:
            raise RuntimeError(self.fail)
        return self._state


class FakePlugins:
    def __init__(self, groups=(), fail=None):
        self._groups = list(groups)
        self.fail = fail
        self.calls = 0

    def groups(self):
        self.calls += 1
        if self.fail:
            raise RuntimeError(self.fail)
        return list(self._groups)


SKILLS = [
    SkillInfo("pdf", "Extract text from PDFs", True, "enabled"),
    SkillInfo("notes", "Take notes", False, "disabled"),
]


def has_devanagari(text: str) -> bool:
    return any("ऀ" <= ch <= "ॿ" for ch in text)


def fake_state():
    return McpState(
        enabled=True,
        servers=(
            McpServerInfo("notes", "npx", True, 2, True),
            McpServerInfo("local-tools", "python3", False, 0, False),
        ),
    )


GROUPS = [
    PluginGroupInfo("mcp", "MCP servers", 2, True, "1 server configured"),
    PluginGroupInfo("tasks", "Tasks", 7, True, "local task list"),
    PluginGroupInfo("connectors", "Connectors", 0, False, ""),
    PluginGroupInfo("system", "System access", 16, True, "read, reversible"),
]


@pytest.fixture()
def page(qapp):
    page = AgentIntegrationsPage(
        skills=FakeSkills(SKILLS), mcp=FakeMcp(fake_state()), plugins=FakePlugins(GROUPS),
        language="en",
    )
    page.refresh()
    yield page
    page.deleteLater()
    pump(qapp)


def test_three_tabs_and_labels(page):
    assert page.tabs.count() == 3
    assert page.keys == ["skills", "mcp", "plugins"]
    assert [page.tabs.tabText(i) for i in range(3)] == ["Skills", "MCP servers", "Plugins"]
    assert page.current_key() == "skills"
    assert page.select("mcp") and page.current_key() == "mcp"
    assert page.select("plugins") and page.current_key() == "plugins"
    assert page.select("nope") is False


def test_skills_tab_lists_name_description_and_state(page):
    assert page.skill_names == ["pdf", "notes"]
    assert page.skills_summary.text() == "2 skills, 1 on"
    assert page.skill_buttons["pdf"].text() == "Disable"
    assert page.skill_buttons["notes"].text() == "Enable"
    assert page.skill_buttons["pdf"].accessibleName() == "Turn off: pdf"
    assert page.skill_buttons["notes"].accessibleName() == "Turn on: notes"
    assert page.skills_empty.isHidden()
    assert page.skills_error.isHidden()
    texts = " ".join(label.text() for label in page.skills_tab.findChildren(type(page.header)))
    assert "Extract text from PDFs" in texts


def test_enable_and_disable_each_call_the_manager_once(qapp):
    skills = FakeSkills(SKILLS)
    page = AgentIntegrationsPage(skills=skills, mcp=FakeMcp(), plugins=FakePlugins(), language="en")
    page.refresh()
    page.skill_buttons["pdf"].click()          # was on -> disable
    assert skills.calls == [("pdf", False)]
    page.skill_buttons["notes"].click()        # now off -> enable
    assert skills.calls == [("pdf", False), ("notes", True)]
    page.deleteLater()


def test_skills_empty_state_shows_the_install_hint(qapp):
    page = AgentIntegrationsPage(skills=FakeSkills([]), mcp=FakeMcp(), plugins=FakePlugins(), language="en")
    page.refresh()
    assert not page.skills_empty.isHidden()
    assert page.skills_empty.text() == "No skills yet."
    assert not page.skills_hint.isHidden()
    assert "jarvis skills install" in page.skills_hint.text()
    assert page.skill_names == []
    page.deleteLater()


def test_skills_error_state_is_shown_not_raised(qapp):
    page = AgentIntegrationsPage(
        skills=FakeSkills([], fail_list="catalog is broken"), mcp=FakeMcp(), plugins=FakePlugins(), language="en"
    )
    page.refresh()
    assert not page.skills_error.isHidden()
    assert "catalog is broken" in page.skills_error.text()
    assert page.skills_empty.isHidden()
    page.deleteLater()


def test_a_failed_toggle_is_shown_and_called_once(qapp):
    skills = FakeSkills(SKILLS, fail_toggle="state file is read-only")
    page = AgentIntegrationsPage(skills=skills, mcp=FakeMcp(), plugins=FakePlugins(), language="en")
    page.refresh()
    page.skill_buttons["pdf"].click()
    assert skills.calls == [("pdf", False)]
    assert "state file is read-only" in page.skills_error.text()
    assert not page.skills_error.isHidden()
    page.deleteLater()


def test_mcp_tab_shows_command_tool_count_and_pin_warning(page):
    page.select("mcp")
    assert page.mcp_names == ["notes", "local-tools"]
    assert page.mcp_rows[0]["command"] == "npx"
    assert page.mcp_rows[0]["tools"] == 2
    assert page.mcp_rows[0]["unpinned"] is True
    assert not page.mcp_rows[0]["warning"].isHidden()
    assert "Pin it" in page.mcp_rows[0]["warning"].text()
    assert page.mcp_rows[1]["unpinned"] is False
    assert page.mcp_rows[1]["warning"].isHidden()
    assert page.mcp_summary.text() == "MCP is on"
    assert page.mcp_error.isHidden()


def test_mcp_refresh_asks_the_manager_exactly_once(qapp):
    manager = FakeMcp(fake_state())
    page = AgentIntegrationsPage(skills=FakeSkills(), mcp=manager, plugins=FakePlugins(), language="en")
    page.refresh_mcp()
    assert manager.calls == 1
    page.mcp_refresh.click()
    assert manager.calls == 2
    page.deleteLater()


def test_mcp_empty_and_error_states(qapp):
    empty = AgentIntegrationsPage(skills=FakeSkills(), mcp=FakeMcp(McpState(False, ())), plugins=FakePlugins())
    empty.refresh()
    assert not empty.mcp_empty.isHidden()
    assert "No MCP servers configured" in empty.mcp_empty.text()
    assert empty.mcp_summary.text() == "MCP is off (mcp.enabled: false)"
    empty.deleteLater()

    broken = AgentIntegrationsPage(skills=FakeSkills(), mcp=FakeMcp(fail="bad mcp section"), plugins=FakePlugins())
    broken.refresh()
    assert not broken.mcp_error.isHidden()
    assert "bad mcp section" in broken.mcp_error.text()
    assert broken.mcp_empty.isHidden()
    broken.deleteLater()


def test_plugins_tab_is_read_only_with_counts_and_status(page):
    page.select("plugins")
    assert page.plugin_names == ["mcp", "tasks", "connectors", "system"]
    assert [row["title"] for row in page.plugin_rows] == ["MCP servers", "Tasks", "Connectors", "System access"]
    assert [row["enabled"] for row in page.plugin_rows] == [True, True, False, True]
    assert page.plugin_rows[1]["tools"] == 7
    assert page.plugins_summary.text() == "4 plugin groups"
    buttons = page.plugins_tab.findChildren(QPushButton)
    assert [button.text() for button in buttons] == ["Refresh"]  # no enable/disable here
    assert not any(button.objectName() == "skillToggle" for button in buttons)


def test_plugins_error_state(qapp):
    page = AgentIntegrationsPage(skills=FakeSkills(), mcp=FakeMcp(), plugins=FakePlugins(fail="registry unavailable"))
    page.refresh()
    assert not page.plugins_error.isHidden()
    assert "registry unavailable" in page.plugins_error.text()
    page.deleteLater()


def test_language_switch_retranslates_tabs_rows_and_names(page):
    page.set_language("hi_en")
    assert not has_devanagari(page.tabs.tabText(0)) and "Skills" in page.tabs.tabText(0)
    assert not has_devanagari(page.skill_buttons["notes"].text())
    assert not has_devanagari(page.skill_buttons["notes"].accessibleName())
    assert "notes" in page.skill_buttons["notes"].accessibleName()
    assert not has_devanagari(page.header.text())
    assert not has_devanagari(page.skills_summary.text())
    page.set_language("en")
    assert page.tabs.tabText(0) == "Skills"
    assert page.skill_buttons["notes"].text() == "Enable"


def test_every_actionable_widget_has_an_accessible_name(page):
    assert a11y.apply_names(page) == []
    assert page.tabs.tabBar().accessibleName() == "Integration tabs"
    assert page.skills_refresh.accessibleName() == "Refresh"


def test_unpinned_npx_rule_matches_doctor():
    assert unpinned_npx("npx", ["-y", "some-mcp-server"]) is True
    assert unpinned_npx("/opt/homebrew/bin/npx", ["--yes", "@scope/pkg@latest"]) is True
    assert unpinned_npx("npx", ["-y", "pkg@1.2.3"]) is False
    assert unpinned_npx("npx", ["-y", "@scope/pkg@0.4.1"]) is False
    assert unpinned_npx("python3", ["server.py"]) is False
    assert unpinned_npx("npx", ["pkg"]) is False  # no -y: npx prompts, not the float risk
    assert command_basename("/usr/local/bin/node") == "node"


def test_default_mcp_manager_only_reads_config(monkeypatch):
    from jarvis import mcp_client

    def boom(*_args, **_kwargs):
        raise AssertionError("the MCP page must never start a server")

    monkeypatch.setattr(mcp_client, "list_tools", boom)
    monkeypatch.setattr(mcp_client, "call_tool", boom)
    manager = McpManager({"mcp": {"enabled": True, "servers": {
        "notes": {"command": "npx", "args": ["-y", "some-mcp-server"], "tools": ["search_notes", "read_note"]},
    }}})
    state = manager.state()
    assert state.enabled is True
    assert [(server.name, server.tools, server.unpinned) for server in state.servers] == [
        ("notes", 2, True)
    ]


def test_real_skills_manager_lists_from_tmp_home_and_never_runs_scripts(tmp_path):
    root = tmp_path / "skills"
    skill = root / "pdf"
    skill.mkdir(parents=True)
    sentinel = tmp_path / "script-ran"
    (skill / "SKILL.md").write_text(
        "---\nname: pdf\ndescription: Extract text from PDFs\n---\nDo the thing.\n", encoding="utf-8"
    )
    (skill / "scripts").mkdir()
    (skill / "scripts" / "boom.py").write_text(
        f"open({str(sentinel)!r}, 'w').write('ran')\n", encoding="utf-8"
    )
    manager = SkillsManager({"skills": {"dir": str(root)}})
    infos = manager.list_skills()
    # A hand-placed skill is off until the user vouches for it (fail-closed).
    assert [(info.name, info.enabled) for info in infos] == [("pdf", False)]
    assert not sentinel.exists()
    manager.set_enabled("pdf", True)
    assert manager.list_skills()[0].enabled is True
    manager.set_enabled("pdf", False)
    assert manager.list_skills()[0].enabled is False
    assert not sentinel.exists()


def test_nav_and_page_registry_include_integrations(qapp, win):
    from jarvis import desktop_qt

    assert "integrations" in [row[0] for row in desktop_qt.PANELS]
    assert "integrations" in desktop_qt.MORE_NAV
    assert win.panels["integrations"] is win.integrations
    win.show_panel("integrations")
    pump(qapp)
    assert win.stack.currentWidget() is win.integrations
    assert win.nav_buttons["integrations"].isChecked()
    assert win.title_label.text() == "Integrations"
    assert win.subtitle_label.text() == "Skills, MCP servers and plugins"
    # Injecting fakes after the window exists is the supported seam.
    win.integrations.set_managers(
        skills=FakeSkills(SKILLS), mcp=FakeMcp(fake_state()), plugins=FakePlugins(GROUPS)
    )
    assert win.integrations.skill_names == ["pdf", "notes"]
    assert win.integrations.mcp_names == ["notes", "local-tools"]
    assert win.integrations.plugin_names == ["mcp", "tasks", "connectors", "system"]


def test_builder_honours_managers_injected_before_the_build(qapp):
    class StubStore:
        def merged(self):
            return {}

    class StubWindow:
        language = "en"
        store = StubStore()
        integration_managers = {
            "skills": FakeSkills(SKILLS),
            "mcp": FakeMcp(fake_state()),
            "plugins": FakePlugins(GROUPS),
        }

    window = StubWindow()
    page = build_integrations_page(window)
    assert page is window.integrations
    assert page.skills is window.integration_managers["skills"]
    assert page.mcp is window.integration_managers["mcp"]
    assert page.plugins is window.integration_managers["plugins"]
    page.deleteLater()


def test_integrations_strings_exist_in_both_languages():
    keys = (
        "nav.integrations", "panel.integrations", "integrations.header", "integrations.intro",
        "integrations.tabs_name", "integrations.tab.skills", "integrations.tab.mcp",
        "integrations.tab.plugins", "integrations.refresh", "integrations.refresh_hint",
        "integrations.on", "integrations.off", "integrations.skills.count",
        "integrations.skills.empty", "integrations.skills.hint", "integrations.skills.error",
        "integrations.skills.enable", "integrations.skills.disable",
        "integrations.skills.enable_name", "integrations.skills.disable_name",
        "integrations.mcp.on", "integrations.mcp.off", "integrations.mcp.empty",
        "integrations.mcp.error", "integrations.mcp.tools", "integrations.mcp.unpinned",
        "integrations.plugins.count", "integrations.plugins.tools", "integrations.plugins.empty",
        "integrations.plugins.error", "integrations.plugin.mcp", "integrations.plugin.tasks",
        "integrations.plugin.connectors", "integrations.plugin.system",
    )
    for key in keys:
        assert i18n.t(key, "en") != key, key
        assert i18n.t(key, "hi_en") != key, key


# -- search (row 2505) -------------------------------------------------------


def test_search_filters_skills_by_name_and_description(page):
    page.search_bar.set_text("pdf", notify=True)
    assert page.skill_names == ["pdf"]
    assert list(page.skill_buttons) == ["pdf"]
    assert page.search_empty.isHidden()

    page.search_bar.set_text("take notes", notify=True)  # the description, not the name
    assert page.skill_names == ["notes"]

    page.search_bar.clear()
    assert page.skill_names == ["pdf", "notes"]
    assert page.search_empty.isHidden()


def test_search_no_match_line_follows_the_current_tab(page):
    page.search_bar.set_text("zzzznotthere", notify=True)
    assert page.skill_names == []
    assert page.skills_empty.isHidden()  # skills exist, just no matches
    assert not page.search_empty.isHidden()
    assert page.search_empty.text() == i18n.t("hud.memory.ask.empty", "en")

    page.select("mcp")
    assert not page.search_empty.isHidden()
    page.select("plugins")
    assert not page.search_empty.isHidden()

    page.search_bar.clear()
    assert page.search_empty.isHidden()
    assert page.plugin_names == ["mcp", "tasks", "connectors", "system"]


def test_search_filters_mcp_by_name_and_command(page):
    page.select("mcp")
    page.search_bar.set_text("python", notify=True)  # the command basename
    assert page.mcp_names == ["local-tools"]
    assert [row["command"] for row in page.mcp_rows] == ["python3"]

    page.search_bar.set_text("npx", notify=True)
    assert page.mcp_names == ["notes"]

    page.search_bar.clear()
    assert page.mcp_names == ["notes", "local-tools"]


def test_search_filters_plugins_by_title_and_detail(page):
    page.select("plugins")
    page.search_bar.set_text("connector", notify=True)
    assert page.plugin_names == ["connectors"]

    page.search_bar.set_text("task list", notify=True)  # the group's detail
    assert page.plugin_names == ["tasks"]

    page.search_bar.clear()
    assert page.plugin_names == ["mcp", "tasks", "connectors", "system"]


def test_search_never_reloads_the_managers(qapp):
    class CountingSkills(FakeSkills):
        def __init__(self, skills=()):
            super().__init__(skills)
            self.list_calls = 0

        def list_skills(self):
            self.list_calls += 1
            return super().list_skills()

    skills = CountingSkills(SKILLS)
    mcp = FakeMcp(fake_state())
    plugins = FakePlugins(GROUPS)
    page = AgentIntegrationsPage(skills=skills, mcp=mcp, plugins=plugins, language="en")
    page.refresh()
    before = (skills.list_calls, mcp.calls, plugins.calls)

    page.search_bar.set_text("pdf", notify=True)
    page.search_bar.set_text("zzz", notify=True)
    page.search_bar.clear()
    assert (skills.list_calls, mcp.calls, plugins.calls) == before
    page.deleteLater()


def test_integrations_search_bar_is_accessible(page):
    assert a11y.apply_names(page) == []
    assert page.search_bar.edit.accessibleName() == "Filter integrations"
    assert "Clear" in page.search_bar.clear_button.accessibleName()
