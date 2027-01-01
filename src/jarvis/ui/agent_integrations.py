"""The Agent & Integrations page (row 2478): skills, MCP servers and plugins.

Three read-mostly tabs over the things the agent can actually use:

  * **Skills** - the ``jarvis.skills`` catalog (name, description, on/off),
    with an enable/disable action per skill. Enabling only writes the skills
    state file; a skill script is never run from here.
  * **MCP** - configured servers from ``mcp.servers``: name, command basename,
    on/off, how many tools the server is *allowed* to expose, and a warning
    when the server is launched as an unpinned ``npx -y`` package. Nothing is
    started: listing is static config inspection (``jarvis mcp list``).
  * **Plugins** - the plugin groups wired through
    ``tools.DEFAULT_PLUGIN_PROVIDERS`` (MCP, tasks, connectors, system access)
    with their tool counts and on/off state. Read-only.

Every manager is injected (``AgentIntegrationsPage(skills=..., mcp=...,
plugins=...)``) so tests never read the real skills folder, start an MCP
server or touch the network. The production managers are thin, lazy wrappers
over the existing modules and only read config/state files.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .. import i18n
from . import a11y
from .hud_search import SearchBar, matches

# Same rule as ``doctor._check_mcp`` (J-38): only a bare package with an exact
# ``@x.y.z`` version counts as pinned; ``@latest``, ranges and no suffix float.
_NPX_VERSION_RE = re.compile(r"\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?")
_NPX_COMMANDS = ("npx", "npx.cmd")
_TAB_KEYS = ("skills", "mcp", "plugins")


# ---------------------------------------------------------------------------
# data the page renders (plain values: easy to fake in tests)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SkillInfo:
    name: str
    description: str = ""
    enabled: bool = True
    status: str = ""


@dataclass(frozen=True)
class McpServerInfo:
    name: str
    command: str = ""
    enabled: bool = True
    tools: int = 0
    unpinned: bool = False


@dataclass(frozen=True)
class McpState:
    enabled: bool = False
    servers: tuple[McpServerInfo, ...] = ()


@dataclass(frozen=True)
class PluginGroupInfo:
    """One plugin group: ``key`` is also the i18n suffix (integrations.plugin.<key>)."""

    key: str
    title: str = ""
    tools: int = 0
    enabled: bool = True
    detail: str = ""


# ---------------------------------------------------------------------------
# production managers (lazy: building the page touches no files)
# ---------------------------------------------------------------------------


class SkillsManager:
    """Reads the ``jarvis.skills`` catalog; enable/disable writes its state file only."""

    def __init__(self, config: Mapping | None = None):
        self._config = dict(config or {})
        self._catalog = None
        self._roots = self._skill_roots()

    def _skill_roots(self) -> list[str]:
        from ..skills import DEFAULT_SKILLS_DIR

        cfg = self._config.get("skills")
        cfg = cfg if isinstance(cfg, Mapping) else {}
        roots = [str(cfg.get("dir") or DEFAULT_SKILLS_DIR)]
        extra = cfg.get("extra_dirs")
        if isinstance(extra, (list, tuple)):
            roots.extend(str(item) for item in extra if item)
        return roots

    def _enabled(self) -> bool:
        cfg = self._config.get("skills")
        return not isinstance(cfg, Mapping) or cfg.get("enabled", True) is not False

    def catalog(self):
        if self._catalog is None:
            from ..skills import SkillCatalog

            if not self._enabled():
                self._catalog = SkillCatalog()
            else:
                self._catalog = SkillCatalog.load(self._roots, config=self._config)
        return self._catalog

    def list_skills(self) -> list[SkillInfo]:
        return [
            SkillInfo(
                name=skill.name,
                description=skill.description,
                enabled=bool(skill.enabled),
                status=skill.status,
            )
            for skill in self.catalog().all_skills
        ]

    def root_for(self, name: str) -> str:
        """The skills root that owns ``name`` (enable/disable take a root, not a skill dir)."""
        skill = self.catalog().get_any(name)
        if skill is not None:
            target = Path(skill.root).expanduser().resolve()
            for root in self._roots:
                try:
                    target.relative_to(Path(root).expanduser().resolve())
                except ValueError:
                    continue
                return root
        return self._roots[0]

    def set_enabled(self, name: str, enabled: bool) -> None:
        from .. import skills as skills_mod

        root = self.root_for(name)
        if enabled:
            skills_mod.enable_skill(root, name, config=self._config)
        else:
            skills_mod.disable_skill(root, name)
        self._catalog = None  # reload on the next list


class McpManager:
    """Static MCP server inventory: config only, nothing is started."""

    def __init__(self, config: Mapping | None = None):
        self._config = dict(config or {})

    def state(self) -> McpState:
        from ..mcp_client import parse_config

        settings = parse_config(self._config)
        servers = tuple(
            McpServerInfo(
                name=server.name,
                command=command_basename(server.command),
                enabled=bool(server.enabled),
                tools=len(server.tools),
                unpinned=unpinned_npx(server.command, server.args),
            )
            for server in sorted(settings.servers.values(), key=lambda item: item.name)
        )
        return McpState(enabled=bool(settings.enabled), servers=servers)


def _section(config: Mapping, name: str) -> Mapping:
    section = config.get(name) if isinstance(config, Mapping) else None
    return section if isinstance(section, Mapping) else {}


#: (connector key, tool count) for the read-only connector tools registered by
#: ``jarvis.connectors:register_tools``. Obsidian also needs a vault path.
_CONNECTOR_TOOLS = {
    "weather": 1,
    "news": 1,
    "apple_notes": 1,
    "obsidian": 2,
    "apple_music": 1,
}


class PluginsManager:
    """The plugin groups wired by ``tools.DEFAULT_PLUGIN_PROVIDERS``, read-only.

    Counts are the tools each provider registers for the *current* config.
    MCP is never started to count: its number is the allowlisted tool count,
    which is exactly what ``register_tools`` may expose.
    """

    def __init__(self, config: Mapping | None = None):
        self._config = dict(config or {})

    def groups(self) -> list[PluginGroupInfo]:
        return [self._mcp(), self._tasks(), self._connectors(), self._system_access()]

    def _mcp(self) -> PluginGroupInfo:
        from ..mcp_client import parse_config

        settings = parse_config(self._config)
        servers = [server for server in settings.servers.values() if server.enabled]
        tools = sum(len(server.tools) for server in servers) if settings.enabled else 0
        detail = f"{len(settings.servers)} server(s) configured"
        return PluginGroupInfo("mcp", "MCP servers", tools, bool(settings.enabled), detail)

    def _tasks(self) -> PluginGroupInfo:
        # tasks_tools registers these seven; the task DB opens lazily on first call.
        return PluginGroupInfo("tasks", "Tasks", 7, True, "local task list")

    def _connectors(self) -> PluginGroupInfo:
        cfg = _section(self._config, "connectors")
        on = bool(cfg.get("enabled"))
        tools = 0
        if on:
            for key, count in _CONNECTOR_TOOLS.items():
                sub = cfg.get(key)
                if not isinstance(sub, Mapping) or sub.get("enabled") is not True:
                    continue
                if key == "obsidian" and not str(sub.get("vault_path") or "").strip():
                    continue
                tools += count
        return PluginGroupInfo("connectors", "Connectors", tools, on, "weather, news, notes, music")

    def _system_access(self) -> PluginGroupInfo:
        from ..system_access import SystemAccessConfig

        try:
            cfg = SystemAccessConfig.from_raw(self._config)
        except Exception:  # noqa: BLE001 - a bad section must not break the page
            return PluginGroupInfo("system", "System access", 0, False, "config error")
        tools = 14  # read/reversible tools that are always registered
        tiers = ["read", "reversible"]
        if cfg.read and cfg.roots():
            tools += 1  # fs_metadata
            tiers.append("files (metadata)")
        if cfg.files_enabled:
            tools += 9  # fs_list/read + 7 confirmed file operations
        if cfg.commands:
            tools += 4  # shortcuts + command templates
            tiers.append("commands")
        if cfg.allow_arbitrary_shell:
            tools += 1  # shell_run
            tiers.append("shell")
        return PluginGroupInfo("system", "System access", tools, True, ", ".join(tiers))


# ---------------------------------------------------------------------------
# static helpers shared with the page and its tests
# ---------------------------------------------------------------------------


def command_basename(command: str) -> str:
    """The executable's bare name (``/opt/homebrew/bin/npx`` -> ``npx``)."""
    return os.path.basename(str(command or "").replace("\\", "/"))


def _npx_package(args) -> str:
    for arg in args or ():
        if isinstance(arg, str) and not arg.startswith("-"):
            return arg
    return ""


def _is_pinned_npm_spec(spec: str) -> bool:
    at = spec.find("@", 1) if spec.startswith("@") else spec.rfind("@")
    return at >= 0 and bool(_NPX_VERSION_RE.fullmatch(spec[at + 1:]))


def unpinned_npx(command: str, args) -> bool:
    """True for ``npx -y <package>`` where the package is not pinned to @x.y.z."""
    if command_basename(command).casefold() not in _NPX_COMMANDS:
        return False
    args = list(args or ())
    if not any(arg in ("-y", "--yes") for arg in args):
        return False
    package = _npx_package(args)
    return bool(package) and not _is_pinned_npm_spec(package)


# ---------------------------------------------------------------------------
# the page
# ---------------------------------------------------------------------------


class AgentIntegrationsPage(QWidget):
    """Skills, MCP servers and plugins as tabs; managers are injected."""

    def __init__(self, skills=None, mcp=None, plugins=None, config: Mapping | None = None,
                 parent=None, language: str | None = None):
        super().__init__(parent)
        self.setObjectName("agentIntegrationsPage")
        self.language = i18n.normalize(language)
        self.skills = skills if skills is not None else SkillsManager(config)
        self.mcp = mcp if mcp is not None else McpManager(config)
        self.plugins = plugins if plugins is not None else PluginsManager(config)

        self.skill_buttons: dict[str, QPushButton] = {}
        self.skill_names: list[str] = []
        self.mcp_rows: list[dict] = []
        self.mcp_names: list[str] = []
        self.plugin_rows: list[dict] = []
        self.plugin_names: list[str] = []
        self._skills_cache: list[SkillInfo] | None = None
        self._mcp_cache: McpState | None = None
        self._plugins_cache: list[PluginGroupInfo] | None = None
        self._skills_error_text = ""
        self._mcp_error_text = ""
        self._plugins_error_text = ""
        self._search_query = ""
        self._loaded = False

        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(10)
        self.header = QLabel()
        self.header.setObjectName("panelTitle")
        box.addWidget(self.header)
        self.header.setVisible(False)  # the window header already names the page
        self.intro = QLabel()
        self.intro.setObjectName("muted")
        self.intro.setWordWrap(True)
        box.addWidget(self.intro)

        self.search_bar = SearchBar(
            self,
            placeholder="Filter integrations…",
            on_change=self._on_search,
            accessible_name="Filter integrations",
            accessible_description="Filters the current tab by name, description or command.",
        )
        self.search_bar.setMaximumWidth(360)
        box.addWidget(self.search_bar)
        self.search_empty = QLabel("")
        self.search_empty.setObjectName("muted")
        self.search_empty.setWordWrap(True)
        self.search_empty.setVisible(False)
        box.addWidget(self.search_empty)

        self.tabs = QTabWidget()
        self.tabs.setObjectName("integrationsTabs")
        self.tabs.setDocumentMode(True)
        self.skills_tab = self._build_skills_tab()
        self.mcp_tab = self._build_mcp_tab()
        self.plugins_tab = self._build_plugins_tab()
        self.tabs.addTab(self.skills_tab, "")
        self.tabs.addTab(self.mcp_tab, "")
        self.tabs.addTab(self.plugins_tab, "")
        self.tabs.currentChanged.connect(self._on_tab_changed)
        box.addWidget(self.tabs, 1)
        self.set_language(self.language)

    # -- construction helpers ---------------------------------------------

    def _tab_shell(self, refresh_slot) -> tuple[QWidget, QHBoxLayout, QPushButton, QLabel, QLabel, QLabel, QVBoxLayout]:
        """Common tab body: refresh + summary line, error line, empty line, scrolling list."""
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.setSpacing(8)
        bar = QHBoxLayout()
        bar.setSpacing(8)
        refresh = QPushButton()
        refresh.setObjectName("accent")
        refresh.clicked.connect(refresh_slot)
        bar.addWidget(refresh)
        summary = QLabel()
        summary.setObjectName("muted")
        bar.addWidget(summary, 1)
        layout.addLayout(bar)
        error = QLabel()
        error.setObjectName("error")
        error.setWordWrap(True)
        error.setVisible(False)
        layout.addWidget(error)
        empty = QLabel()
        empty.setObjectName("muted")
        empty.setWordWrap(True)
        empty.setVisible(False)
        layout.addWidget(empty)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        host = QWidget()
        list_layout = QVBoxLayout(host)
        list_layout.setContentsMargins(0, 0, 0, 0)
        list_layout.setSpacing(8)
        list_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        scroll.setWidget(host)
        layout.addWidget(scroll, 1)
        return tab, bar, refresh, summary, error, empty, list_layout

    def _build_skills_tab(self) -> QWidget:
        tab, _bar, self.skills_refresh, self.skills_summary, self.skills_error, self.skills_empty, \
            self.skills_list_layout = self._tab_shell(self.refresh_skills)
        self.skills_hint = QLabel()
        self.skills_hint.setObjectName("muted")
        self.skills_hint.setWordWrap(True)
        self.skills_hint.setVisible(False)
        self.skills_hint.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        # The hint belongs to the empty state: keep it directly under the empty line.
        tab.layout().insertWidget(tab.layout().indexOf(self.skills_empty) + 1, self.skills_hint)
        return tab

    def _build_mcp_tab(self) -> QWidget:
        tab, _bar, self.mcp_refresh, self.mcp_summary, self.mcp_error, self.mcp_empty, \
            self.mcp_list_layout = self._tab_shell(self.refresh_mcp)
        return tab

    def _build_plugins_tab(self) -> QWidget:
        tab, _bar, self.plugins_refresh, self.plugins_summary, self.plugins_error, self.plugins_empty, \
            self.plugins_list_layout = self._tab_shell(self.refresh_plugins)
        return tab

    # -- search ------------------------------------------------------------

    def search_query(self) -> str:
        """The current filter text (trimmed; ``""`` means every row)."""
        return self._search_query

    def _on_search(self, text: str) -> None:
        self._search_query = " ".join(str(text or "").split())
        self._render_skills()
        self._render_mcp()
        self._render_plugins()
        self._update_search_empty()

    def _on_tab_changed(self, _index: int) -> None:
        self._update_search_empty()

    def _tab_rows(self) -> list[str]:
        key = self.current_key()
        if key == "skills":
            return self.skill_names
        if key == "mcp":
            return self.mcp_names
        return self.plugin_names

    def _update_search_empty(self) -> None:
        """One no-match line for whichever tab is showing."""
        empty = bool(self._search_query) and not self._tab_rows()
        self.search_empty.setText(self._t("hud.memory.ask.empty") if empty else "")
        self.search_empty.setVisible(empty)

    # -- language ---------------------------------------------------------

    def _t(self, key: str, **kwargs) -> str:
        text = i18n.t(key, self.language)
        if not kwargs:
            return text
        try:
            return text.format(**kwargs)
        except (KeyError, IndexError, ValueError):
            return text

    def set_language(self, language: str | None) -> None:
        self.language = i18n.normalize(language)
        self.header.setText(self._t("integrations.header"))
        self.intro.setText(self._t("integrations.intro"))
        for index, key in enumerate(_TAB_KEYS):
            self.tabs.setTabText(index, self._t(f"integrations.tab.{key}"))
        a11y.describe(self.tabs.tabBar(), self._t("integrations.tabs_name"))
        for button in (self.skills_refresh, self.mcp_refresh, self.plugins_refresh):
            button.setText(self._t("integrations.refresh"))
            a11y.describe(button, self._t("integrations.refresh"), self._t("integrations.refresh_hint"))
        self.skills_empty.setText(self._t("integrations.skills.empty"))
        self.skills_hint.setText(self._t("integrations.skills.hint"))
        self.mcp_empty.setText(self._t("integrations.mcp.empty"))
        self.plugins_empty.setText(self._t("integrations.plugins.empty"))
        self._render_skills()
        self._render_mcp()
        self._render_plugins()
        self._update_search_empty()

    # -- loading ----------------------------------------------------------

    def refresh(self) -> None:
        """Reload all three tabs from their managers (the page's one entry point)."""
        self.refresh_skills()
        self.refresh_mcp()
        self.refresh_plugins()
        self._loaded = True
        self._update_search_empty()

    def refresh_skills(self, error: str = "") -> None:
        self._skills_error_text = error
        try:
            self._skills_cache = list(self.skills.list_skills())
        except Exception as exc:  # noqa: BLE001 - a broken catalog is shown, not raised
            self._skills_cache = []
            self._skills_error_text = str(exc) or type(exc).__name__
        self._render_skills()

    def refresh_mcp(self) -> None:
        self._mcp_error_text = ""
        try:
            state = self.mcp.state()
            if isinstance(state, McpState):
                self._mcp_cache = state
            else:  # tolerate a manager that returns (enabled, servers)
                enabled, servers = state
                self._mcp_cache = McpState(bool(enabled), tuple(servers))
        except Exception as exc:  # noqa: BLE001 - a bad mcp section is shown, not raised
            self._mcp_cache = McpState()
            self._mcp_error_text = str(exc) or type(exc).__name__
        self._render_mcp()

    def refresh_plugins(self) -> None:
        self._plugins_error_text = ""
        try:
            self._plugins_cache = list(self.plugins.groups())
        except Exception as exc:  # noqa: BLE001
            self._plugins_cache = []
            self._plugins_error_text = str(exc) or type(exc).__name__
        self._render_plugins()

    def set_managers(self, *, skills=None, mcp=None, plugins=None, refresh: bool = True) -> None:
        """Inject test/production managers after construction; reload on request."""
        if skills is not None:
            self.skills = skills
            self._skills_cache = None
        if mcp is not None:
            self.mcp = mcp
            self._mcp_cache = None
        if plugins is not None:
            self.plugins = plugins
            self._plugins_cache = None
        if refresh:
            self.refresh()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt name
        super().showEvent(event)
        if not self._loaded:
            self.refresh()

    # -- rendering --------------------------------------------------------

    @staticmethod
    def _clear(layout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    @staticmethod
    def _row() -> tuple[QFrame, QVBoxLayout, QHBoxLayout]:
        frame = QFrame()
        frame.setObjectName("integrationsRow")
        frame.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Maximum)
        outer = QHBoxLayout(frame)
        outer.setContentsMargins(12, 9, 12, 9)
        outer.setSpacing(10)
        text_col = QVBoxLayout()
        text_col.setContentsMargins(0, 0, 0, 0)
        text_col.setSpacing(2)
        outer.addLayout(text_col, 1)
        return frame, text_col, outer

    def _render_skills(self) -> None:
        skills = self._skills_cache
        if skills is None:
            return
        query = self._search_query
        visible = [
            info
            for info in skills
            if not query or matches(query, info.name, info.description)
        ]
        self._clear(self.skills_list_layout)
        self.skill_buttons = {}
        self.skill_names = [info.name for info in visible]
        has_rows = bool(visible)
        self.skills_empty.setVisible(not skills and not self._skills_error_text)
        self.skills_hint.setVisible(not skills and not self._skills_error_text)
        self.skills_error.setVisible(bool(self._skills_error_text))
        self.skills_error.setText(
            self._t("integrations.skills.error", error=self._skills_error_text)
            if self._skills_error_text else ""
        )
        on = sum(1 for info in visible if info.enabled)
        self.skills_summary.setText(self._t("integrations.skills.count", total=len(visible), on=on))
        self.skills_summary.setVisible(has_rows)
        for info in visible:
            frame, text_col, outer = self._row()
            name = QLabel(info.name)
            name.setObjectName("cardValue")
            text_col.addWidget(name)
            description = QLabel(info.description)
            description.setObjectName("muted")
            description.setWordWrap(True)
            text_col.addWidget(description)
            if info.status in ("", "enabled"):
                state = self._t("integrations.on")
            elif info.status == "disabled":
                state = self._t("integrations.off")
            else:
                state = info.status  # "needs X" / a fail-closed reason: diagnostic text
            status = QLabel(state)
            status.setObjectName("cardDetail")
            text_col.addWidget(status)
            button = QPushButton(
                self._t("integrations.skills.disable") if info.enabled
                else self._t("integrations.skills.enable")
            )
            button.setObjectName("skillToggle")
            a11y.describe(
                button,
                self._t(
                    "integrations.skills.disable_name" if info.enabled
                    else "integrations.skills.enable_name",
                    name=info.name,
                ),
            )
            button.clicked.connect(
                lambda _checked=False, skill=info.name, enabled=info.enabled: self._toggle_skill(
                    skill, not enabled
                )
            )
            outer.addWidget(button)
            self.skill_buttons[info.name] = button
            self.skills_list_layout.addWidget(frame)

    def _toggle_skill(self, name: str, enabled: bool) -> None:
        """Enable/disable once, then reload the catalog; a failure is shown, never raised."""
        error = ""
        try:
            self.skills.set_enabled(name, enabled)
        except Exception as exc:  # noqa: BLE001 - the action failed, the page stays usable
            error = str(exc) or type(exc).__name__
        self.refresh_skills(error=error)

    def _render_mcp(self) -> None:
        state = self._mcp_cache
        if state is None:
            return
        query = self._search_query
        visible = [
            server
            for server in state.servers
            if not query or matches(query, server.name, server.command)
        ]
        self._clear(self.mcp_list_layout)
        self.mcp_rows = []
        self.mcp_names = [server.name for server in visible]
        self.mcp_empty.setVisible(not state.servers and not self._mcp_error_text)
        self.mcp_error.setVisible(bool(self._mcp_error_text))
        self.mcp_error.setText(
            self._t("integrations.mcp.error", error=self._mcp_error_text)
            if self._mcp_error_text else ""
        )
        self.mcp_summary.setText(
            self._t("integrations.mcp.on" if state.enabled else "integrations.mcp.off")
        )
        for server in visible:
            frame, text_col, outer = self._row()
            name = QLabel(server.name)
            name.setObjectName("cardValue")
            text_col.addWidget(name)
            command = QLabel(server.command)
            command.setObjectName("mono")
            command.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            text_col.addWidget(command)
            detail = QLabel(
                self._t("integrations.mcp.tools", count=server.tools)
                + " · "
                + self._t("integrations.on" if server.enabled else "integrations.off")
            )
            detail.setObjectName("cardDetail")
            text_col.addWidget(detail)
            warning = QLabel(self._t("integrations.mcp.unpinned"))
            warning.setObjectName("error")
            warning.setWordWrap(True)
            warning.setVisible(bool(server.unpinned))
            text_col.addWidget(warning)
            self.mcp_rows.append(
                {"name": server.name, "command": server.command, "tools": server.tools,
                 "enabled": server.enabled, "unpinned": server.unpinned,
                 "warning": warning, "frame": frame}
            )
            self.mcp_list_layout.addWidget(frame)

    def _plugin_title(self, group: PluginGroupInfo) -> str:
        key = f"integrations.plugin.{group.key}"
        label = i18n.t(key, self.language)
        return group.title if label == key else label

    def _render_plugins(self) -> None:
        groups = self._plugins_cache
        if groups is None:
            return
        query = self._search_query
        visible = [
            group
            for group in groups
            if not query
            or matches(query, self._plugin_title(group), group.key, group.detail)
        ]
        self._clear(self.plugins_list_layout)
        self.plugin_rows = []
        self.plugin_names = [group.key for group in visible]
        has_rows = bool(visible)
        self.plugins_empty.setVisible(not groups and not self._plugins_error_text)
        self.plugins_error.setVisible(bool(self._plugins_error_text))
        self.plugins_error.setText(
            self._t("integrations.plugins.error", error=self._plugins_error_text)
            if self._plugins_error_text else ""
        )
        self.plugins_summary.setText(self._t("integrations.plugins.count", count=len(visible)))
        self.plugins_summary.setVisible(has_rows)
        for group in visible:
            frame, text_col, _outer = self._row()
            name = QLabel(self._plugin_title(group))
            name.setObjectName("cardValue")
            text_col.addWidget(name)
            detail = QLabel(
                self._t("integrations.plugins.tools", count=group.tools)
                + " · "
                + self._t("integrations.on" if group.enabled else "integrations.off")
            )
            detail.setObjectName("cardDetail")
            text_col.addWidget(detail)
            if group.detail:
                note = QLabel(group.detail)
                note.setObjectName("muted")
                note.setWordWrap(True)
                text_col.addWidget(note)
            self.plugin_rows.append(
                {"key": group.key, "tools": group.tools, "enabled": group.enabled,
                 "title": name.text(), "frame": frame}
            )
            self.plugins_list_layout.addWidget(frame)

    # -- tab helpers ------------------------------------------------------

    @property
    def keys(self) -> list[str]:
        return list(_TAB_KEYS)

    def current_key(self) -> str:
        return _TAB_KEYS[self.tabs.currentIndex()]

    def select(self, key: str) -> bool:
        if key not in _TAB_KEYS:
            return False
        self.tabs.setCurrentIndex(_TAB_KEYS.index(key))
        return True


def build_integrations_page(window) -> QWidget:
    """Build the page for ``window``; managers can be injected via ``window.integration_managers``."""
    managers = getattr(window, "integration_managers", None) or {}
    page = AgentIntegrationsPage(
        skills=managers.get("skills"),
        mcp=managers.get("mcp"),
        plugins=managers.get("plugins"),
        config=window.store.merged(),
        language=window.language,
    )
    window.integrations = page
    return page


def set_language(window, language: str | None) -> None:
    page = getattr(window, "integrations", None)
    if page is not None:
        page.set_language(language)
