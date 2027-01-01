"""Voice-accessible capability tools (row 2479).

The agent can *describe* what it can use, and the person can switch one skill
on or off by voice:

* ``agent_capabilities`` - read-only summary: installed/enabled skills, MCP
  servers with their tool counts, and plugin tool groups.
* ``mcp_status`` - read-only per-server line: enabled/disabled, tool count and
  any pin warning. It reads config and the pins file only; it never starts a
  server or calls one.
* ``skill_enable`` / ``skill_disable`` - change one skill's enabled flag through
  the existing skills state API (:func:`jarvis.skills.enable_skill` /
  :func:`jarvis.skills.disable_skill`). The model has no ``confirmed``
  argument: the yes comes only from ``registry.confirm`` (the UI dialog), and an
  unknown skill name is refused before the dialog is shown. Enabling or
  disabling never runs a skill script or imports it as code.

Managers are injected, never imported by name from config. Each tool is
registered only while its manager is present: no skills manager means no skill
summary or switches, no MCP manager means no ``mcp_status``, and no manager at
all means no capability tools. The accepted shapes are deliberately small so
tests and the UI can pass fakes:

* skills: a ``SkillCatalog``-like object with ``all_skills`` (and preferably
  ``get_any(name)``); each skill carries ``name``, ``enabled`` and ``root``.
* MCP: an object with ``servers()`` returning server objects/mappings with
  ``name``, ``enabled``, ``tools`` (an allowlist or a count) and optionally
  ``pin_warning``. A plain ``{name: entry}`` mapping also works.
* plugins: an object with ``groups``/``groups()``, or a plain mapping of
  ``group name -> tool names`` (a count is accepted too).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

MAX_KNOWN_NAMES = 12


@dataclass(frozen=True)
class McpServerStatus:
    """One configured MCP server, as the read-only status tool reports it."""

    name: str
    enabled: bool = True
    tools: tuple[str, ...] = ()
    pin_warning: str = ""


def _field(obj, key: str, default=None):
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _as_list(value) -> list:
    if value is None:
        return []
    if isinstance(value, (str, bytes)):
        return [value]
    try:
        return list(value)
    except TypeError:
        return []


def _tool_count(value) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    return len(_as_list(value))


def _servers_of(manager) -> list:
    """Server rows from a manager, mapping or single server entry."""
    source = manager
    if isinstance(manager, Mapping):
        if "servers" in manager:
            source = manager.get("servers")
        elif "name" in manager:
            source = [manager]
    else:
        source = getattr(manager, "servers", None)
        if callable(source):
            try:
                source = source()
            except Exception:
                return []
        if source is None:
            source = getattr(manager, "status", None)
            if callable(source):
                try:
                    source = source()
                except Exception:
                    return []
    if isinstance(source, Mapping):
        rows = []
        for name, entry in source.items():
            if isinstance(entry, Mapping):
                row = dict(entry)
                row.setdefault("name", str(name))
                rows.append(row)
            else:
                rows.append(entry)
        return rows
    return _as_list(source)


def _manager_problems(manager) -> list[str]:
    """Optional global pin problems a manager exposes (never a server call)."""
    source = getattr(manager, "problems", None)
    if callable(source):
        try:
            source = source()
        except Exception:
            return []
    return [str(item) for item in _as_list(source) if str(item).strip()]


def _problems_text(manager) -> list[str]:
    return _manager_problems(manager)


def _plugin_groups(plugins) -> list[tuple[str, int]]:
    """``[(group, tool count)]`` from a manager, its groups mapping, or a mapping."""
    source = plugins
    if not isinstance(plugins, Mapping):
        source = getattr(plugins, "groups", None)
        if callable(source):
            try:
                source = source()
            except Exception:
                return []
    if isinstance(source, Mapping):
        items = list(source.items())
    else:
        items = _as_list(source)
    groups: list[tuple[str, int]] = []
    for item in items:
        if isinstance(item, (tuple, list)) and len(item) == 2:
            name, value = item
        else:
            name, value = _field(item, "name", ""), _field(item, "tools", ())
        text = str(name or "").strip()
        if text:
            groups.append((text, _tool_count(value)))
    return groups


def _all_skills(catalog) -> list:
    if isinstance(catalog, (list, tuple)):
        return list(catalog)
    value = getattr(catalog, "all_skills", None)
    if value is None:
        value = getattr(catalog, "skills", None)
    return _as_list(value)


def _skill_enabled(skill) -> bool:
    enabled = _field(skill, "enabled", None)
    if enabled is None:
        enabled = _field(skill, "usable", False)
    return bool(enabled)


def _known_names(catalog) -> str:
    names = sorted({str(_field(skill, "name", "")) for skill in _all_skills(catalog)} - {""})
    if not names:
        return "none"
    shown = names[:MAX_KNOWN_NAMES]
    suffix = f", ... ({len(names)} total)" if len(names) > len(shown) else ""
    return ", ".join(shown) + suffix


def _find_skill(catalog, name: str):
    wanted = str(name or "").strip()
    if not wanted:
        return None
    getter = getattr(catalog, "get_any", None)
    if callable(getter):
        try:
            found = getter(wanted)
        except Exception:
            found = None
        if found is not None:
            return found
    rows = _all_skills(catalog)
    for skill in rows:
        if str(_field(skill, "name", "")) == wanted:
            return skill
    key = wanted.casefold()
    for skill in rows:
        if str(_field(skill, "name", "")).casefold() == key:
            return skill
    return None


def _state_root(skill, roots) -> Path | None:
    """The catalog root that owns this skill's state file, or its parent folder."""
    raw = _field(skill, "root", "")
    if not raw:
        return None
    resolved = Path(str(raw)).expanduser().resolve()
    for candidate in roots or ():
        root = Path(str(candidate)).expanduser().resolve()
        if resolved == root or root in resolved.parents:
            return root
    return resolved.parent


def skills_roots_from_config(app_cfg: Mapping | None) -> tuple[Path, ...]:
    """Configured skill roots (``skills.dir`` + ``skills.extra_dirs``); () when absent."""
    section = (app_cfg or {}).get("skills") if isinstance(app_cfg, Mapping) else None
    if not isinstance(section, Mapping):
        return ()
    raw = [section.get("dir") or "~/.jarvis/skills"]
    extra = section.get("extra_dirs")
    if isinstance(extra, (list, tuple)):
        raw.extend(extra)
    return tuple(Path(str(item)).expanduser() for item in raw if item)


class McpStatusManager:
    """Read-only view of the MCP config and pins; starts no server."""

    def __init__(self, settings, *, problems: Callable[[], list[str]] | list[str] | None = None):
        self.settings = settings
        self.enabled = bool(getattr(settings, "enabled", False))
        self._problems = problems

    def problems(self) -> list[str]:
        source = self._problems
        if callable(source):
            try:
                source = source()
            except Exception:
                return []
        if source is not None:
            return [str(item) for item in _as_list(source) if str(item).strip()]
        try:
            from .mcp_client import pin_problems

            return list(pin_problems())
        except Exception:
            return []

    def servers(self) -> list[McpServerStatus]:
        damaged = ""
        try:
            from .mcp_client import PinFileError, PinStore, pins_path

            try:
                PinStore(pins_path(self.settings)).read()
            except PinFileError:
                damaged = "the pins file is damaged; MCP tools stay off until it is rebuilt"
        except Exception:  # noqa: S110 - status must work without the mcp extra
            pass
        problems = self.problems()
        rows: list[McpServerStatus] = []
        for server in getattr(self.settings, "servers", {}).values():
            name = str(getattr(server, "name", ""))
            warnings = [item for item in problems if name and f"{name}/" in item]
            if damaged:
                warnings.insert(0, damaged)
            rows.append(
                McpServerStatus(
                    name=name,
                    enabled=bool(getattr(server, "enabled", True)),
                    tools=tuple(str(tool) for tool in getattr(server, "tools", ()) or ()),
                    pin_warning="; ".join(dict.fromkeys(warnings)),
                )
            )
        return rows


def mcp_status_from_config(app_cfg: Mapping | None) -> McpStatusManager | None:
    """A status manager when ``mcp.servers`` is configured; None otherwise."""
    try:
        from .mcp_client import McpConfigError, parse_config

        settings = parse_config(app_cfg)
    except McpConfigError as exc:
        log.warning("mcp status unavailable: %s", exc)
        return None
    except Exception:
        return None
    if not getattr(settings, "servers", None):
        return None
    return McpStatusManager(settings)


def build_capability_tools(
    *,
    skills=None,
    mcp=None,
    plugins=None,
    skills_roots=(),
    registry=None,
    confirm: Callable[[str, str], bool] | None = None,
) -> list:
    """Capability tools for the agent loop, only for the managers passed in.

    ``registry`` supplies ``confirm(action, detail)`` (the UI dialog) at call
    time; ``confirm`` is a test seam for callers that have no registry. A
    missing dialog means an enable/disable is refused, never assumed.
    """
    from .tool_spec import ToolSpec

    roots = tuple(Path(str(item)).expanduser() for item in skills_roots or ())
    if not roots:
        roots = tuple(Path(str(item)).expanduser() for item in getattr(skills, "roots", ()) or ())

    def dialog():
        if registry is not None:
            handler = getattr(registry, "confirm", None)
            if callable(handler):
                return handler
        return confirm if callable(confirm) else None

    def agent_capabilities() -> str:
        lines = ["Agent capabilities:"]
        if skills is not None:
            rows = _all_skills(skills)
            enabled = sum(1 for skill in rows if _skill_enabled(skill))
            lines.append(f"- Skills: {len(rows)} installed, {enabled} enabled")
        if mcp is not None:
            servers = _servers_of(mcp)
            on = sum(1 for server in servers if bool(_field(server, "enabled", True)))
            total = sum(_tool_count(_field(server, "tools", ())) for server in servers)
            off = f", {len(servers) - on} disabled" if len(servers) > on else ""
            lines.append(f"- MCP: {len(servers)} server(s), {total} tool(s){off}")
        if plugins is not None:
            groups = _plugin_groups(plugins)
            if groups:
                summary = ", ".join(f"{name}: {count}" for name, count in groups)
                lines.append(f"- Plugin groups: {len(groups)} ({summary})")
            else:
                lines.append("- Plugin groups: none")
        return "\n".join(lines)

    def mcp_status() -> str:
        servers = _servers_of(mcp)
        lines = ["MCP servers:"]
        if getattr(mcp, "enabled", None) is False:
            lines.append("- MCP is switched off in config, so none of these servers is running")
        if not servers:
            lines.append("- none configured")
        names: list[str] = []
        for server in servers:
            name = str(_field(server, "name", "") or "unnamed")
            names.append(name)
            enabled = "enabled" if bool(_field(server, "enabled", True)) else "disabled"
            count = _tool_count(_field(server, "tools", ()))
            line = f"- {name}: {enabled}, {count} tool(s)"
            warning = " ".join(str(_field(server, "pin_warning", "") or "").split())
            if warning:
                line += f"; pin warning: {warning}"
            lines.append(line)
        for problem in _problems_text(mcp):
            if not any(name and f"{name}/" in problem for name in names):
                lines.append(f"- pin warning: {problem}")
        return "\n".join(lines)

    def _change(name: str, enabled: bool) -> str:
        wanted = str(name or "").strip()
        if not wanted:
            return "error: a skill name is required"
        skill = _find_skill(skills, wanted)
        if skill is None:
            return f"error: unknown skill {wanted!r}; known: {_known_names(skills)}"
        skill_name = str(_field(skill, "name", wanted))
        root = _state_root(skill, roots)
        if root is None:
            return f"error: skill {skill_name!r} has no folder to record the change in"
        action = "skill_enable" if enabled else "skill_disable"
        verb = "Enable" if enabled else "Disable"
        detail = (
            f'{verb} the skill "{skill_name}"? '
            + ("The assistant can use it again." if enabled else "The assistant will stop using it.")
        )
        handler = dialog()
        if not callable(handler):
            return (
                "I cannot change a skill without a confirmation window from the app, "
                "so nothing was changed."
            )
        try:
            approved = handler(action, detail) is True
        except Exception:  # a broken dialog must change nothing
            approved = False
        if not approved:
            return "The person did not approve it, so nothing was changed."
        from .skills import SkillError, disable_skill, enable_skill

        try:
            updated = enable_skill(root, skill_name) if enabled else disable_skill(root, skill_name)
        except SkillError as exc:
            return f"error: {exc}"
        final = str(_field(updated, "name", skill_name))
        return f'skill "{final}" ' + ("enabled" if enabled else "disabled")

    def skill_enable(name: str) -> str:
        return _change(name, True)

    def skill_disable(name: str) -> str:
        return _change(name, False)

    tools: list = []
    if skills is not None or mcp is not None or plugins is not None:
        tools.append(
            ToolSpec(
                name="agent_capabilities",
                description=(
                    "Summarise what the assistant can use right now: installed and enabled skills, "
                    "MCP servers with tool counts, and plugin groups. Read-only."
                ),
                parameters={"type": "object", "properties": {}},
                handler=agent_capabilities,
                read_only=True,
            )
        )
    if mcp is not None:
        tools.append(
            ToolSpec(
                name="mcp_status",
                description=(
                    "Report each configured MCP server: enabled or disabled, its tool count and any "
                    "pin warning. Read-only; starts no server."
                ),
                parameters={"type": "object", "properties": {}},
                handler=mcp_status,
                read_only=True,
            )
        )
    if skills is not None:
        tools.extend(
            [
                ToolSpec(
                    name="skill_enable",
                    description=(
                        "Enable one installed skill by its exact name. Asks the person for confirmation "
                        "in a dialog first; an unknown name is refused. Never runs the skill's scripts."
                    ),
                    parameters={
                        "type": "object",
                        "properties": {"name": {"type": "string", "description": "exact skill name"}},
                        "required": ["name"],
                    },
                    handler=skill_enable,
                ),
                ToolSpec(
                    name="skill_disable",
                    description=(
                        "Disable one installed skill by its exact name. Asks the person for confirmation "
                        "in a dialog first; an unknown name is refused. Never runs the skill's scripts."
                    ),
                    parameters={
                        "type": "object",
                        "properties": {"name": {"type": "string", "description": "exact skill name"}},
                        "required": ["name"],
                    },
                    handler=skill_disable,
                ),
            ]
        )
    return tools
