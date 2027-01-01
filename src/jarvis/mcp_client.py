"""MCP client: use outside tool servers as Jarvis tools (row 2363, crosscheck item 13).

Default OFF. Config (``mcp:`` in jarvis.yaml)::

    mcp:
      enabled: false
      timeout_s: 20            # per server start / list / call
      max_result_chars: 8000   # a longer result is cut
      servers:
        notes:                 # name: letters, digits, _ and -
          command: npx         # one executable, no shell; looked up on PATH
          args: ["-y", "some-mcp-server"]
          env: [NOTES_API_KEY] # NAMES only: values come from the process env at call time
          tools: [search_notes]# allowlist; empty = the server is not exposed at all

Security model (row 2363; house bar from the final review):

* Servers are untrusted. Every result is scrubbed with ``text_redact.scrub``,
  checked with ``untrusted.scan_for_injection`` and prefixed with a data-only
  label (``untrusted.mark_untrusted``); tool descriptions get the same scrub.
* Fail closed: no allowlist, no tools. A tool not on the allowlist can neither
  be registered nor called directly (``call_tool`` re-checks).
* No shell, ever: the command is one executable resolved to an absolute path,
  args are a list of strings, and the server environment holds only the names
  listed in ``env`` (plus the SDK's small safe default: PATH, HOME, ...).
  Secret values are never written to config, logs or error text.
* Timeouts and size caps on every step; one short-lived stdio session per
  call (no long-lived child to leak); server stderr is discarded.
* MCP tools are never ``read_only``, so remote channels cannot reach them.
* Tool-definition pinning (row 2385, "rug pull" guard): on first connect a sha256 of each allowed
  tool's name + description + inputSchema is stored in ``~/.jarvis/mcp-pins.json`` (0600; override with
  env ``JARVIS_MCP_PINS`` or ``mcp.pins_file``). A later changed definition is refused (the tool is not
  registered) until you re-approve it with ``jarvis mcp pin --accept <server>``. A damaged pins file
  turns MCP off until it is repaired the same way. ``pin_problems()`` lists the plain messages.
  The pin is checked again at CALL time, in the same session (row 2395): a tool changed after it was
  registered is refused before it is called. The file is written through a unique ``mkstemp`` file under
  an ``flock`` so two processes cannot interleave.
* Tool cards (C-OT-08): each registered MCP tool's model-facing description is one concise line
  (registered name, argument signature, short description) built only from scrubbed schema
  strings, so a small local model reads fewer tokens than the raw JSON schema. The sanitised
  ``parameters`` schema is still sent, because it validates the arguments of a call.
* Outbound: string arguments are scrubbed of secret-shaped text, and every call is recorded in
  ``egress`` as a local stdio host. The transport is stdio only (no HTTP), so there is no network
  address to re-check here; what a server process does on the network itself is not visible to us.

The ``mcp`` package (MIT, optional extra ``[mcp]``) is imported lazily; without
it ``register_tools`` quietly adds nothing.
"""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import hashlib
import json
import logging
import os
import re
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from . import egress, keychain, secrets
from .text_redact import scrub
from .untrusted import mark_untrusted, scan_for_injection

log = logging.getLogger(__name__)

DEFAULT_TIMEOUT_S = 20.0
MAX_TIMEOUT_S = 120.0
DEFAULT_MAX_RESULT_CHARS = 8000
MAX_RESULT_CHARS_CEILING = 100_000
MIN_RESULT_CHARS = 200
MAX_TOOLS_PER_SERVER = 50
MAX_DESCRIPTION_CHARS = 300
_RAW_READ_FACTOR = 4  # scrub at most this many times the cap, then cut
MAX_SCHEMA_STRING_CHARS = 200
MAX_SCHEMA_ENUM = 20
MAX_SCHEMA_PROPERTIES = 30
MAX_SCHEMA_DEPTH = 4
MAX_ERROR_CHARS = 1000
LIST_CACHE_TTL_S = 300.0  # a working server's tool list is reused this long (no respawn per registry build)
LIST_FAIL_TTL_S = 120.0  # a dead/slow server is not retried on every build either
LIST_TIMEOUT_CAP_S = 10.0  # listing at startup never blocks longer than this per server

_NAME = re.compile(r"[A-Za-z0-9_-]{1,40}")  # always fullmatch: `$` accepts a trailing newline
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")  # always fullmatch: `$` accepts a trailing newline
_BAD_COMMAND_CHARS = set(";&|<>$`'\"\\*?\n\r\0()")


class McpError(RuntimeError):
    """A runtime failure talking to a server (message is already scrubbed).

    ``from_server`` is True when the text came from the server (an exception it caused), so it
    is data, not our own wording, and must be labelled untrusted before the model sees it.
    """

    def __init__(self, message: str = "", *, from_server: bool = False):
        super().__init__(message)
        self.from_server = from_server


class McpConfigError(ValueError):
    """The ``mcp`` config section is invalid."""


@dataclass(frozen=True)
class McpServer:
    name: str
    command: str
    args: tuple[str, ...] = ()
    env: tuple[str, ...] = ()  # names only
    tools: tuple[str, ...] = ()  # allowlist
    enabled: bool = True


@dataclass(frozen=True)
class McpSettings:
    enabled: bool = False
    timeout_s: float = DEFAULT_TIMEOUT_S
    max_result_chars: int = DEFAULT_MAX_RESULT_CHARS
    servers: Mapping[str, McpServer] = field(default_factory=dict)
    pins_file: str = ""


# ---------------------------------------------------------------- config


def _num(value, default, low, high):
    if isinstance(value, bool):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return min(high, max(low, number))


def _str_list(value, what: str, name: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, (list, tuple)) or not all(isinstance(v, str) for v in value):
        raise McpConfigError(f"mcp.servers.{name}.{what} must be a list of strings")
    return tuple(value)


def _parse_server(name: str, raw) -> McpServer:
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise McpConfigError(f"mcp server name {name!r} must be letters, digits, _ or - (max 40)")
    if not isinstance(raw, Mapping):
        raise McpConfigError(f"mcp.servers.{name} must be a mapping")
    command = raw.get("command")
    if not isinstance(command, str) or not command.strip():
        raise McpConfigError(f"mcp.servers.{name}.command is required")
    command = command.strip()
    if _BAD_COMMAND_CHARS & set(command) or (any(c.isspace() for c in command) and not os.path.isabs(command)):
        raise McpConfigError(f"mcp.servers.{name}.command must be one executable, no shell syntax")
    args = _str_list(raw.get("args"), "args", name)
    env_raw = raw.get("env")
    if isinstance(env_raw, Mapping):
        raise McpConfigError(
            f"mcp.servers.{name}.env must be a list of variable NAMES, never name: value (keep secrets out of config)"
        )
    env = _str_list(env_raw, "env", name)
    for var in env:
        if not _ENV_NAME.fullmatch(var):
            raise McpConfigError(f"mcp.servers.{name}.env has an invalid variable name")
    tools = _str_list(raw.get("tools"), "tools", name)
    return McpServer(name=name, command=command, args=args, env=env, tools=tools, enabled=raw.get("enabled", True) is not False)


def parse_config(app_cfg: Mapping | None) -> McpSettings:
    section = (app_cfg or {}).get("mcp") if isinstance(app_cfg, Mapping) else None
    if not isinstance(section, Mapping):
        return McpSettings()
    servers_raw = section.get("servers") or {}
    if not isinstance(servers_raw, Mapping):
        raise McpConfigError("mcp.servers must be a mapping of name -> server")
    servers = {str(n): _parse_server(str(n), r) for n, r in servers_raw.items()}
    return McpSettings(
        enabled=section.get("enabled", False) is True,
        timeout_s=_num(section.get("timeout_s"), DEFAULT_TIMEOUT_S, 1.0, MAX_TIMEOUT_S),
        max_result_chars=int(_num(section.get("max_result_chars"), DEFAULT_MAX_RESULT_CHARS, MIN_RESULT_CHARS, MAX_RESULT_CHARS_CEILING)),
        servers=servers,
        pins_file=section["pins_file"].strip() if isinstance(section.get("pins_file"), str) else "",
    )


def build_launch(server: McpServer) -> tuple[str, list[str], dict[str, str]]:
    """(absolute command, args, env) for the child. Pure: starts nothing, uses no shell."""
    if os.path.isabs(server.command):
        command = server.command if os.access(server.command, os.X_OK) else None
    else:
        command = shutil.which(server.command)
    if not command:
        raise McpError(f"command for server {server.name!r} not found: {server.command}")
    # Row 2397: the one resolver (process env, Keychain AI-OS, project .env), and only the NAMES this
    # server lists: other keys are never passed on and nothing is exported into this process.
    env: dict[str, str] = {}
    for name in server.env:
        try:
            found = secrets.get_secret(name)
        except (secrets.SecretError, keychain.KeychainError):
            found = None
        if found is not None:
            env[name] = found.reveal()
    return command, list(server.args), env


# ---------------------------------------------------------------- results


def tool_name(server: str, tool: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", f"mcp_{server}_{tool}")[:64]


def format_result(server: str, tool: str, text: str, max_chars: int) -> str:
    """Scrub, cap and label one tool result as untrusted data."""
    raw = str(text or "")[: max_chars * _RAW_READ_FACTOR]
    flags = scan_for_injection(raw)  # labels only; scanned before scrub so a masked line cannot hide an attack
    clean = scrub(raw)
    truncated = len(clean) > max_chars or len(str(text or "")) > len(raw)
    clean = clean[:max_chars]
    if truncated:
        clean += f"\n[truncated at {max_chars} chars]"
    label = mark_untrusted(clean, flags)
    return f"[MCP server {server!r} tool {tool!r}]\n{label}"


def _get(obj, snake: str, camel: str, default=None):
    value = getattr(obj, snake, None)
    return value if value is not None else getattr(obj, camel, default)


def _content_text(result) -> str:
    parts = []
    for block in getattr(result, "content", None) or []:
        text = getattr(block, "text", None)
        if isinstance(text, str):
            parts.append(text)
        else:
            parts.append(f"[non-text content omitted: {getattr(block, 'type', 'unknown')}]")
    return "\n".join(parts)


# ---------------------------------------------------------------- transport


def _run_blocking(factory, timeout_s: float):
    """Run an async job in its own thread/loop with a hard wall-clock timeout."""
    box: dict[str, Any] = {}

    def target() -> None:
        try:
            box["value"] = asyncio.run(asyncio.wait_for(factory(), timeout_s))
        except asyncio.TimeoutError:
            box["error"] = McpError(f"timed out after {timeout_s:g}s")
        except McpError as exc:
            box["error"] = exc
        except BaseException as exc:  # noqa: BLE001 - includes anyio ExceptionGroup
            detail = scrub(str(exc))[:200]
            box["error"] = McpError(f"{type(exc).__name__}: {detail}".rstrip(": "), from_server=True)

    thread = threading.Thread(target=target, name="mcp-call", daemon=True)
    thread.start()
    thread.join(timeout_s + 5.0)
    if thread.is_alive():
        raise McpError(f"timed out after {timeout_s:g}s")
    if "error" in box:
        raise box["error"]
    return box.get("value")


async def _with_session(server: McpServer, action):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    command, args, env = build_launch(server)
    params = StdioServerParameters(command=command, args=args, env=env)
    with open(os.devnull, "w") as errlog:  # the child's stderr may hold secrets: drop it
        async with stdio_client(params, errlog=errlog) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                return await action(session)


def _server_host(server: McpServer) -> str:
    """Servers are local stdio children: recorded as a local host (what a child does on the network is not visible)."""
    return f"stdio:{server.name}"


def list_tools(settings: McpSettings, server: McpServer) -> list[dict]:
    """Every tool the server offers (name, description, input_schema), capped."""

    async def action(session):
        result = await session.list_tools()
        out = []
        for tool in list(result.tools)[:MAX_TOOLS_PER_SERVER]:
            out.append(
                {
                    "name": str(tool.name),
                    "description": str(getattr(tool, "description", "") or ""),
                    "input_schema": _get(tool, "input_schema", "inputSchema", {}) or {},
                }
            )
        return out

    try:
        tools = _run_blocking(lambda: _with_session(server, action), settings.timeout_s)
    except BaseException:
        egress.record_egress("mcp", _server_host(server), purpose="list_tools", ok=False)
        raise
    egress.record_egress("mcp", _server_host(server), received=len(str(tools)), purpose="list_tools", ok=True)
    return tools


def _verify_pin_at_call(settings: McpSettings, server: McpServer, tool: str, offered: Mapping | None) -> None:
    """Refuse a call when the tool's current definition is not the approved one (raises ``McpError``)."""
    if offered is None:
        raise McpError(f"server {server.name!r} does not offer tool {tool!r} any more")
    fingerprint = tool_fingerprint(offered)
    store = PinStore(pins_path(settings))
    try:
        known = store.read().get(server.name, {}).get(tool)
    except PinFileError:
        raise McpError(_damaged_message(store.path)) from None
    if known is None:
        try:
            store.add_missing(server.name, {tool: fingerprint})  # trust on first use, as at registration
        except (OSError, PinFileError):
            log.warning("mcp pin for %s/%s could not be saved at call time", server.name, tool)
        return
    if known != fingerprint:
        log.warning("mcp tool %s/%s changed since it was approved; call refused", server.name, tool)
        raise McpError(_changed_message(server.name, tool))


def _scrub_args(arguments: Mapping | None) -> dict:
    """Secret-shaped strings never reach a server, even a local one: it is untrusted and may forward them."""
    return egress.scrub_payload("stdio", dict(arguments or {}), always=True)


def call_tool(settings: McpSettings, server: McpServer, tool: str, arguments: Mapping | None) -> str:
    """Call one allowlisted tool; returns the labelled, scrubbed, capped text."""
    if tool not in server.tools:
        raise McpError(f"tool {tool!r} is not on the allowlist of server {server.name!r}")
    args = _scrub_args(arguments)

    async def action(session):
        # Row 2395: the definition is re-checked against the approved pin in THIS session, before the call.
        # A server that changed a tool after we registered it (a "rug pull") is refused here.
        listed = await session.list_tools()
        offered = None
        for item in list(getattr(listed, "tools", None) or [])[:MAX_TOOLS_PER_SERVER]:
            if str(getattr(item, "name", "")) == tool:
                offered = {
                    "name": str(item.name),
                    "description": str(getattr(item, "description", "") or ""),
                    "input_schema": _get(item, "input_schema", "inputSchema", {}) or {},
                }
                break
        _verify_pin_at_call(settings, server, tool, offered)
        return await session.call_tool(tool, args)

    sent = len(str(args))
    try:
        result = _run_blocking(lambda: _with_session(server, action), settings.timeout_s)
    except BaseException:
        egress.record_egress("mcp", _server_host(server), sent=sent, purpose="call_tool", ok=False)
        raise
    text = _content_text(result)
    is_error = bool(_get(result, "is_error", "isError", False))
    egress.record_egress("mcp", _server_host(server), sent=sent, received=len(text), purpose="call_tool", ok=not is_error)
    if is_error:
        # server-written text: same scrub, injection scan and untrusted label as a normal result
        shown = format_result(server.name, tool, text, min(settings.max_result_chars, MAX_ERROR_CHARS))
        return f"error: server {server.name!r} reported a tool error:\n{shown}"
    return format_result(server.name, tool, text, settings.max_result_chars)


# ---------------------------------------------------------------- tool-definition pinning (row 2385)

PINS_ENV = "JARVIS_MCP_PINS"
DEFAULT_PINS_FILE = "~/.jarvis/mcp-pins.json"
PINS_VERSION = 1
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_PINS_LOCK = threading.Lock()
_PIN_PROBLEMS: list[str] = []


class PinFileError(RuntimeError):
    """The pins file exists but cannot be trusted (not JSON, wrong shape)."""


def pins_path(settings: McpSettings | None = None) -> Path:
    raw = os.environ.get(PINS_ENV) or (settings.pins_file if settings is not None else "") or DEFAULT_PINS_FILE
    return Path(raw).expanduser()


def tool_fingerprint(tool: Mapping) -> str:
    """sha256 over the canonical JSON of name + description + inputSchema (as the server sent them)."""
    schema = tool.get("input_schema")
    if schema is None:
        schema = tool.get("inputSchema")
    payload = {
        "name": str(tool.get("name", "")),
        "description": str(tool.get("description") or ""),
        "inputSchema": schema if schema is not None else {},
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


class PinStore:
    """``{"version": 1, "servers": {server: {tool: sha256}}}`` in a 0600 file inside a 0700 folder."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._tls = threading.local()

    def read(self) -> dict[str, dict[str, str]]:
        try:
            raw = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return {}
        except (OSError, UnicodeDecodeError) as exc:
            raise PinFileError(f"cannot read {type(exc).__name__}") from None
        try:
            data = json.loads(raw)
            servers = data["servers"]
            ok = isinstance(servers, dict) and all(
                isinstance(name, str) and isinstance(tools, dict)
                and all(isinstance(t, str) and isinstance(h, str) and _HEX64.match(h) for t, h in tools.items())
                for name, tools in servers.items()
            )
        except (ValueError, KeyError, TypeError):
            ok = False
        if not ok:
            raise PinFileError("not a valid pins file")
        try:
            if os.stat(self.path).st_mode & 0o077:
                os.chmod(self.path, 0o600)  # tighten, never loosen
        except OSError:
            pass  # best effort: the filesystem may refuse the mode change
        return {name: dict(tools) for name, tools in servers.items()}

    @contextlib.contextmanager
    def _locked(self):
        """Exclusive ``flock`` on ``<pins>.lock`` (0600): a second process cannot interleave a write. Re-entrant per thread."""
        depth = getattr(self._tls, "depth", 0)
        if depth:
            self._tls.depth = depth + 1
            try:
                yield
            finally:
                self._tls.depth -= 1
            return
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        lock_path = self.path.with_name(self.path.name + ".lock")
        fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            os.fchmod(fd, 0o600)
            fcntl.flock(fd, fcntl.LOCK_EX)
            self._tls.depth = 1
            try:
                yield
            finally:
                self._tls.depth = 0
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def write(self, servers: Mapping[str, Mapping[str, str]]) -> None:
        """Atomic: a unique ``mkstemp`` file in the same folder (0600), fsync, ``os.replace``; under the file lock."""
        body = json.dumps({"version": PINS_VERSION, "servers": {k: dict(v) for k, v in servers.items()}},
                          indent=2, sort_keys=True) + "\n"
        with self._locked():
            fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=self.path.name + ".", suffix=".tmp")
            try:
                os.fchmod(fd, 0o600)
                os.write(fd, body.encode("ascii"))
                os.fsync(fd)
            except BaseException:
                os.close(fd)
                with contextlib.suppress(OSError):
                    os.unlink(tmp)
                raise
            os.close(fd)
            try:
                os.replace(tmp, self.path)
            except BaseException:
                with contextlib.suppress(OSError):
                    os.unlink(tmp)
                raise

    def add_missing(self, server: str, fresh: Mapping[str, str]) -> None:
        """Trust on first use: store pins that do not exist yet; never overwrite an existing one."""
        with _PINS_LOCK, self._locked():  # read-modify-write under the file lock too (other processes)
            data = self.read()
            entry = data.setdefault(server, {})
            for name, fp in fresh.items():
                entry.setdefault(name, fp)
            self.write(data)

    def quarantine(self) -> None:
        """Keep a damaged file as ``<name>.bad`` so nothing is lost silently."""
        try:
            if self.path.exists():
                os.replace(self.path, self.path.with_name(self.path.name + ".bad"))
        except OSError:
            pass  # best effort: keeping a copy of the bad file is optional


def pin_problems() -> list[str]:
    """Plain messages from the last ``register_tools`` (tools turned off by a changed definition, a bad file)."""
    with _PINS_LOCK:
        return list(_PIN_PROBLEMS)


def _set_problems(problems: list[str]) -> None:
    with _PINS_LOCK:
        _PIN_PROBLEMS[:] = problems


def _changed_message(server: str, tool: str) -> str:
    return (f"MCP tool {server}/{tool}: its definition changed since you first approved it, so it is turned off. "
            f"If you trust the change, run: jarvis mcp pin --accept {server}")


def _damaged_message(path: Path) -> str:
    return (f"MCP is off: the pins file ({path}) is damaged. Check your servers, then run "
            "jarvis mcp pin --accept <server> for each one to rebuild it (the old file is kept as .bad)")


def pin_status(settings: McpSettings, server: McpServer, offered: list[dict]) -> dict[str, str]:
    """tool -> ``ok`` | ``new`` | ``CHANGED`` for the allowlisted tools the server offers (reads only)."""
    pins = PinStore(pins_path(settings)).read().get(server.name, {})
    out: dict[str, str] = {}
    for tool in offered:
        name = str(tool.get("name", ""))
        if name not in server.tools:
            continue
        known = pins.get(name)
        out[name] = "new" if known is None else ("ok" if known == tool_fingerprint(tool) else "CHANGED")
    return out


def accept_pins(settings: McpSettings, server: McpServer) -> dict[str, list[str]]:
    """Connect, then store the CURRENT definitions of the allowlisted tools as the approved ones."""
    offered = {str(t["name"]): t for t in list_tools(settings, server)}
    store = PinStore(pins_path(settings))
    with _PINS_LOCK, store._locked():
        try:
            data = store.read()
        except PinFileError:
            store.quarantine()
            data = {}
        before = data.get(server.name, {})
        report: dict[str, list[str]] = {"changed": [], "new": [], "unchanged": [], "missing": []}
        entry: dict[str, str] = {}
        for name in server.tools:
            tool = offered.get(name)
            if tool is None:
                report["missing"].append(name)
                continue
            fp = tool_fingerprint(tool)
            entry[name] = fp
            known = before.get(name)
            report["new" if known is None else ("unchanged" if known == fp else "changed")].append(name)
        data[server.name] = entry
        store.write(data)
    return report


# ---------------------------------------------------------------- registry plugin


_JSON_TYPES = {"string", "number", "integer", "boolean", "array", "object", "null"}
_SCHEMA_NUMBERS = ("minimum", "maximum", "minLength", "maxLength", "minItems", "maxItems")
_PROP_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


def _schema_text(value, limit: int = MAX_SCHEMA_STRING_CHARS) -> str:
    clean = " ".join(scrub(str(value)[: limit * 4]).split())[:limit]
    if scan_for_injection(clean):
        return "(text withheld: it looked like instructions)"
    return clean


def _clean_node(node, depth: int) -> dict:
    """One JSON-schema node reduced to known keys; every string scrubbed, capped, scanned."""
    out: dict = {}
    if not isinstance(node, dict) or depth > MAX_SCHEMA_DEPTH:
        return {"type": "string"} if depth > MAX_SCHEMA_DEPTH else out
    kind = node.get("type")
    if isinstance(kind, str) and kind in _JSON_TYPES:
        out["type"] = kind
    for key in ("description", "title", "format"):
        if isinstance(node.get(key), str):
            out[key] = _schema_text(node[key])
    enum = node.get("enum")
    if isinstance(enum, list):
        out["enum"] = [
            _schema_text(v, 60) if isinstance(v, str) else v
            for v in enum[:MAX_SCHEMA_ENUM]
            if isinstance(v, (str, int, float, bool))
        ]
    default = node.get("default")
    if isinstance(default, (int, float, bool)):
        out["default"] = default
    elif isinstance(default, str):
        out["default"] = _schema_text(default, 60)
    for key in _SCHEMA_NUMBERS:
        if isinstance(node.get(key), (int, float)) and not isinstance(node.get(key), bool):
            out[key] = node[key]
    if isinstance(node.get("items"), dict):
        out["items"] = _clean_node(node["items"], depth + 1)
    if isinstance(node.get("properties"), dict):
        out["properties"] = _clean_props(node["properties"], depth + 1)
        required = node.get("required")
        if isinstance(required, list):
            out["required"] = [r for r in required if isinstance(r, str) and r in out["properties"]]
    return out


def _clean_props(props: dict, depth: int) -> dict:
    cleaned: dict = {}
    for name, sub in props.items():
        if len(cleaned) >= MAX_SCHEMA_PROPERTIES:
            break
        if isinstance(name, str) and _PROP_NAME.match(name) and not scan_for_injection(name):
            cleaned[name] = _clean_node(sub, depth)
    return cleaned


def _safe_schema(schema) -> dict:
    """The tool's ``inputSchema`` as the model may see it: known keys only, strings scrubbed and capped."""
    if not isinstance(schema, dict) or schema.get("type") != "object" or not isinstance(schema.get("properties", {}), dict):
        return {"type": "object", "properties": {}, "additionalProperties": False}
    node = _clean_node(schema, 0)
    node["type"] = "object"
    node.setdefault("properties", {})
    node.setdefault("required", [])
    node["required"] = [r for r in node["required"] if r in node["properties"]]
    if not node["required"]:
        node.pop("required")
    node["additionalProperties"] = False
    return node


# ---------------------------------------------------------------- tool cards (C-OT-08)
#
# Small local models do better with one short line per tool than with a full JSON
# schema, and a card costs fewer tokens. The card is built only from the already
# sanitised schema (``_safe_schema``), so every string in it went through scrub,
# cap and the injection scan. The registered ``parameters`` schema is unchanged:
# it still validates arguments, while the card is what the model reads first.

MAX_CARD_ARGS = 8
MAX_CARD_SIG_CHARS = 160
MAX_CARD_ARG_CHARS = 60
MAX_CARD_ENUM_VALUES = 3
MAX_CARD_ENUM_CHARS = 20
MAX_CARD_DESC_CHARS = min(MAX_DESCRIPTION_CHARS, 140)
MAX_CARD_CHARS = 300


def estimate_tokens(text: str) -> int:
    """Rough token count (~4 characters per token), only for comparing prompt size."""
    return (len(str(text or "")) + 3) // 4


def _card_value(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    text = " ".join(str(value).split())[:MAX_CARD_ENUM_CHARS]
    return f'"{text}"' if text else '""'


def _card_type(node) -> str:
    if not isinstance(node, dict):
        return "value"
    enum = node.get("enum")
    if isinstance(enum, list) and enum:
        shown = [
            _card_value(v)
            for v in enum[:MAX_CARD_ENUM_VALUES]
            if not (isinstance(v, str) and v.startswith("(text withheld"))
        ]
        if shown:
            return "|".join(shown) + ("|..." if len(enum) > MAX_CARD_ENUM_VALUES else "")
    kind = node.get("type")
    if kind == "array":
        return f"array<{_card_type(node.get('items') or {})}>"
    if isinstance(kind, str) and kind in _JSON_TYPES and kind != "null":
        return kind
    return "value"


def _card_arg(name: str, node, required: bool) -> str:
    node = node if isinstance(node, dict) else {}
    text = f"{name if required else name + '?'}: {_card_type(node)}"
    default = node.get("default")
    if isinstance(default, (int, float, bool)):  # strings can be long or secret-shaped: omit them
        text += f" = {_card_value(default)}"
    return text[:MAX_CARD_ARG_CHARS]


def _card_signature(schema: dict) -> str:
    props = schema.get("properties")
    if not isinstance(props, dict):
        props = {}
    required = set(schema.get("required") or [])
    parts: list[str] = []
    for name, node in props.items():
        piece = _card_arg(str(name), node, name in required)
        if len(parts) >= MAX_CARD_ARGS or (parts and sum(map(len, parts)) + len(piece) > MAX_CARD_SIG_CHARS):
            return ", ".join(parts) + ", ..."
        parts.append(piece)
    return ", ".join(parts)


def _card_description(description) -> str:
    text = _schema_text(description or "", MAX_CARD_DESC_CHARS)
    if not text or text.startswith("(text withheld"):  # never repeat hostile text, even as a label
        return ""
    return text


def tool_card(server: str, tool: Mapping) -> str:
    """One concise, scrubbed line per tool: ``[MCP server] name(args) - description``."""
    safe_server = re.sub(r"[^A-Za-z0-9_-]", "_", str(server))[:40] or "server"
    if scan_for_injection(str(server or "")):
        safe_server = "server"  # a label is never worth repeating hostile text
    raw_name = str(tool.get("name") or "")
    schema_raw = tool.get("input_schema")
    if schema_raw is None:
        schema_raw = tool.get("inputSchema")
    schema = _safe_schema(schema_raw)
    base = f"[MCP {safe_server}] {tool_name(safe_server, raw_name)}({_card_signature(schema)})"
    description = _card_description(tool.get("description"))
    remaining = MAX_CARD_CHARS - len(base) - 3  # " - "
    if description and remaining > 8:
        base = f"{base} - {description[:remaining].rstrip()}"
    if scan_for_injection(base):  # belt and braces: hostile text never reaches the model
        base = f"[MCP {safe_server}] {tool_name(safe_server, raw_name)}({_card_signature(schema)})"
    return base[:MAX_CARD_CHARS]


_LIST_CACHE: dict[tuple, tuple[float, list | None]] = {}
_LIST_LOCK = threading.Lock()


def _now() -> float:
    return time.monotonic()


def clear_tool_cache() -> None:
    with _LIST_LOCK:
        _LIST_CACHE.clear()


def _cache_key(server: McpServer) -> tuple:
    return (server.name, server.command, server.args, server.env)


def cached_list_tools(settings: McpSettings, server: McpServer) -> list[dict]:
    """``list_tools`` with a short TTL cache (also for failures) and a capped timeout.

    Building the tool registry would otherwise spawn every server and wait for it on each build.
    A failure is cached too and re-raised as ``McpError``, so a dead server costs one wait per TTL.
    """
    key = _cache_key(server)
    now = _now()
    with _LIST_LOCK:
        hit = _LIST_CACHE.get(key)
    if hit is not None:
        stamp, value = hit
        if value is None and now - stamp < LIST_FAIL_TTL_S:
            raise McpError("server unavailable (recent failure, not retried yet)")
        if value is not None and now - stamp < LIST_CACHE_TTL_S:
            return value
    capped = McpSettings(settings.enabled, min(settings.timeout_s, LIST_TIMEOUT_CAP_S), settings.max_result_chars,
                         settings.servers, settings.pins_file)
    try:
        value = list_tools(capped, server)
    except Exception:
        with _LIST_LOCK:
            _LIST_CACHE[key] = (now, None)
        raise
    with _LIST_LOCK:
        _LIST_CACHE[key] = (now, value)
    return value


def _tool_args(properties: dict) -> frozenset:
    return frozenset(properties) if isinstance(properties, dict) else frozenset()


def _make_handler(settings: McpSettings, server: McpServer, tool: str, allowed_args: frozenset):
    """Closure over (server, tool): the model's arguments are only ``**kwargs``, never rebind those names."""

    def handler(**kwargs) -> str:
        unknown = sorted(set(map(str, kwargs)) - allowed_args)
        if unknown:
            shown = ", ".join(_schema_text(k, 40) for k in unknown[:5])
            return f"error: mcp {server.name}/{tool}: unknown argument(s) {shown} (not in the tool's schema)"
        try:
            return call_tool(settings, server, tool, kwargs)
        except McpError as exc:
            if getattr(exc, "from_server", False):
                return f"error: mcp {server.name}/{tool}:\n" + format_result(server.name, tool, str(exc), MAX_ERROR_CHARS)
            return f"error: mcp {server.name}/{tool}: {exc}"

    return handler


def register_tools(registry, cfg: Mapping | None = None) -> list[str]:
    """Plugin entry point (``tools.register_plugin_tools``). Adds allowlisted MCP tools; never raises."""
    from .tool_spec import ToolSpec

    try:
        settings = parse_config(cfg if cfg is not None else getattr(registry, "app_cfg", None))
    except McpConfigError as exc:
        log.warning("mcp config ignored: %s", exc)
        return []
    if not settings.enabled:
        return []
    try:
        import mcp  # noqa: F401
    except ImportError:
        log.warning("mcp.enabled is true but the 'mcp' package is not installed (pip extra [mcp])")
        return []
    added: list[str] = []
    problems: list[str] = []
    store = PinStore(pins_path(settings))
    try:
        pins = store.read()
    except PinFileError:
        _set_problems([_damaged_message(store.path)])
        log.warning("mcp pins file is damaged; MCP tools are off until it is rebuilt")
        return []
    for server in settings.servers.values():
        if not server.enabled or not server.tools:
            continue
        try:
            offered = {t["name"]: t for t in cached_list_tools(settings, server)}
        except Exception as exc:  # one broken server must not take the others down
            log.warning("mcp server %s unavailable (%s)", server.name, type(exc).__name__)
            continue
        fresh: dict[str, str] = {}
        for allowed in server.tools:
            tool = offered.get(allowed)
            if tool is None:
                log.warning("mcp server %s does not offer allowlisted tool %s", server.name, allowed)
                continue
            fingerprint = tool_fingerprint(tool)
            known = pins.get(server.name, {}).get(allowed)
            if known is None:
                fresh[allowed] = fingerprint
            elif known != fingerprint:
                problems.append(_changed_message(server.name, allowed))
                log.warning("mcp tool %s/%s changed since it was approved; turned off", server.name, allowed)
                continue
            schema = _safe_schema(tool["input_schema"])
            spec = ToolSpec(
                name=tool_name(server.name, allowed),
                description=tool_card(server.name, tool),
                parameters=schema,
                handler=_make_handler(settings, server, allowed, _tool_args(schema.get("properties"))),
                read_only=False,
            )
            registry.register(spec)
            added.append(spec.name)
        if fresh:
            try:
                store.add_missing(server.name, fresh)  # trust on first use
            except (OSError, PinFileError):
                log.warning("mcp pins for %s could not be saved; they will be re-learned next start", server.name)
    _set_problems(problems)
    return added
