"""`jarvis mcp list|test|pin` (row 2363, pin: row 2385). Same shape as cli_platform.py: ``COMMANDS``, ``register``, ``run``.

  jarvis mcp list [--config F] [--json]            configured servers (static: starts nothing, shows no env values)
  jarvis mcp test SERVER [--config F] [--json]     start one server and show its tools vs the allowlist
  jarvis mcp pin [--json]                          show the pinned tool-definition hashes (starts nothing)
  jarvis mcp pin --accept SERVER                   re-approve the server's CURRENT tool definitions (row 2385)

Wiring (cli.py is not edited by this lane; one-line wiring for the cli.py owner)::

    from . import cli_mcp            # next to `from . import cli_platform ...`
    cli_mcp.register(sub)            # next to `cli_platform.register(sub)`
    if args.cmd in cli_mcp.COMMANDS: # next to the cli_platform dispatch
        return cli_mcp.run(args)
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from . import mcp_client
from .connectors.common import clean_text
from .config import ConfigError, JarvisConfig

COMMANDS = frozenset({"mcp"})


def _load(args) -> mcp_client.McpSettings:
    cfg = JarvisConfig.load(args.config)
    return mcp_client.parse_config(cfg.raw)


def _cmd_list(args) -> int:
    settings = _load(args)
    rows = []
    for server in settings.servers.values():
        rows.append(
            {
                "name": server.name,
                "enabled": server.enabled,
                "command": server.command,
                "args": len(server.args),
                "env": [{"name": n, "set": n in os.environ} for n in server.env],  # names + set/unset, never values
                "tools": list(server.tools),
            }
        )
    if args.json:
        print(json.dumps({"enabled": settings.enabled, "servers": rows}, indent=2))
        return 0
    print(f"MCP is {'ON' if settings.enabled else 'OFF (mcp.enabled: false)'}")
    if not rows:
        print("No servers configured under mcp.servers.")
    for row in rows:
        env = ", ".join(f"{e['name']}={'set' if e['set'] else 'NOT SET'}" for e in row["env"]) or "-"
        tools = ", ".join(row["tools"]) or "(none: server not exposed)"
        state = "on" if row["enabled"] else "off"
        print(f"{row['name']:<16} {state:<4} {row['command']}  env: {env}  allowed tools: {tools}")
    return 0


def _cmd_test(args) -> int:
    settings = _load(args)
    server = settings.servers.get(args.server)
    if server is None:
        print(f"error: unknown MCP server {args.server!r}; known: {', '.join(settings.servers) or 'none'}", file=sys.stderr)
        return 1
    try:
        offered = mcp_client.list_tools(settings, server)
    except (mcp_client.McpError, ImportError) as exc:
        print(f"error: could not start {args.server!r}: {exc}", file=sys.stderr)
        return 1
    try:
        pin_state = mcp_client.pin_status(settings, server, offered)
    except mcp_client.PinFileError:
        pin_state = {}
        print("warning: the pins file is damaged; run `jarvis mcp pin --accept " + server.name + "` to rebuild it", file=sys.stderr)
    tools = [{"name": clean_text(t["name"], 80).replace("\n", " "), "allowed": t["name"] in server.tools,
              "pin": pin_state.get(t["name"], "")} for t in offered]
    if args.json:
        print(json.dumps({"server": server.name, "tools": tools}, indent=2))
        return 0
    print(f"{server.name}: {len(tools)} tool(s) offered")
    for t in tools:
        pin = f"  [pin: {t['pin']}]" if t["pin"] else ""
        print(f"  {'allowed' if t['allowed'] else 'blocked'}  {t['name']}{pin}")
    if any(t["pin"] == "CHANGED" for t in tools):
        print(f"  A tool definition changed since you approved it and is turned off. "
              f"If you trust it: jarvis mcp pin --accept {server.name}")
    offered_names = {t["name"] for t in offered}
    for name in [n for n in server.tools if n not in offered_names]:
        name = clean_text(name, 80).replace("\n", " ")
        print(f"  MISSING  {name} (allowlisted but the server does not offer it)")
    return 0


def _cmd_pin(args) -> int:
    settings = _load(args)
    if args.accept:
        server = settings.servers.get(args.accept)
        if server is None:
            print(f"error: unknown MCP server {args.accept!r}; known: {', '.join(settings.servers) or 'none'}", file=sys.stderr)
            return 1
        try:
            report = mcp_client.accept_pins(settings, server)
        except (mcp_client.McpError, ImportError, OSError) as exc:
            print(f"error: could not approve {args.accept!r}: {clean_text(exc, 200)}", file=sys.stderr)
            return 1
        if args.json:
            print(json.dumps({"server": server.name, **report}, indent=2))
            return 0
        print(f"Approved the current tool definitions of {server.name!r}.")
        for label in ("new", "changed", "unchanged", "missing"):
            names = ", ".join(clean_text(n, 80).replace("\n", " ") for n in report[label])
            if names:
                print(f"  {label}: {names}")
        return 0
    try:
        pins = mcp_client.PinStore(mcp_client.pins_path(settings)).read()
    except mcp_client.PinFileError:
        print("error: the pins file is damaged; run `jarvis mcp pin --accept SERVER` for each server to rebuild it", file=sys.stderr)
        return 1
    short = {server: {tool: digest[:12] for tool, digest in tools.items()} for server, tools in pins.items()}
    if args.json:
        print(json.dumps({"servers": short}, indent=2))
        return 0
    if not short:
        print("No tool definitions are pinned yet (they are pinned the first time a server connects).")
    for server, tools in short.items():
        for tool, digest in tools.items():
            print(f"{clean_text(server, 40):<16} {clean_text(tool, 60)}  {digest}")
    return 0


def register(sub: argparse._SubParsersAction) -> None:
    parser = sub.add_parser("mcp", help="MCP client: list configured servers / test one (default OFF)")
    mcp_sub = parser.add_subparsers(dest="mcp_cmd", required=True)
    lst = mcp_sub.add_parser("list", help="show configured MCP servers (starts nothing)")
    lst.add_argument("--config", default="config/jarvis.yaml")
    lst.add_argument("--json", action="store_true")
    tst = mcp_sub.add_parser("test", help="start one server and list its tools against the allowlist")
    tst.add_argument("server")
    tst.add_argument("--config", default="config/jarvis.yaml")
    tst.add_argument("--json", action="store_true")
    pin = mcp_sub.add_parser("pin", help="show pinned tool definitions, or re-approve a server's changed ones")
    pin.add_argument("--accept", metavar="SERVER", default=None, help="approve the server's current tool definitions")
    pin.add_argument("--config", default="config/jarvis.yaml")
    pin.add_argument("--json", action="store_true")


def run(args: argparse.Namespace) -> int:
    try:
        return {"list": _cmd_list, "test": _cmd_test, "pin": _cmd_pin}[args.mcp_cmd](args)
    except (ConfigError, mcp_client.McpConfigError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def main(argv: list[str] | None = None) -> int:
    """Standalone: ``python -m jarvis.cli_mcp list``."""
    parser = argparse.ArgumentParser(prog="jarvis")
    sub = parser.add_subparsers(dest="cmd", required=True)
    register(sub)
    return run(parser.parse_args(["mcp", *(argv if argv is not None else sys.argv[1:])]))


if __name__ == "__main__":
    raise SystemExit(main())
