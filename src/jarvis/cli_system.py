"""`jarvis system info|apps|top|run-template|audit|status` (row 2401, lane K5).

  jarvis system info [--json]                         CPU, memory, disk, battery, uptime, network, OS
  jarvis system apps [--json]                         apps that are open (not helper processes)
  jarvis system top [--by cpu|mem] [--limit N]        busiest processes (names and pids only)
  jarvis system run-template NAME [--param k=v ...]   run a command template from system_access.templates
  jarvis system audit [--last N] [--json]             the last entries of ~/.jarvis/system-audit.jsonl
  jarvis system status                                which tiers are on, approved folders, config problems

There is deliberately no ``--yes``: anything that changes the Mac asks on the terminal and refuses when
there is no interactive terminal, so a script (or a model driving a shell) cannot confirm for itself.
Same policy, same audit log and same limits as the voice tools: every call goes through ``SystemAccess``.

Wiring in cli.py: ``cli_system.register(sub)`` and ``if args.cmd in cli_system.COMMANDS: return cli_system.run(args)``.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Callable

from . import system_access as sa
from .config import JarvisConfig

COMMANDS = frozenset({"system"})
EXIT_USAGE = 2


def register(sub: argparse._SubParsersAction) -> None:
    parser = sub.add_parser("system", help="system access: info, apps, processes, command templates, audit log")
    ssub = parser.add_subparsers(dest="system_cmd", required=True)
    for name, help_ in (("info", "CPU, memory, disk, battery, uptime, network, OS version"),
                        ("apps", "apps that are open"), ("status", "which tiers are on")):
        p = ssub.add_parser(name, help=help_)
        p.add_argument("--config", default="config/jarvis.yaml")
        p.add_argument("--json", action="store_true")
    top = ssub.add_parser("top", help="busiest processes (names and pids only)")
    top.add_argument("--config", default="config/jarvis.yaml")
    top.add_argument("--by", choices=("cpu", "mem"), default="cpu")
    top.add_argument("--limit", type=int, default=5)
    top.add_argument("--json", action="store_true")
    run_t = ssub.add_parser("run-template", help="run a command template from the config (asks first unless read-only)")
    run_t.add_argument("--config", default="config/jarvis.yaml")
    run_t.add_argument("name")
    run_t.add_argument("--param", action="append", default=[], metavar="KEY=VALUE")
    run_t.add_argument("--json", action="store_true")
    audit = ssub.add_parser("audit", help="last entries of the system audit log")
    audit.add_argument("--config", default="config/jarvis.yaml")
    audit.add_argument("--last", type=int, default=20)
    audit.add_argument("--json", action="store_true")


def _build_access(args) -> sa.SystemAccess:
    try:
        cfg = sa.SystemAccessConfig.from_raw(JarvisConfig.load(getattr(args, "config", "config/jarvis.yaml")).raw)
    except Exception as exc:  # noqa: BLE001 - a broken config means the safe defaults, said plainly
        print(f"warning: could not read the config ({type(exc).__name__}); using the safe defaults", file=sys.stderr)
        cfg = sa.SystemAccessConfig.from_raw(None)
    return sa.SystemAccess(cfg)


def _show(res, as_json: bool) -> int:
    if as_json:
        print(json.dumps(res.as_dict(), ensure_ascii=False, indent=2, default=str))
        return 0 if res.ok else 1
    print(res.plain)
    data = res.data or {}
    for row in data.get("processes", []):
        print(f"  {row['pid']:>6}  {row['name']}  cpu {row['cpu_percent']}%  mem {row['mem_percent']}%")
    for name in data.get("apps", []):
        print(f"  {name}")
    if data.get("output"):
        print(data["output"])
    if res.undo_note and res.ok:
        print(f"  ({res.undo_note})")
    return 0 if res.ok else 1


def _parse_params(items: list[str]) -> dict | None:
    params: dict[str, str] = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key or key in params:
            return None
        params[key] = value
    return params


def _status(acc: sa.SystemAccess, as_json: bool) -> int:
    cfg = acc.cfg
    rows = {
        "read": cfg.read, "reversible": cfg.reversible, "files": cfg.files_enabled, "commands": cfg.commands,
        "shell": cfg.allow_arbitrary_shell, "network_commands": cfg.allow_network_commands,
    }
    info = {"tiers": rows, "folders": list(cfg.folders), "shortcuts": len(cfg.shortcuts), "templates": sorted(cfg.templates),
            "problems": list(cfg.errors)}
    if as_json:
        print(json.dumps(info, indent=2))
        return 0
    for name, on in rows.items():
        print(f"{name:<18} {'on' if on else 'off'}")
    print(f"approved folders   {len(cfg.folders)}" + ("" if cfg.folders else "  (files stay off until one is added)"))
    print(f"shortcuts allowed  {len(cfg.shortcuts)}    command templates {len(cfg.templates)}")
    for problem in cfg.errors:
        print(f"  problem: {problem}")
    return 0


def _audit(acc: sa.SystemAccess, args) -> int:
    rows = acc.audit.tail(max(1, min(500, args.last)))
    if args.json:
        print(json.dumps(rows, ensure_ascii=False, indent=2))
        return 0
    if not rows:
        print("no entries yet")
    for row in rows:
        print(f"{row.get('ts', '?')}  {row.get('who', '?'):<6} tier {row.get('tier', '?')}  {row.get('action', '?'):<14} "
              f"{row.get('phase', '?'):<9} {row.get('outcome', '')}  {str(row.get('detail', ''))[:70]}")
    return 0


def run(args: argparse.Namespace, *, access: sa.SystemAccess | None = None, ask: Callable[[str], bool] | None = None,
        interactive: bool | None = None) -> int:
    acc = access or _build_access(args)
    if interactive is None:
        interactive = sys.stdin.isatty() and sys.stdout.isatty()

    def confirm(title: str, text: str) -> bool:
        if ask is not None:
            return bool(ask(text))
        if not interactive:
            print("this needs your yes at an interactive terminal; nothing was run", file=sys.stderr)
            return False
        print(f"\n{title}\n\n{text}\n")
        try:
            return input("Run it? [y/N] ").strip().casefold() in ("y", "yes")
        except (EOFError, KeyboardInterrupt):
            return False

    acc.set_confirm(confirm)
    cmd = args.system_cmd
    as_json = bool(getattr(args, "json", False))
    with acc.as_who("cli"):
        if cmd == "info":
            return _show(acc.system_info(), as_json)
        if cmd == "apps":
            return _show(acc.running_apps(), as_json)
        if cmd == "top":
            return _show(acc.top_processes(args.by, args.limit), as_json)
        if cmd == "run-template":
            params = _parse_params(args.param)
            if params is None:
                print("error: --param must look like key=value, once per key", file=sys.stderr)
                return EXIT_USAGE
            return _show(acc.run_template(args.name, params), as_json)
        if cmd == "audit":
            return _audit(acc, args)
        if cmd == "status":
            return _status(acc, as_json)
    print(f"error: unknown system command {cmd!r}", file=sys.stderr)
    return EXIT_USAGE


def main(argv: list[str] | None = None) -> int:
    """Standalone: ``python -m jarvis.cli_system status``."""
    parser = argparse.ArgumentParser(prog="jarvis")
    sub = parser.add_subparsers(dest="cmd", required=True)
    register(sub)
    return run(parser.parse_args(["system", *(argv if argv is not None else sys.argv[1:])]))


if __name__ == "__main__":
    raise SystemExit(main())
