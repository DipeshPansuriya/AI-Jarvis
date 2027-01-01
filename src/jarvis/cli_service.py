"""``jarvis service preview|install|uninstall|status`` (row 2399, lane K3). See ``service.py`` for the rules."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import service

COMMANDS = frozenset({"service"})


def register(sub) -> None:
    parser = sub.add_parser("service", help="start the scheduler at login (launchd): preview, install, uninstall, status")
    cmds = parser.add_subparsers(dest="service_cmd", required=True)
    for name, text in (
        ("preview", "print the exact plist and commands; changes nothing"),
        ("install", "write the plist and load it (needs --yes-i-approve)"),
        ("uninstall", "stop and remove the service (needs --yes-i-approve)"),
        ("status", "is it installed and running"),
    ):
        item = cmds.add_parser(name, help=text)
        item.add_argument("--config", default="config/jarvis.yaml")
        item.add_argument("--interval", type=float, default=service.DEFAULT_INTERVAL_S,
                          help="seconds between scheduler ticks (1 to 3600; a non-finite value falls back to 30)")
        if name in ("install", "uninstall"):
            item.add_argument("--yes-i-approve", action="store_true", dest="approve",
                              help="confirm that this may change this Mac (nothing happens without it)")
        if name == "status":
            item.add_argument("--json", action="store_true")


def _plan(args, home: Path | None, root: Path | None):
    raw: dict = {}
    try:
        from .config import JarvisConfig

        config = Path(args.config)
        if not config.is_absolute():
            config = (root or service.project_root()) / config
        raw = JarvisConfig.load(config, user_config=False).raw
    except Exception:  # noqa: BLE001 - the preview still works without a readable config
        raw = {}
    return service.build_plan(home=home, root=root, config=args.config, interval=args.interval, raw=raw)


def run(args: argparse.Namespace, *, runner=None, home: Path | None = None, root: Path | None = None) -> int:
    """Dispatch. ``runner``/``home``/``root`` are for tests (a fake launchctl and temp dirs)."""
    runner = runner or service.default_runner
    plan = _plan(args, home, root)
    try:
        if args.service_cmd == "preview":
            print(service.preview_text(plan))
            return 0
        if args.service_cmd == "status":
            info = service.status(plan, runner)
            if args.json:
                print(json.dumps(info, indent=2))
            else:
                state = "running" if info["loaded"] else ("installed, not loaded" if info["installed"] else "not installed")
                print(f"{info['label']}: {state}\n  plist: {info['plist']}\n  logs:  {', '.join(info['logs'])}")
            return 0
        if args.service_cmd == "install":
            for line in service.install(plan, runner, approve=bool(args.approve)):
                print(line)
            return 0
        if args.service_cmd == "uninstall":
            for line in service.uninstall(plan, runner, approve=bool(args.approve)):
                print(line)
            return 0
    except service.ServiceError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2 if "not approved" in str(exc) else 1
    print("error: unknown service command", file=sys.stderr)
    return 2
