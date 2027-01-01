"""`jarvis --version` and `jarvis update check|apply|rollback|status|env` (row 2400, lane K4).

  jarvis --version                         what is installed (version, commit, branch)
  jarvis update check [--json]             read-only: fetch the configured remote, list what is new
  jarvis update apply [--yes] [--json]     show the plan; with --yes: fast-forward, sync deps if needed,
                                           self-test, go back on failure
  jarvis update rollback [--yes]           undo the last applied update
  jarvis update status                     version, last checked, what is waiting (no network)
  jarvis update env [--json]               local model server / voice model versions vs the pinned ones

Wiring: ONE line in ``cli.main`` (``intercept`` handles only ``--version`` and ``update``; everything else
returns None and the normal parser runs)::

    if (rc := cli_update.intercept(argv)) is not None: return rc
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import update as upd
from . import version as ver

DEFAULT_CONFIG = "config/jarvis.yaml"


def load_raw(config_path: str | None) -> dict:
    """The config as a plain dict (shipped file + the user's override); never raises, no validation."""
    import os

    import yaml

    from .config import USER_CONFIG_PATH, _deep_merge

    raw: dict = {}
    for path in (Path(config_path or DEFAULT_CONFIG),
                 Path(os.environ.get("JARVIS_USER_CONFIG") or USER_CONFIG_PATH).expanduser()):
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else None
        except (OSError, yaml.YAMLError):
            data = None
        if isinstance(data, dict):
            raw = _deep_merge(raw, data)
    return raw


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="jarvis update", description="Check for and apply Jarvis updates")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default=DEFAULT_CONFIG)
    common.add_argument("--state", default=None, help=argparse.SUPPRESS)
    common.add_argument("--json", action="store_true", help="machine-readable output")
    sub = p.add_subparsers(dest="update_cmd", required=True)
    sub.add_parser("check", parents=[common], help="look for new versions (read-only)")
    ap = sub.add_parser("apply", parents=[common], help="update to the newest version")
    ap.add_argument("--yes", action="store_true", help="do it without asking")
    rb = sub.add_parser("rollback", parents=[common], help="undo the last update")
    rb.add_argument("--yes", action="store_true", help="do it without asking")
    sub.add_parser("status", parents=[common], help="version and last check")
    sub.add_parser("env", parents=[common], help="local model and voice model versions")
    return p


def intercept(argv: list[str] | None = None) -> int | None:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        return None
    if args[0] in ("--version", "-V"):
        print(f"jarvis {ver.version_string()}")
        return 0
    if args[0] != "update":
        return None
    try:
        parsed = _parser().parse_args(args[1:])
    except SystemExit as exc:
        return int(exc.code or 0)
    return run(parsed)


def _repo_or_explain(cfg: upd.UpdateSettings) -> Path | None:
    repo = upd.resolve_repo(cfg)
    if repo is None:
        print("I cannot find the Jarvis source folder to update (this copy has no git history).\n"
              "Set update.repo in your config to the folder you cloned Jarvis into, then try again.")
    return repo


def _confirm(args, plan_lines: list[str]) -> bool | None:
    """True = go ahead, False = declined, None = cannot ask (not interactive and no --yes)."""
    if args.yes:
        return True
    if not sys.stdin.isatty():
        return None
    return input("Type yes to continue: ").strip().lower() in ("yes", "y")


def _print_check(res: upd.CheckResult) -> None:
    print(res.message)
    for c in res.commits:
        print(f"  {c['sha']}  {c['subject']}")


def run(args) -> int:
    raw = load_raw(args.config)
    cfg = upd.settings(raw)
    cmd = args.update_cmd
    if cmd == "env":
        from . import doctor_updates

        return doctor_updates.run_cli(raw, as_json=args.json)
    if cmd == "status":
        info = ver.get_version()
        state = upd.load_state(args.state)
        print(f"Version: {ver.version_string()}")
        print(f"Last checked: {state.get('last_checked') or 'never'}")
        behind = int(state.get("behind") or 0)
        print(f"Waiting: {behind} new change{'s' if behind != 1 else ''}" if behind else "Waiting: nothing known")
        if info["source"] == "pyproject":
            print("(No git history here, so the exact commit is unknown.)")
        return 0
    repo = _repo_or_explain(cfg)
    if repo is None:
        return 1
    if cmd == "check":
        res = upd.check(repo, remote=cfg.remote, branch=cfg.branch, state_path=args.state)
        if args.json:
            print(json.dumps(res.to_dict(), indent=2))
        else:
            _print_check(res)
        return 0 if res.ok or res.offline else 1
    if cmd == "apply":
        plan = upd.plan_apply(repo, remote=cfg.remote, branch=cfg.branch, state_path=args.state,
                              deps_command=cfg.deps_command)
        if not plan.ok:
            print(plan.refusal)
            return 1
        if not plan.behind:
            print("You are up to date.")
            return 0
        print("This is what I will do:")
        for step in plan.steps:
            print(f"  - {step}")
        for c in plan.commits:
            print(f"      {c['sha']}  {c['subject']}")
        go = _confirm(args, plan.steps)
        if go is None:
            print("Nothing was changed. Run again with --yes to do this.")
            return 2
        if not go:
            print("Nothing was changed.")
            return 0
        res = upd.apply(repo, remote=cfg.remote, branch=cfg.branch, state_path=args.state,
                        deps_command=cfg.deps_command, plan=plan)  # the plan just shown: no second fetch
        print(res.message)
        return 0 if res.ok else 1
    if cmd == "rollback":
        state = upd.load_state(args.state)
        if not state.get("previous"):
            print("There is no update to undo.")
            return 1
        print(f"This will go back to {str(state['previous'])[:9]} (the version before the last update).")
        go = _confirm(args, [])
        if go is None:
            print("Nothing was changed. Run again with --yes to do this.")
            return 2
        if not go:
            print("Nothing was changed.")
            return 0
        res = upd.rollback(repo, state_path=args.state, deps_command=cfg.deps_command)
        print(res.message)
        return 0 if res.status == "rolled_back" else 1
    return 1
