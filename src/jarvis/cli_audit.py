"""``jarvis audit verify`` (P3-03, C-OJ-10): check the hash chain in the audit logs.

  jarvis audit verify [PATH ...] [--config F] [--json]

With no PATH, verifies the system audit log (``system_access.audit_path``,
default ``~/.jarvis/system-audit.jsonl``) and the teams audit log
(``$JARVIS_TEAMS_AUDIT`` or ``~/.jarvis/teams-audit.jsonl``). Rotated files
(``audit.jsonl.1`` ... ``.N``) are checked oldest first, as one chain.

Each line carries the hash of the previous line and its own hash; the first
broken line is reported with its file and line number. Legacy lines without
chain fields are counted, not failed: old logs stay readable. Exit codes:
0 every file verifies, 1 a broken line was found, 2 usage error (an explicit
path does not exist).

Wiring in cli.py: ``cli_audit.register(sub)`` and
``if args.cmd in cli_audit.COMMANDS: return cli_audit.run(args)``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from . import audit_chain, teams
from .config import JarvisConfig

COMMANDS = frozenset({"audit"})
EXIT_BROKEN = 1
EXIT_USAGE = 2


def register(sub: argparse._SubParsersAction) -> None:
    parser = sub.add_parser("audit", help="audit logs: verify the hash chain")
    asub = parser.add_subparsers(dest="audit_cmd", required=True)
    verify = asub.add_parser("verify", help="report the first line whose hash or link to the previous line is broken")
    verify.add_argument(
        "paths",
        nargs="*",
        metavar="PATH",
        help="audit JSONL file(s); default: the system and teams audit logs",
    )
    verify.add_argument("--config", default="config/jarvis.yaml")
    verify.add_argument("--json", action="store_true")


def _default_paths(config_path: str) -> list[str]:
    try:
        from . import system_access as sa

        cfg = sa.SystemAccessConfig.from_raw(JarvisConfig.load(config_path).raw)
        system_path = cfg.audit_path
    except Exception:  # noqa: BLE001 - a broken config still gets the safe default
        from . import system_access as sa

        system_path = sa.DEFAULT_AUDIT_PATH
    paths = [str(system_path), str(teams.teams_audit_path())]
    seen: list[str] = []
    for path in paths:
        path = os.path.expanduser(path)
        if path not in seen:
            seen.append(path)
    return seen


def _problem_dict(report: audit_chain.FileReport) -> dict | None:
    problem = report.problem
    if problem is None:
        return None
    return {"path": problem.path, "line": problem.line, "reason": problem.reason}


def _report_dict(report: audit_chain.FileReport) -> dict:
    return {
        "path": report.path,
        "exists": report.exists,
        "lines": report.lines,
        "chained": report.chained,
        "legacy": report.legacy,
        "ok": report.ok,
        "note": report.note,
        "problem": _problem_dict(report),
    }


def run(args, *, paths: list[str] | None = None) -> int:
    provided = list(paths) if paths is not None else list(getattr(args, "paths", []) or [])
    explicit = bool(provided)
    requested = provided or _default_paths(getattr(args, "config", "config/jarvis.yaml"))

    reports = [audit_chain.verify_path(path) for path in requested]

    if explicit:
        missing = [report.path for report in reports if not report.exists]
        if missing:
            for path in missing:
                print(f"error: no such audit log: {path}", file=sys.stderr)
            return EXIT_USAGE

    as_json = bool(getattr(args, "json", False))
    broken = [report for report in reports if not report.ok]
    if as_json:
        print(json.dumps({"ok": not broken, "checked": len(reports),
                          "files": [_report_dict(report) for report in reports]}, ensure_ascii=False, indent=2))
    else:
        for report in reports:
            if not report.exists:
                print(f"missing  {report.path}  (no audit log yet)")
            elif not report.ok:
                assert report.problem is not None
                print(f"BROKEN   {report.problem.path}:{report.problem.line}  {report.problem.reason}")
            else:
                detail = f"{report.lines} line(s): {report.chained} chained, {report.legacy} legacy"
                if report.note:
                    detail += f"  ({report.note})"
                print(f"ok       {report.path}  {detail}")
        if broken:
            print(f"{len(broken)} of {len(reports)} file(s) broken", file=sys.stderr)
    return EXIT_BROKEN if broken else 0
