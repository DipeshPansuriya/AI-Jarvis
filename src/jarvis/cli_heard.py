"""``jarvis heard --last N``: print the last transcripts, the same list the desktop "What I heard" view shows (row 2426)."""

from __future__ import annotations

import argparse
import json
import sys

from . import heard

COMMANDS = frozenset({"heard"})


def register(sub) -> None:
    parser = sub.add_parser("heard", help="show what the speech-to-text stage heard (last transcripts)")
    parser.add_argument("--last", type=int, default=20, help="how many to show (default 20)")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument("--dir", default=None, help="history folder (default ~/.jarvis/heard)")


def run(args: argparse.Namespace) -> int:
    if args.last < 1:
        print("error: --last must be at least 1", file=sys.stderr)
        return 2
    entries = heard.HeardStore(args.dir).last(args.last)
    if args.json:
        print(json.dumps([e.to_dict() for e in entries], indent=2, ensure_ascii=False))
    else:
        for line in heard.format_entries(entries):
            print(line)
    return 0
