#!/usr/bin/env python
"""End-user entry point for read-only IMAP setup (same as `jarvis email setup`).

Usage:
    python scripts/setup_email.py
    python scripts/setup_email.py --host imap.gmail.com --username me@gmail.com --yes
    python scripts/setup_email.py --check-only

Nothing secret is written: the app password stays in the environment
variable named by `email.imap.password_env` (default JARVIS_EMAIL_PASSWORD).
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jarvis.cli import main  # noqa: E402


def run(argv=None) -> int:
    return main(["email", "setup", *(sys.argv[1:] if argv is None else argv)])


if __name__ == "__main__":
    raise SystemExit(run())
