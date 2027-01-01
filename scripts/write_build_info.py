#!/usr/bin/env python3
"""Installer helper (row 2405): tell the runtime copy which commit it is and where its source lives.

The installed app runs a COPY of the repo without ``.git`` (see ``Install AI-OS.command``), so it could not say
which version it is nor find the checkout to update from. After the copy this script:

* writes ``<runtime>/.build-info.json`` = ``{commit, describe, branch, built}`` (what ``jarvis/version.py`` reads);
* sets ``update.repo`` in ``<runtime>/config/jarvis.yaml`` to the checkout path (only when it is a git checkout),
  editing that one line so the rest of the file, comments included, stays byte for byte the same.

Standard library only; touches nothing outside the runtime folder; never raises into the installer.
Usage: ``write_build_info.py <checkout> <runtime>``
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

BUILD_INFO = ".build-info.json"


def _git(root: Path, *args: str) -> str:
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_OPTIONAL_LOCKS="0", LC_ALL="C")
    try:
        proc = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, timeout=15,
                              check=False, env=env)
    except (OSError, subprocess.SubprocessError):
        return ""
    return (proc.stdout or "").strip() if proc.returncode == 0 else ""


def is_checkout(path: Path) -> bool:
    top = _git(path, "rev-parse", "--show-toplevel")
    try:
        return bool(top) and Path(top).resolve() == Path(path).resolve()
    except OSError:
        return False


def _atomic_write(path: Path, text: str) -> None:
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass  # best-effort cleanup; the original error is re-raised
        raise


def write_build_info(checkout: Path, runtime: Path) -> dict:
    checkout, runtime = Path(checkout), Path(runtime)
    git = is_checkout(checkout)
    branch = _git(checkout, "rev-parse", "--abbrev-ref", "HEAD") if git else ""
    info = {
        "commit": _git(checkout, "rev-parse", "--short=9", "HEAD") if git else "",
        "describe": _git(checkout, "describe", "--tags", "--always", "--dirty") if git else "",
        "branch": "" if branch == "HEAD" else branch,
        "built": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    _atomic_write(runtime / BUILD_INFO, json.dumps(info, indent=2) + "\n")
    return info


_TOP_KEY = re.compile(r"^[A-Za-z_][\w-]*\s*:")
_UPDATE = re.compile(r"^update\s*:\s*(#.*)?$")
_REPO = re.compile(r"""^(?P<head>\s+repo\s*:)[ \t]*(?:"(?:[^"\\]|\\.)*"|'[^']*'|[^#\s]*)(?P<tail>.*)$""")


def set_update_repo(config: Path, checkout: Path) -> bool:
    """Set ``update.repo`` to ``checkout`` in a YAML config by editing one line. True when the file now says so."""
    config = Path(config)
    value = json.dumps(str(checkout))  # a JSON string is a valid YAML double-quoted scalar (quotes/newlines escaped)
    try:
        lines = config.read_text(encoding="utf-8").splitlines(keepends=True) if config.exists() else []
    except OSError:
        return False
    start = next((i for i, ln in enumerate(lines) if _UPDATE.match(ln.rstrip("\r\n"))), None)
    if start is None:
        sep = "" if not lines or lines[-1].endswith("\n") else "\n"
        lines.append(f"{sep}\nupdate:\n  repo: {value}\n")
    else:
        end = len(lines)
        for j in range(start + 1, len(lines)):
            if _TOP_KEY.match(lines[j]):
                end = j
                break
        for j in range(start + 1, end):
            m = _REPO.match(lines[j].rstrip("\r\n"))
            if m:
                lines[j] = f"{m.group('head')} {value}{m.group('tail')}\n"
                break
        else:
            lines.insert(start + 1, f"  repo: {value}\n")
    try:
        _atomic_write(config, "".join(lines))
    except OSError:
        return False
    return True


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 2:
        print("usage: write_build_info.py <checkout> <runtime>", file=sys.stderr)
        return 2
    checkout, runtime = Path(args[0]).expanduser(), Path(args[1]).expanduser()
    try:
        info = write_build_info(checkout, runtime)
        print(f"build-info: {info['commit'] or 'no git'} {info['branch']} -> {runtime / BUILD_INFO}")
        if is_checkout(checkout):
            ok = set_update_repo(runtime / "config" / "jarvis.yaml", checkout)
            print(f"update.repo: {'set to ' + str(checkout) if ok else 'could not be set (left as it was)'}")
        else:
            print("update.repo: not set (the source folder is not a git checkout)")
    except Exception as exc:  # noqa: BLE001 - never block the install over this
        print(f"build-info: skipped ({type(exc).__name__}: {exc})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
