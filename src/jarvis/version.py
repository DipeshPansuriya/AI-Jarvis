"""One place that says which Jarvis this is (row 2400, lane K4).

Single source: the ``version`` in ``pyproject.toml`` (repo root), plus the git commit and branch when
the folder is a git checkout. The installed app runs a COPY of the repo without ``.git`` (see
``Install AI-OS.command``), so that copy can carry a ``.build-info.json`` (commit, branch, built) that is
read instead. Nothing here touches the network and nothing raises.
"""

from __future__ import annotations

import json
import os
import subprocess
import tomllib
from pathlib import Path

BUILD_INFO = ".build-info.json"
FALLBACK_VERSION = "0.0.0"


def package_root() -> Path:
    """The repo (or runtime copy) folder: two levels above ``src/jarvis``."""
    return Path(__file__).resolve().parents[2]


def run_git(root: Path, *args: str, timeout: float = 10.0) -> tuple[int, str]:
    """Run ``git -C root ...``; (returncode, stdout). Never prompts, never raises."""
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_OPTIONAL_LOCKS="0", LC_ALL="C")
    try:
        proc = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True,
                              timeout=timeout, check=False, env=env)
    except (OSError, subprocess.SubprocessError):
        return 127, ""
    return proc.returncode, (proc.stdout or "").strip()


def is_checkout(root: Path) -> bool:
    """True when ``root`` itself is the top of a git work tree (not a folder inside another repo)."""
    code, top = run_git(root, "rev-parse", "--show-toplevel")
    if code != 0 or not top:
        return False
    try:
        return Path(top).resolve() == Path(root).resolve()
    except OSError:
        return False


def read_pyproject_version(root: Path) -> str:
    try:
        data = tomllib.loads((Path(root) / "pyproject.toml").read_text(encoding="utf-8"))
        return str((data.get("project") or {}).get("version") or "")
    except (OSError, ValueError):
        return ""


def _installed_version() -> str:
    try:
        from importlib.metadata import version as _v

        return _v("jarvis")
    except Exception:  # noqa: BLE001 - not installed as a package
        return ""


def _read_build_info(root: Path) -> dict:
    try:
        data = json.loads((Path(root) / BUILD_INFO).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def get_version(root: Path | None = None) -> dict:
    """``{version, commit, branch, describe, dirty, source}``; empty strings when unknown."""
    root = Path(root) if root is not None else package_root()
    info = {"version": read_pyproject_version(root) or _installed_version() or FALLBACK_VERSION,
            "commit": "", "branch": "", "describe": "", "dirty": False, "source": "pyproject"}
    if is_checkout(root):
        _, commit = run_git(root, "rev-parse", "--short=9", "HEAD")
        _, branch = run_git(root, "rev-parse", "--abbrev-ref", "HEAD")
        _, describe = run_git(root, "describe", "--tags", "--always", "--dirty")
        _, status = run_git(root, "status", "--porcelain", "--untracked-files=no")
        info.update(commit=commit, branch=branch if branch != "HEAD" else "", describe=describe,
                    dirty=bool(status), source="git")
        return info
    build = _read_build_info(root)
    if build:
        info.update(commit=str(build.get("commit") or "")[:40], branch=str(build.get("branch") or "")[:80],
                    describe=str(build.get("describe") or "")[:120], source="build-info")
        info["built"] = str(build.get("built") or "")[:40]
    return info


def version_string(root: Path | None = None) -> str:
    """``0.1.0 (a1b2c3d9e, main, local changes)`` for ``jarvis --version`` and the Updates panel."""
    info = get_version(root)
    extra = [x for x in (info["commit"], info["branch"]) if x]
    if info["dirty"]:
        extra.append("local changes")
    return f"{info['version']} ({', '.join(extra)})" if extra else str(info["version"])
