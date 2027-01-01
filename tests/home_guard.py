"""No test may open or write anything under the user's real ~/.jarvis.

conftest calls `isolate()` before it imports `jarvis`, so HOME is already a temporary folder when
product modules expand `~` at import time; each test then gets its own HOME, which subprocesses
inherit. An audit hook refuses any `open`, `sqlite3.connect` (plain path or `file:` URI), mkdir,
remove or rename under the real folder. The refusal is also recorded, so a test whose code swallows
the error still fails, naming the path.

Not covered: files opened by native code or inside a subprocess, and SQL `ATTACH DATABASE`.
"""

from __future__ import annotations

import atexit
import contextlib
import os
import pwd
import shutil
import sys
import tempfile
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest

REAL_HOME = Path(pwd.getpwuid(os.getuid()).pw_dir)  # not $HOME: the caller may have changed it
# JARVIS_* switches a developer sets on purpose; every other JARVIS_* is dropped.
OPT_IN = {"JARVIS_REAL_STORE", "JARVIS_ALLOW_REAL_PIPELINE", "JARVIS_MAYA_INTEGRATION", "JARVIS_REGEN_PAGES", "JARVIS_LIVE_LLM"}
MODEL_CACHES = (".cache/jarvis/openwakeword", ".cache/haru")  # found through ~, so linked into each HOME
EVENTS = {"open": 1, "sqlite3.connect": 1, "os.mkdir": 1, "os.remove": 1, "os.rmdir": 1, "os.chmod": 1,
          "os.truncate": 1, "os.utime": 1, "os.rename": 2, "os.link": 2, "shutil.rmtree": 1}
VIOLATIONS: list[str] = []
_protected: list[str] = []
_session_home = ""


class RealHomeAccess(AssertionError):
    """A test tried to reach the user's real data."""


def _norm(path) -> str:
    return os.path.realpath(os.fsdecode(path)).casefold()  # macOS file names ignore case


def _audit(event, args):
    count = EVENTS.get(event)
    if not count or not _protected:
        return
    for path in args[:count]:
        if not isinstance(path, (str, bytes, os.PathLike)):
            continue  # an already-open file descriptor
        path = os.fsdecode(path)
        if event == "sqlite3.connect" and path.startswith("file:"):
            path = unquote(urlsplit(path).path)
        real = _norm(path)
        if any((real + os.sep).startswith(root) for root in _protected):
            named = path if path.casefold() == real else f"{path} -> {os.path.realpath(path)}"
            VIOLATIONS.append(f"{event}: {named}")
            raise RealHomeAccess(f"a test reached the real user data ({event}): {named}")


@contextlib.contextmanager
def protect(folder):
    """Refuse access under `folder` while the block runs."""
    _protected.append(_norm(folder) + os.sep)
    try:
        yield
    finally:
        _protected.pop()


def scrub(env) -> None:
    for name in [n for n in env if n.startswith("JARVIS_") and n not in OPT_IN]:
        del env[name]


def _make_home(home: Path) -> str:
    for cache in MODEL_CACHES:
        if (REAL_HOME / cache).is_dir():
            (home / cache).parent.mkdir(parents=True, exist_ok=True)
            (home / cache).symlink_to(REAL_HOME / cache)
    return str(home)


def isolate() -> None:
    """Point this process (and its children) away from the real home. Call once, before importing jarvis."""
    global _session_home
    scrub(os.environ)
    os.environ.setdefault("HF_HOME", str(REAL_HOME / ".cache" / "huggingface"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # the real cache is read, never filled
    home = tempfile.mkdtemp(prefix="jarvis-test-home-")
    atexit.register(shutil.rmtree, home, ignore_errors=True)
    _session_home = os.environ["HOME"] = _make_home(Path(home))
    _protected.append(_norm(REAL_HOME / ".jarvis") + os.sep)
    sys.addaudithook(_audit)


def drain(start: int) -> list[str]:
    found = VIOLATIONS[start:]
    del VIOLATIONS[start:]
    return found


def fail_on_violations(start: int) -> None:
    found = drain(start)
    if found:
        pytest.fail("real user data was reached:\n" + "\n".join(dict.fromkeys(found)), pytrace=False)


@pytest.fixture(autouse=True)
def _isolated_home(request, monkeypatch, tmp_path_factory):
    # A module that set its own HOME keeps it.
    if os.environ.get("HOME") == _session_home:
        monkeypatch.setenv("HOME", _make_home(tmp_path_factory.mktemp("home")))
    start = len(VIOLATIONS)
    real_store = request.node.get_closest_marker("real_store") and os.environ.get("JARVIS_REAL_STORE") == "1"
    saved = _protected[:]
    if real_store:
        _protected.clear()
    try:
        yield
    finally:
        _protected[:] = saved
    fail_on_violations(start)


def pytest_sessionfinish(session):
    """Catch refusals outside any test (collection, session fixtures, stray threads)."""
    if VIOLATIONS:
        print("\nreal user data was reached outside a test:\n" + "\n".join(dict.fromkeys(VIOLATIONS)))
        session.exitstatus = 1
