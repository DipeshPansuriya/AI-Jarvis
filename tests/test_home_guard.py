"""Proof that tests run in a throwaway HOME and cannot open the real ~/.jarvis (tests/home_guard.py).

The guard is exercised against a stand-in "real" folder under tmp_path, never the real one.
"""

import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

import home_guard


@pytest.fixture()
def stand_in(tmp_path):
    real = tmp_path / "stand-in" / ".jarvis"
    real.mkdir(parents=True)
    (real / "memory.db").write_bytes(b"")
    (tmp_path / "link").symlink_to(real)
    with home_guard.protect(real):
        yield real


def test_home_is_temporary_and_not_the_real_one():
    home = Path.home()
    assert home != home_guard.REAL_HOME
    assert Path("~/.jarvis").expanduser() == home / ".jarvis"


def test_subprocess_inherits_the_temporary_home():
    out = subprocess.run([sys.executable, "-c", "from pathlib import Path; print(Path.home())"],
                         capture_output=True, text=True, check=True)
    assert out.stdout.strip() == os.environ["HOME"]


def test_import_time_paths_use_the_temporary_home():
    from jarvis.stages import wake_openwakeword

    assert not str(wake_openwakeword.DEFAULT_MODELS_DIR).startswith(str(home_guard.REAL_HOME))


def test_shell_path_variables_are_scrubbed_but_opt_in_flags_stay():
    env = {"JARVIS_TASKS_DB": "/x", "JARVIS_USER_CONFIG": "/y", "JARVIS_REAL_STORE": "1", "PATH": "/bin"}
    home_guard.scrub(env)
    assert env == {"JARVIS_REAL_STORE": "1", "PATH": "/bin"}


def test_model_caches_are_still_found():
    assert Path(os.environ["HF_HOME"]).is_absolute()
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    real = home_guard.REAL_HOME / ".cache" / "jarvis" / "openwakeword"
    if real.is_dir():
        assert (Path.home() / ".cache" / "jarvis" / "openwakeword").resolve() == real.resolve()


@pytest.mark.parametrize("touch", [
    lambda d: open(d / "memory.db", "rb"),
    lambda d: (d / "new.txt").write_text("x"),
    lambda d: os.open(d / "memory.db", os.O_RDONLY),
    lambda d: sqlite3.connect(d / "memory.db"),
    lambda d: sqlite3.connect(str(d / "memory.db")),
    lambda d: sqlite3.connect(f"file:{d / 'memory.db'}?mode=ro", uri=True),
    lambda d: open(d.parents[1] / "link" / "memory.db", "rb"),
    lambda d: os.mkdir(d / "sub"),
    lambda d: os.remove(d / "memory.db"),
    lambda d: os.rename(d / "memory.db", d.parent / "moved"),
])
def test_guard_refuses_and_names_the_path(stand_in, touch):
    start = len(home_guard.VIOLATIONS)
    with pytest.raises(home_guard.RealHomeAccess, match="stand-in"):
        touch(stand_in)
    assert home_guard.drain(start)
    assert (stand_in / "memory.db").exists() and not (stand_in / "new.txt").exists()


def test_a_swallowed_refusal_still_fails_the_test(stand_in):
    start = len(home_guard.VIOLATIONS)
    try:  # product code often catches broad exceptions
        sqlite3.connect(stand_in / "memory.db")
    except Exception:  # noqa: BLE001
        pass
    with pytest.raises(pytest.fail.Exception, match="memory.db"):
        home_guard.fail_on_violations(start)
    assert home_guard.VIOLATIONS[start:] == []


def test_paths_outside_the_protected_folder_are_allowed(stand_in, tmp_path):
    start = len(home_guard.VIOLATIONS)
    (tmp_path / ".jarvis-other").write_text("x")
    sqlite3.connect(":memory:").close()
    assert home_guard.VIOLATIONS[start:] == []
