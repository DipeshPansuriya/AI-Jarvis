"""N-5: memory.db, reminders.db and facts.db are private (0600), new or old."""

import os
import stat

from jarvis.basics import ensure_private_file
from jarvis.fact_extractor import FactStore
from jarvis.memory import Fts5MemoryBackend
from jarvis.reminders import ReminderStore


def mode(path) -> int:
    return stat.S_IMODE(os.stat(path).st_mode)


def test_new_dbs_are_created_0600(tmp_path):
    old = os.umask(0o022)  # the umask that made them 0644 in the QA
    try:
        Fts5MemoryBackend(tmp_path / "memory.db")
        ReminderStore(tmp_path / "reminders.db")
        FactStore(tmp_path / "facts.db").exists("x")  # lazy: opens only when asked
        FactStore(tmp_path / "facts2.db")._connect().close()
    finally:
        os.umask(old)
    for name in ("memory.db", "reminders.db", "facts2.db"):
        assert mode(tmp_path / name) == 0o600, name


def test_existing_0644_dbs_are_tightened_at_open(tmp_path):
    for name in ("memory.db", "reminders.db", "facts.db"):
        p = tmp_path / name
        p.touch()
        os.chmod(p, 0o644)
    Fts5MemoryBackend(tmp_path / "memory.db")
    ReminderStore(tmp_path / "reminders.db")
    FactStore(tmp_path / "facts.db")._connect().close()
    for name in ("memory.db", "reminders.db", "facts.db"):
        assert mode(tmp_path / name) == 0o600, name


def test_ensure_private_file_creates_parent_and_ignores_missing_chmod(tmp_path):
    target = tmp_path / "a" / "b.db"
    ensure_private_file(target)
    assert mode(target) == 0o600


def test_memory_path_is_not_turned_into_a_file(tmp_path, monkeypatch):
    """':memory:' stays an in-memory database: no file is created, no mkdir."""
    monkeypatch.chdir(tmp_path)
    ensure_private_file(":memory:")
    ensure_private_file("")
    ensure_private_file("file:shared?mode=memory&cache=shared")
    store = ReminderStore(":memory:")
    backend = Fts5MemoryBackend(":memory:")
    facts = FactStore(":memory:")
    facts.path.parent  # constructing must not touch disk either
    assert list(tmp_path.iterdir()) == []
    assert store.conn.execute("PRAGMA database_list").fetchone()[2] == ""
    assert backend.conn.execute("PRAGMA database_list").fetchone()[2] == ""
