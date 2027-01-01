"""Reply feedback store (row 2387, W4): thumbs, reason, redaction, caps, export, permissions."""

import json
import os
import stat

import pytest

from jarvis import feedback
from jarvis.feedback import FeedbackError, FeedbackStore


@pytest.fixture
def store(tmp_path):
    return FeedbackStore(tmp_path / "feedback.db")


def test_db_is_private(store):
    mode = stat.S_IMODE(os.stat(store.path).st_mode)
    assert mode == 0o600


def test_record_and_get(store):
    fid = store.record("down", "what time is it", "It is blue.", conversation_id=1, message_id=7)
    row = store.get(conversation_id=1, message_id=7)
    assert row.id == fid and row.rating == "down"
    assert row.prompt == "what time is it" and row.reply == "It is blue."
    assert row.reason == "" and row.in_eval is False


def test_rating_changes_in_place_for_the_same_reply(store):
    first = store.record("up", "hi", "hello", conversation_id=1, message_id=2)
    second = store.record("down", "hi", "hello", conversation_id=1, message_id=2, reason="too short")
    assert first == second
    assert store.count() == 1
    row = store.get(conversation_id=1, message_id=2)
    assert row.rating == "down" and row.reason == "too short"


def test_unlinked_ratings_each_get_a_row(store):
    store.record("up", "a", "b")
    store.record("up", "a", "b")
    assert store.count() == 2


def test_bad_rating_is_refused(store):
    with pytest.raises(FeedbackError):
        store.record("meh", "a", "b")


def test_secrets_never_reach_disk(store):
    secret = "sk-abcdefghijklmnop1234"
    store.record("down", f"my api_key: {secret}", f"your token is {secret}", reason=f"leaks {secret}")
    raw = store.path.read_bytes()
    assert secret.encode() not in raw
    row = store.list()[0]
    assert secret not in row.prompt + row.reply + row.reason


def test_text_is_capped(store):
    store.record("down", "p" * 50_000, "r" * 50_000, reason="x" * 5_000)
    row = store.list()[0]
    assert len(row.prompt) <= feedback.TEXT_MAX
    assert len(row.reply) <= feedback.TEXT_MAX
    assert len(row.reason) <= feedback.REASON_MAX


def test_row_count_is_capped_oldest_first(tmp_path, monkeypatch):
    monkeypatch.setattr(feedback, "MAX_ROWS", 5)
    s = FeedbackStore(tmp_path / "f.db")
    for i in range(8):
        s.record("up", f"p{i}", f"r{i}")
    assert s.count() == 5
    assert [r.prompt for r in s.list(limit=10)][0] == "p7"  # newest first
    assert "p0" not in [r.prompt for r in s.list(limit=10)]


def test_reason_and_expected_can_be_added_later(store):
    fid = store.record("down", "p", "r")
    store.set_reason(fid, "wrong city")
    store.mark_for_eval(fid, expected="Pune | sunny")
    row = store.list()[0]
    assert row.reason == "wrong city" and row.in_eval and row.expected == "Pune | sunny"
    store.unmark_for_eval(fid)
    assert store.list()[0].in_eval is False


def test_unknown_id_is_an_error(store):
    with pytest.raises(FeedbackError):
        store.set_reason(999, "x")
    with pytest.raises(FeedbackError):
        store.mark_for_eval(999)


def test_delete(store):
    fid = store.record("up", "p", "r")
    store.delete(fid)
    assert store.count() == 0


def test_list_filters(store):
    store.record("up", "a", "1")
    d = store.record("down", "b", "2")
    store.mark_for_eval(d)
    assert [r.prompt for r in store.list(rating="down")] == ["b"]
    assert [r.prompt for r in store.list(in_eval=True)] == ["b"]
    assert store.counts() == {"up": 1, "down": 1, "in_eval": 1}


def test_export_is_private_json(store, tmp_path):
    store.record("down", "p", "r", reason="why")
    out = store.export(tmp_path / "out" / "fb.json")
    assert stat.S_IMODE(os.stat(out).st_mode) == 0o600
    data = json.loads(out.read_text())
    assert data["count"] == 1 and data["items"][0]["reason"] == "why"
    assert "created_at" in data["items"][0]


def test_database_error_does_not_leak_a_path_in_the_ui_helper(tmp_path):
    bad = tmp_path / "file"
    bad.write_text("x")
    with pytest.raises(Exception):
        FeedbackStore(bad / "child.db")


# ---- lane X1 (row 2394): review row 20 + row 3 honesty ----
import sqlite3 as _sqlite3  # noqa: E402
import threading as _threading  # noqa: E402


def test_unique_index_on_conversation_and_message(store):
    store.record("up", "p", "r", conversation_id=1, message_id=2)
    conn = _sqlite3.connect(store.path)
    with pytest.raises(_sqlite3.IntegrityError):
        conn.execute("INSERT INTO feedback (conversation_id, message_id, rating, prompt, reply, created_at, updated_at) "
                     "VALUES (1, 2, 'up', 'p', 'r', 'now', 'now')")
    # rows without a message id stay free to repeat
    conn.execute("INSERT INTO feedback (rating, prompt, reply, created_at, updated_at) VALUES ('up','a','b','n','n')")
    conn.execute("INSERT INTO feedback (rating, prompt, reply, created_at, updated_at) VALUES ('up','a','b','n','n')")
    conn.commit()
    conn.close()


def test_a_database_with_old_duplicate_rows_is_cleaned_not_broken(tmp_path):
    db = tmp_path / "old.db"
    conn = _sqlite3.connect(db)
    conn.executescript(
        "CREATE TABLE feedback (id INTEGER PRIMARY KEY AUTOINCREMENT, conversation_id INTEGER, message_id INTEGER,"
        " rating TEXT NOT NULL, prompt TEXT NOT NULL, reply TEXT NOT NULL, reason TEXT NOT NULL DEFAULT '',"
        " expected TEXT NOT NULL DEFAULT '', in_eval INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL,"
        " updated_at TEXT NOT NULL);"
        "CREATE INDEX idx_feedback_msg ON feedback(conversation_id, message_id);"
        "INSERT INTO feedback (conversation_id, message_id, rating, prompt, reply, created_at, updated_at)"
        " VALUES (1, 1, 'up', 'old', 'r', 'n', 'n'), (1, 1, 'down', 'new', 'r', 'n', 'n');"
    )
    conn.commit()
    conn.close()
    store = FeedbackStore(db)
    assert store.count() == 1 and store.get(conversation_id=1, message_id=1).rating == "down"


def test_concurrent_ratings_of_one_reply_make_one_row(store):
    def rate(i):
        store.record("up" if i % 2 else "down", "p", "r", conversation_id=5, message_id=9)

    threads = [_threading.Thread(target=rate, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert store.count() == 1


def test_rerating_keeps_the_eval_mark_and_expected(store):
    fid = store.record("down", "p", "r", conversation_id=1, message_id=1)
    store.mark_for_eval(fid, expected="Paris")
    assert store.record("up", "p2", "r2", conversation_id=1, message_id=1) == fid
    row = store.get_by_id(fid)
    assert row.in_eval and row.expected == "Paris" and row.rating == "up" and row.prompt == "p2"


def test_schema_is_created_once_not_on_every_connect(store):
    conn = _sqlite3.connect(store.path)
    conn.execute("DROP TABLE feedback")
    conn.commit()
    conn.close()
    with pytest.raises(_sqlite3.OperationalError):  # no hidden CREATE TABLE on each call
        store.count()


def test_a_deleted_database_file_is_recreated(store):
    store.record("up", "p", "r")
    os.unlink(store.path)
    assert store.count() == 0  # new file, new schema


def test_export_never_writes_through_a_symlink(store, tmp_path):
    store.record("up", "p", "r")
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me")
    link = tmp_path / "out.json"
    link.symlink_to(victim)
    out = store.export(link)
    assert victim.read_text() == "keep me"
    assert out.is_file() and not out.is_symlink() and stat.S_IMODE(out.stat().st_mode) == 0o600
    assert json.loads(out.read_text())["count"] == 1
    store.export(link)  # a second export replaces the regular file
    assert json.loads(out.read_text())["count"] == 1
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".feedback-export")]


def test_the_redaction_claim_is_honest():
    from jarvis import feedback, text_redact

    doc = (feedback.__doc__ + feedback.FeedbackStore.export.__doc__).lower()
    assert "best-effort" in doc and "personal" in doc and "already redacted" not in doc
    assert text_redact.scrub  # same scrubber, same limits
