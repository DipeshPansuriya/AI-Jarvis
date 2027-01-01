"""Saved conversations store (ledger row 2352 item 1)."""

import json
import sqlite3

import pytest

from jarvis.conversations import ConversationError, ConversationStore


@pytest.fixture()
def store(tmp_path):
    return ConversationStore(tmp_path / "conv.db")


def test_create_append_open_roundtrip(store):
    cid = store.create()
    store.append(cid, "user", "What is the weather today?")
    store.append(cid, "assistant", "Sunny, 31 degrees.")
    conv = store.open(cid)
    assert conv.id == cid
    assert [m.role for m in conv.messages] == ["user", "assistant"]
    assert conv.messages[1].text == "Sunny, 31 degrees."


def test_title_is_taken_from_first_user_message_and_truncated(store):
    cid = store.create()
    store.append(cid, "user", "x" * 200)
    title = store.open(cid).title
    assert title.startswith("xxx") and len(title) <= 61
    cid2 = store.create()
    got = store.open(cid2)
    assert got.title == "New conversation"


def test_title_not_overwritten_after_manual_rename(store):
    cid = store.create()
    store.rename(cid, "Trip plan")
    store.append(cid, "user", "hello there")
    got = store.open(cid)
    assert got.title == "Trip plan"


def test_list_newest_first_with_counts_and_preview(store):
    a = store.create("first")
    b = store.create("second")
    store.append(a, "user", "older message")
    store.append(b, "user", "newer message")
    store.append(b, "assistant", "reply")
    rows = store.list()
    assert [r.id for r in rows] == [b, a]
    assert rows[0].message_count == 2 and rows[0].preview == "reply"
    assert len(store.list(limit=1)) == 1


def test_rename_delete_and_unknown_ids(store):
    cid = store.create("old")
    store.rename(cid, "  new name  ")
    got = store.open(cid)
    assert got.title == "new name"
    store.append(cid, "user", "hi")
    store.delete(cid)
    got = store.open(cid)
    assert got is None
    assert store.list() == []
    with pytest.raises(ConversationError):
        store.rename(cid, "x")
    with pytest.raises(ConversationError):
        store.append(cid, "user", "x")
    with pytest.raises(ConversationError):
        store.rename(store.create(), "   ")


def test_search_matches_titles_and_messages_and_escapes_wildcards(store):
    a = store.create("Dentist booking")
    store.append(a, "user", "remind me about the 100% discount")
    b = store.create("Other")
    store.append(b, "user", "router password is in the drawer")
    assert [r.id for r in store.search("dentist")] == [a]
    assert [r.id for r in store.search("ROUTER")] == [b]
    assert [r.id for r in store.search("100%")] == [a]
    assert store.search("%") == [] or all(r.id == a for r in store.search("%"))
    assert store.search("") == []
    assert store.search("zzzz-nothing") == []


def test_invalid_role_rejected(store):
    cid = store.create()
    with pytest.raises(ConversationError):
        store.append(cid, "hacker", "x")


def test_secrets_are_redacted_before_storage(tmp_path):
    store = ConversationStore(tmp_path / "c.db", env_values=["supersecretvalue99"])
    cid = store.create()
    store.append(cid, "user", "my key is supersecretvalue99 ok")
    store.append(cid, "assistant", "api_key: sk-live-abcdef123456")
    text = " ".join(m.text for m in store.open(cid).messages)
    assert "supersecretvalue99" not in text and "sk-live-abcdef123456" not in text
    raw = sqlite3.connect(tmp_path / "c.db").execute("select group_concat(text) from messages").fetchone()[0]
    assert "supersecretvalue99" not in raw


def test_trace_is_stored_as_json_and_returned(store):
    cid = store.create()
    trace = [{"name": "add_reminder", "ok": True, "duration_ms": 12}]
    store.append(cid, "assistant", "done", trace=trace)
    got = store.open(cid)
    assert got.messages[0].trace == trace


def test_persists_across_instances(tmp_path):
    first = ConversationStore(tmp_path / "p.db")
    cid = first.create("keep")
    first.append(cid, "user", "remember me")
    second = ConversationStore(tmp_path / "p.db")
    got = second.open(cid)
    assert got.messages[0].text == "remember me"


def test_to_dict_is_json_serialisable_for_the_ui(store):
    cid = store.create()
    store.append(cid, "user", "hello")
    json.dumps(store.open(cid).to_dict())
    json.dumps([r.to_dict() for r in store.list()])


# ---- Lane E hardening (row 2357) ----

def test_n3_inline_secrets_never_land_on_disk_not_even_in_the_trace(tmp_path):
    db = tmp_path / "c.db"
    store = ConversationStore(db)
    cid = store.create()
    store.append(cid, "user", "my api_key: sk-abcdefghijklmnop1234567890 please, password=hunter2hunter2, "
                              "Authorization: Bearer abcdefghijklmnopqrstuvwxyz0123 and sk-abcdefghijklmnopqrstuv1234")
    store.append(cid, "assistant", "ok", trace=[{"name": "t", "args_summary": "k=sk-abcdefghijklmnopqrstuv1234",
                                                  "result_summary": "token=abcd1234efgh"}])
    raw = db.read_bytes()
    for secret in (b"abcdefghijklmnop1234567890", b"hunter2hunter2", b"abcdefghijklmnopqrstuvwxyz0123",
                   b"abcd1234efgh", b"abcdefghijklmnopqrstuv1234"):
        assert secret not in raw
    got = store.open(cid)
    assert json.loads(json.dumps(got.messages[1].trace))  # still valid JSON


def test_e_db_is_private_0600_even_if_it_existed_world_readable(tmp_path):
    import stat

    path = tmp_path / "old.db"
    path.write_bytes(b"")
    path.chmod(0o644)
    ConversationStore(path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    fresh = tmp_path / "new.db"
    ConversationStore(fresh)
    assert stat.S_IMODE(fresh.stat().st_mode) == 0o600


def test_n17_connections_are_closed_after_each_call(tmp_path, monkeypatch):
    opened = []
    real = sqlite3.connect

    def spy(*a, **k):
        conn = real(*a, **k)
        opened.append(conn)
        return conn

    monkeypatch.setattr("jarvis.conversations.sqlite3.connect", spy)
    store = ConversationStore(tmp_path / "c.db")
    cid = store.create("t")
    store.append(cid, "user", "hello there")
    store.list()
    store.search("hello")
    assert opened
    for conn in opened:
        with pytest.raises(sqlite3.ProgrammingError):
            conn.execute("SELECT 1")
