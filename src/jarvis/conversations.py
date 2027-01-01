"""Saved conversations (SQLite): list / open / rename / delete / search.

Closes the cross-check gap "history is an in-memory list" (ledger row 2352 item 1). Stored under
``~/.jarvis/conversations.db`` by default. Stdlib only. Own design; ideas only from the cross-check
(no code taken from ULTRON, which is CC BY-NC).

API for the Chat page (Lane C1):

    store = ConversationStore()                     # or ConversationStore(path)
    cid = store.create()                            # new empty chat -> id
    store.append(cid, "user", text)                 # roles: user | assistant | system | tool
    store.append(cid, "assistant", reply, trace=[...])   # trace = trace.TraceRecorder.drain()
    store.list(limit=50)    -> [ConversationSummary]    # newest first: id, title, updated_at,
                                                        #   message_count, preview (.to_dict())
    store.open(cid)         -> Conversation | None      # .messages in order (.to_dict())
    store.rename(cid, "New title")                      # ConversationError on unknown id / blank
    store.delete(cid)                                   # messages go with it
    store.search("dentist", limit=20) -> [ConversationSummary]   # title + message text, case-insens.

Rules: the title is taken from the first user message (60 chars) unless set by hand; message text and trace cards are
passed through ``text_redact.scrub`` before they are stored, so a pasted ``api_key: ...`` line, an
inline ``password=...``/token shape or a known env secret never lands on disk (pass ``env_values=`` to scrub the values of your configured ``*_env``
variables). Each call opens its own short connection, so the UI thread and a voice thread can both
use one store.
"""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

DEFAULT_DB = "~/.jarvis/conversations.db"
ROLES = frozenset({"user", "assistant", "system", "tool"})
TITLE_MAX = 60
DEFAULT_TITLE = "New conversation"

SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    title_auto INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id INTEGER NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    role TEXT NOT NULL,
    text TEXT NOT NULL,
    trace TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_conv ON messages(conversation_id, id);
"""


class ConversationError(RuntimeError):
    """Unknown conversation id, blank title or invalid role."""


@dataclass
class Message:
    id: int
    role: str
    text: str
    created_at: str
    trace: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"id": self.id, "role": self.role, "text": self.text,
                "created_at": self.created_at, "trace": self.trace}


@dataclass
class ConversationSummary:
    id: int
    title: str
    created_at: str
    updated_at: str
    message_count: int = 0
    preview: str = ""

    def to_dict(self) -> dict:
        return {"id": self.id, "title": self.title, "created_at": self.created_at,
                "updated_at": self.updated_at, "message_count": self.message_count,
                "preview": self.preview}


@dataclass
class Conversation:
    id: int
    title: str
    created_at: str
    updated_at: str
    messages: list[Message] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"id": self.id, "title": self.title, "created_at": self.created_at,
                "updated_at": self.updated_at, "messages": [m.to_dict() for m in self.messages]}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _like_escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


@dataclass(frozen=True)
class Turn:
    """One saved (user, assistant) exchange with its timestamps.

    ``message_ids`` makes the turn idempotent: re-indexing the same messages
    must not add a second row to the memory index.
    """

    conversation_id: int
    started_at: str
    ended_at: str
    user_text: str
    reply_text: str
    message_ids: tuple[int, ...]

    @property
    def key(self) -> str:
        return "conv:%d:msgs:%s" % (self.conversation_id, "-".join(str(i) for i in self.message_ids))

    @property
    def text(self) -> str:
        parts = []
        if self.user_text:
            parts.append("User: " + self.user_text)
        if self.reply_text:
            parts.append("Assistant: " + self.reply_text)
        return "\n".join(parts)

    @property
    def date(self) -> str:
        return (self.started_at or "")[:10]


def iter_turns(
    path: str | Path,
    *,
    limit: int | None = None,
    since: str | None = None,
) -> list[Turn]:
    """Saved turns with timestamps, oldest first; read-only, never creates the file.

    A turn is a user message plus the assistant reply that follows it. Messages
    with no partner still index (a lone assistant line, or a user line the
    assistant never answered), and system/tool messages are not turns. Rows are
    paired by id order, so a crash mid-write cannot scramble a pair.
    """
    p = Path(path).expanduser()
    if not p.exists():
        return []
    uri = "file:" + quote(str(p), safe="/") + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        rows = conn.execute(
            "SELECT id, conversation_id, role, text, created_at FROM messages ORDER BY id"
        ).fetchall()
    except sqlite3.Error:
        return []
    finally:
        conn.close()

    turns: list[Turn] = []
    current: dict | None = None
    for message_id, conversation_id, role, text, created_at in rows:
        role = (role or "").strip().lower()
        if role == "user":
            if current is not None:
                turns.append(_make_turn(current))
            current = {
                "conversation_id": int(conversation_id),
                "ids": [int(message_id)],
                "start": created_at or "",
                "end": created_at or "",
                "user": text or "",
                "reply": "",
            }
        elif role == "assistant" and current is not None:
            current["ids"].append(int(message_id))
            current["end"] = created_at or current["end"]
            current["reply"] = text or ""
        elif current is None:
            current = {
                "conversation_id": int(conversation_id),
                "ids": [int(message_id)],
                "start": created_at or "",
                "end": created_at or "",
                "user": "",
                "reply": text or "",
            }
        else:
            current["ids"].append(int(message_id))
            current["end"] = created_at or current["end"]
    if current is not None:
        turns.append(_make_turn(current))

    if since:
        turns = [t for t in turns if (t.started_at or "") >= since]
    if limit is not None:
        turns = turns[: max(0, int(limit))]
    return turns


def _make_turn(raw: dict) -> Turn:
    return Turn(
        conversation_id=int(raw["conversation_id"]),
        started_at=raw["start"] or "",
        ended_at=raw["end"] or "",
        user_text=raw["user"] or "",
        reply_text=raw["reply"] or "",
        message_ids=tuple(raw["ids"]),
    )


class ConversationStore:
    def __init__(self, path: str | Path = DEFAULT_DB, env_values: list[str] | None = None):
        self.path = Path(path).expanduser()
        self.env_values = list(env_values or [])
        self._connect().close()  # create the schema now so a bad path fails early
        try:
            os.chmod(self.path, 0o600)  # conversations are private, even if an older run made it 0644
        except OSError:
            pass  # best effort: the filesystem may refuse the mode change

    @contextlib.contextmanager
    def _tx(self):
        """One short transaction on its own connection; always closed (``with conn`` only commits)."""
        conn = self._connect()
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            os.close(os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600))
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.executescript(SCHEMA)
        return conn

    def _redact(self, text: str) -> str:
        from .text_redact import scrub

        return scrub(text, self.env_values)

    def _require(self, conn: sqlite3.Connection, cid: int) -> sqlite3.Row:
        row = conn.execute("SELECT * FROM conversations WHERE id = ?", (int(cid),)).fetchone()
        if row is None:
            raise ConversationError(f"unknown conversation {cid!r}")
        return row

    # -- write ------------------------------------------------------------

    def create(self, title: str = "") -> int:
        title = (title or "").strip()
        now = _now()
        with self._tx() as conn:
            cur = conn.execute(
                "INSERT INTO conversations (title, title_auto, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (title[:TITLE_MAX] or DEFAULT_TITLE, 0 if title else 1, now, now),
            )
            return int(cur.lastrowid)

    def append(self, cid: int, role: str, text: str, trace: list | None = None) -> int:
        if role not in ROLES:
            raise ConversationError(f"role must be one of {sorted(ROLES)}, got {role!r}")
        clean = self._redact(str(text or ""))
        if trace:
            from .text_redact import redact_value

            trace = redact_value(trace, self.env_values)
        trace_json = json.dumps(trace, ensure_ascii=False) if trace else ""
        now = _now()
        with self._tx() as conn:
            row = self._require(conn, cid)
            cur = conn.execute(
                "INSERT INTO messages (conversation_id, role, text, trace, created_at) VALUES (?, ?, ?, ?, ?)",
                (int(cid), role, clean, trace_json, now),
            )
            if role == "user" and row["title_auto"] and row["title"] == DEFAULT_TITLE and clean.strip():
                title = " ".join(clean.split())[:TITLE_MAX]
                conn.execute("UPDATE conversations SET title = ? WHERE id = ?", (title, int(cid)))
            conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, int(cid)))
            return int(cur.lastrowid)

    def rename(self, cid: int, title: str) -> None:
        title = " ".join((title or "").split())[:TITLE_MAX]
        if not title:
            raise ConversationError("title must not be blank")
        with self._tx() as conn:
            self._require(conn, cid)
            conn.execute("UPDATE conversations SET title = ?, title_auto = 0 WHERE id = ?", (title, int(cid)))

    def delete(self, cid: int) -> None:
        with self._tx() as conn:
            conn.execute("DELETE FROM messages WHERE conversation_id = ?", (int(cid),))
            conn.execute("DELETE FROM conversations WHERE id = ?", (int(cid),))

    # -- read -------------------------------------------------------------

    def _summaries(self, conn: sqlite3.Connection, rows) -> list[ConversationSummary]:
        out = []
        for r in rows:
            count = conn.execute("SELECT COUNT(*) FROM messages WHERE conversation_id = ?", (r["id"],)).fetchone()[0]
            last = conn.execute(
                "SELECT text FROM messages WHERE conversation_id = ? ORDER BY id DESC LIMIT 1", (r["id"],)
            ).fetchone()
            preview = " ".join((last["text"] if last else "").split())[:120]
            out.append(ConversationSummary(r["id"], r["title"], r["created_at"], r["updated_at"], int(count), preview))
        return out

    def list(self, limit: int = 50) -> list[ConversationSummary]:
        limit = max(1, min(int(limit), 500))
        with self._tx() as conn:
            rows = conn.execute(
                "SELECT * FROM conversations ORDER BY updated_at DESC, id DESC LIMIT ?", (limit,)
            ).fetchall()
            return self._summaries(conn, rows)

    def open(self, cid: int) -> Conversation | None:
        with self._tx() as conn:
            row = conn.execute("SELECT * FROM conversations WHERE id = ?", (int(cid),)).fetchone()
            if row is None:
                return None
            msgs = conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id", (int(cid),)
            ).fetchall()
        messages = [
            Message(m["id"], m["role"], m["text"], m["created_at"], json.loads(m["trace"]) if m["trace"] else [])
            for m in msgs
        ]
        return Conversation(row["id"], row["title"], row["created_at"], row["updated_at"], messages)

    def search(self, query: str, limit: int = 20) -> list[ConversationSummary]:
        needle = (query or "").strip()
        if not needle:
            return []
        pattern = f"%{_like_escape(needle)}%"
        limit = max(1, min(int(limit), 200))
        with self._tx() as conn:
            rows = conn.execute(
                """
                SELECT * FROM conversations c
                WHERE c.title LIKE ? ESCAPE '\\'
                   OR EXISTS (SELECT 1 FROM messages m WHERE m.conversation_id = c.id AND m.text LIKE ? ESCAPE '\\')
                ORDER BY c.updated_at DESC, c.id DESC LIMIT ?
                """,
                (pattern, pattern, limit),
            ).fetchall()
            return self._summaries(conn, rows)
