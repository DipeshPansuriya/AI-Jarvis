"""Reply feedback (thumbs up / down) kept on this Mac, the base of the personal regression set.

Row 2387 (Lane W4). The idea (rate a reply, keep the bad ones as a regression check) comes from the
OpenJarvis cross-check; the code is our own. Stored in ``~/.jarvis/feedback.db`` (SQLite, mode 0600).

    store = FeedbackStore()                                   # or FeedbackStore(path)
    fid = store.record("down", prompt, reply, reason="", conversation_id=3, message_id=11)
    store.set_reason(fid, "wrong city")
    store.mark_for_eval(fid, expected="Pune | sunny")         # becomes a personal eval case
    store.list(rating="down", in_eval=True)  -> [Feedback]
    store.export("feedback.json")                             # redacted, 0600

Rules: every text is passed through ``text_redact.scrub`` before it is written (best-effort: it masks
secret-shaped text such as API keys, tokens and ``password: ...`` lines; it does NOT remove personal text,
emails, phone numbers or unlabelled secrets, so the database and exports can still hold personal data);
text, reason and the number of rows are capped (the oldest rows go first); rating the same reply again
changes the row in place (a UNIQUE index on conversation + message makes that safe across threads). Each
call opens its own short connection (UI and voice threads); the schema is created once, not on every call.
"""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_DB = "~/.jarvis/feedback.db"
RATINGS = frozenset({"up", "down"})
TEXT_MAX = 4000
REASON_MAX = 500
EXPECTED_MAX = 500
MAX_ROWS = 2000

SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id INTEGER,
    message_id INTEGER,
    rating TEXT NOT NULL,
    prompt TEXT NOT NULL,
    reply TEXT NOT NULL,
    reason TEXT NOT NULL DEFAULT '',
    expected TEXT NOT NULL DEFAULT '',
    in_eval INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""

# Run once per database (create / upgrade), never on every connection.
MIGRATE = """
DELETE FROM feedback
 WHERE conversation_id IS NOT NULL AND message_id IS NOT NULL
   AND id NOT IN (SELECT MAX(id) FROM feedback
                   WHERE conversation_id IS NOT NULL AND message_id IS NOT NULL
                   GROUP BY conversation_id, message_id);
DROP INDEX IF EXISTS idx_feedback_msg;
CREATE UNIQUE INDEX IF NOT EXISTS uq_feedback_msg ON feedback(conversation_id, message_id);
"""


class FeedbackError(RuntimeError):
    """Bad rating or unknown feedback id."""


@dataclass
class Feedback:
    id: int
    rating: str
    prompt: str
    reply: str
    reason: str
    expected: str
    in_eval: bool
    created_at: str
    updated_at: str
    conversation_id: int | None = None
    message_id: int | None = None

    def to_dict(self) -> dict:
        return {
            "id": self.id, "rating": self.rating, "prompt": self.prompt, "reply": self.reply,
            "reason": self.reason, "expected": self.expected, "in_eval": self.in_eval,
            "created_at": self.created_at, "updated_at": self.updated_at,
            "conversation_id": self.conversation_id, "message_id": self.message_id,
        }


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _row(r: sqlite3.Row) -> Feedback:
    return Feedback(
        id=r["id"], rating=r["rating"], prompt=r["prompt"], reply=r["reply"], reason=r["reason"],
        expected=r["expected"], in_eval=bool(r["in_eval"]), created_at=r["created_at"],
        updated_at=r["updated_at"], conversation_id=r["conversation_id"], message_id=r["message_id"],
    )


class FeedbackStore:
    def __init__(self, path: str | Path = DEFAULT_DB, env_values: list[str] | None = None):
        self.path = Path(path).expanduser()
        self.env_values = list(env_values or [])
        self._connect(setup=True).close()  # create the schema now so a bad path fails early
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass  # best effort: the filesystem may refuse the mode change

    @contextlib.contextmanager
    def _tx(self):
        conn = self._connect()
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _connect(self, setup: bool = False) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            os.close(os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600))
            setup = True  # a new (or deleted and recreated) file needs its schema
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        if setup:
            conn.executescript(SCHEMA)
            conn.executescript(MIGRATE)
        return conn

    def _clean(self, text: str, limit: int) -> str:
        from .text_redact import scrub

        return scrub(str(text or ""), self.env_values)[:limit]

    @staticmethod
    def _require(conn: sqlite3.Connection, fid: int) -> sqlite3.Row:
        row = conn.execute("SELECT * FROM feedback WHERE id = ?", (int(fid),)).fetchone()
        if row is None:
            raise FeedbackError(f"unknown feedback {fid!r}")
        return row

    # -- write ---------------------------------------------------------------

    def record(self, rating: str, prompt: str, reply: str, *, reason: str = "",
               conversation_id: int | None = None, message_id: int | None = None) -> int:
        """Save a rating. The same (conversation, message) is changed in place. Returns the id."""
        if rating not in RATINGS:
            raise FeedbackError(f"rating must be one of {sorted(RATINGS)}, got {rating!r}")
        prompt = self._clean(prompt, TEXT_MAX)
        reply = self._clean(reply, TEXT_MAX)
        reason = self._clean(reason, REASON_MAX)
        now = _now()
        with self._tx() as conn:
            # One atomic upsert on the UNIQUE (conversation_id, message_id) index: two threads rating the same
            # reply cannot make two rows. Rows without a message id never conflict (NULLs are distinct).
            cur = conn.execute(
                "INSERT INTO feedback (conversation_id, message_id, rating, prompt, reply, reason, "
                "created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(conversation_id, message_id) DO UPDATE SET rating = excluded.rating, "
                "prompt = excluded.prompt, reply = excluded.reply, reason = excluded.reason, "
                "updated_at = excluded.updated_at",
                (None if conversation_id is None else int(conversation_id),
                 None if message_id is None else int(message_id), rating, prompt, reply, reason, now, now),
            )
            if conversation_id is not None and message_id is not None:
                fid = int(conn.execute(
                    "SELECT id FROM feedback WHERE conversation_id = ? AND message_id = ?",
                    (int(conversation_id), int(message_id)),
                ).fetchone()["id"])
            else:
                fid = int(cur.lastrowid)
            conn.execute(
                "DELETE FROM feedback WHERE id IN (SELECT id FROM feedback ORDER BY id DESC "
                "LIMIT -1 OFFSET ?)", (int(MAX_ROWS),),
            )
            return fid

    def set_reason(self, fid: int, reason: str) -> None:
        with self._tx() as conn:
            self._require(conn, fid)
            conn.execute("UPDATE feedback SET reason = ?, updated_at = ? WHERE id = ?",
                         (self._clean(reason, REASON_MAX), _now(), int(fid)))

    def mark_for_eval(self, fid: int, expected: str | None = None) -> None:
        """Make this turn a personal check. ``expected`` = optional words a good answer has (a | b)."""
        with self._tx() as conn:
            self._require(conn, fid)
            if expected is None:
                conn.execute("UPDATE feedback SET in_eval = 1, updated_at = ? WHERE id = ?",
                             (_now(), int(fid)))
            else:
                conn.execute("UPDATE feedback SET in_eval = 1, expected = ?, updated_at = ? WHERE id = ?",
                             (self._clean(expected, EXPECTED_MAX), _now(), int(fid)))

    def unmark_for_eval(self, fid: int) -> None:
        with self._tx() as conn:
            self._require(conn, fid)
            conn.execute("UPDATE feedback SET in_eval = 0, updated_at = ? WHERE id = ?", (_now(), int(fid)))

    def delete(self, fid: int) -> None:
        with self._tx() as conn:
            conn.execute("DELETE FROM feedback WHERE id = ?", (int(fid),))

    # -- read ----------------------------------------------------------------

    def get(self, *, conversation_id: int, message_id: int) -> Feedback | None:
        with self._tx() as conn:
            r = conn.execute(
                "SELECT * FROM feedback WHERE conversation_id = ? AND message_id = ?",
                (int(conversation_id), int(message_id)),
            ).fetchone()
        return _row(r) if r else None

    def get_by_id(self, fid: int) -> Feedback | None:
        with self._tx() as conn:
            r = conn.execute("SELECT * FROM feedback WHERE id = ?", (int(fid),)).fetchone()
        return _row(r) if r else None

    def list(self, *, rating: str | None = None, in_eval: bool | None = None, limit: int = 200) -> list[Feedback]:
        limit = max(1, min(int(limit), MAX_ROWS))
        where, args = [], []
        if rating is not None:
            where.append("rating = ?")
            args.append(rating)
        if in_eval is not None:
            where.append("in_eval = ?")
            args.append(1 if in_eval else 0)
        sql = "SELECT * FROM feedback" + (" WHERE " + " AND ".join(where) if where else "")
        with self._tx() as conn:
            rows = conn.execute(sql + " ORDER BY id DESC LIMIT ?", (*args, limit)).fetchall()
        return [_row(r) for r in rows]

    def count(self) -> int:
        with self._tx() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0])

    def counts(self) -> dict[str, int]:
        with self._tx() as conn:
            def n(sql: str) -> int:
                return int(conn.execute(sql).fetchone()[0])
            return {
                "up": n("SELECT COUNT(*) FROM feedback WHERE rating = 'up'"),
                "down": n("SELECT COUNT(*) FROM feedback WHERE rating = 'down'"),
                "in_eval": n("SELECT COUNT(*) FROM feedback WHERE in_eval = 1"),
            }

    def export(self, path: str | Path, *, rating: str | None = None) -> Path:
        """Write the rows as JSON, mode 0600. Returns the path.

        The texts were scrubbed when saved (best-effort: secret-shaped text only; personal text such as
        names, emails or phone numbers can remain, so treat the file as personal data). The file is written
        to a fresh private temp file next to the target and moved into place, so a symlink at ``path`` is
        replaced, never written through, and an old file is never truncated in place.
        """
        target = Path(path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        items = [f.to_dict() for f in self.list(rating=rating, limit=MAX_ROWS)]
        payload = {"exported_at": _now(), "count": len(items), "items": items}
        fd, tmp = tempfile.mkstemp(prefix=".feedback-export-", dir=str(target.parent))  # 0600, O_EXCL
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
            os.chmod(tmp, 0o600)
            os.replace(tmp, target)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass  # best-effort cleanup; the original error is re-raised
            raise
        return target
