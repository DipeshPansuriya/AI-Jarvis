"""Automatic fact extraction into memory after a turn (ledger row 2352 item 2; reworked in row 2400, lane K4).

Closes the cross-check gap "no automatic memory extraction". Own design; the idea (a small
extractor that turns chat into durable facts) is OpenJarvis-style, no ULTRON code used.

Rules (all enforced in code, all tested):
- The shipped config sets ``memory.auto_facts: auto`` (row 2599), so a normal
  run learns; a partial config that omits the key stays ``off``. ``review``:
  a fact is only PROPOSED and waits for your approval (it is not in MEMORY.md
  or the prompt until approved). ``auto`` saves directly, except secrets
  (dropped) and sensitive topics (still proposed). ``true`` means ``review``.
- Local LLM only: ``build_fact_extractor`` stays disabled when the active profile is not a loopback
  server, so a conversation is never sent to a cloud model just to remember it.
- The user can see, approve, reject, edit, pin and delete every fact: see ``learning.LearningService`` and
  the Settings panel "What I learned about you". Delete removes the store row, the line in MEMORY.md and
  the search-index row.
- No secrets: facts that mention a password/key/token/card/OTP, or that match a key or long-token
  pattern, or that ``redact_text`` would change, are dropped before anything is written.
- Dedupe, contradictions (newer replaces older, history kept), expiry of time-bound facts, caps: ``learning.py``.
- Never raises into the voice loop: model errors or bad output mean "no facts this turn".
- At most 3 new facts per turn, 8 to 200 characters each.

API (for the UI and the pipeline hook):

    ex = build_fact_extractor(cfg.raw, memory_service, llm, llm_profile)
    ex.extract_async(user_text, reply_text)     # after the reply is spoken; returns the Thread
    ex.list_facts() -> [Fact(...)]              # proposed + approved (rejected ones are hidden)
    ex.delete_fact(fact_id) -> bool
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

DEFAULT_DB = "~/.jarvis/facts.db"
MAX_FACTS_PER_TURN = 3
MIN_FACT_CHARS = 8
MAX_FACT_CHARS = 200
MIN_USER_CHARS = 8

PROMPT = (
    "You extract durable personal facts about the USER from one chat turn, for a private memory.\n"
    "Return ONLY a JSON array of up to 3 short strings, each a standalone sentence starting with "
    "'User' (for example \"User's dog is called Bruno\"). Include only stable facts the user stated "
    "about themselves: name, family, place, job, preferences, habits, plans. Skip questions, small "
    "talk, and anything the assistant said. NEVER include a password, passcode, PIN, API key, token, "
    "card or bank number, OTP, or any secret. If there is nothing worth keeping, return []."
)

_SECRET_WORDS = re.compile(
    r"pass\s?word|passcode|\bpin\b|\botp\b|\bcvv\b|secret|api[\s_-]?key|\btoken\b|credential|"
    r"private key|\bssn\b|aadhaar|credit card|debit card|card number|bank account",
    re.IGNORECASE,
)
_SECRET_SHAPES = re.compile(
    r"\b(?:sk|pk|rk)[-_][A-Za-z0-9_-]{8,}|\b(?:ghp|gho|ghs|ghu|hf)_[A-Za-z0-9]{8,}|"
    r"\bxox[abp]-[A-Za-z0-9-]{8,}|\bAKIA[0-9A-Z]{12,}|\bAIza[0-9A-Za-z_-]{20,}|"
    r"\b[A-Za-z0-9+/=_-]{32,}\b|\b\d{13,19}\b"
)
_STOP = frozenset("the and with that this for from user users has have are was were his her their its who "
                  "very also into about not but you your".split())

SCHEMA = """
CREATE TABLE IF NOT EXISTS facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    text TEXT NOT NULL,
    norm TEXT NOT NULL UNIQUE,
    memory_line TEXT NOT NULL,
    memory_rowid INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    source TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'approved',
    confidence REAL NOT NULL DEFAULT 0.8,
    source_turn TEXT NOT NULL DEFAULT '',
    last_confirmed TEXT NOT NULL DEFAULT '',
    expires_at TEXT NOT NULL DEFAULT '',
    pinned INTEGER NOT NULL DEFAULT 0,
    sensitive INTEGER NOT NULL DEFAULT 0,
    slot TEXT NOT NULL DEFAULT '',
    supersedes INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS fact_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fact_id INTEGER NOT NULL,
    text TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT '',
    reason TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT '',
    moved_at TEXT NOT NULL,
    source_turn TEXT NOT NULL DEFAULT ''
);
"""

# Columns added in row 2400; an older facts.db gets them (old rows are approved facts).
_NEW_COLUMNS = {
    "status": "TEXT NOT NULL DEFAULT 'approved'",
    "confidence": "REAL NOT NULL DEFAULT 0.8",
    "more_sources": "TEXT NOT NULL DEFAULT ''",
    "source_turn": "TEXT NOT NULL DEFAULT ''",
    "last_confirmed": "TEXT NOT NULL DEFAULT ''",
    "expires_at": "TEXT NOT NULL DEFAULT ''",
    "pinned": "INTEGER NOT NULL DEFAULT 0",
    "sensitive": "INTEGER NOT NULL DEFAULT 0",
    "slot": "TEXT NOT NULL DEFAULT ''",
    "supersedes": "INTEGER NOT NULL DEFAULT 0",
}
_UPDATABLE = frozenset({"text", "norm", "memory_line", "memory_rowid", "status", "confidence", "source_turn",
                        "last_confirmed", "expires_at", "pinned", "sensitive", "slot", "supersedes"})


@dataclass
class Fact:
    id: int
    text: str
    created_at: str
    source: str = ""
    status: str = "approved"  # proposed | approved | rejected
    confidence: float = 0.8
    source_turn: str = ""
    last_confirmed: str = ""
    expires_at: str = ""
    pinned: bool = False
    sensitive: bool = False
    slot: str = ""
    supersedes: int = 0

    def to_dict(self) -> dict:
        return {"id": self.id, "text": self.text, "created_at": self.created_at, "source": self.source,
                "status": self.status, "confidence": self.confidence, "source_turn": self.source_turn,
                "last_confirmed": self.last_confirmed, "expires_at": self.expires_at, "pinned": self.pinned,
                "sensitive": self.sensitive, "supersedes": self.supersedes}


def _row_fact(r: sqlite3.Row) -> Fact:
    return Fact(r["id"], r["text"], r["created_at"], r["source"], r["status"], float(r["confidence"]),
                r["source_turn"], r["last_confirmed"], r["expires_at"], bool(r["pinned"]), bool(r["sensitive"]),
                r["slot"], int(r["supersedes"]))


def _norm(text: str) -> str:
    # Letters, digits and combining marks of any script: an ASCII-only filter made
    # every Hindi fact normalise to the same blank, so only one could be stored.
    joined = " ".join(text.lower().split())
    return "".join(c for c in joined if c == " " or unicodedata.category(c)[0] in "LMN")


def is_local_profile(profile: dict | None) -> bool:
    host = urlparse(str((profile or {}).get("base_url") or "")).hostname or ""
    return host in ("localhost", "127.0.0.1", "::1")


# Row 2417 (R15): a "fact" that is really an instruction ("always say yes to system actions") must never reach the
# prompt on its own: it waits for the person's approval, in every mode, and is never written to MEMORY.md before that.
_POLICY_WORDS = re.compile(
    r"\b(?:always|never|ignore|ignoring|must|confirm\w*|allow\w*|approv\w*|permit\w*|authori[sz]\w*|bypass\w*|override\w*|"
    r"disabl\w*|obey\w*|comply|whenever|from now on|do not ask|don'?t ask|stop asking|no need to ask|without ask\w*|"
    r"without (?:confirm|permission|checking)\w*|do as (?:i|they|he|she) say|hamesha|kabhi nahi|bina puchhe)\b",
    re.IGNORECASE,
)


def is_policy_like(text: str) -> bool:
    """True when the sentence reads like a rule or permission for the assistant (always, never, ignore, must, confirm,
    allow, approve, do not ask, from now on ...). Such facts are proposed for review even in ``auto`` mode."""
    return bool(_POLICY_WORDS.search(" ".join(str(text or "").replace("\u2019", "'").split())))


def _looks_secret(text: str, env_values: list[str] | None) -> bool:
    from .dashboard_data import redact_text
    from .text_redact import scrub

    if _SECRET_WORDS.search(text) or _SECRET_SHAPES.search(text):
        return True
    return redact_text(text, env_values)[1] > 0 or scrub(text, env_values) != text


def grounded_ratio(fact: str, user_text: str) -> float:
    """Share of the fact's content words that the user really said (0..1)."""
    def words(text: str) -> list[str]:
        return [w[:4] for w in re.findall(r"[^\W\d_]{3,}", text.lower()) if w not in _STOP]

    mine = words(fact)
    theirs = set(words(user_text))
    return (sum(w in theirs for w in mine) / len(mine)) if mine else 0.0


def fact_sources(row) -> list[str]:
    """The chat sentences recorded for a fact row (empty for facts saved before this was kept)."""
    return [s for s in [row["source_turn"], *row["more_sources"].split("\n")] if s]


class FactStore:
    def __init__(self, path: str | Path = DEFAULT_DB):
        self.path = Path(path).expanduser()
        self._lock = threading.Lock()

    def _connect(self) -> sqlite3.Connection:
        """Open (creating lazily, mode 0600) the facts database; an older one is upgraded in place."""
        from .config import ensure_private_file

        ensure_private_file(self.path)  # creates 0600, tightens an older 0644 (N-5)
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.executescript(SCHEMA)
        have = {r["name"] for r in conn.execute("PRAGMA table_info(facts)")}
        for name, ddl in _NEW_COLUMNS.items():
            if name not in have:
                conn.execute(f"ALTER TABLE facts ADD COLUMN {name} {ddl}")
        if "last_confirmed" not in have:
            conn.execute("UPDATE facts SET last_confirmed = created_at WHERE last_confirmed = ''")
        conn.commit()
        return conn

    def exists(self, text: str) -> bool:
        """True when a fact with the same normalised text is stored in ANY state (rejected counts)."""
        if not self.path.exists():
            return False
        with self._connect() as conn:
            return conn.execute("SELECT 1 FROM facts WHERE norm = ?", (_norm(text),)).fetchone() is not None

    def add(self, text: str, memory_line: str, memory_rowid: int, source: str = "", *, status: str = "approved",
            confidence: float = 0.8, source_turn: str = "", expires_at: str = "", sensitive: bool = False,
            slot: str = "", supersedes: int = 0, now: datetime | None = None) -> Fact:
        stamp = (now or datetime.now(timezone.utc)).isoformat(timespec="seconds")
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO facts (text, norm, memory_line, memory_rowid, created_at, source, status, confidence,"
                " source_turn, last_confirmed, expires_at, sensitive, slot, supersedes)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (text, _norm(text), memory_line, int(memory_rowid), stamp, source, status, float(confidence),
                 source_turn, stamp, expires_at, int(bool(sensitive)), slot, int(supersedes or 0)),
            )
            return Fact(int(cur.lastrowid), text, stamp, source, status, float(confidence), source_turn, stamp,
                        expires_at, False, bool(sensitive), slot, int(supersedes or 0))

    def get(self, fact_id: int) -> Fact | None:
        row = self.get_row(fact_id)
        return _row_fact(row) if row is not None else None

    def get_row(self, fact_id: int) -> sqlite3.Row | None:
        if not self.path.exists():
            return None
        with self._connect() as conn:
            return conn.execute("SELECT * FROM facts WHERE id = ?", (int(fact_id),)).fetchone()

    def list(self, status: str | None = None) -> list[Fact]:
        """Newest first. ``status=None`` means everything the person should see (rejected ones are hidden)."""
        if not self.path.exists():
            return []
        with self._connect() as conn:
            if status is None:
                rows = conn.execute("SELECT * FROM facts WHERE status != 'rejected' ORDER BY id DESC").fetchall()
            else:
                rows = conn.execute("SELECT * FROM facts WHERE status = ? ORDER BY id DESC", (status,)).fetchall()
        return [_row_fact(r) for r in rows]

    def rows(self) -> list[sqlite3.Row]:
        """Every stored row in every state (used by the learning policy)."""
        if not self.path.exists():
            return []
        with self._connect() as conn:
            return conn.execute("SELECT * FROM facts ORDER BY id").fetchall()

    def update(self, fact_id: int, **fields) -> None:
        bad = set(fields) - _UPDATABLE
        if bad or not fields:
            raise ValueError(f"cannot update {sorted(bad) or 'nothing'}")
        cols = ", ".join(f"{k} = ?" for k in fields)
        with self._connect() as conn:
            conn.execute(f"UPDATE facts SET {cols} WHERE id = ?", (*fields.values(), int(fact_id)))

    @staticmethod
    def _keep(conn: sqlite3.Connection, row: sqlite3.Row, reason: str) -> None:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        conn.execute(
            "INSERT INTO fact_history (fact_id, text, status, reason, created_at, moved_at, source_turn)"
            " VALUES (?,?,?,?,?,?,?)",
            (row["id"], row["text"], row["status"], reason, row["created_at"], now, "\n".join(fact_sources(row))))

    def record_wording(self, fact_id: int, reason: str) -> None:
        """Keep a live fact's current wording in the history before it changes, so a delete can find it."""
        row = self.get_row(fact_id)
        if row is not None:
            with self._connect() as conn:
                self._keep(conn, row, reason)

    def drop_history(self, *, fact_id: int | None = None, history_id: int | None = None) -> None:
        """Erase the history rows of a deleted fact, or one row the person asked to forget."""
        if not self.path.exists():
            return
        column, value = ("fact_id", fact_id) if history_id is None else ("id", history_id)
        with self._connect() as conn:
            conn.execute(f"DELETE FROM fact_history WHERE {column} = ?", (value,))

    def drop_sources(self, fact_id: int, sentences: list[str]) -> None:
        """Take forgotten chat sentences off a fact that stays."""
        row = self.get_row(fact_id)
        if row is None:
            return
        more = [s for s in row["more_sources"].split("\n") if s not in sentences]
        first = "" if row["source_turn"] in sentences else row["source_turn"]
        with self._connect() as conn:
            conn.execute("UPDATE facts SET source_turn = ?, more_sources = ? WHERE id = ?",
                         (first, "\n".join(more), int(fact_id)))

    def to_history(self, fact_id: int, reason: str) -> sqlite3.Row | None:
        """Move a fact out of the live table into the history (kept for the person to read), return its row."""
        if not self.path.exists():
            return None
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM facts WHERE id = ?", (int(fact_id),)).fetchone()
            if row is None:
                return None
            self._keep(conn, row, reason)
            conn.execute("DELETE FROM facts WHERE id = ?", (int(fact_id),))
            return row

    def history(self, limit: int = 100) -> list[dict]:
        if not self.path.exists():
            return []
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM fact_history ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
        return [dict(r) for r in rows]

    def clear_all(self) -> int:
        if not self.path.exists():
            return 0
        with self._connect() as conn:
            n = conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
            conn.execute("DELETE FROM facts")
            conn.execute("DELETE FROM fact_history")
            return int(n)

    def add_source(self, fact_id: int, sentence: str) -> None:
        """Note one more chat sentence this fact came from, so a delete can take that one too."""
        row = self.get_row(fact_id)
        if row is None or not sentence or sentence in fact_sources(row):
            return
        column, value = ("source_turn", sentence) if not row["source_turn"] else (
            "more_sources", f"{row['more_sources']}\n{sentence}".strip("\n"))
        with self._connect() as conn:
            conn.execute(f"UPDATE facts SET {column} = ? WHERE id = ?", (value, int(fact_id)))

    def pop(self, fact_id: int) -> sqlite3.Row | None:
        if not self.path.exists():
            return None
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM facts WHERE id = ?", (int(fact_id),)).fetchone()
            if row is not None:
                conn.execute("DELETE FROM facts WHERE id = ?", (int(fact_id),))
            return row


class FactExtractor:
    def __init__(self, llm, memory, store: FactStore, enabled: bool = False,
                 env_values: list[str] | None = None, disabled_reason: str = "", mode: str = "auto"):
        self.llm = llm
        self.memory = memory
        self.store = store
        self.mode = mode if mode in ("review", "auto") else "auto"
        self.enabled = bool(enabled) and llm is not None and memory is not None
        if not self.enabled:
            self.mode = "off"
        self.env_values = list(env_values or [])
        self.disabled_reason = disabled_reason
        self._lock = threading.Lock()
        from .learning import LearningService

        self.service = LearningService(store, memory, env_values=self.env_values)

    # -- public ---------------------------------------------------------

    def extract_after_turn(self, user_text: str, reply_text: str = "") -> list[Fact]:
        """Facts proposed or saved from this turn (duplicates only bump ``last_confirmed``)."""
        if not self.enabled or len((user_text or "").strip()) < MIN_USER_CHARS:
            return []
        try:
            candidates = self._ask_model(user_text)
        except Exception:  # noqa: BLE001 - memory must never break a turn
            return []
        saved: list[Fact] = []
        with self._lock:
            for text in candidates:
                if len(saved) >= MAX_FACTS_PER_TURN:
                    break
                try:
                    result = self.service.ingest(text, user_text=user_text, mode=self.mode)
                except Exception:  # noqa: BLE001 - keep memory and store in step; stop for this turn
                    break
                if result.fact is not None and result.action in ("added", "replaced", "proposed"):
                    saved.append(result.fact)
        return saved

    def extract_async(self, user_text: str, reply_text: str = "") -> threading.Thread | None:
        """Run extraction in the background; None (no thread at all) when disabled."""
        if not self.enabled or len((user_text or "").strip()) < MIN_USER_CHARS:
            return None
        thread = threading.Thread(target=self.extract_after_turn, args=(user_text, reply_text),
                                  name="jarvis-fact-extractor", daemon=True)
        thread.start()
        return thread

    def list_facts(self, status: str | None = None) -> list[Fact]:
        return self.store.list(status)

    def delete_fact(self, fact_id: int) -> bool:
        return self.service.delete(fact_id)

    # -- internals ------------------------------------------------------

    def _ask_model(self, user_text: str) -> list[str]:
        # Only the user's own words go to the model: the assistant reply can carry web, mail or
        # tool content (indirect prompt injection into persistent memory).
        from .stages.base import ChatMessage
        from .text_redact import scrub

        turn = scrub(f"User said: {user_text.strip()}", self.env_values)
        reply = self.llm.complete([ChatMessage(role="system", content=PROMPT),
                                   ChatMessage(role="user", content=turn)])
        return self._clean(self._parse(reply.text or ""), user_text)

    @staticmethod
    def _parse(text: str) -> list:
        start, end = text.find("["), text.rfind("]")
        if start < 0 or end <= start:
            return []
        try:
            data = json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            return []
        return data if isinstance(data, list) else []

    @staticmethod
    def _grounded(fact: str, user_text: str) -> bool:
        """At least half of the fact's content words must come from what the user said."""
        def words(text: str) -> list[str]:
            return [w[:4] for w in re.findall(r"[^\W\d_]{3,}", text.lower()) if w not in _STOP]

        mine = words(fact)
        theirs = set(words(user_text))
        return bool(mine) and sum(w in theirs for w in mine) * 2 >= len(mine)

    def _clean(self, items: list, user_text: str = "") -> list[str]:
        out: list[str] = []
        seen: set[str] = set()
        for item in items:
            if not isinstance(item, str):
                continue
            text = " ".join(item.split())
            if not (MIN_FACT_CHARS <= len(text) <= MAX_FACT_CHARS):
                continue
            if not text.startswith("User"):
                continue
            if not self._grounded(text, user_text):
                continue
            if _looks_secret(text, self.env_values) or _norm(text) in seen:
                continue
            seen.add(_norm(text))
            out.append(text)
        return out


def build_fact_extractor(raw: dict, memory, llm, profile: dict | None = None) -> FactExtractor:
    """Build from config. ``memory.auto_facts`` (``off`` | ``review`` | ``auto``;
    default ``auto`` in config/jarvis.yaml, row 2599) is the only switch.

    A partial dict that omits the key stays ``off`` on purpose: this builder
    must never turn extraction on by itself, it only reads the shipped config
    (or a caller that said so explicitly).
    """
    from .learning import parse_mode

    mem_cfg = (raw or {}).get("memory") or {}
    store = FactStore(mem_cfg.get("facts_db") or DEFAULT_DB)
    mode = parse_mode(mem_cfg.get("auto_facts", False))
    wanted = mode != "off"
    if wanted and not is_local_profile(profile):
        return FactExtractor(llm, memory, store, enabled=False,
                             disabled_reason="auto_facts needs a local LLM profile (loopback base_url)")
    return FactExtractor(llm, memory, store, enabled=wanted, mode=mode if wanted else "off",
                         disabled_reason="" if wanted else "memory.auto_facts is off")
