"""Memory layer (ADR phase 2, Decision 2).

Three pieces:

- MemoryFiles: the config-driven markdown memory directory holding
  SOUL.md / MEMORY.md / USER.md. Templates are created on first run;
  the block is injected into the system prompt at session start.
  Patterns ported from OpenJarvis (Apache-2.0): three markdown files,
  append-only facts, auditable by reading the files.
- MemoryBackend (ABC): store / retrieve / delete / clear. The single
  swap point for future backends (embeddings in phase 3 ride this).
- Fts5MemoryBackend: SQLite + FTS5 full-text search with BM25 ranking,
  zero dependencies (sqlite3 is stdlib; FTS5 verified available in the
  repo venv, sqlite 3.53.1). Persists to a config-driven DB path. Query
  construction drops English stopwords and ORs the quoted content terms
  so a natural question can match a one-line fact; an exact-token miss
  falls back to prefix matching over the rarest terms.
- Two search modes (P3-11, B-19): ``hybrid`` is the default and measures
  best (OR + inline prefix for long terms + the rarest-term fallback);
  ``bm25_or`` is the plain "OR/BM25 + stopwords" construction the plan
  asked to ship behind a flag — quoted stopword-stripped terms ORed, BM25
  ranking, no prefix widening and no fallback. The flag is
  ``memory.search.bm25_or`` (default false), so the shipped default does
  not change.

MemoryService wires the files and the backend together: it indexes the
memory files (plus optional config `memory.index_paths`) into the FTS5
table, and `remember` appends a timestamped fact to MEMORY.md AND
stores it, so recall finds it immediately.
"""

import json
import re
import sqlite3
import threading
import unicodedata
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

MEMORY_FILE_NAMES = ("SOUL.md", "MEMORY.md", "USER.md")

# Small built-in English stopword list: articles, pronouns, auxiliaries,
# prepositions and question words. FTS5 has no stopword handling of its own,
# and these words carry no retrieval signal in "Where is the router?"; they
# only made the old implicit-AND query impossible to satisfy. Negations
# ("no", "not") are deliberately kept: they can flip a fact's meaning.
STOPWORDS = frozenset(
    """a about also am an and any are as at be been being but by can could did
    do does doing done for from further get got had has have how i if in into
    is it its just know many me much my of on once or our ours please should so
    some than that the their them then there these they this those to too was
    we were what when where which who whom whose why will with would you your
    है हैं था थी थे को का की के में से पर और यह वह ये वो मेरा मेरी मेरे मुझे कि""".split()
)

# FTS5 tokenizes on non-alphanumerics (unicode61), so a term is a run of word
# characters; possessive/contraction tails are split off before use.
# ``\w`` alone leaves out combining marks, which splits Hindi (and other Indic)
# words at every vowel sign, so the marks are added to the word class.
_MARKS = "".join(chr(c) for c in range(0x300, 0x10000) if unicodedata.category(chr(c))[0] == "M")
_TOKEN_RE = re.compile(rf"[\w{_MARKS}]+(?:['\u2019][\w{_MARKS}]+)?")

# Bound the MATCH expression: long user text should not become a 500-term OR.
MAX_QUERY_TERMS = 32

# Terms at least this long are also matched by prefix, so a query with the
# singular matches a stored plural ("invoice" -> "invoices"). Short terms are
# excluded because their prefixes are ambiguous ("car" -> career, carpet);
# measured on the WP2a eval, thresholds 4-6 gave the same recall/answer@1 and
# 7+ collapsed back to exact matching, so 5 is inside the flat region.
PREFIX_MIN_LEN = 5

# Prefix fallback examines at most this many query terms (each needs a
# document-frequency count, so keep it small).
_FALLBACK_TERM_CAP = 8

# ---------- search modes (P3-11, B-19) ----------
#
# `hybrid` is what shipped after the 2026-12-15 fix and is measured best on
# the WP2a eval: 40/45 recall@5. `bm25_or` is the literal "OR/BM25 +
# stopwords" candidate from plan item B-19: quoted
# stopword-stripped terms ORed, BM25 ranking, and nothing else — no inline
# prefix and no rarest-term fallback. It measures 38/45 on the same harness,
# so it stays opt-in via `memory.search.bm25_or` (default false) instead of
# replacing the default.
SEARCH_HYBRID = "hybrid"
SEARCH_BM25_OR = "bm25_or"
SEARCH_MODES = (SEARCH_HYBRID, SEARCH_BM25_OR)
DEFAULT_SEARCH_MODE = SEARCH_HYBRID

_TRUE_FLAG_WORDS = frozenset({"1", "true", "yes", "on"})


def flag_enabled(value: object) -> bool:
    """Read a config flag: real bools, 1/0, or the usual word spellings.

    Config files are YAML and hand-edited, so a quoted "true" must count as
    on, and a nested mapping or any other object must count as off (a bare
    ``bool({})``/``bool({"x": 1})`` would silently flip a typo to on).
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, int | float):
        return value == 1
    if isinstance(value, str):
        return value.strip().casefold() in _TRUE_FLAG_WORDS
    return False


_TEMPLATES = {
    "SOUL.md": (
        "# SOUL.md\n\n"
        "How Jarvis behaves: concise, warm, direct. One or two short "
        "sentences per reply on the voice path. Local-first, open source "
        "only, never invent facts about the user.\n"
    ),
    "MEMORY.md": (
        "# MEMORY.md\n\n"
        "Facts about the user. Jarvis appends timestamped facts here "
        "(append-only; edit by hand to correct anything wrong).\n"
    ),
    "USER.md": (
        "# USER.md\n\n"
        "Who the user is: name, preferences, context. Kept short on "
        "purpose; this whole file rides in the system prompt.\n"
    ),
}


class MemoryError(RuntimeError):
    pass


#: A fact line is injected into the system prompt inside the "### MEMORY.md"
#: section, and ``remember_fact`` is a tool: its text can be shaped by model
#: output that was steered by mail/calendar/web content. So a fact is stored
#: as one plain line — every whitespace run (newline, CR, tab) collapses to a
#: single space — and markdown heading markers are dropped, so the text cannot
#: open a new "### ..." section inside the prompt block.
_HEADING_MARKER_RE = re.compile(r"(?<!\S)#{1,6}\s+")


def one_line_fact(fact: str) -> str:
    """Flatten a fact to a single line with no markdown heading markers."""
    return _HEADING_MARKER_RE.sub("", " ".join(str(fact).split())).strip()


class MemoryFiles:
    """The markdown memory directory. Templates created on first use."""

    def __init__(self, directory: str | Path):
        self.dir = Path(directory).expanduser()
        self.dir.mkdir(parents=True, exist_ok=True)
        for name, template in _TEMPLATES.items():
            p = self.dir / name
            if not p.exists():
                p.write_text(template)

    def path(self, name: str) -> Path:
        return self.dir / name

    def all_paths(self) -> list[Path]:
        return [self.dir / name for name in MEMORY_FILE_NAMES]

    def read(self, name: str) -> str:
        p = self.path(name)
        return p.read_text() if p.exists() else ""

    def append_fact(self, fact: str) -> Path:
        """Append one timestamped fact to MEMORY.md (append-only, one line)."""
        p = self.path("MEMORY.md")
        stamp = datetime.now().isoformat(timespec="seconds")
        with p.open("a") as f:
            f.write(f"- [{stamp}] {one_line_fact(fact)}\n")
        return p

    def remove_fact_line(self, line: str) -> bool:
        """Drop one exact line from MEMORY.md (used when the user deletes an auto fact)."""
        p = self.path("MEMORY.md")
        if not p.exists():
            return False
        kept, removed = [], False
        for existing in p.read_text().splitlines():
            if not removed and existing.strip() == line.strip():
                removed = True
                continue
            kept.append(existing)
        if removed:
            p.write_text("\n".join(kept) + "\n")
        return removed

    def prompt_block(self) -> str:
        """The memory injection for the system prompt."""
        parts = ["## Memory files"]
        for name in MEMORY_FILE_NAMES:
            content = self.read(name).strip()
            if content:
                parts.append(f"\n### {name}\n{content}")
        return "\n".join(parts)


@dataclass
class MemoryHit:
    id: int
    text: str
    metadata: dict = field(default_factory=dict)
    score: float = 0.0


class MemoryBackend(ABC):
    """One interface, swappable backends (OpenJarvis pattern)."""

    @abstractmethod
    def store(self, text: str, metadata: dict | None = None) -> int:
        """Store one document; returns its id."""

    @abstractmethod
    def retrieve(self, query: str, k: int = 5) -> list[MemoryHit]:
        """Top-k hits for a query, best first."""

    @abstractmethod
    def delete(self, id: int) -> None:
        """Delete one stored document by id."""

    @abstractmethod
    def clear(self) -> None:
        """Delete everything."""

    def close(self) -> None:
        pass


# ---------- FTS5 query construction ----------
#
# The first implementation quoted every whitespace token and relied on FTS5's
# implicit AND, so a natural question ("Where is the router?") needed where,
# is and the to appear in the same memory line. Memory rows are single lines,
# so that query matched nothing: measured recall@5 was 0/45 on the WP2a eval
# (docs/research/ai-jarvis-phase3-1-embeddings-eval.md). Retrieval now drops
# English function words and ORs the remaining terms (long ones also by
# prefix), which lets BM25 rank partial matches: measured 40/45, 88.9%,
# same harness, same corpus.


def query_terms(text: str, limit: int = MAX_QUERY_TERMS) -> list[str]:
    """Content-bearing terms for an FTS5 query, in query order.

    Tokens are runs of word characters (FTS5's unicode61 splits the same
    way); possessives/contractions keep their stem ("car's" -> "car"),
    stopwords are dropped, single letters are dropped unless they are a
    digit ("B-14" keeps "14"), and duplicates are removed.
    """
    terms: list[str] = []
    for raw in _TOKEN_RE.findall(text or ""):
        base = re.split(r"['\u2019]", raw)[0].strip("_").casefold()
        if not base or (len(base) < 2 and not base.isdigit()):
            continue
        if base in STOPWORDS or base in terms:
            continue
        terms.append(base)
        if len(terms) >= limit:
            break
    return terms


def quote_term(term: str) -> str:
    """Quote one term so user text can never be read as MATCH syntax."""
    return '"' + term.replace('"', '""') + '"'


def _match_expression(
    terms: list[str], *, joiner: str, prefix_min_len: int | None = None
) -> str:
    """Join quoted terms; `prefix_min_len` also matches longer words by prefix.

    Terms are always quoted, so FTS5 can only read `*` as a prefix operator
    and can never read user text as MATCH syntax. `None` disables prefixes;
    0 prefixes every term.
    """
    if prefix_min_len is None:
        return joiner.join(quote_term(t) for t in terms)
    return joiner.join(
        quote_term(t) + ("*" if len(t) >= prefix_min_len else "") for t in terms
    )


def build_match_query(text: str, limit: int = MAX_QUERY_TERMS) -> str:
    """The default MATCH expression for a user query: terms ORed, or ''."""
    terms = query_terms(text, limit=limit)
    if not terms:
        return ""
    return _match_expression(terms, joiner=" OR ", prefix_min_len=PREFIX_MIN_LEN)


def _run_match(conn: sqlite3.Connection, match: str, k: int) -> list[MemoryHit]:
    """Execute one MATCH expression; never raise on user-supplied text."""
    if not match or k <= 0:
        return []
    try:
        rows = conn.execute(
            "SELECT rowid, content, meta, bm25(memory_fts) AS score "
            "FROM memory_fts WHERE memory_fts MATCH ? ORDER BY score LIMIT ?",
            (match, int(k)),
        ).fetchall()
    except sqlite3.OperationalError:
        # Quoting plus the alphanumeric token filter should make this
        # unreachable; if it is not, empty results beat a crashed recall.
        return []
    hits: list[MemoryHit] = []
    for row in rows:
        try:
            meta = json.loads(row[2]) if row[2] else {}
        except (TypeError, json.JSONDecodeError):
            meta = {}
        if not isinstance(meta, dict):
            meta = {}
        hits.append(MemoryHit(id=row[0], text=row[1], metadata=meta, score=row[3]))
    return hits


def _doc_count(conn: sqlite3.Connection, term: str) -> int:
    """How many rows contain this term (used only by the fallback)."""
    try:
        row = conn.execute(
            "SELECT count(*) FROM memory_fts WHERE memory_fts MATCH ?",
            (quote_term(term),),
        ).fetchone()
    except sqlite3.OperationalError:
        return 0
    return int(row[0])


def _prefix_fallback(conn: sqlite3.Connection, terms: list[str], k: int) -> list[MemoryHit]:
    """Last resort when the exact-token OR found nothing.

    Widen only the rarest terms, first as a single prefix AND, then as a
    prefix OR. Short terms are the ones the inline prefix rule skips, so this
    is what recovers a query like "cat" against a stored "cats".
    """
    bounded = terms[:_FALLBACK_TERM_CAP]
    if not bounded:
        return []
    counts = sorted((_doc_count(conn, t), i, t) for i, t in enumerate(bounded))
    rarest = [t for _, _, t in counts[:3]]
    for expression in (
        _match_expression(rarest, joiner=" ", prefix_min_len=0),
        _match_expression(bounded, joiner=" OR ", prefix_min_len=0),
    ):
        hits = _run_match(conn, expression, k)
        if hits:
            return hits
    return []


def search_memory_bm25_or(conn: sqlite3.Connection, query: str, k: int = 5) -> list[MemoryHit]:
    """P3-11 ``bm25_or`` mode: quoted stopword-stripped terms ORed, BM25 ranked.

    Exactly the construction plan item B-19 asked to ship behind
    a flag: no inline prefix and no fallback widening, so "backup" does not
    match "Backups" and "cat" does not match "cats". Measured 38/45
    recall@5 on the WP2a fixture, against 40/45 for the default hybrid.
    """
    if k <= 0:
        return []
    terms = query_terms(query)
    if not terms:
        return []
    return _run_match(conn, _match_expression(terms, joiner=" OR "), k)


def search_memory_fts(
    conn: sqlite3.Connection, query: str, k: int = 5, mode: str = DEFAULT_SEARCH_MODE
) -> list[MemoryHit]:
    """Shared retrieval pipeline for read/write and read-only FTS5 backends.

    `mode` selects the query construction (see SEARCH_MODES); an unknown
    value falls back to the default so a config typo can never break recall.
    """
    if k <= 0:
        return []
    if mode == SEARCH_BM25_OR:
        return search_memory_bm25_or(conn, query, k)
    terms = query_terms(query)
    if not terms:  # empty or stopword-only query: nothing meaningful to match
        return []
    hits = _run_match(
        conn, _match_expression(terms, joiner=" OR ", prefix_min_len=PREFIX_MIN_LEN), k
    )
    return hits or _prefix_fallback(conn, terms, k)


def run_match_expression(conn: sqlite3.Connection, expression: str, k: int = 5) -> list[MemoryHit]:
    """Execute one raw MATCH expression (eval diagnostics only)."""
    return _run_match(conn, expression, k)


def line_fact(line: str) -> str:
    """The fact text of a ``- [timestamp] fact`` line in MEMORY.md."""
    return re.sub(r"^- \[[^\]]*\]\s*", "", line.strip())


class Fts5MemoryBackend(MemoryBackend):
    """SQLite FTS5 full-text search with BM25 ranking. Zero dependencies."""

    def __init__(self, db_path: str | Path, *, search_mode: str = DEFAULT_SEARCH_MODE):
        self.db_path = Path(db_path).expanduser()
        # An unknown mode is a config typo, not a crash: keep the default.
        self.search_mode = (
            search_mode if search_mode in SEARCH_MODES else DEFAULT_SEARCH_MODE
        )
        from .config import ensure_private_file

        ensure_private_file(self.db_path)  # 0600 (N-5)
        # Shared across threads (voice loop, UI, background fact extractor); one lock serialises use.
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._lock = threading.RLock()
        self.conn.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts "
            "USING fts5(content, source UNINDEXED, meta UNINDEXED)"
        )
        self.conn.commit()

    def store(self, text: str, metadata: dict | None = None) -> int:
        meta = metadata or {}
        with self._lock:
            cur = self.conn.execute(
                "INSERT INTO memory_fts(content, source, meta) VALUES (?, ?, ?)",
                (text, str(meta.get("source", "")), json.dumps(meta)),
            )
            self.conn.commit()
            return int(cur.lastrowid)

    def retrieve(self, query: str, k: int = 5) -> list[MemoryHit]:
        """Top-k hits, best first, using this backend's search mode.

        Default ``hybrid``: content terms are ORed (stopwords dropped, long
        terms also matched by prefix) so a question can match a fact that
        holds only some of its words; BM25 ranks the survivors. When that
        finds nothing, a prefix fallback over the rarest terms runs before
        giving up. ``bm25_or``: the same stopword-stripped OR without prefix
        widening or fallback. Empty or stopword-only queries return [].
        """
        with self._lock:
            return search_memory_fts(self.conn, query, k, mode=self.search_mode)

    def search_match(self, expression: str, k: int = 5) -> list[MemoryHit]:
        """Run a raw FTS5 MATCH expression (eval diagnostics only).

        The eval harness uses this to compare query constructions (legacy
        AND, stopword AND, OR+phrase RRF) against the shipped one.
        """
        with self._lock:
            return _run_match(self.conn, expression, k)

    def delete(self, id: int) -> None:
        with self._lock:
            self.conn.execute("DELETE FROM memory_fts WHERE rowid = ?", (int(id),))
            self.conn.commit()

    def clear(self) -> None:
        with self._lock:
            self.conn.execute("DELETE FROM memory_fts")
            self.conn.commit()

    def delete_fact_row(self, rowid: int, text: str) -> None:
        """Delete a fact's mirror row only if it still holds that fact.

        Older stores hold row ids that a reindex has since given to other rows.
        """
        with self._lock:
            self.conn.execute(
                "DELETE FROM memory_fts WHERE rowid = ? AND content = ?", (int(rowid), text)
            )
            self.conn.commit()

    def index_source(self, source: str, lines: list[str]) -> None:
        """(Re)index one source file: drop its old line rows, insert current lines.

        A fact's mirror row (``kind: fact``) stays, with its date and row id, for
        as long as its line is still in the file.
        """
        with self._lock:
            mirrors: dict[str, list[int]] = {}
            doomed: list[int] = []
            found = self.conn.execute(
                "SELECT rowid, content, meta FROM memory_fts WHERE source = ?", (source,)
            ).fetchall()
            for rowid, content, meta in found:
                if '"kind": "fact"' in (meta or ""):
                    mirrors.setdefault(content, []).append(rowid)
                else:
                    doomed.append(rowid)
            new_lines = []
            for i, line in enumerate(lines):
                kept = mirrors.get(line_fact(line))
                if kept:
                    kept.pop()
                else:
                    new_lines.append((i, line))
            doomed += [rowid for ids in mirrors.values() for rowid in ids]
            self.conn.executemany(
                "DELETE FROM memory_fts WHERE rowid = ?", [(rowid,) for rowid in doomed]
            )
            for i, line in new_lines:
                self.conn.execute(
                    "INSERT INTO memory_fts(content, source, meta) VALUES (?, ?, ?)",
                    (line, source, json.dumps({"source": source, "line": i})),
                )
            self.conn.commit()

    def delete_meta_field(self, field: str, value: Any) -> int:
        """Delete every row whose JSON ``meta`` has ``meta[field] == value``.

        Used by forget() to drop a fact's mirror rows without knowing their
        rowids. Scans in Python rather than json_extract so it works on any
        SQLite build that has FTS5 (JSON1 is not guaranteed with it).
        """
        with self._lock:
            rows = self.conn.execute("SELECT rowid, meta FROM memory_fts").fetchall()
            doomed = []
            for rowid, meta in rows:
                try:
                    data = json.loads(meta) if meta else {}
                except (TypeError, json.JSONDecodeError):
                    continue
                if isinstance(data, dict) and data.get(field) == value:
                    doomed.append(int(rowid))
            for rowid in doomed:
                self.conn.execute("DELETE FROM memory_fts WHERE rowid = ?", (rowid,))
            self.conn.commit()
            return len(doomed)

    def close(self) -> None:
        self.conn.close()


class MemoryService:
    """Files + backend, wired: injection block, remember, recall."""

    def __init__(
        self,
        files: MemoryFiles,
        backend: MemoryBackend,
        index_paths: list[Path] | None = None,
        *,
        facts_db: str | Path | None = None,
        conversations_db: str | Path | None = None,
        fact_extractor: Any = None,
    ):
        self.files = files
        self.backend = backend
        self.index_paths = [Path(p).expanduser() for p in (index_paths or [])]
        self.conversations_db = str(Path(conversations_db).expanduser()) if conversations_db else None
        self.fact_extractor = fact_extractor
        # FactStore is the canonical facts table (facts.db); the FTS table keeps
        # a dated mirror of every fact so recall and the console agree. A service
        # built without a facts_db stays file+FTS only (backward compatible).
        self.facts_db = str(Path(facts_db).expanduser()) if facts_db else None
        self.facts_store = None
        if self.facts_db:
            from .fact_extractor import FactStore

            self.facts_store = FactStore(self.facts_db)
        # Conversation ids that chat turns were linked to (None until first checked).
        self._seen_conversations: set[int] | None = None
        self._indexing_db = self.conversations_db  # the database a backfill is reading
        self._just_forgot: set[str] = set()
        self._to_link: list[int] = []  # facts from remember_fact waiting for their sentence
        if isinstance(backend, Fts5MemoryBackend):
            with backend._lock:
                backend.conn.execute(
                    "CREATE TABLE IF NOT EXISTS forgotten_turns (terms TEXT, forgotten_at TEXT)"
                )
                backend.conn.commit()
        self.reindex()
        self._purge_deleted_conversations()

    def reindex(self) -> None:
        """Index memory files + configured extra paths into the backend."""
        if not isinstance(self.backend, Fts5MemoryBackend):
            return  # indexing is an FTS5-table operation for now
        for p in list(self.files.all_paths()) + self.index_paths:
            if p.exists():
                lines = [ln.strip() for ln in p.read_text().splitlines() if ln.strip()]
                self.backend.index_source(str(p), lines)

    def prompt_block(self) -> str:
        return self.files.prompt_block()

    def remember(self, fact: str) -> Path:
        fact = one_line_fact(fact)
        p = self.files.append_fact(fact)
        self.backend.store(
            fact,
            {"source": str(p), "kind": "fact", "created_at": _now_iso(), "date": _today()},
        )
        return p

    def remember_entry(self, fact: str) -> tuple[str, int]:
        """Like ``remember`` but returns ``(MEMORY.md line, backend row id)`` so the
        fact can be forgotten later (auto-extracted facts are user-deletable)."""
        fact = one_line_fact(fact)
        p = self.files.append_fact(fact)
        line = p.read_text().splitlines()[-1]
        rowid = self.backend.store(
            fact,
            {"source": str(p), "kind": "fact", "created_at": _now_iso(), "date": _today()},
        )
        return line, rowid

    def forget_entry(self, line: str, rowid: int) -> None:
        """Undo ``remember_entry``: backend row, MEMORY.md line and its index row."""
        self._delete_mirror(rowid, line)
        self.files.remove_fact_line(line)
        self.reindex()

    def _delete_mirror(self, rowid: int, line: str) -> None:
        if isinstance(self.backend, Fts5MemoryBackend) and line:
            self.backend.delete_fact_row(rowid, line_fact(line))
        else:
            self.backend.delete(rowid)

    def recall(self, query: str, k: int = 5) -> list[MemoryHit]:
        self._purge_deleted_conversations()
        return [_masked(hit) for hit in self.backend.retrieve(query, k)]

    # ------------------------------------------------------------------
    # row 2599: the year-scale memory API (append-only, additive)
    # ------------------------------------------------------------------

    def _now_iso(self) -> str:
        return _now_iso()

    def _date(self) -> str:
        return _today()

    def remember_fact(self, text: str) -> dict:
        """Remember one fact directly (the API behind the remember_fact tool).

        Writes the fact to MEMORY.md (so it stays readable), the facts table
        (so the console and graph show it) and the FTS store with its date
        (so recall finds it). Idempotent: an existing fact is returned, not
        duplicated. A service without a facts store degrades to MEMORY.md+FTS.
        """
        result = self._remember_fact(text)
        if result.get("stored") and result.get("id"):
            # No chat sentence is known yet: the turn being answered is remembered after the reply.
            self._to_link.append(result["id"])
        return result

    def link_source(self, user_text: str) -> None:
        """Record ``user_text`` as where the facts just saved by ``remember_fact`` came from."""
        waiting, self._to_link = self._to_link, []
        if not waiting or self.facts_store is None:
            return
        said = _words(user_text)
        for fact_id in waiting:
            row = self.facts_store.get_row(fact_id)
            # A shared word is required, so a later unrelated chat is never taken for the source.
            if row is not None and said & (_words(row["text"]) - _EVERY_TURN):
                self.facts_store.add_source(fact_id, _said(user_text))

    def _remember_fact(self, text: str) -> dict:
        fact_text = one_line_fact(text)
        if not fact_text:
            return {"stored": False, "id": 0, "created_at": "", "duplicate": False, "reason": "empty"}
        try:
            # Same filter extraction uses: a model (or a user) that echoes a key
            # or a password must not persist it. Fail closed on redaction errors.
            from .fact_extractor import _looks_secret

            if _looks_secret(fact_text, None):
                return {
                    "stored": False,
                    "id": 0,
                    "created_at": "",
                    "duplicate": False,
                    "reason": "secret",
                }
        except Exception:  # noqa: BLE001 - never let redaction break a turn
            pass
        from .fact_extractor import is_policy_like

        # An instruction dressed as a fact passes the same approval step as an
        # extracted one: proposed only, out of MEMORY.md and the prompt.
        needs_approval = is_policy_like(fact_text)
        refused = {"stored": False, "id": 0, "created_at": "", "duplicate": False}
        if needs_approval and self.facts_store is None:
            return {**refused, "reason": "needs_approval"}
        if self.facts_store is not None:
            existing = self._find_fact(fact_text)
            if existing is None and self.facts_store.exists(fact_text):
                return {**refused, "reason": "rejected"}  # the user already said no to this one
            if existing is not None:
                return {
                    "proposed": existing.status == "proposed",
                    "stored": True,
                    "id": existing.id,
                    "created_at": existing.created_at,
                    "duplicate": True,
                    "text": existing.text,
                }
        if needs_approval:
            fact = self.facts_store.add(fact_text, "", 0, "remember_fact", status="proposed")
            return {
                "stored": True,
                "proposed": True,
                "id": fact.id,
                "created_at": fact.created_at,
                "duplicate": False,
                "text": fact_text,
            }
        created_at = self._now_iso()
        path = self.files.append_fact(fact_text)
        line = path.read_text().splitlines()[-1]
        rowid = self.backend.store(
            fact_text,
            {
                "source": str(path),
                "kind": "fact",
                "fact_id": 0,
                "created_at": created_at,
                "date": created_at[:10],
            },
        )
        fact_id = 0
        if self.facts_store is not None:
            fact = self.facts_store.add(
                fact_text, memory_line=line, memory_rowid=rowid, source="remember_fact"
            )
            fact_id = fact.id
            self.facts_store.update(fact_id, memory_rowid=rowid)
        self.export_facts_daily()
        return {
            "stored": True,
            "id": fact_id,
            "rowid": rowid,
            "created_at": created_at,
            "duplicate": False,
            "text": fact_text,
        }

    def _find_fact(self, text: str):
        from .fact_extractor import FactStore, _norm

        if self.facts_store is None:
            return None
        wanted = _norm(text)
        for fact in self.facts_store.list():
            if _norm(fact.text) == wanted:
                return fact
        return None

    def _fact_matches(self, query: str, limit: int = 20) -> list[dict]:
        """Facts a confirm step should offer for ``forget(query)``."""
        tokens = set(query_terms(query))
        if not tokens:  # nothing to match on must never mean "match everything"
            return []
        if self.facts_store is not None:
            out = []
            for fact in self.facts_store.list():
                if tokens <= _words(fact.text):  # whole words: "car" is not "career"
                    out.append(
                        {
                            "id": fact.id,
                            "text": fact.text,
                            "date": fact.created_at[:10],
                            "source": fact.source,
                            "status": fact.status,
                        }
                    )
                    if len(out) >= limit:
                        break
            return out
        # No facts table: fall back to the mirror in the FTS store.
        out = []
        for hit in self.backend.retrieve(query, max(limit * 4, 20)):
            meta = hit.metadata or {}
            if meta.get("kind") != "fact":
                continue
            out.append(
                {
                    "id": hit.id,
                    "rowid": hit.id,
                    "text": hit.text,
                    "date": meta.get("date") or (meta.get("created_at") or "")[:10],
                    "source": meta.get("source") or "",
                    "status": "approved",
                }
            )
            if len(out) >= limit:
                break
        return out

    def _history_matches(self, query: str) -> list[dict]:
        """Old wordings, replaced and expired facts for ``forget(query)``; no limit, unlike live facts."""
        tokens = set(query_terms(query))
        if not tokens or self.facts_store is None:
            return []
        return [
            {
                "id": row["fact_id"],
                "history_id": row["id"],
                "text": row["text"],
                "date": row["created_at"][:10],
                "status": row["status"],
                "sources": [s for s in row["source_turn"].split("\n") if s],
            }
            for row in self.facts_store.history(-1)
            if tokens <= _words(row["text"])
        ]

    def _delete_history(self, match: dict) -> int:
        self.forget_in_notes([match["text"]])
        self.facts_store.drop_history(history_id=match["history_id"])
        self.facts_store.drop_sources(match["id"], match["sources"])  # a live fact after an edit
        return 1

    def _delete_fact(self, match: dict) -> int:
        fact_id = match.get("id")
        rowid = match.get("rowid")
        texts = [match.get("text") or ""]
        if self.facts_store is not None and fact_id is not None:
            row = self.facts_store.pop(int(fact_id))
            if row is None:
                return 0
            if rowid is None:
                rowid = int(row["memory_rowid"] or 0)
            line = row["memory_line"] or ""
            texts += [row["text"], line_fact(line)]
        else:
            line = ""
        if rowid:
            self._delete_mirror(int(rowid), line)
        else:
            self.backend.delete_meta_field("fact_id", int(fact_id))
        if line:
            self.files.remove_fact_line(line)
        self.reindex()
        if self.facts_store is not None and fact_id is not None:
            self.forget_in_notes(texts, fact_id)
            self.facts_store.drop_history(fact_id=int(fact_id))
        else:
            self.forget_in_notes(texts)
        return 1

    # -- chat turns (the copies of typed and saved chats in the FTS store) ------

    def _turn_rows(self) -> list[tuple[int, str, dict]]:
        if not isinstance(self.backend, Fts5MemoryBackend):
            return []
        with self.backend._lock:
            found = self.backend.conn.execute("SELECT rowid, content, meta FROM memory_fts").fetchall()
        out = []
        for rowid, content, meta in found:
            try:
                data = json.loads(meta) if meta else {}
            except (TypeError, json.JSONDecodeError):
                continue
            if isinstance(data, dict) and data.get("kind") == "turn":
                out.append((int(rowid), content, data))
        return out

    def _conversations_query(self, sql: str, args: tuple = ()) -> list[tuple] | None:
        """Read the conversation database; None when it is missing or unreadable."""
        if not self.conversations_db or not Path(self.conversations_db).exists():
            return None
        try:
            conn = sqlite3.connect("file:" + quote(self.conversations_db, safe="/") + "?mode=ro", uri=True)
            try:
                return conn.execute(sql, args).fetchall()
            finally:
                conn.close()
        except sqlite3.Error:
            return None

    def _purge_deleted_conversations(self) -> None:
        """Drop the turn copies of conversations the user has deleted."""
        found = self._conversations_query("SELECT id FROM conversations")
        if found is None:
            return
        live = {int(row[0]) for row in found}
        if self._seen_conversations is not None and not self._seen_conversations - live:
            self._seen_conversations |= live
            return
        # Ids are never reused, so an id above the highest one ever issued belongs
        # to some other database and says nothing about a delete.
        last = self._conversations_query("SELECT seq FROM sqlite_sequence WHERE name = 'conversations'")
        highest = int(last[0][0]) if last else 0
        for rowid, _content, meta in self._turn_rows():
            cid = _conversation_id(meta)
            if meta.get("conversation_db", self.conversations_db) != self.conversations_db:
                continue
            if cid and cid <= highest and cid not in live:
                self.backend.delete(rowid)
        self._seen_conversations = live

    def _conversation_of(self, user_text: str) -> int:
        """The saved conversation holding this user message (the window saves it first)."""
        found = self._conversations_query(
            "SELECT conversation_id FROM messages WHERE role = 'user' AND text = ? ORDER BY id DESC LIMIT 1",
            (user_text,),
        )
        return int(found[0][0]) if found else 0

    def _was_forgotten(self, text: str, started_at: str) -> bool:
        """True for a turn older than a forget that covers it (a backfill must not restore it)."""
        words = {_term_hash(t) for t in _words(text)}
        with self.backend._lock:
            found = self.backend.conn.execute("SELECT terms, forgotten_at FROM forgotten_turns").fetchall()
        for terms, forgotten_at in found:
            if set(terms.split()) <= words:
                try:
                    if datetime.fromisoformat(started_at) > datetime.fromisoformat(forgotten_at):
                        continue  # said again after the forget
                except (TypeError, ValueError):
                    pass  # unreadable timestamp: treat the fact as still forgotten
                return True
        return False

    def _forget_turns(self, terms: list[str], turns: list[tuple[int, str, dict]]) -> None:
        for rowid, _content, _meta in turns:
            self.backend.delete(rowid)
        if isinstance(self.backend, Fts5MemoryBackend):
            with self.backend._lock:
                self.backend.conn.execute(
                    "INSERT INTO forgotten_turns VALUES (?, ?)",
                    (" ".join(_term_hash(t) for t in terms), datetime.now().astimezone().isoformat()),
                )
                self.backend.conn.commit()
        # The turn that asked for this is remembered after the reply: skip it.
        self._just_forgot = set(terms)

    def _fact_turns(self, text: str, sources: list[str], turns: list) -> list:
        """The chat copies a fact came from: its recorded sentences, and any saying every word of it.

        The History chats themselves are not touched (existing decision): only memory's copies.
        """
        wanted, terms = set(sources), _words(text) - _EVERY_TURN
        return [r for r in turns if _said(_user_part(r[1])) in wanted or (terms and terms <= _words(r[1]))]

    def _block_backfill(self, sentences: list[str]) -> None:
        """Keep these sentences from being indexed again from the saved chats."""
        from .learning import SOURCE_TURN_CHARS

        if not isinstance(self.backend, Fts5MemoryBackend):
            return
        for sentence in sentences:
            if len(sentence) >= SOURCE_TURN_CHARS:
                sentence = sentence.rsplit(" ", 1)[0]  # the last word may be cut in half
            terms = _words(sentence)
            if not terms:  # an empty row would cover every chat
                continue
            with self.backend._lock:
                self.backend.conn.execute(
                    "INSERT INTO forgotten_turns VALUES (?, ?)",
                    (" ".join(_term_hash(t) for t in terms), datetime.now().astimezone().isoformat()),
                )
                self.backend.conn.commit()

    def forget_fact_chats(self, text: str, sources: list[str]) -> bool:
        """Drop the chat copies of one deleted fact. False: chats remain and none could be linked to it."""
        turns = self._turn_rows()
        found = self._fact_turns(text, sources, turns)
        for rowid, _content, _meta in found:
            self.backend.delete(rowid)
        self._block_backfill(sources + [_user_part(content) for _rowid, content, _meta in found])
        return bool(sources or found or not turns)

    def forget_all_chats(self) -> None:
        """Every chat copy and every daily note. History keeps the chats themselves (decision)."""
        self._forget_turns([], self._turn_rows())  # no terms: covers every older turn
        for note in self.files.dir.glob("notes/facts-*.md"):
            note.unlink()

    def forget(self, query: str, confirm: bool = False) -> dict:
        """Ask (then, with ``confirm=True``, do) to forget facts matching ``query``.

        Returns the matches so the caller can show a confirm step. Without
        ``confirm`` nothing is deleted; with it, every match is removed from the
        facts table, the FTS mirror and MEMORY.md, and the count is returned.
        """
        from .fact_extractor import fact_sources

        matches = self._fact_matches(query) + self._history_matches(query)
        terms = query_terms(query)
        # Whole words only: forgetting "car" must not take the "career" chats.
        every = self._turn_rows()
        turns = [row for row in every if terms and set(terms) <= _words(row[1])]
        found = {row[0]: row for row in turns}
        unlinked, sentences = [], []
        for match in matches:
            row = self.facts_store.get_row(match["id"]) if self.facts_store is not None else None
            sources = fact_sources(row) if row is not None else []
            if "history_id" in match:
                sources = match["sources"]
            own = self._fact_turns(match["text"], sources, every)
            found.update((r[0], r) for r in own)
            sentences += sources
            if every and not sources and not own:
                unlinked.append(match["text"])
        turns = list(found.values())
        sentences += [_user_part(content) for _rowid, content, _meta in turns]
        samples = [" ".join(_scrub(content).split())[:120] for _rowid, content, _meta in turns]
        if not confirm:
            return {
                "query": query,
                "needs_confirmation": True,
                "deleted": 0,
                "matches": matches,
                "turns": len(turns),
                "turn_samples": samples,
                "unlinked": unlinked,
            }
        deleted = sum(
            self._delete_history(match) if "history_id" in match else self._delete_fact(match)
            for match in matches
        )
        if matches or turns:
            self._forget_turns(terms, turns)
            self._block_backfill(sentences)
        return {
            "query": query,
            "needs_confirmation": False,
            "deleted": deleted,
            "matches": matches,
            "turns": len(turns),
            "turn_samples": samples,
            "unlinked": unlinked,
        }

    def _turn_exists(self, key: str) -> bool:
        if not isinstance(self.backend, Fts5MemoryBackend):
            return False
        with self.backend._lock:
            rows = self.backend.conn.execute("SELECT meta FROM memory_fts").fetchall()
        for (meta,) in rows:
            data = json.loads(meta) if meta else {}
            if isinstance(data, dict) and data.get("turn_key") == key:
                return True
        return False

    def existing_turn_keys(self) -> set[str]:
        """Every indexed conversation-turn key (for an idempotent backfill)."""
        if not isinstance(self.backend, Fts5MemoryBackend):
            return set()
        keys: set[str] = set()
        with self.backend._lock:
            rows = self.backend.conn.execute(
                "SELECT meta FROM memory_fts WHERE source LIKE 'conversations:%'"
            ).fetchall()
        for (meta,) in rows:
            data = json.loads(meta) if meta else {}
            if isinstance(data, dict) and data.get("turn_key"):
                keys.add(str(data["turn_key"]))
        return keys

    def index_turn(self, turn) -> bool:
        """Index one conversation turn with its timestamp. False if empty/duplicate."""
        if turn is None:
            return False
        text = _scrub(getattr(turn, "text", "") or "")
        if not text.strip():
            return False
        key = getattr(turn, "key", None) or _turn_key(text)
        if self._turn_exists(key):
            return False
        if isinstance(self.backend, Fts5MemoryBackend) and self._was_forgotten(
            text, getattr(turn, "started_at", "") or ""
        ):
            return False
        meta = {
            "source": f"conversations:{getattr(turn, 'conversation_id', 0)}",
            "kind": "turn",
            "created_at": getattr(turn, "started_at", "") or "",
            "date": getattr(turn, "date", "") or "",
            "turn_key": key,
            "conversation_db": self._indexing_db,
        }
        self.backend.store(text, meta)
        if self._seen_conversations is not None and getattr(turn, "conversation_id", 0):
            self._seen_conversations.add(int(turn.conversation_id))
        return True

    def index_conversations(
        self,
        db_path: str | Path | None = None,
        *,
        limit: int | None = None,
        since: str | None = None,
        force: bool = False,
    ) -> dict:
        """Index saved turns (idempotent; used by the CLI and by startup)."""
        from .memory_index import IndexResult, index_turns

        path = Path(db_path or self.conversations_db or "").expanduser()
        if not str(path):
            raise ValueError("index_conversations needs a conversation database path")
        self._indexing_db = str(path)
        try:
            result: IndexResult = index_turns(self, path, limit=limit, since=since, force=force)
        finally:
            self._indexing_db = self.conversations_db
        return result.to_dict()

    def backfill(self, db_path: str | Path | None = None, **kwargs) -> dict:
        """Idempotent full reindex of the conversation log into memory."""
        return self.index_conversations(db_path, **kwargs)

    def _extract_async(self, user_text: str, reply_text: str = "") -> None:
        """Fact extraction runs off the caller's thread; failures never surface."""
        extractor = self.fact_extractor
        if extractor is None:
            return
        try:
            extractor.extract_async(user_text, reply_text)
        except Exception as exc:  # noqa: BLE001 - memory must never break a turn
            import logging

            logging.getLogger(__name__).warning("fact extraction failed: %s", exc)

    def remember_turn(
        self,
        user_text: str,
        reply_text: str = "",
        source: str = "chat",
        *,
        timestamp: str | None = None,
        conversation_id: int | None = None,
    ) -> dict:
        """Index one conversation turn (with a timestamp) and extract facts for it.

        Returns a small dict; extraction is asynchronous, so a reply never waits
        on the model. The same text is never indexed twice.
        """
        # Scrubbed before anything is stored or handed to the extractor.
        user_text, reply_text = _scrub(user_text), _scrub(reply_text)
        self.link_source(user_text)
        body = " ".join(part for part in (user_text, reply_text) if part and part.strip())
        if not body.strip():
            return {"indexed": False, "reason": "empty"}
        forgot, self._just_forgot = self._just_forgot, set()
        if forgot and forgot <= _words(body):
            return {"indexed": False, "reason": "forgotten"}
        created_at = timestamp or _now_iso()
        key = _turn_key(body)
        if self._turn_exists(key):
            return {"indexed": False, "duplicate": True, "key": key, "created_at": created_at}
        cid = conversation_id or self._conversation_of(user_text)
        link = {"conversation_id": int(cid), "conversation_db": self.conversations_db} if cid else {}
        if cid and self._seen_conversations is not None:
            self._seen_conversations.add(int(cid))
        self.backend.store(
            f"User: {user_text}\nAssistant: {reply_text}".strip("\n"),
            {
                **link,
                "source": f"chat:{source}",
                "kind": "turn",
                "created_at": created_at,
                "date": created_at[:10],
                "turn_key": key,
            },
        )
        self._extract_async(user_text, reply_text)
        return {
            "indexed": True,
            "key": key,
            "created_at": created_at,
            "date": created_at[:10],
            "source": source,
        }

    def recall_for_turn(self, text: str, k: int = 6) -> list[dict]:
        """Compact dated snippets for ``text``: facts first, then conversation
        chunks, each with its date and source. Never raises on an empty store."""
        if not isinstance(self.backend, Fts5MemoryBackend):
            return []
        self._purge_deleted_conversations()
        hits = [_masked(hit) for hit in self.backend.retrieve(text, max(int(k) * 2, 12))]
        facts: list[dict] = []
        turns: list[dict] = []
        chunks: list[dict] = []
        for hit in hits:
            meta = hit.metadata or {}
            source = str(meta.get("source") or "")
            kind = meta.get("kind")
            if kind == "fact" or source in MEMORY_FILE_NAMES:
                bucket, kind_name = facts, "fact"
            elif kind == "turn" or source.startswith("conversations:") or source.startswith("chat:"):
                bucket, kind_name = turns, "turn"
            else:
                bucket, kind_name = chunks, "chunk"
            bucket.append(
                {
                    "text": " ".join(str(hit.text).split())[:400],
                    "date": meta.get("date") or (meta.get("created_at") or "")[:10],
                    "source": source,
                    "kind": kind_name,
                    "score": float(hit.score or 0.0),
                }
            )
        return (facts + turns + chunks)[: max(0, int(k))]

    def format_recall(self, items: list[dict]) -> str:
        """Human-readable dated recall for the tool output / logs."""
        lines = []
        for item in items or []:
            when = item.get("date") or "unknown date"
            lines.append(f"- [{when}] ({item.get('kind', 'memory')}) {item.get('text', '')}")
        return "\n".join(lines)

    def forget_in_notes(self, texts: list[str], fact_id: int | None = None) -> None:
        """Take one deleted fact out of every daily note, in every wording it had.

        Only for a delete the person asked for. Every other line stays as it was;
        a note goes only when nothing but its generated header would be left.
        """
        if fact_id is not None and self.facts_store is not None:
            history = self.facts_store.history(-1)  # -1: no limit
            texts = [*texts, *(h["text"] for h in history if h["fact_id"] == int(fact_id))]
        gone = {" ".join(text.split()) for text in texts} - {""}
        for note in self.files.dir.glob("notes/facts-*.md"):
            with note.open(encoding="utf-8", errors="surrogateescape", newline="") as handle:
                lines = handle.readlines()
            stay = [line for line in lines if not _note_line_of(line, gone)]
            if len(stay) == len(lines):
                continue
            if all(_NOTE_HEADER.fullmatch(line.strip()) for line in stay):
                note.unlink()
                continue
            with note.open("w", encoding="utf-8", errors="surrogateescape", newline="") as handle:
                handle.writelines(stay)

    def export_facts_daily(self, day: str | None = None) -> str | None:
        """Write today's facts to ``<memory dir>/notes/facts-YYYY-MM-DD.md``."""
        notes = self.files.dir / "notes"
        if self.facts_store is None:
            rows = [
                {
                    "text": hit.text,
                    "created_at": (hit.metadata or {}).get("created_at") or "",
                    "source": (hit.metadata or {}).get("source") or "",
                }
                for hit in self.backend.retrieve("fact", 50)
                if (hit.metadata or {}).get("kind") == "fact"
            ]
        else:
            rows = [
                {"text": fact.text, "created_at": fact.created_at, "source": fact.source}
                for fact in self.facts_store.list()
            ]
        from .memory_index import export_facts_daily

        target = export_facts_daily(rows, notes, day=day)
        return str(target) if target else None


# The lines memory_index.export_facts_daily writes above the facts.
_NOTE_HEADER = re.compile(
    r"|# Facts \u2014 \d{4}-\d\d-\d\d|Auto-exported by Jarvis from local memory \(\d+ facts\)\."
)


def _note_line_of(line: str, texts: set[str]) -> bool:
    """Is this daily-note line ("- [date] fact \u2014 source") one of ``texts``?"""
    if not line.startswith("- ["):
        return False
    said = line.partition("] ")[2].rstrip("\r\n")
    return said in texts or said.rpartition(" \u2014 ")[0] in texts


def _user_part(content: str) -> str:
    """What the person said in a stored turn ("User: ...\nAssistant: ...")."""
    said = content.split("\nAssistant:", 1)[0]
    return said[len("User:"):].strip() if said.startswith("User:") else ""


def _said(text: str) -> str:
    """The form in which a fact keeps its source sentence (learning.LearningService._source_turn)."""
    from .learning import SOURCE_TURN_CHARS

    return " ".join(_scrub(text).split())[:SOURCE_TURN_CHARS]


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _scrub(text: str) -> str:
    from .text_redact import scrub

    return scrub(text or "")


def _masked(hit: MemoryHit) -> MemoryHit:
    """Chat rows written before scrubbing existed are masked on the way out."""
    source = str(hit.metadata.get("source") or "")
    if hit.metadata.get("kind") == "turn" or source.startswith(("chat:", "conversations:")):
        return replace(hit, text=_scrub(hit.text))
    return hit


# Words every stored turn or fact carries, so they say nothing about which chat is meant.
_EVERY_TURN = {"user", "user's", "users", "assistant"}


def _words(text: str) -> set[str]:
    return set(query_terms(text, limit=len(text) + 1))


def _term_hash(term: str) -> str:
    """The forgotten words are not kept in the clear."""
    import hashlib

    return hashlib.sha1(term.encode("utf-8")).hexdigest()


def _conversation_id(meta: dict) -> int:
    source = str(meta.get("source") or "")
    cid = meta.get("conversation_id")
    if not cid and source.startswith("conversations:"):
        cid = source.partition(":")[2]
    try:
        return int(cid or 0)
    except (TypeError, ValueError):
        return 0


def _today() -> str:
    return datetime.now().astimezone().date().isoformat()


def _turn_key(text: str) -> str:
    import hashlib

    return "turn:" + hashlib.sha1(" ".join(text.lower().split()).encode("utf-8")).hexdigest()


def build_memory_service(memory_cfg: dict) -> MemoryService | None:
    """Build from the `memory` config section; None when disabled.

    ``memory.search.bm25_or`` (default false) selects the plain
    OR/BM25 + stopwords construction; absent or false keeps the shipped
    hybrid query, so an existing config behaves exactly as before.
    """
    if not memory_cfg.get("enabled", False):
        return None
    directory = memory_cfg.get("dir", "~/.jarvis/memory")
    db_path = memory_cfg.get("db_path", "~/.jarvis/memory.db")
    index_paths = memory_cfg.get("index_paths", []) or []
    search_cfg = memory_cfg.get("search") or {}
    if not isinstance(search_cfg, dict):
        search_cfg = {}
    search_mode = (
        SEARCH_BM25_OR
        if flag_enabled(search_cfg.get("bm25_or", False))
        else DEFAULT_SEARCH_MODE
    )
    files = MemoryFiles(directory)
    backend = Fts5MemoryBackend(db_path, search_mode=search_mode)
    return MemoryService(
        files,
        backend,
        index_paths,
        facts_db=memory_cfg.get("facts_db") or None,
        conversations_db=memory_cfg.get("conversations_db") or None,
    )