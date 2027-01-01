"""Skill suggestions from repeated tool sequences (P3-14, C-OJ-08).

The assistant watches the *trace cards* of finished turns (``trace.py``): the
ordered tool names of a turn, already shortened and scrubbed. When the same
short sequence ("look at the reminders, then add one") shows up several times,
this module writes ONE proposal: a draft ``SKILL.md`` body in its own store.

Rules that keep this honest:

* A proposal is never installed. Nothing here writes to ``~/.jarvis/skills``,
  never calls ``skills.install_skills`` and never enables a skill. The draft is
  text a person reviews and installs themselves (``jarvis skills install``).
* Only names are kept, never arguments or results: the trace recorder stores
  no raw arguments, so a proposal cannot leak a value from a turn.
* A turn counts only when every tool in it succeeded, and only sequences of at
  least two steps. A failed habit is not a habit.
* The suggestion store is capped (proposal count, sequence lengths) and the
  section is OFF by default (``learning_loop.skill_suggestions.enabled``).
* A dismissed proposal is never raised again.

stdlib only; the clock is injectable so the tests use a fake one.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger(__name__)

DEFAULT_DB = "~/.jarvis/skill-suggestions.db"
SECTION = "learning_loop"
DEFAULT_MIN_REPEATS = 3
DEFAULT_MAX_STEPS = 8
HARD_MAX_STEPS = 12
DEFAULT_MAX_PROPOSALS = 50
HARD_MAX_PROPOSALS = 200
MIN_REPEATS_FLOOR = 2
MAX_NAME_CHARS = 64
MAX_SEQUENCES = 2000
MAX_COUNT = 100_000

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


class SuggestionError(RuntimeError):
    """A suggestion action was refused; the message is safe to show."""


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat(timespec="seconds")


def suggestions_cfg(raw: dict | None) -> dict:
    """The ``learning_loop.skill_suggestions`` section with safe defaults; bad values fall back."""
    section = (raw or {}).get(SECTION) or {}
    cfg = section.get("skill_suggestions") if isinstance(section, dict) else None
    cfg = cfg if isinstance(cfg, dict) else {}
    from .config import strict_bool

    min_repeats = cfg.get("min_repeats", DEFAULT_MIN_REPEATS)
    try:
        min_repeats = int(min_repeats)
    except (TypeError, ValueError):
        min_repeats = DEFAULT_MIN_REPEATS
    min_repeats = max(MIN_REPEATS_FLOOR, min(min_repeats, 50))
    max_steps = cfg.get("max_steps", DEFAULT_MAX_STEPS)
    try:
        max_steps = int(max_steps)
    except (TypeError, ValueError):
        max_steps = DEFAULT_MAX_STEPS
    max_steps = max(2, min(max_steps, HARD_MAX_STEPS))
    max_proposals = cfg.get("max_proposals", DEFAULT_MAX_PROPOSALS)
    try:
        max_proposals = int(max_proposals)
    except (TypeError, ValueError):
        max_proposals = DEFAULT_MAX_PROPOSALS
    max_proposals = max(1, min(max_proposals, HARD_MAX_PROPOSALS))
    db = str(cfg.get("db") or "").strip() or DEFAULT_DB
    return {
        "enabled": strict_bool(cfg.get("enabled", False)),
        "min_repeats": min_repeats,
        "max_steps": max_steps,
        "max_proposals": max_proposals,
        "db": db,
    }


def enabled(raw: dict | None) -> bool:
    return bool(suggestions_cfg(raw)["enabled"])


def sequence_of(cards: list[dict] | None, *, max_steps: int = DEFAULT_MAX_STEPS) -> tuple[str, ...]:
    """The tool-name sequence of one finished turn, or ``()`` when it does not count.

    Every card must be OK (``ok is not False``) and the sequence must hold 2 to
    ``max_steps`` names. Names are plain identifiers; anything else is ignored
    (a trace card never invents a name, this is belt and braces).
    """
    names: list[str] = []
    items = list(cards or [])
    if not items:
        return ()
    for card in items:
        if not isinstance(card, dict) or card.get("ok") is False:
            return ()
        name = str(card.get("name") or "").strip()
        if not _NAME_RE.match(name):
            return ()
        names.append(name)
    if not 2 <= len(names) <= int(max_steps):
        return ()
    return tuple(names)


def _slug(names: tuple[str, ...]) -> str:
    parts = [re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:24] for name in names[:3]]
    slug = "seq-" + "-".join(part for part in parts if part)
    return slug[:MAX_NAME_CHARS].rstrip("-._")


def proposal_id(signature: str) -> str:
    return "sg-" + hashlib.sha1(signature.encode("utf-8")).hexdigest()[:10]


def draft_body(names: tuple[str, ...], count: int) -> str:
    """A SKILL.md draft: names only, explicitly a proposal, never an installed skill."""
    lines = [
        "---",
        f"name: {_slug(names)}",
        "description: " + ("Runs this tool sequence in order (suggested from your repeated use; "
                              "review and install it yourself).")[:200],
        "---",
        "",
        f"# Suggested skill: {_slug(names)}",
        "",
        f"Jarvis saw this exact sequence in your tool trace cards {count} times:",
        "",
    ]
    for index, name in enumerate(names, start=1):
        lines.append(f"{index}. `{name}`")
    lines += [
        "",
        "This is a PROPOSAL only. Nothing was installed, enabled or run.",
        "Fill in the real arguments (a suggestion keeps tool names, never values),",
        "then review and install it yourself:",
        "",
        "    jarvis skills install <folder-with-this-SKILL.md>",
        "",
        "Jarvis never installs or enables a skill on its own.",
    ]
    return "\n".join(lines)


@dataclass
class Proposal:
    id: str
    signature: str
    tools: tuple[str, ...]
    name: str
    count: int
    status: str
    created_at: str
    updated_at: str
    body: str

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "signature": self.signature,
            "tools": list(self.tools),
            "name": self.name,
            "count": self.count,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@dataclass
class Observation:
    action: str  # counted | proposed | ignored
    signature: str = ""
    count: int = 0
    proposal: Proposal | None = None


class SuggestionStore:
    """SQLite store for repeated sequences and their proposals (one file, mode 0600)."""

    def __init__(self, path: str | Path = DEFAULT_DB, *, max_proposals: int = DEFAULT_MAX_PROPOSALS):
        self.path = Path(path).expanduser()
        self.max_proposals = max(1, int(max_proposals))
        self._lock = threading.RLock()

    def _connect(self) -> sqlite3.Connection:
        from .config import ensure_private_file

        self.path.parent.mkdir(parents=True, exist_ok=True)
        ensure_private_file(self.path)
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sequences (
                sig TEXT PRIMARY KEY,
                tools TEXT NOT NULL,
                count INTEGER NOT NULL DEFAULT 0,
                first_seen TEXT NOT NULL,
                last_seen TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS proposals (
                id TEXT PRIMARY KEY,
                sig TEXT NOT NULL UNIQUE,
                tools TEXT NOT NULL,
                name TEXT NOT NULL,
                count INTEGER NOT NULL,
                status TEXT NOT NULL DEFAULT 'proposed',
                body TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            """
        )
        return conn

    def _row_proposal(self, row: sqlite3.Row) -> Proposal:
        return Proposal(
            id=row["id"], signature=row["sig"], tools=tuple(json.loads(row["tools"] or "[]")),
            name=row["name"], count=int(row["count"]), status=row["status"],
            created_at=row["created_at"], updated_at=row["updated_at"], body=row["body"],
        )

    def bump(self, names: tuple[str, ...], *, now: datetime) -> int:
        """Count one sighting of ``names`` and return the new count."""
        signature = "|".join(names)
        with self._lock, self._connect() as conn:
            stamp = _iso(now)
            conn.execute(
                "INSERT INTO sequences (sig, tools, count, first_seen, last_seen) VALUES (?, ?, 1, ?, ?) "
                "ON CONFLICT(sig) DO UPDATE SET count = MIN(count + 1, ?), last_seen = excluded.last_seen",
                (signature, json.dumps(list(names)), stamp, stamp, MAX_COUNT),
            )
            row = conn.execute("SELECT count FROM sequences WHERE sig = ?", (signature,)).fetchone()
            count = int(row["count"]) if row else 1
            total = conn.execute("SELECT COUNT(*) AS n FROM sequences").fetchone()["n"]
            if total > MAX_SEQUENCES:  # keep the store bounded: drop the oldest, never-seen-recently rows
                conn.execute(
                    "DELETE FROM sequences WHERE sig IN (SELECT sig FROM sequences ORDER BY last_seen ASC LIMIT ?)",
                    (int(total) - MAX_SEQUENCES,),
                )
            return count

    def get_proposal(self, proposal_id: str) -> Proposal | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM proposals WHERE id = ?", (proposal_id,)).fetchone()
            return self._row_proposal(row) if row else None

    def get_for_signature(self, signature: str) -> Proposal | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM proposals WHERE sig = ?", (signature,)).fetchone()
            return self._row_proposal(row) if row else None

    def proposals(self, status: str | None = None) -> list[Proposal]:
        query = "SELECT * FROM proposals"
        params: tuple = ()
        if status:
            query += " WHERE status = ?"
            params = (status,)
        query += " ORDER BY count DESC, created_at DESC"
        with self._lock, self._connect() as conn:
            return [self._row_proposal(row) for row in conn.execute(query, params).fetchall()]

    def add(self, names: tuple[str, ...], count: int, *, name: str, body: str, now: datetime) -> Proposal:
        signature = "|".join(names)
        pid = proposal_id(signature)
        stamp = _iso(now)
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO proposals (id, sig, tools, name, count, status, body, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, 'proposed', ?, ?, ?)",
                (pid, signature, json.dumps(list(names)), name, int(count), body, stamp, stamp),
            )
            total = conn.execute("SELECT COUNT(*) AS n FROM proposals WHERE status = 'proposed'").fetchone()["n"]
            if total > self.max_proposals:  # newest win; the oldest proposals are dropped, never shown
                conn.execute(
                    "DELETE FROM proposals WHERE id IN (SELECT id FROM proposals WHERE status = 'proposed' "
                    "ORDER BY created_at ASC LIMIT ?)",
                    (int(total) - self.max_proposals,),
                )
            row = conn.execute("SELECT * FROM proposals WHERE id = ?", (pid,)).fetchone()
            if row is None:
                raise SuggestionError("The suggestion store is full; dismiss an old proposal first.")
            return self._row_proposal(row)

    def set_status(self, proposal_id: str, status: str, *, now: datetime) -> Proposal:
        if status not in ("proposed", "dismissed"):
            raise SuggestionError("status must be 'proposed' or 'dismissed'")
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM proposals WHERE id = ?", (proposal_id,)).fetchone()
            if row is None:
                raise SuggestionError(f"unknown suggestion {proposal_id!r}")
            conn.execute(
                "UPDATE proposals SET status = ?, updated_at = ? WHERE id = ?",
                (status, _iso(now), proposal_id),
            )
            row = conn.execute("SELECT * FROM proposals WHERE id = ?", (proposal_id,)).fetchone()
            return self._row_proposal(row)

    def clear(self) -> int:
        """Forget every sequence and proposal (``jarvis learn suggestions --forget``)."""
        with self._lock, self._connect() as conn:
            n = conn.execute("SELECT COUNT(*) AS n FROM proposals").fetchone()["n"]
            conn.execute("DELETE FROM proposals")
            conn.execute("DELETE FROM sequences")
            return int(n)


class SkillSuggestionService:
    """Observe trace-card sequences, and propose a draft skill once one repeats."""

    def __init__(self, store: SuggestionStore, *, min_repeats: int = DEFAULT_MIN_REPEATS,
                 max_steps: int = DEFAULT_MAX_STEPS, clock=None):
        self.store = store
        self.min_repeats = max(MIN_REPEATS_FLOOR, int(min_repeats))
        self.max_steps = max(2, min(int(max_steps), HARD_MAX_STEPS))
        self.clock = clock or _now

    def observe(self, cards: list[dict] | None) -> Observation:
        """Count one turn's sequence; on the Nth repeat create one proposal (never install)."""
        names = sequence_of(cards, max_steps=self.max_steps)
        if not names:
            return Observation("ignored")
        signature = "|".join(names)
        now = self.clock()
        count = self.store.bump(names, now=now)
        existing = self.store.get_for_signature(signature)
        if existing is not None:  # proposed or dismissed before: never raise it again
            return Observation("counted", signature, count, existing if existing.status == "proposed" else None)
        if count < self.min_repeats:
            return Observation("counted", signature, count)
        proposal = self.store.add(names, count, name=_slug(names), body=draft_body(names, count), now=now)
        log.info("skill suggestion: proposed %s after %d sightings", proposal.id, count)
        return Observation("proposed", signature, count, proposal)

    def proposals(self, status: str | None = "proposed") -> list[Proposal]:
        return self.store.proposals(status)

    def get(self, proposal_id: str) -> Proposal:
        proposal = self.store.get_proposal(proposal_id)
        if proposal is None:
            raise SuggestionError(f"unknown suggestion {proposal_id!r}")
        return proposal

    def dismiss(self, proposal_id: str) -> Proposal:
        return self.store.set_status(proposal_id, "dismissed", now=self.clock())


def service_from_config(raw: dict | None, *, clock=None) -> SkillSuggestionService | None:
    """A service on the configured store; None while ``learning_loop.skill_suggestions.enabled`` is off."""
    cfg = suggestions_cfg(raw)
    if not cfg["enabled"]:
        return None
    import os

    path = os.environ.get("JARVIS_SUGGESTIONS_DB") or cfg["db"]
    return SkillSuggestionService(
        SuggestionStore(path, max_proposals=cfg["max_proposals"]),
        min_repeats=cfg["min_repeats"], max_steps=cfg["max_steps"], clock=clock,
    )


def build_observer(raw: dict | None, *, clock=None):
    """A ``TraceRecorder(observer=...)`` callable, or None when the flag is off.

    A suggestion is a side note: any error here is logged and swallowed so a
    turn can never fail because counting habits failed.
    """
    try:
        service = service_from_config(raw, clock=clock)
    except Exception:  # noqa: BLE001 - a broken store must not break the app
        log.debug("skill suggestions: service could not start", exc_info=True)
        return None
    if service is None:
        return None

    def observe(cards: list[dict]) -> None:
        try:
            service.observe(cards)
        except Exception:  # noqa: BLE001 - see the docstring
            log.debug("skill suggestions: observe failed", exc_info=True)

    return observe
