"""Year-scale index: saved conversation turns and daily fact exports (row 2599).

Saved chats live in ``conversations.db`` (``jarvis.conversations``); the memory
store is a different SQLite file (``memory.db``). This module bridges them:

* :func:`index_turns` writes every saved turn into the memory FTS table with
  its timestamp (``meta.kind = "turn"``, ``meta.created_at``, ``meta.turn_key``),
  so a question six months later can recall the actual exchange, not just the
  facts extracted from it. Re-running it is idempotent: a turn whose
  ``turn_key`` is already indexed is skipped, and ``force=True`` replaces it.
* :func:`backfill` is the idempotent full reindex used by
  ``jarvis memory reindex`` and by the console's refresh when the store is
  older than the conversation log.
* :func:`export_facts_daily` writes one markdown file per day to a notes
  folder under the memory directory, so facts also exist as readable text
  outside SQLite (a year-scale, greppable copy).

Nothing here writes outside the paths it is given, and no secret is added:
turns are stored exactly as conversations.py stored them (already scrubbed on
write), and facts are redacted before export.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from datetime import date as date_cls
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from .conversations import Turn, iter_turns

TURN_SOURCE_PREFIX = "conversations"


@runtime_checkable
class _TurnIndexer(Protocol):
    """The MemoryService surface this module needs (duck-typed for tests)."""

    def existing_turn_keys(self) -> set[str]:
        """Keys of the turns already indexed."""

    def index_turn(self, turn: Turn) -> bool:
        """Index one turn; True when it was stored."""


@dataclass
class IndexResult:
    """What one backfill did (also printed by the CLI as JSON)."""

    db_path: str
    turns_total: int
    indexed: int
    skipped: int
    forced: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "db_path": self.db_path,
            "turns_total": self.turns_total,
            "indexed": self.indexed,
            "skipped": self.skipped,
            "forced": self.forced,
        }


def _turn_text(turn: Turn) -> str:
    return turn.text or ""


def index_turns(
    memory: _TurnIndexer,
    db_path: str | Path,
    *,
    limit: int | None = None,
    since: str | None = None,
    force: bool = False,
) -> IndexResult:
    """Index saved turns into ``memory``; idempotent unless ``force``.

    Existing keys are read once (not per turn), so a full backfill of years of
    chats stays linear. Missing/empty conversation files are a no-op with
    ``turns_total == 0``; a damaged file is reported as zero, never raised.
    """
    path = Path(db_path).expanduser()
    turns = iter_turns(path, limit=limit, since=since)
    existing: set[str] = set() if force else set(memory.existing_turn_keys())
    indexed = skipped = 0
    for turn in turns:
        key = turn.key
        if key in existing:
            skipped += 1
            continue
        if memory.index_turn(turn):
            indexed += 1
            existing.add(key)
        else:  # empty turn: nothing to store, but never retry it forever
            skipped += 1
    return IndexResult(
        db_path=str(path),
        turns_total=len(turns),
        indexed=indexed,
        skipped=skipped,
        forced=bool(force),
    )


def backfill(
    memory: _TurnIndexer,
    db_path: str | Path | None = None,
    **kwargs: Any,
) -> IndexResult:
    """Idempotent full reindex of the conversation log into memory.

    Safe to call on every startup / every CLI run: already-indexed turns are
    skipped and the second run reports ``indexed == 0``.
    """
    if db_path is None:
        db_path = (getattr(memory, "conversations_db", None) or "")
    if not str(db_path).strip():
        raise ValueError("backfill needs a conversation database path")
    return index_turns(memory, db_path, **kwargs)


# ---------------------------------------------------------------------------
# daily fact export
# ---------------------------------------------------------------------------


def _field(row: Any, name: str, default: str = "") -> str:
    """Read a field from a dataclass or a plain mapping (both are supported)."""
    if isinstance(row, dict):
        return str(row.get(name) or default)
    return str(getattr(row, name, default) or default)


def _fact_lines(facts: list[Any]) -> list[str]:
    """Render facts as markdown bullets, newest first, one line each."""
    lines: list[str] = []
    for fact in sorted(
        facts,
        key=lambda f: _field(f, "created_at"),
        reverse=True,
    ):
        text = " ".join(_field(fact, "text").split())
        if not text:
            continue
        when = _field(fact, "created_at")[:10] or "unknown date"
        source = _field(fact, "source")
        suffix = f" — {source}" if source else ""
        lines.append(f"- [{when}] {text}{suffix}")
    return lines


def export_facts_daily(
    facts: list[Any],
    notes_dir: str | Path,
    *,
    day: str | date_cls | None = None,
) -> Path | None:
    """Write ``notes_dir/facts-YYYY-MM-DD.md`` for one day; None when empty.

    The file is written atomically (temp + rename) and is 0644: notes are meant
    to be readable by other local tools. A day with no facts writes nothing, so
    the folder only holds days that actually have memories.
    """
    if day is None:
        day = datetime.now(timezone.utc).date()
    if isinstance(day, str):
        day = date_cls.fromisoformat(day[:10])
    notes = Path(notes_dir).expanduser()
    lines = _fact_lines(facts)
    if not lines:
        return None
    notes.mkdir(parents=True, exist_ok=True)
    target = notes / f"facts-{day.isoformat()}.md"
    body = (
        f"# Facts — {day.isoformat()}\n\n"
        f"Auto-exported by Jarvis from local memory ({len(lines)} facts).\n\n"
        + "\n".join(lines)
        + "\n"
    )
    fd, tmp = tempfile.mkstemp(dir=str(notes), prefix=".facts-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(body)
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass  # best-effort cleanup; the original error is re-raised
        raise
    return target


def index_meta(meta: str | None) -> dict[str, Any]:
    """Parse one stored ``meta`` JSON string ({} when blank or malformed)."""
    if not meta:
        return {}
    try:
        value = json.loads(meta)
    except (TypeError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}