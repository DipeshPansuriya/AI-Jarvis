"""What the assistant remembers about the user: one list, one count, two deletes.

The list is the facts table plus any fact line that only lives in MEMORY.md.
Deletes go through ``memory.py`` / ``learning.py`` so MEMORY.md, the search index
and the chat copies go together.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

from .. import learning
from ..fact_extractor import DEFAULT_DB, FactStore
from ..memory import line_fact

log = logging.getLogger(__name__)

_FACT_LINE = re.compile(r"^- \[\d{4}-[^\]]*\]\s*\S")


@dataclass(frozen=True)
class Memory:
    text: str
    fact_id: int | None = None  # None: the fact is only a MEMORY.md line
    line: str = ""
    waiting: bool = False  # proposed: not used until approved


def memory_config(window) -> dict | None:
    """The ``memory`` section of the window's settings, or None for a host without settings."""
    store = getattr(window, "store", None)
    if store is None:
        return None
    try:
        return dict(store.merged().get("memory") or {})
    except Exception as exc:  # noqa: BLE001 - a broken config must not stop the page
        log.warning("memory settings unreadable: %s: %s", type(exc).__name__, exc)
        return None


def list_memories(cfg: dict) -> list[Memory]:
    """Newest first. Read-only: nothing is created or re-indexed."""
    facts = FactStore(cfg.get("facts_db") or DEFAULT_DB)
    items = [Memory(f.text, fact_id=f.id, waiting=f.status == "proposed") for f in facts.list()]
    owned = {row["memory_line"].strip() for row in facts.rows() if row["memory_line"]}
    path = Path(cfg.get("dir") or "~/.jarvis/memory").expanduser() / "MEMORY.md"
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    for line in reversed(lines):
        line = line.strip()
        if not _FACT_LINE.match(line) or line in owned:
            continue
        text = line_fact(line)
        if not text.startswith("[scheduled:"):  # job output, not about the user
            items.append(Memory(text, line=line))
    return items


def fact_count(window) -> int | None:
    """The one number every screen shows, or None when it cannot be read."""
    cfg = memory_config(window)
    if cfg is None or not cfg.get("enabled"):
        return None
    try:
        return len(list_memories(cfg))
    except Exception as exc:  # noqa: BLE001 - a missing number is better than a wrong one
        log.warning("memory count failed: %s: %s", type(exc).__name__, exc)
        return None


def _service(cfg: dict) -> learning.LearningService:
    service = learning.build_service({"memory": cfg})
    if service is None:
        raise RuntimeError("memory is turned off")
    return service


UNLINKED = ("Deleted. I couldn't find the chat line this came from, "
            "so a copy may still be in my memory of chats.")


def forget_one(cfg: dict, item: Memory) -> str:
    """Delete one remembered thing and the chat copies it came from. Returns a note for the person, or "".

    The chats themselves stay in History (existing decision)."""
    service = _service(cfg)
    memory = service.memory
    if item.fact_id is None:
        memory.forget_entry(item.line, 0)
        linked = memory.forget_fact_chats(item.text, [])
        memory.forget_in_notes([item.text])
    else:
        service.delete(item.fact_id)
        linked = not service.unlinked
    return "" if linked else UNLINKED


def forget_all(cfg: dict) -> None:
    """Forget every fact and every saved chat copy. History keeps the chats themselves."""
    service = _service(cfg)
    memory = service.memory
    service.forget_everything()
    for item in list_memories(cfg):
        memory.forget_entry(item.line, 0)
    memory.forget_all_chats()
