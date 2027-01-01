"""How Jarvis learns about you, done properly (row 2400, lane K4).

The AI model itself is NEVER retrained. What "learning" means here is only this:

* it remembers short facts about you (``facts.db`` + ``MEMORY.md``), under your control, and
* it keeps your thumbs up/down as personal checks (``feedback.py`` / ``jarvis eval --personal``).

Nothing leaves this Mac. This module is the policy layer around the fact store:

* modes ``memory.auto_facts``: ``off`` | ``review`` (facts wait for your approval) | ``auto``
* dedupe (normalised text + similarity), contradictions (a newer fact replaces an older one for the same
  thing; the old one is kept in the history), time-bound facts expire, decay of facts you never confirm
* per-fact sensitivity: secrets are dropped; health, money, religion, politics, family and address stay
  "proposed" until you approve, even in ``auto``
* caps, and ``consolidate()`` (a weekly tidy-up; the scheduler job spec is ``CONSOLIDATE_JOB``)

Pure stdlib + the existing stores; the clock is injectable (``now=``) so every rule is testable.
"""

from __future__ import annotations

import json
import os
import re
import tempfile
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from difflib import SequenceMatcher
from pathlib import Path

from .fact_extractor import (
    fact_sources,
    MAX_FACT_CHARS,
    MIN_FACT_CHARS,
    Fact,
    FactStore,
    _looks_secret,
    _norm,
    _row_fact,
    grounded_ratio,
    is_policy_like,
)

MAX_APPROVED = 200  # all approved facts ride into the prompt, so keep them few
MAX_PROPOSED = 50
SOURCE_TURN_CHARS = 200
DECAY_AFTER_DAYS = 90
DECAY_HALF_LIFE_DAYS = 180
MIN_EFFECTIVE_CONFIDENCE = 0.25
PROPOSAL_MAX_AGE_DAYS = 30

# Schedule spec for Lane K3 / Mira (the scheduler's runners are llm|digest today, so a callable runner is needed).
CONSOLIDATE_JOB = {
    "id": "learning-consolidate",
    "name": "Tidy what I learned",
    "schedule": "30 3 * * 0",  # Sundays 03:30
    "runner": "callable",
    "target": "jarvis.learning:consolidate_job",
    "channels": ["console"],
    "enabled": True,
}


class LearningError(RuntimeError):
    """A learning action was refused; the message is plain English and safe to show."""


# -- modes ---------------------------------------------------------------------------------------------

def parse_mode(value) -> str:
    """``off`` | ``review`` | ``auto``. Fail closed: anything unclear is ``off``; ``true`` means ``review``."""
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("review", "auto", "off"):
            return text
    from .basics import strict_bool

    return "review" if strict_bool(value) else "off"


# -- text rules -----------------------------------------------------------------------------------------

_FILLER = frozenset("a an the really very also just quite actually currently now still often usually always "
                    "personally truly absolutely".split())
_AUX = frozenset("do does did".split())
_NEG = frozenset("not no never dont doesnt didnt cant cannot wont isnt arent wasnt".split())
_NUMBER_WORDS = frozenset("zero one two three four five six seven eight nine ten eleven twelve".split())


def _tokens(norm: str) -> list[str]:
    return norm.split()


def _content(norm: str) -> tuple[frozenset[str], bool, frozenset[str]]:
    """(content words, has negation, numbers) of a normalised fact."""
    words, nums, neg = [], [], False
    for tok in _tokens(norm):
        if tok in _NEG:
            neg = True
        elif tok in _AUX or tok in _FILLER:
            continue
        elif tok.isdigit() or tok in _NUMBER_WORDS:
            nums.append(tok)
        else:
            words.append(tok[:-1] if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss") else tok)
    return frozenset(words), neg, frozenset(nums)


_SLOTS = [
    (re.compile(r"\buser(?:'s|s)? name is (.+)$"), lambda m: "name"),
    (re.compile(r"\buser(?:'s|s)? (\w+(?: \w+)?) is (?:called|named) (.+)$"), lambda m: f"{m.group(1)}_name"),
    (re.compile(r"\buser (?:lives|live|is living|stays|is based) in (.+)$"), lambda m: "lives_in"),
    (re.compile(r"\buser (?:has )?moved to (.+)$"), lambda m: "lives_in"),
    (re.compile(r"\buser works (?:at|for) (.+)$"), lambda m: "works_at"),
    (re.compile(r"\buser works as (?:an? )?(.+)$"), lambda m: "job"),
    (re.compile(r"\buser is (\d{1,3}) years old$"), lambda m: "age"),
    (re.compile(r"\buser(?:'s|s)? birthday is (.+)$"), lambda m: "birthday"),
    (re.compile(r"\buser(?:'s|s)? favou?rite (\w+(?: \w+)?) is (.+)$"), lambda m: f"fav_{m.group(1)}"),
]


def slot_of(text: str) -> tuple[str, str]:
    """(slot, value) for facts like 'User lives in Pune'; ('', '') when the sentence has no known shape."""
    low = " ".join(str(text).lower().replace("’", "'").split()).rstrip(" .!")
    for pattern, name in _SLOTS:
        m = pattern.search(low)
        if m:
            return name(m), _norm(m.group(m.lastindex or 1))
    return "", ""


_TIME_RULES = [
    (re.compile(r"\b(?:today|tonight|tomorrow|this (?:morning|afternoon|evening)|at \d{1,2}(?::\d\d)? ?(?:am|pm))\b"), 2),
    (re.compile(r"\b(?:this (?:week|weekend)|next (?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
                r"on (?:monday|tuesday|wednesday|thursday|friday|saturday|sunday))\b"), 8),
    (re.compile(r"\b(?:next week|this month|meeting|appointment|deadline|flight|exam|interview|trip|visiting)\b"), 14),
    (re.compile(r"\bnext month\b"), 30),
]


def expiry_days(text: str) -> int:
    """Days a time-bound fact stays useful (the shortest matching rule); 0 for a stable fact."""
    low = str(text).lower()
    days = [d for pattern, d in _TIME_RULES if pattern.search(low)]
    return min(days) if days else 0


_SENSITIVE = re.compile(
    r"diabet|cancer|depress|anxiety|medicat|medicine|surgery|pregnan|disease|illness|therapy|therapist|\bhiv\b|"
    r"disorder|disabilit|"
    r"religio|muslim|\bhindu|christian|\bsikh|jewish|buddhis|church|mosque|atheis|"
    r"\bvote[sd]?\b|political|\bbjp\b|congress party|democrat|republican|"
    r"salary|income|\bloan\b|\bdebt|mortgage|net worth|\bearns? |₹ ?\d|\$ ?\d|rs\.? ?\d|"
    r"\bgay\b|lesbian|bisexual|transgender|sexual orientation|"
    r"\b(?:son|daughter|kids?|children|child)\b.*\bschool|\bschool\b.*\b(?:son|daughter|kid|child)|"
    r"home address|lives at|\bflat no|\bstreet\b|pin ?code|\b\d{6}\b",
    re.IGNORECASE,
)


def is_sensitive(text: str) -> bool:
    return bool(_SENSITIVE.search(str(text)))


def relation(new: str, old: str) -> str:
    """How two fact sentences relate: ``same`` | ``conflict`` | ``different`` (slot rules, then wording)."""
    nn, on = _norm(new), _norm(old)
    if nn == on:
        return "same"
    ns, nv = slot_of(new)
    os_, ov = slot_of(old)
    if ns and ns == os_:
        return "same" if nv == ov else "conflict"
    nw, nneg, nnum = _content(nn)
    ow, oneg, onum = _content(on)
    if nw == ow:
        if nneg != oneg or nnum != onum:
            return "conflict"
        return "same"
    if not (nneg != oneg or nnum != onum) and SequenceMatcher(None, nn, on).ratio() >= 0.93:
        return "same"
    return "different"


def effective_confidence(fact: Fact, now: datetime) -> float:
    """Confidence after fading: halves every 180 days once a fact has gone 90 days unconfirmed."""
    last = _parse_iso(fact.last_confirmed or fact.created_at) or now
    idle = max(0.0, (now - last).total_seconds() / 86400.0)
    if fact.pinned or idle <= DECAY_AFTER_DAYS:
        return float(fact.confidence)
    return float(fact.confidence) * 0.5 ** ((idle - DECAY_AFTER_DAYS) / DECAY_HALF_LIFE_DAYS)


def _parse_iso(text: str) -> datetime | None:
    try:
        value = datetime.fromisoformat(str(text))
    except (TypeError, ValueError):
        return None
    return value if value.tzinfo else value.replace(tzinfo=timezone.utc)


def _iso(when: datetime) -> str:
    return when.isoformat(timespec="seconds")


def _now() -> datetime:
    return datetime.now(timezone.utc)


# -- the service ---------------------------------------------------------------------------------------------

@dataclass
class IngestResult:
    action: str  # added | proposed | replaced | duplicate | rejected_before | dropped
    fact: Fact | None = None


class LearningService:
    """Everything that can happen to a fact. One lock; every method is safe from the UI and voice threads."""

    def __init__(self, store: FactStore, memory=None, *, max_approved: int = MAX_APPROVED,
                 max_proposed: int = MAX_PROPOSED, env_values: list[str] | None = None):
        self.store = store
        self.memory = memory
        self.max_approved = int(max_approved)
        self.max_proposed = int(max_proposed)
        self.env_values = list(env_values or [])
        self._lock = threading.RLock()
        self.unlinked: list[str] = []  # from the last delete()

    # -- memory file helpers ------------------------------------------------------------------------------

    def _write_memory(self, text: str) -> tuple[str, int]:
        if self.memory is None:
            return "", 0
        return self.memory.remember_entry(text)

    def _erase_memory(self, row) -> None:
        if self.memory is not None and row["memory_line"]:
            self.memory.forget_entry(row["memory_line"], row["memory_rowid"])

    # -- ingest ---------------------------------------------------------------------------------------------------

    def ingest(self, text: str, *, user_text: str = "", mode: str = "review", confidence: float | None = None,
               now: datetime | None = None, source: str = "auto") -> IngestResult:
        now = now or _now()
        text = " ".join(str(text).split())
        if not (MIN_FACT_CHARS <= len(text) <= MAX_FACT_CHARS) or _looks_secret(text, self.env_values):
            return IngestResult("dropped")
        with self._lock:
            rows = self.store.rows()
            live = [r for r in rows if r["status"] in ("approved", "proposed")]
            for r in rows:  # a fact you rejected is never proposed again
                if r["status"] == "rejected" and relation(text, r["text"]) == "same":
                    return IngestResult("rejected_before", _row_fact(r))
            conflict = None
            for r in live:
                rel = relation(text, r["text"])
                if rel == "same":
                    self.store.add_source(r["id"], self._source_turn(user_text))
                    return IngestResult("duplicate", self._confirm(r, now, confidence))
                if rel == "conflict" and conflict is None:
                    conflict = r
            if confidence is None:
                confidence = round(0.5 + 0.4 * grounded_ratio(text, user_text), 2)
            turn = self._source_turn(user_text)
            days = expiry_days(text)
            expires = _iso(now + timedelta(days=days)) if days else ""
            sensitive = is_sensitive(text)
            slot = slot_of(text)[0]
            approved_n = sum(1 for r in rows if r["status"] == "approved")
            policy = is_policy_like(text)  # an instruction dressed as a fact: the person approves it, never auto
            auto_ok = mode == "auto" and not sensitive and not policy
            supersedes = 0
            replaced = False
            if conflict is not None:
                if conflict["status"] == "proposed":
                    self.store.to_history(conflict["id"], "replaced by a newer fact before review")
                elif conflict["pinned"] or not auto_ok:
                    supersedes = int(conflict["id"])  # approving the new fact replaces the old one
                    auto_ok = False
                else:
                    self._erase_memory(conflict)
                    self.store.to_history(conflict["id"], "replaced by a newer fact")
                    replaced = True
                    approved_n -= 1
            if auto_ok and approved_n >= self.max_approved:
                auto_ok = False
            if auto_ok:
                fact = self._add_approved(text, confidence, turn, expires, sensitive, slot, source, now)
                return IngestResult("replaced" if replaced else "added", fact)
            fact = self.store.add(text, "", 0, source, status="proposed", confidence=confidence, source_turn=turn,
                                  expires_at=expires, sensitive=sensitive, slot=slot, supersedes=supersedes, now=now)
            self._trim_proposed()
            return IngestResult("proposed", fact)

    def _add_approved(self, text, confidence, turn, expires, sensitive, slot, source, now, supersedes=0) -> Fact:
        line, rowid = self._write_memory(text)
        try:
            return self.store.add(text, line, rowid, source, status="approved", confidence=confidence,
                                  source_turn=turn, expires_at=expires, sensitive=sensitive, slot=slot,
                                  supersedes=supersedes, now=now)
        except Exception:
            if self.memory is not None and line:
                try:
                    self.memory.forget_entry(line, rowid)
                except Exception:  # noqa: BLE001 - best effort, keep the original error
                    pass
            raise

    def _confirm(self, row, now: datetime, confidence: float | None) -> Fact:
        """The same fact came up again: it was just confirmed."""
        new_conf = min(1.0, max(float(row["confidence"]), confidence or 0.0) + 0.1)
        self.store.update(row["id"], last_confirmed=_iso(now), confidence=round(new_conf, 2))
        return self.store.get(row["id"])

    @staticmethod
    def _source_turn(user_text: str) -> str:
        from .text_redact import scrub

        return " ".join(scrub(str(user_text or "")).split())[:SOURCE_TURN_CHARS]

    def _trim_proposed(self) -> None:
        proposed = self.store.list("proposed")  # newest first
        for old in proposed[self.max_proposed:]:
            self.store.to_history(old.id, "dropped: too many unreviewed facts")

    # -- the person's actions --------------------------------------------------------------------------------------------

    def list(self, status: str | None = None) -> list[Fact]:
        return self.store.list(status)

    def history(self, limit: int = 100) -> list[dict]:
        return self.store.history(limit)

    def _need(self, fact_id: int):
        row = self.store.get_row(fact_id)
        if row is None:
            raise LearningError("That fact no longer exists.")
        return row

    def approve(self, fact_id: int, now: datetime | None = None) -> Fact:
        now = now or _now()
        with self._lock:
            row = self._need(fact_id)
            if row["status"] == "approved":
                return _row_fact(row)
            if int(row["supersedes"]):
                old = self.store.get_row(row["supersedes"])
                if old is not None and old["status"] == "approved":
                    self._erase_memory(old)
                    self.store.to_history(old["id"], "replaced by a newer fact you approved")
            line, rowid = self._write_memory(row["text"])
            self.store.update(row["id"], status="approved", confidence=1.0, last_confirmed=_iso(now),
                              memory_line=line, memory_rowid=rowid, supersedes=0)
            return self.store.get(row["id"])

    def reject(self, fact_id: int) -> Fact:
        with self._lock:
            row = self._need(fact_id)
            if row["status"] == "approved":
                self._erase_memory(row)
            self.store.update(row["id"], status="rejected", memory_line="", memory_rowid=0, pinned=0)
            return self.store.get(row["id"])

    def edit(self, fact_id: int, text: str) -> Fact:
        text = " ".join(str(text or "").split())
        with self._lock:
            row = self._need(fact_id)
            if row["status"] == "rejected":
                raise LearningError("Restore this fact before editing it.")
            if not (MIN_FACT_CHARS <= len(text) <= MAX_FACT_CHARS):
                raise LearningError(f"A fact needs {MIN_FACT_CHARS} to {MAX_FACT_CHARS} characters.")
            if _looks_secret(text, self.env_values):
                raise LearningError("That looks like a password or key. I do not keep those.")
            clash = [r for r in self.store.rows() if r["id"] != row["id"] and r["norm"] == _norm(text)]
            if clash:
                raise LearningError("I already have that fact.")
            fields = {"text": text, "norm": _norm(text), "confidence": 1.0, "slot": slot_of(text)[0],
                      "sensitive": int(is_sensitive(text)), "last_confirmed": _iso(_now())}
            if row["status"] == "approved":
                line, rowid = self._write_memory(text)
                self._erase_memory(row)
                fields.update(memory_line=line, memory_rowid=rowid)
            if text != row["text"]:
                self.store.record_wording(row["id"], "edited")
            self.store.update(row["id"], **fields)
            return self.store.get(row["id"])

    def pin(self, fact_id: int, pinned: bool = True) -> Fact:
        with self._lock:
            self._need(fact_id)
            self.store.update(fact_id, pinned=int(bool(pinned)))
            return self.store.get(fact_id)

    def delete(self, fact_id: int) -> bool:
        with self._lock:
            self.unlinked = []
            row = self.store.pop(fact_id)
            if row is None:
                return False
            if row["status"] == "approved":
                self._erase_memory(row)
            if hasattr(self.memory, "forget_fact_chats"):
                if not self.memory.forget_fact_chats(row["text"], fact_sources(row)):
                    self.unlinked = [row["text"]]  # its chat line was not found: the caller says so
                from .memory import line_fact

                self.memory.forget_in_notes([row["text"], line_fact(row["memory_line"])], row["id"])
            self.store.drop_history(fact_id=row["id"])
            return True

    def export(self, path) -> int:
        """Write every fact and the history as JSON (scrubbed, mode 0600). Returns the number of facts."""
        from .text_redact import redact_value

        facts = [f.to_dict() for f in self.store.list()]
        payload = redact_value({"exported_at": _iso(_now()), "facts": facts, "history": self.store.history(500)},
                               self.env_values)
        target = Path(path).expanduser()
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".facts-export.")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
        os.chmod(tmp, 0o600)
        os.replace(tmp, target)
        return len(facts)

    def forget_everything(self) -> int:
        """Remove every fact, rejected and history row, and their lines in MEMORY.md. Returns facts removed."""
        with self._lock:
            for row in self.store.rows():
                if row["status"] == "approved":
                    self._erase_memory(row)
            removed = self.store.clear_all()
            if hasattr(self.memory, "forget_all_chats"):
                self.memory.forget_all_chats()  # History keeps the chats themselves (decision)
            return removed

    # -- weekly tidy-up -------------------------------------------------------------------------------------------------------

    def consolidate(self, now: datetime | None = None) -> dict:
        now = now or _now()
        out = {"expired": 0, "decayed": 0, "merged": 0, "dropped_proposed": 0, "approved": 0, "proposed": 0}
        with self._lock:
            for row in self.store.rows():
                fact = _row_fact(row)
                if row["status"] == "proposed":
                    created = _parse_iso(fact.created_at) or now
                    if (now - created).days >= PROPOSAL_MAX_AGE_DAYS:
                        self.store.to_history(row["id"], "dropped: never reviewed")
                        out["dropped_proposed"] += 1
                    continue
                if row["status"] != "approved" or fact.pinned:
                    continue
                expires = _parse_iso(fact.expires_at) if fact.expires_at else None
                if expires is not None and now >= expires:
                    self._erase_memory(row)
                    self.store.to_history(row["id"], "expired (time-bound fact)")
                    out["expired"] += 1
                elif effective_confidence(fact, now) < MIN_EFFECTIVE_CONFIDENCE:
                    self._erase_memory(row)
                    self.store.to_history(row["id"], "faded (not confirmed for a long time)")
                    out["decayed"] += 1
            approved = [r for r in self.store.rows() if r["status"] == "approved"]
            gone: set[int] = set()
            for i, a in enumerate(approved):
                if a["id"] in gone:
                    continue
                for b in approved[i + 1:]:
                    if b["id"] in gone or relation(a["text"], b["text"]) != "same":
                        continue
                    keep, drop = sorted((a, b), key=lambda r: (r["pinned"], r["confidence"], r["id"]), reverse=True)
                    self._erase_memory(drop)
                    self.store.to_history(drop["id"], "merged with a duplicate")
                    gone.add(drop["id"])
                    out["merged"] += 1
                    if drop["id"] == a["id"]:
                        break
            rows = self.store.rows()
            out["approved"] = sum(1 for r in rows if r["status"] == "approved")
            out["proposed"] = sum(1 for r in rows if r["status"] == "proposed")
        return out


# -- building from config + the scheduler entry point ---------------------------------------------------------------

def build_service(raw: dict | None) -> LearningService | None:
    """A service on the configured facts.db and memory files; None when memory is switched off."""
    from .fact_extractor import DEFAULT_DB
    from .memory import build_memory_service

    mem_cfg = (raw or {}).get("memory") or {}
    memory = build_memory_service(mem_cfg)
    if memory is None:
        return None
    return LearningService(FactStore(mem_cfg.get("facts_db") or DEFAULT_DB), memory,
                           max_approved=int(mem_cfg.get("max_facts") or MAX_APPROVED))


def consolidate_job(raw: dict | None = None) -> str:
    """Scheduler target for ``CONSOLIDATE_JOB``: tidy, then say what happened in one line."""
    if raw is None:
        from .cli_update import load_raw

        raw = load_raw(None)
    service = build_service(raw if isinstance(raw, dict) else {})
    if service is None:
        return "Tidied what I learned: memory is off, nothing to do."
    r = service.consolidate()
    return (f"Tidied what I learned: {r['expired']} expired, {r['decayed']} faded, {r['merged']} merged, "
            f"{r['dropped_proposed']} old suggestions dropped; {r['approved']} facts kept, {r['proposed']} waiting for you.")
