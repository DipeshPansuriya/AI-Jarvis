"""Tamper-evident audit lines: a sha256 chain through each audit JSONL file (P3-03, C-OJ-10).

Every line written by the new code carries two extra fields:

``prev``
    The sha256 of the line before it (``GENESIS`` for the first line of a
    fresh log), so removing, reordering or editing an earlier line breaks
    the link at the next line.
``hash``
    The sha256 of this line's own canonical JSON with ``hash`` removed, so
    editing the line itself is detected even when it is the last line.

Hashes are computed over the JSON object (sorted keys, compact separators,
UTF-8), never over the pretty bytes on disk, so the record stays readable and
the chain does not depend on serialization details.

Old logs stay readable. A line without both fields is *legacy*: readers
return it as before and :func:`verify_path` counts it instead of failing.
When a new line is appended after a legacy line, ``prev`` is the sha256 of
the legacy line's exact bytes, so a mixed file is still one chain. For the
same reason rotation carries the chain across files: the first line of a
fresh ``audit.jsonl.1`` points at the last hash of the rotated file, and
verification walks the rotated family oldest first.

Honest limit (documented, not hidden): a legacy prefix cannot be checked
for edits made before chaining existed, and an attacker who replaces the
whole file with a self-consistent chain built from ``GENESIS`` is only
detectable with an external anchor (not shipped). The same applies to head
truncation when the oldest rotated file is already gone; verification then
reports ``chain starts mid-history`` as a note, not a failure.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

GENESIS = "0" * 64
PREV_FIELD = "prev"
HASH_FIELD = "hash"

_HEX64 = re.compile(r"\A[0-9a-f]{64}\Z")
_READ_WINDOW = 256_000


def canonical(record: dict) -> str:
    """The exact string a line's hash is computed over."""
    return json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def entry_hash(record: dict) -> str:
    """Sha256 of ``record`` without its own ``hash`` field (``prev`` included)."""
    body = {key: value for key, value in record.items() if key != HASH_FIELD}
    return hashlib.sha256(canonical(body).encode("utf-8")).hexdigest()


def chained(record: dict, prev: str) -> dict:
    """A copy of ``record`` carrying ``prev`` and its own ``hash``."""
    line = dict(record)
    line[PREV_FIELD] = prev
    line[HASH_FIELD] = entry_hash(line)
    return line


def raw_line_hash(line: bytes) -> str:
    """Chain value for a legacy line: sha256 of its exact bytes minus the newline."""
    return hashlib.sha256(line.rstrip(b"\r\n")).hexdigest()


def _valid_hash(value) -> bool:
    return isinstance(value, str) and bool(_HEX64.match(value))


def _tail_hash(path: str | os.PathLike) -> str | None:
    """The chain value of ``path``'s last line, or ``None`` when it has none."""
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        return None
    try:
        size = os.fstat(fd).st_size
        os.lseek(fd, max(0, size - _READ_WINDOW), os.SEEK_SET)
        raw = os.read(fd, _READ_WINDOW)
    except OSError:
        return None
    finally:
        os.close(fd)
    lines = [line for line in raw.splitlines() if line.strip()]
    if not lines:
        return None
    last = lines[-1]
    try:
        record = json.loads(last.decode("utf-8", errors="replace"))
    except ValueError:
        return raw_line_hash(last)
    if isinstance(record, dict) and _valid_hash(record.get(HASH_FIELD)):
        return record[HASH_FIELD]
    return raw_line_hash(last)


def last_link(path: str | os.PathLike) -> str:
    """The ``prev`` value for the next line in ``path``.

    The last line's ``hash`` when it is chained; the raw-byte hash when it is
    legacy; ``GENESIS`` for a missing or empty file. When the live file is
    missing or empty (the crash window between rotation and write), the
    newest rotated sibling is used so the chain heals instead of forking.
    Never raises: an unreadable log starts a chain at genesis and the write
    itself decides.
    """
    value = _tail_hash(path)
    if value is not None:
        return value
    for number in range(1, 101):
        value = _tail_hash(f"{os.fspath(path)}.{number}")
        if value is not None:
            return value
    return GENESIS


@dataclass
class Problem:
    """The first broken line in one audit file (or rotated family)."""

    path: str
    line: int
    reason: str


@dataclass
class FileReport:
    path: str
    exists: bool = False
    lines: int = 0
    chained: int = 0
    legacy: int = 0
    problem: Problem | None = None
    note: str = ""

    @property
    def ok(self) -> bool:
        return self.problem is None


def _segments(path: Path) -> list[Path]:
    """Rotated family oldest first: ``.N`` ... ``.1`` then ``path``."""
    rotated: list[tuple[int, Path]] = []
    try:
        siblings = list(path.parent.iterdir())
    except OSError:
        siblings = []
    prefix = path.name + "."
    for candidate in siblings:
        if not candidate.name.startswith(prefix):
            continue
        suffix = candidate.name[len(prefix):]
        if suffix.isdigit() and candidate.is_file():
            rotated.append((int(suffix), candidate))
    rotated.sort(key=lambda pair: -pair[0])
    return [candidate for _, candidate in rotated] + [path]


def verify_path(path: str | os.PathLike) -> FileReport:
    """Verify one audit log and its rotated siblings; report only the first broken line."""
    requested = Path(path)
    report = FileReport(path=str(path))
    expect: str | None = None  # None = no previous line in the oldest file we still have
    for segment in _segments(requested):
        try:
            data = segment.read_bytes()
        except FileNotFoundError:
            continue
        except OSError as exc:  # noqa: BLE001 - a report, never a crash
            report.problem = Problem(str(segment), 0, f"cannot read: {exc}")
            return report
        report.exists = True
        seen_chained = False
        for number, raw in enumerate(data.splitlines(), 1):
            if not raw.strip():
                continue
            report.lines += 1
            try:
                record = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                report.problem = Problem(str(segment), number, "not valid JSON")
                return report
            if not isinstance(record, dict):
                report.problem = Problem(str(segment), number, "not a JSON object")
                return report
            prev_value = record.get(PREV_FIELD)
            hash_value = record.get(HASH_FIELD)
            if HASH_FIELD in record or PREV_FIELD in record:
                if not (_valid_hash(prev_value) and _valid_hash(hash_value)):
                    report.problem = Problem(
                        str(segment), number, "broken chain fields: prev/hash missing or not a sha256"
                    )
                    return report
                if entry_hash(record) != hash_value:
                    report.problem = Problem(str(segment), number, "hash mismatch: this line was changed")
                    return report
                if expect is not None and prev_value != expect:
                    report.problem = Problem(
                        str(segment), number, "previous-hash mismatch: a line was changed, removed or reordered"
                    )
                    return report
                if expect is None and prev_value != GENESIS:
                    report.note = "chain starts mid-history (older lines or rotated files are gone)"
                expect = hash_value
                report.chained += 1
                seen_chained = True
            else:
                if seen_chained:
                    report.problem = Problem(
                        str(segment), number, "chain fields missing after the chain started"
                    )
                    return report
                report.legacy += 1
                expect = raw_line_hash(raw)
    return report
