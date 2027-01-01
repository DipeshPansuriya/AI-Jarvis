"""What I heard: the last transcripts, and an opt-in "misheard" log (row 2426).

Dipesh's Hindi+English voice is sometimes understood wrongly. Before tuning anything he needs to SEE what the
speech-to-text stage returned. Two small local files under ``~/.jarvis/heard`` (override: ``JARVIS_HEARD_DIR``):

* ``history.jsonl``  - the last N transcripts (raw STT text, language tag, confidence when the stage has it, the
  STT engine, time). On by default (``heard.history``), capped (``heard.max_entries``, default 200), mode 0600,
  secret-shaped text masked by ``text_redact.scrub``. ``HeardStore.clear()`` deletes it.
* ``misheard.jsonl`` - OPT-IN, off by default (``heard.misheard_log``). When on, the person marks a transcript
  "wrong" and types what they meant. One row per transcript (marking it again replaces the row). The correction
  becomes a personal check through ``agent_eval.load_misheard_tasks`` (the same personal-eval set the thumbs feed).
  No audio is kept unless ``heard.save_audio`` is also on. Nothing here is ever sent anywhere.

Everything takes its directory as an argument, so tests use a temp directory and never the real one.
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

ENV_DIR = "JARVIS_HEARD_DIR"
DEFAULT_DIR = "~/.jarvis/heard"
HISTORY_FILE = "history.jsonl"
MISHEARD_FILE = "misheard.jsonl"
AUDIO_DIR = "audio"
DEFAULT_MAX_ENTRIES = 200
TEXT_MAX = 2000
MISHEARD_MAX = 1000

_LOCK = threading.RLock()


def data_dir(path: str | Path | None = None) -> Path:
    """The folder for both files: explicit path, else ``JARVIS_HEARD_DIR``, else ``~/.jarvis/heard``."""
    if path is not None:
        return Path(path).expanduser()
    env = os.environ.get(ENV_DIR, "").strip()
    return Path(env).expanduser() if env else Path(DEFAULT_DIR).expanduser()


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _clean(text: object, limit: int = TEXT_MAX) -> str:
    from .text_redact import scrub

    return scrub(str(text or "").strip())[:limit]


def _private_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(path, 0o700)


def _write_private(path: Path, text: str) -> None:
    """Replace `path` with `text` (atomic, mode 0600)."""
    _private_dir(path.parent)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".heard-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def _read_rows(path: Path) -> list[dict]:
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return []
    rows: list[dict] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue  # a half-written or hand-edited line never blocks the rest
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _write_rows(path: Path, rows: list[dict]) -> None:
    _write_private(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


# ---------------------------------------------------------------------------
# settings
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HeardSettings:
    history: bool = True
    max_entries: int = DEFAULT_MAX_ENTRIES
    misheard_log: bool = False
    save_audio: bool = False


def settings_from(raw: dict | None) -> HeardSettings:
    """`heard.*` from a raw config dict. Anything odd falls back to the safe default (misheard log OFF)."""
    section = (raw or {}).get("heard") if isinstance(raw, dict) else None
    if not isinstance(section, dict):
        return HeardSettings()
    try:
        cap = max(1, min(5000, int(section.get("max_entries", DEFAULT_MAX_ENTRIES))))
    except (TypeError, ValueError):
        cap = DEFAULT_MAX_ENTRIES
    return HeardSettings(
        history=bool(section.get("history", True)),
        max_entries=cap,
        misheard_log=section.get("misheard_log") is True,
        save_audio=section.get("save_audio") is True,
    )


# ---------------------------------------------------------------------------
# the transcript history
# ---------------------------------------------------------------------------


@dataclass
class HeardEntry:
    id: str
    ts: str
    text: str
    language: str | None = None
    confidence: float | None = None
    engine: str = ""
    duration_s: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _entry(row: dict) -> HeardEntry | None:
    text = str(row.get("text") or "")
    if not text or not row.get("id"):
        return None
    conf = row.get("confidence")
    dur = row.get("duration_s")
    return HeardEntry(
        id=str(row["id"]),
        ts=str(row.get("ts") or ""),
        text=text,
        language=(str(row["language"]) if row.get("language") else None),
        confidence=float(conf) if isinstance(conf, (int, float)) and not isinstance(conf, bool) else None,
        engine=str(row.get("engine") or ""),
        duration_s=float(dur) if isinstance(dur, (int, float)) and not isinstance(dur, bool) else None,
    )


class HeardStore:
    """Newest-last JSON-lines file of the last `max_entries` transcripts."""

    def __init__(self, directory: str | Path | None = None, *, max_entries: int = DEFAULT_MAX_ENTRIES,
                 enabled: bool = True):
        self.dir = data_dir(directory)
        self.max_entries = max(1, int(max_entries))
        self.enabled = bool(enabled)

    @property
    def path(self) -> Path:
        return self.dir / HISTORY_FILE

    def record(self, text: str, *, language: str | None = None, confidence: float | None = None,
               engine: str = "", duration_s: float | None = None) -> HeardEntry | None:
        """Keep one transcript. Returns the entry, or None when history is off or the text is empty."""
        if not self.enabled:
            return None
        clean = _clean(text)
        if not clean:
            return None
        entry = HeardEntry(
            id=uuid.uuid4().hex[:12],
            ts=_now(),
            text=clean,
            language=str(language) if language else None,
            confidence=None if confidence is None else round(float(confidence), 4),
            engine=str(engine or ""),
            duration_s=None if duration_s is None else round(float(duration_s), 2),
        )
        with _LOCK:
            rows = _read_rows(self.path)
            rows.append(entry.to_dict())
            _write_rows(self.path, rows[-self.max_entries:])
        return entry

    def last(self, n: int = 20) -> list[HeardEntry]:
        """The newest `n` entries, newest first."""
        try:
            n = int(n)
        except (TypeError, ValueError):
            return []
        if n <= 0 or not self.path.exists():
            return []
        with _LOCK:
            rows = _read_rows(self.path)
        entries = [e for e in (_entry(r) for r in rows) if e is not None]
        return list(reversed(entries[-n:]))

    def get(self, entry_id: str) -> HeardEntry | None:
        return next((e for e in self.last(self.max_entries) if e.id == entry_id), None)

    def clear(self) -> None:
        """Forget what was heard, the "misheard" corrections made from it and their audio clips."""
        folder = self.path.parent
        with _LOCK:
            for path in [self.path, folder / MISHEARD_FILE, *(folder / AUDIO_DIR).glob("*.wav")]:
                with contextlib.suppress(OSError):
                    path.unlink()


def format_entries(entries: list[HeardEntry]) -> list[str]:
    """One plain line per entry. The CLI and the desktop view both show exactly these."""
    if not entries:
        return ["Nothing heard yet."]
    lines = []
    for e in entries:
        when = e.ts[11:19] if len(e.ts) >= 19 else e.ts
        day = e.ts[:10]
        conf = "-" if e.confidence is None else f"{e.confidence:.2f}"
        lines.append(
            f"{day} {when}  [{e.engine or '?'} | lang {e.language or '?'} | conf {conf}]  {e.text}"
        )
    return lines


# ---------------------------------------------------------------------------
# the opt-in misheard log
# ---------------------------------------------------------------------------


class MisheardLog:
    """Rows of (what STT returned, what the person meant). Off unless `enabled` is True."""

    def __init__(self, directory: str | Path | None = None, *, enabled: bool = False, save_audio: bool = False):
        self.dir = data_dir(directory)
        self.enabled = bool(enabled)
        self.save_audio = bool(save_audio)

    @property
    def path(self) -> Path:
        return self.dir / MISHEARD_FILE

    def add(self, entry: HeardEntry | dict, correction: str, *, audio_wav: bytes | None = None) -> dict | None:
        """Mark `entry` wrong and keep the typed `correction`. None when the log is off or nothing was typed."""
        if not self.enabled:
            return None
        fix = _clean(correction)
        if not fix:
            return None
        src = entry.to_dict() if isinstance(entry, HeardEntry) else dict(entry or {})
        entry_id = str(src.get("id") or src.get("entry_id") or uuid.uuid4().hex[:12])
        row = {
            "entry_id": entry_id,
            "ts": _now(),
            "heard": _clean(src.get("text") or src.get("heard")),
            "correction": fix,
            "language": src.get("language"),
            "confidence": src.get("confidence"),
            "engine": str(src.get("engine") or ""),
        }
        with _LOCK:
            if self.save_audio and audio_wav:
                audio_path = self.dir / AUDIO_DIR / f"{entry_id}.wav"
                _private_dir(audio_path.parent)
                fd = os.open(str(audio_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                with os.fdopen(fd, "wb") as fh:
                    fh.write(audio_wav)
                row["audio"] = f"{AUDIO_DIR}/{audio_path.name}"
            rows = [r for r in _read_rows(self.path) if r.get("entry_id") != entry_id]
            rows.append(row)
            _write_rows(self.path, rows[-MISHEARD_MAX:])
        return row

    def list(self, limit: int = 200) -> list[dict]:
        """Newest first."""
        with _LOCK:
            rows = _read_rows(self.path)
        return list(reversed(rows[-max(0, int(limit)):])) if limit else []

    def count(self) -> int:
        return len(_read_rows(self.path))
