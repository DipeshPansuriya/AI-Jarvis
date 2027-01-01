"""Two small helpers many modules need. A leaf module: it imports nothing from jarvis."""

from __future__ import annotations

import os
from pathlib import Path

def strict_bool(value, default: bool = False) -> bool:
    """Parse a config switch fail-closed: only a real True or a clear "true"/"yes"/"on"/"1" string is on.

    ``bool("false")`` is True in Python, so a quoted string must never be passed to ``bool()``.
    """
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in ("true", "yes", "on", "1")
    return False


def ensure_private_file(path: "Path | str") -> None:
    """Make sure ``path`` exists and is owner-only (0600), creating it if needed.

    The three local databases hold personal text. A new one is created 0600 (not
    the umask's 0644) and an older one is tightened when it is opened (N-5).
    """
    text = str(path).strip()
    if text in ("", ":memory:") or text.startswith("file:"):
        return  # in-memory / URI databases are not files: leave them alone
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        os.close(os.open(path, os.O_CREAT | os.O_RDWR, 0o600))
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass  # not ours to change (read-only mount): opening it will still work
