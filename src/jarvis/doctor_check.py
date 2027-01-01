"""One health-check result. A leaf module: it imports nothing from jarvis."""

from __future__ import annotations

from dataclasses import dataclass

@dataclass
class Check:
    name: str
    status: str  # pass | warn | fail
    detail: str = ""
    fix: str = ""
