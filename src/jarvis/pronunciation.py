"""Pronunciation overrides for TTS (config, never code).

``voice.pronunciation.overrides`` maps a written form to the respelling the
synthesizer should read, e.g. ``SQL: sequel``. Matching is whole-word and
case-sensitive (``AI`` never touches ``MAIL``); the longest key wins. The
table is applied ONLY to the text sent to TTS, never to the transcript the
user sees.

    voice:
      pronunciation:
        enabled: true
        overrides: {SQL: sequel, macOS: "mac O S"}
"""

from __future__ import annotations

import re

__all__ = ["PronunciationTable"]


class PronunciationTable:
    def __init__(self, overrides: dict | None = None):
        clean: dict[str, str] = {}
        for key, value in (overrides or {}).items():
            if isinstance(key, str) and isinstance(value, str) and key.strip():
                clean[key.strip()] = value
        self.overrides = clean
        self._pattern = None
        if clean:
            keys = sorted(clean, key=len, reverse=True)
            self._pattern = re.compile(
                r"(?<![\w])(?:" + "|".join(re.escape(k) for k in keys) + r")(?![\w])"
            )

    @classmethod
    def from_config(cls, raw: dict | None) -> "PronunciationTable":
        section = ((raw or {}).get("voice") or {}).get("pronunciation") or {}
        if not isinstance(section, dict) or not section.get("enabled", True):
            return cls({})
        overrides = section.get("overrides")
        return cls(overrides if isinstance(overrides, dict) else {})

    def apply(self, text: str) -> str:
        if not text or self._pattern is None:
            return text
        return self._pattern.sub(lambda m: self.overrides[m.group(0)], text)

    def __bool__(self) -> bool:
        return bool(self.overrides)
