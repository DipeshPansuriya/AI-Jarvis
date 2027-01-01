"""Incremental sentence segmenter for streaming TTS.

``SentenceSegmenter.feed(text)`` takes LLM deltas (any size, even one
character) and returns the sentences that are now COMPLETE; ``flush()``
returns what is left (a tail without final punctuation is still spoken, the
old pipeline dropped it).

Rules (own implementation, ideas only from the cross-check):
  * boundary = run of ``.!?`` (plus closing quotes/brackets) followed by
    whitespace, or a newline. Nothing is emitted before the whitespace shows
    up, so ``3.`` + ``14`` never splits a decimal.
  * not a boundary after an abbreviation (``Dr.``, ``e.g.``) or a single
    letter initial (``J. K. Rowling``).
  * the first chunk goes out as soon as it is complete (first sound ASAP);
    later chunks shorter than ``min_chars`` merge into the next one so Kokoro
    is not called for ``Ok.``.
  * a sentence longer than ``max_chars`` is cut at a clause (``, ; :``) or a
    space so one TTS call stays short.
"""

from __future__ import annotations

import re
import unicodedata

__all__ = ["SentenceSegmenter", "split_sentences"]

_BOUNDARY = re.compile(r"""[.!?…।॥]+["'”’)\]]*\s|\n+""")
_CLAUSE = re.compile(r"[,;:]\s")
_ABBREVIATIONS = frozenset(
    {
        "dr", "mr", "mrs", "ms", "prof", "sr", "jr", "st", "vs", "e.g", "i.e",
        "no", "approx", "p.m", "a.m", "inc", "ltd", "co", "mt", "fig", "al", "dept", "est",
        "rs", "inr", "re", "sri", "smt", "hon",
    }
)
# Devanagari abbreviations that end in a period: डॉ. शर्मा, प्रो. राव, श्री. / रु. 500.
_DEVANAGARI_ABBREVIATIONS = frozenset({"डॉ", "प्रो", "रु", "श्री", "श्रीमती", "कु", "सं", "पृ"})
_TOKEN_BEFORE = re.compile(r"([\w.]+)[.!?…]*$")


def _is_abbreviation(before: str, terminator: str) -> bool:
    """True when the period that ends `before` belongs to an abbreviation."""
    if not terminator.startswith("."):
        return False
    dm = re.search(r"([\u0900-\u0963\u0966-\u097F]+)$", before)
    if dm and dm.group(1) in _DEVANAGARI_ABBREVIATIONS:
        return True
    m = re.search(r"([A-Za-z][A-Za-z.]*)$", before)
    if not m:
        return False
    token = m.group(1).lower().rstrip(".")
    if token in _ABBREVIATIONS:
        return True
    return len(token) == 1  # initial: "J." in "J. K. Rowling"


class SentenceSegmenter:
    def __init__(self, min_chars: int = 12, min_first_chars: int = 0, max_chars: int = 220):
        self.min_chars = int(min_chars)
        self.min_first_chars = int(min_first_chars)
        self.max_chars = int(max_chars)
        self._buffer = ""
        self._pending = ""
        self._emitted = 0

    # -- public ----------------------------------------------------------

    def feed(self, text: str) -> list[str]:
        if not text:
            return []
        self._buffer += text
        out: list[str] = []
        while True:
            cut = self._next_cut()
            if cut is None:
                break
            piece, self._buffer = self._buffer[:cut], self._buffer[cut:]
            self._take(piece, out, final=False)
        return out

    def flush(self) -> list[str]:
        out: list[str] = []
        rest, self._buffer = self._buffer, ""
        self._take(rest, out, final=True)
        if self._pending:
            out.append(self._pending)
            self._pending = ""
            self._emitted += 1
        return out

    # -- internals -------------------------------------------------------

    def _next_cut(self) -> int | None:
        buf = self._buffer
        pos = 0
        while True:
            m = _BOUNDARY.search(buf, pos)
            if m is None:
                break
            text = m.group(0)
            if text.startswith("\n") or not _is_abbreviation(buf[: m.start()], text):
                return m.end()
            pos = m.end()
        if len(buf) > self.max_chars:
            cut = self._clause_cut(buf)
            if cut:
                return cut
        return None

    def _clause_cut(self, text: str) -> int | None:
        window = text[: self.max_chars]
        last = None
        for m in _CLAUSE.finditer(window):
            last = m.end()
        if last:
            return last
        first = _CLAUSE.search(text)
        if first:
            return first.end()
        space = window.rfind(" ")
        if space > 0:
            return space + 1
        # No space or clause mark at all (URL, Devanagari without spaces): hard cut, but never
        # between a letter and its combining sign.
        cut = self.max_chars
        if cut >= len(text):
            return None
        while cut > 1 and unicodedata.category(text[cut]).startswith("M"):
            cut -= 1
        return cut

    def _take(self, piece: str, out: list[str], final: bool) -> None:
        for part in self._split_long(piece.strip()):
            if not part:
                continue
            merged = f"{self._pending} {part}".strip() if self._pending else part
            threshold = self.min_first_chars if self._emitted == 0 else self.min_chars
            if not final and len(merged) < threshold:
                self._pending = merged
                continue
            self._pending = ""
            out.append(merged)
            self._emitted += 1

    def _split_long(self, text: str) -> list[str]:
        parts: list[str] = []
        while len(text) > self.max_chars:
            cut = self._clause_cut(text)
            if not cut or cut >= len(text):
                break
            parts.append(text[:cut].strip())
            text = text[cut:].strip()
        if text:
            parts.append(text)
        return parts


def split_sentences(
    text: str, min_chars: int = 12, min_first_chars: int = 0, max_chars: int = 220
) -> list[str]:
    seg = SentenceSegmenter(min_chars, min_first_chars, max_chars)
    return seg.feed(text) + seg.flush()
