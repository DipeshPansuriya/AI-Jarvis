"""Reasoning/thinking leak guard (row 2327).

A reasoning model can expose its chain of thought in three places, and all
three must stay out of the chat UI and the voice transcript:

1. a dedicated wire field -- OpenAI ``reasoning_content`` / ``reasoning``,
   Ollama ``message.thinking``. Parsers read ``content`` only and never fall
   back to a reasoning field when content is empty.
2. inside the content delta -- a tagged block (``<think>...</think>``,
   ``<reasoning>...</reasoning>``, ...). Streaming clients can split a tag
   across deltas, so the filter here is incremental and stateful.
3. inside the content as prose -- a preamble such as ``Let me think about
   this.`` or ``Reasoning: ...``. Stripped from the front of the reply.

:func:`public_reply_text` is the single public entry point. Every sink goes
through it (LlmReply.text, stream deltas, pipeline reply, dashboard payload,
UI bubble), so a leak in one layer cannot survive the next. The primary
control is still the request itself: reasoning_effort "none" (OpenAI
compatible) / think false (Ollama) keeps the model from producing it, which
is what the LLM stage sends by default.
"""

from __future__ import annotations

import re

# Wire fields that carry reasoning. Never read, never used as a fallback.
REASONING_FIELDS = (
    "reasoning_content",
    "reasoning",
    "reasoning_text",
    "thinking",
    "thought",
    "thoughts",
)

_TAG_NAMES = r"(?:think|thinking|reasoning|reason|thought|scratchpad)"
_OPEN_TAG = re.compile(rf"<\s*{_TAG_NAMES}\s*>", re.IGNORECASE)
_CLOSE_TAG = re.compile(rf"</\s*{_TAG_NAMES}\s*>", re.IGNORECASE)

# Longest tag spelling we recognise, used to hold a partial tag back so a
# delta that ends mid-tag cannot leak a half-tag into the visible text.
_TAG_SPELLINGS = ("think", "thinking", "reasoning", "reason", "thought", "scratchpad")
_PREFIXES = "|".join(
    re.escape(spelling[: i + 1]) for spelling in _TAG_SPELLINGS for i in range(len(spelling))
)
_TAG_PREFIX_RE = re.compile(rf"^<\s*/?\s*(?:{_PREFIXES})?\s*>?$", re.IGNORECASE)

_MAX_HOLD = 48

# Leading meta-commentary that is reasoning, not an answer.
_PREAMBLE = re.compile(
    r"""
    ^\s*
    (?:
        (?:
            (?:let\s+me|let's|i\s+will|i'll|i\s+need\s+to|i\s+should)
          |
            (?:okay|ok|alright|so)[,\s]+(?:so\s+)?(?:let\s+me|let's|i\s+will|i'll|i\s+need\s+to|i\s+should)
        )[,\s]*
        (?:think(?:ing)?|reason(?:ing)?|analyse|analyze|consider|plan
         |work\s+through|figure\s+out|work\s+out)
        [^.!?\n]{0,200}?[.!?]
      |
        (?:reasoning|analysis|thoughts?|internal\s+monologue|chain\s+of\s+thought)
        \s*[:\-][^.!?\n]{0,400}?[.!?]
      |
        (?:thinking|reasoning)\s*[:\-][^.!?\n]{0,400}?[.!?]
    )
    \s*""",
    re.IGNORECASE | re.VERBOSE,
)

_MAX_PREAMBLE_LOOPS = 20


def _is_complete_tag(tail: str) -> bool:
    return bool(_OPEN_TAG.fullmatch(tail) or _CLOSE_TAG.fullmatch(tail))


def _split_tag_tail(buf: str) -> tuple[str, str]:
    """Split a buffer into (safe text, held tail that may start a tag)."""
    for n in range(min(len(buf), _MAX_HOLD), 0, -1):
        tail = buf[-n:]
        if _TAG_PREFIX_RE.fullmatch(tail):
            return buf[:-n], tail
    return buf, ""


class ReasoningFilter:
    """Incremental filter: feed() text deltas, finish() at end of stream.

    Drops reasoning fields' content, tagged blocks (paired and unclosed) and
    stray closing tags, and holds back a partial tag so a delta boundary
    cannot split one. Outside a block the output is the input verbatim.
    """

    def __init__(self) -> None:
        self._buf = ""
        self._in_reasoning = False

    def feed(self, delta: str) -> str:
        if not delta:
            return ""
        self._buf += delta
        return self._drain(final=False)

    def finish(self) -> str:
        out = self._drain(final=True)
        self._buf = ""
        self._in_reasoning = False
        return out

    def _drain(self, final: bool) -> str:
        out: list[str] = []
        while self._buf:
            if self._in_reasoning:
                close = _CLOSE_TAG.search(self._buf)
                if close is None:
                    if final:
                        # Unterminated block: the rest was reasoning.
                        self._in_reasoning = False
                        self._buf = ""
                        break
                    break  # wait for the closing tag in a later delta
                self._buf = self._buf[close.end():]
                self._in_reasoning = False
                continue

            open_m = _OPEN_TAG.search(self._buf)
            close_m = _CLOSE_TAG.search(self._buf)
            if open_m is not None and (close_m is None or open_m.start() < close_m.start()):
                # Emit text before the block, then swallow the block.
                out.append(self._buf[: open_m.start()])
                self._buf = self._buf[open_m.end():]
                self._in_reasoning = True
                continue
            if close_m is not None:
                # Stray closing tag with no opening block: keep what precedes it.
                out.append(self._buf[: close_m.start()])
                self._buf = self._buf[close_m.end():]
                continue

            safe, held = _split_tag_tail(self._buf)
            if held and not final:
                # Emit the text before the possible tag; hold only the tail.
                out.append(safe)
                self._buf = held
                break
            if held and final and not _is_complete_tag(held):
                # A trailing "<" that never became a tag is text, not markup.
                out.append(self._buf)
                self._buf = ""
                break
            out.append(safe)
            self._buf = ""
            break
        return "".join(out)


def strip_reasoning_blocks(text: str) -> str:
    """One-shot filter for complete text (non-streaming callers/tests)."""
    if not text:
        return ""
    filt = ReasoningFilter()
    return filt.feed(text) + filt.finish()


def strip_reasoning_preamble(text: str) -> str:
    """Drop leading reasoning prose (``Let me think...``, ``Reasoning:``)."""
    for _ in range(_MAX_PREAMBLE_LOOPS):
        updated = _PREAMBLE.sub("", text, count=1)
        if updated == text:
            break
        text = updated
    return text


def public_reply_text(text: str | None) -> str:
    """The only reply text that may reach the UI or the speaker.

    Returns ``""`` when nothing but reasoning came back, and never a
    reasoning field or a reasoning block. Normal answers pass through
    unchanged (whitespace aside).
    """
    if not text:
        return ""
    if not isinstance(text, str):
        text = str(text)
    return strip_reasoning_preamble(strip_reasoning_blocks(text))


def message_text(message: dict | None) -> str:
    """Content of an OpenAI-style message, with reasoning fields dropped.

    ``reasoning_content``/``thinking``/etc. are never returned, and content
    that is only a reasoning block becomes ``""`` rather than falling back
    to the reasoning field.
    """
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if content is None:
        content = ""
    if isinstance(content, list):
        # Multimodal content parts: keep the text parts only.
        parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                parts.append(str(part.get("text") or ""))
            elif isinstance(part, str):
                parts.append(part)
        content = "".join(parts)
    elif not isinstance(content, str):
        content = "" if content is None else str(content)
    return public_reply_text(content)