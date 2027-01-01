"""Optional session compression for long chats (P3-01, C-OJ-07).

Off by default: ``chat.compress_after_turns: 0``. When a positive value is
configured and a chat session has MORE turns than that, the oldest turns are
replaced by one summary written by the configured LOCAL LLM and the most
recent ``chat.keep_recent_turns`` turns are sent untouched.

Rules that keep this safe:

* The summarizer must be a loopback server (``127.0.0.1`` / ``localhost`` /
  ``::1``) and must not use an Ollama cloud tag; a cloud or paid profile is
  refused and the history is left as it was (the chat still answers).
* Compression is best effort: an LLM error, an empty summary or any parsing
  problem leaves the messages unchanged. A chat turn never fails because
  compression failed.
* The summary is a ``system`` message whose text starts with
  :data:`SUMMARY_PREFIX`, so the model and any reader see that it is a
  summary of earlier turns, not a real user/assistant turn. It replaces the
  turns it summarizes (it is "stored" in the compressed history); clients
  that want to keep the smaller session can store the returned history.
* A summary that comes back in a later history (the client round-tripped it)
  is folded into the next summary instead of being counted as a turn or
  summarized twice.

A turn starts at a user message and includes the assistant messages that
follow it until the next user message. Invalid history entries are ignored,
exactly like the chat path ignored them before this module existed.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from urllib.parse import urlparse

from .stages.base import ChatMessage
from .stages.reasoning import public_reply_text

SUMMARY_PREFIX = "[Summary of earlier conversation]"
SUMMARY_ROLE = "system"

SUMMARY_RULES = (
    "You compress a chat transcript for a local assistant. Keep names, "
    "decisions, preferences, facts, dates, numbers and open questions. Drop "
    "small talk, greetings and repetition. Write plain text, no preamble, "
    "no markdown headings, at most {limit} characters."
)

DEFAULT_KEEP_RECENT_TURNS = 4
DEFAULT_SUMMARY_MAX_CHARS = 1200
DEFAULT_INPUT_MAX_CHARS = 12000
DEFAULT_TIMEOUT_S = 20.0

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
# Ollama cloud tags (`model:cloud`) bill a remote service; never summarize there.
_CLOUD_MODEL_MARKERS = (":cloud", "-cloud")


def is_summary_text(text: str) -> bool:
    """True when `text` is one of our stored session summaries."""
    return str(text or "").lstrip().startswith(SUMMARY_PREFIX)


def summary_message(summary: str) -> ChatMessage:
    """One marked summary message (role ``system``), never a fake user turn."""
    text = str(summary or "").strip()
    return ChatMessage(role=SUMMARY_ROLE, content=f"{SUMMARY_PREFIX}\n{text}")


def local_llm_refusal(llm) -> str | None:
    """None when `llm` may summarize (a loopback server), else the reason it may not.

    A client with no ``base_url`` is refused: the production LLM stages all
    carry one, and an unknown client must not silently become a paid call.
    """
    base = str(getattr(llm, "base_url", "") or "").strip()
    if not base:
        return "no base_url (not a loopback LLM)"
    try:
        host = (urlparse(base).hostname or "").lower()
    except ValueError:
        host = ""
    if host not in _LOOPBACK_HOSTS:
        return f"non-loopback base_url {base!r}"
    model = str(getattr(llm, "model", "") or "").lower()
    if any(marker in model for marker in _CLOUD_MODEL_MARKERS):
        return f"cloud model tag {model!r}"
    return None


def _int(value, default: int, minimum: int = 0) -> int:
    try:
        return max(minimum, int(value))
    except (TypeError, ValueError):
        return default


def _text(value, limit: int) -> str:
    text = str(value or "").strip()
    return text[:limit] if limit > 0 else text


@dataclass
class _Entry:
    role: str  # user | assistant | summary
    content: str


@dataclass
class CompressionResult:
    """The history to send, plus what compression did (for the payload/tests)."""

    messages: list[ChatMessage] = field(default_factory=list)
    summary: str | None = None
    compressed: bool = False
    summarized_turns: int = 0
    kept_turns: int = 0
    reason: str = ""

    def to_history(self) -> list[dict]:
        """Dict form a client can store as its session history.

        The summary entry carries ``summary: true`` so a later request can
        keep it without treating it as a system prompt injection.
        """
        out: list[dict] = []
        for message in self.messages:
            item = {"role": message.role, "content": message.content}
            if message.role == SUMMARY_ROLE and is_summary_text(message.content):
                item["summary"] = True
            out.append(item)
        return out


class SessionCompressor:
    """Compress the oldest turns of one chat session behind a config flag."""

    def __init__(
        self,
        llm,
        compress_after_turns: int = 0,
        keep_recent_turns: int = DEFAULT_KEEP_RECENT_TURNS,
        summary_max_chars: int = DEFAULT_SUMMARY_MAX_CHARS,
        input_max_chars: int = DEFAULT_INPUT_MAX_CHARS,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_recent_messages: int | None = None,
        message_max_chars: int = 4000,
        logger=None,
    ):
        self.llm = llm
        self.compress_after_turns = _int(compress_after_turns, 0)
        self.keep_recent_turns = _int(keep_recent_turns, DEFAULT_KEEP_RECENT_TURNS, minimum=1)
        self.summary_max_chars = _int(summary_max_chars, DEFAULT_SUMMARY_MAX_CHARS, minimum=1)
        self.input_max_chars = _int(input_max_chars, DEFAULT_INPUT_MAX_CHARS, minimum=200)
        self.message_max_chars = _int(message_max_chars, 4000, minimum=1)
        try:
            self.timeout_s = max(1.0, float(timeout_s))
        except (TypeError, ValueError):
            self.timeout_s = DEFAULT_TIMEOUT_S
        # Dashboard-style cap on how many raw history messages ride along.
        self.max_recent_messages = (
            None if max_recent_messages is None else _int(max_recent_messages, 0)
        )
        self.logger = logger

    @property
    def enabled(self) -> bool:
        return self.compress_after_turns > 0

    @classmethod
    def from_config(cls, chat_cfg: dict | None, llm, logger=None, **kwargs) -> "SessionCompressor":
        """Build from the ``chat:`` config section (missing keys = off/defaults)."""
        cfg = dict(chat_cfg or {})
        return cls(
            llm=llm,
            compress_after_turns=(
                cfg.get("compress_after_turns", 0) if cfg.get("summarize", True) else 0
            ),
            keep_recent_turns=cfg.get("keep_recent_turns", DEFAULT_KEEP_RECENT_TURNS),
            summary_max_chars=cfg.get("summary_max_chars", DEFAULT_SUMMARY_MAX_CHARS),
            input_max_chars=cfg.get("summary_input_max_chars", DEFAULT_INPUT_MAX_CHARS),
            timeout_s=cfg.get("summary_timeout_s", DEFAULT_TIMEOUT_S),
            logger=logger,
            **kwargs,
        )

    def _log(self, message: str) -> None:
        if self.logger is not None:
            try:
                self.logger(f"session_compression: {message}")
            except Exception:  # noqa: BLE001 - logging never fails a chat
                pass

    # -- history parsing --------------------------------------------------

    def _parse(self, history) -> list[_Entry]:
        """Valid entries in order, from dicts or ``ChatMessage`` objects.

        Only real chat roles and marked summaries survive. An unmarked system
        entry is ignored, never replayed: chat history is client-supplied and
        must not be able to inject a system prompt.
        """
        entries: list[_Entry] = []
        for item in history or []:
            if isinstance(item, ChatMessage):
                role, content, marked = item.role, item.content, False
            elif isinstance(item, dict):
                role = str(item.get("role") or "")
                content = item.get("content")
                marked = bool(item.get("summary"))
            else:
                continue
            role = role.strip().lower()
            text = _text(content, self.message_max_chars)
            if not text:
                continue
            if role == "system" and (marked or is_summary_text(text)):
                entries.append(_Entry("summary", text))
            elif role in ("user", "assistant"):
                entries.append(_Entry(role, text))
            # Any other role (system without a summary mark, tool, unknown)
            # is not part of a chat session and is dropped.
        return entries

    @staticmethod
    def _turns(entries: list[_Entry]) -> list[list[_Entry]]:
        """Group entries into turns; stored summaries are not turns."""
        turns: list[list[_Entry]] = []
        for entry in entries:
            if entry.role == "summary":
                continue
            if entry.role == "user" or not turns:
                turns.append([entry])
            else:
                turns[-1].append(entry)
        return turns

    # -- summarization ----------------------------------------------------

    def _complete(self, messages: list[ChatMessage]):
        fn = self.llm.complete
        try:
            accepts_timeout = "timeout_s" in inspect.signature(fn).parameters
        except (TypeError, ValueError):
            accepts_timeout = False
        if accepts_timeout:
            return fn(messages, timeout_s=self.timeout_s)
        return fn(messages)

    def _render(self, turns: list[list[_Entry]], prior_summary: str | None) -> str:
        lines: list[str] = []
        if prior_summary:
            lines.append(f"Summary so far:\n{prior_summary}")
            lines.append("")
        for turn in turns:
            for entry in turn:
                label = "User" if entry.role == "user" else "Assistant"
                lines.append(f"{label}: {entry.content}")
        text = "\n".join(lines)
        if len(text) > self.input_max_chars:
            # Keep the most recent part of the old block; older detail is
            # already covered by the summary so far, if there is one.
            text = "..." + text[-self.input_max_chars:]
        return text

    def _summarize(self, turns: list[list[_Entry]], prior_summary: str | None) -> str | None:
        transcript = self._render(turns, prior_summary)
        if not transcript.strip():
            return None
        prompt = [
            ChatMessage(
                role="system",
                content=SUMMARY_RULES.format(limit=self.summary_max_chars),
            ),
            ChatMessage(role="user", content=transcript),
        ]
        try:
            reply = self._complete(prompt)
        except Exception as exc:  # noqa: BLE001 - best effort, never fails the chat
            self._log(f"summary call failed: {type(exc).__name__}: {exc}")
            return None
        text = public_reply_text(str(getattr(reply, "text", "") or ""))
        text = " ".join(text.split()).strip()
        if not text:
            self._log("summary was empty; history left unchanged")
            return None
        return text[: self.summary_max_chars]

    # -- public API -------------------------------------------------------

    def _safe_messages(self, history) -> list[ChatMessage]:
        """The old chat path's conversion, used when anything unexpected breaks."""
        messages: list[ChatMessage] = []
        try:
            items = list(history or [])
        except TypeError:
            return messages
        for item in items:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role") or "").strip().lower()
            text = _text(item.get("content"), self.message_max_chars)
            if role in ("user", "assistant") and text:
                messages.append(ChatMessage(role=role, content=text))
        cap = self.max_recent_messages
        if cap is not None and cap > 0:
            messages = messages[-cap:]
        return messages

    def compress(self, history) -> CompressionResult:
        """Return the history to send: summary + recent turns, or unchanged.

        Never raises: every failure path returns the input messages as they
        were (capped only by `max_recent_messages`, the chat's old behavior).
        """
        try:
            return self._compress(history)
        except Exception as exc:  # noqa: BLE001 - compression never fails a chat
            self._log(f"compression failed: {type(exc).__name__}: {exc}")
            return CompressionResult(
                messages=self._safe_messages(history),
                reason=f"compression failed: {type(exc).__name__}",
            )

    def _compress(self, history) -> CompressionResult:
        entries = self._parse(history)

        def unchanged(reason: str) -> CompressionResult:
            # Stored summaries survive (first), then the raw turns; the chat's
            # old message cap still applies to the raw part only.
            summaries = [
                ChatMessage(role=SUMMARY_ROLE, content=e.content)
                for e in entries
                if e.role == "summary"
            ]
            raw = [
                ChatMessage(role=e.role, content=e.content)
                for e in entries
                if e.role != "summary"
            ]
            cap = self.max_recent_messages
            if cap is not None and cap > 0:
                room = max(0, cap - len(summaries))
                raw = raw[-room:] if room else []
            return CompressionResult(messages=summaries + raw, reason=reason)

        if not self.enabled:
            return unchanged("off (chat.compress_after_turns = 0)")

        turns = self._turns(entries)
        if len(turns) <= self.compress_after_turns:
            return unchanged(
                f"{len(turns)} turn(s) <= compress_after_turns "
                f"({self.compress_after_turns})"
            )

        summarize_count = len(turns) - self.keep_recent_turns
        # The chat's message cap is a hard bound: if the recent window alone
        # would exceed it, summarize whole extra turns instead of truncating
        # a turn that the user was told would ride untouched.
        cap = self.max_recent_messages
        if cap is not None and cap > 0:
            while summarize_count < len(turns) - 1:
                if sum(len(turn) for turn in turns[summarize_count:]) <= cap:
                    break
                summarize_count += 1
        if summarize_count <= 0:
            return unchanged("nothing older than the recent window")

        refusal = local_llm_refusal(self.llm)
        if refusal is not None:
            self._log(f"local LLM required; history left unchanged ({refusal})")
            return unchanged(f"local LLM required: {refusal}")

        old_turns = turns[:summarize_count]
        recent_turns = turns[summarize_count:]
        prior = "\n".join(
            e.content[len(SUMMARY_PREFIX):].strip() if is_summary_text(e.content) else e.content
            for e in entries
            if e.role == "summary"
        ).strip() or None
        summary = self._summarize(old_turns, prior)
        if summary is None:
            return unchanged("summary unavailable; history left unchanged")

        recent_messages = [
            ChatMessage(role=entry.role, content=entry.content)
            for turn in recent_turns
            for entry in turn
        ]

        return CompressionResult(
            messages=[summary_message(summary)] + recent_messages,
            summary=summary,
            compressed=True,
            summarized_turns=len(old_turns),
            kept_turns=len(recent_turns),
            reason="compressed",
        )


def compress_chat_history(
    history,
    llm,
    chat_cfg: dict | None,
    *,
    max_recent_messages: int | None = None,
    message_max_chars: int = 4000,
    logger=None,
) -> CompressionResult:
    """One-call helper used by the shared chat path (`DashboardData.chat`)."""
    return SessionCompressor.from_config(
        chat_cfg,
        llm,
        logger=logger,
        max_recent_messages=max_recent_messages,
        message_max_chars=message_max_chars,
    ).compress(history)


__all__ = [
    "CompressionResult",
    "SessionCompressor",
    "SUMMARY_PREFIX",
    "compress_chat_history",
    "is_summary_text",
    "local_llm_refusal",
    "summary_message",
]
