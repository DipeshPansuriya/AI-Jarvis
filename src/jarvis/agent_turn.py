"""One agent brain for typed and dock chat (row 2597).

The voice lane already runs a model loop with a :class:`~jarvis.tools.ToolRegistry`
(bridge, capability, calendar, reminder, skill tools), the window's confirm
dispatcher and memory. Typed chat must behave the same way - from the dock
Dipesh can assign a team task, set a reminder, add a calendar event, toggle a
skill or recall memory - so this module owns the text lane's turn:

* one pure function, :func:`run_text_turn`, driven by injected collaborators
  (llm, registry, memory, history) plus a delta callback;
* the same tool registry the pipeline built, so tools run with the registry's
  own guards and the confirm callback the window attached;
* memory recall (and the memory block the voice turn uses) rides in the system
  prompt;
* one final answer, emitted to ``delta`` in chunks (or streamed token by token
  when the llm exposes a tool-aware stream / ``stream_final`` is requested).

No Qt, no threads, no settings: the window owns scheduling, cancellation and
speech. If the registry cannot be built the window falls back to a plain
single-call turn (see :func:`run_plain_turn`), so typed chat never breaks.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Callable, Iterable, Sequence

from .stages.base import ChatMessage, LlmReply
from .timers import Timers
from .tool_finder import TurnTools
from .tools import (
    DEADLINE_REPLY,
    UNBACKED_CLAIM_FALLBACK,
    ToolRegistry,
    claimed_action,
)

DeltaCb = Callable[[str], None]
CancelCb = Callable[[], bool]

_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_TOOL_ERROR_PREFIX = "error"
log = logging.getLogger(__name__)


class TurnCancelled(RuntimeError):
    """The window asked to stop: nothing was spoken and no error is shown."""


class AgentTurnError(RuntimeError):
    """The turn could not be completed; the caller shows one error bubble."""


def _memory_block(memory, user_text: str) -> str:
    """The memory block for the prompt: the voice block plus a recall of this ask.

    The voice lane rides ``memory.prompt_block()`` (session facts). Typed chat
    additionally recalls what this question is about, so a follow-up like
    "assign that to the backend team" still sees the earlier fact. A broken
    memory service must never break a turn: every access is guarded.
    """
    parts: list[str] = []
    prompt_block = getattr(memory, "prompt_block", None)
    if callable(prompt_block):
        try:
            block = str(prompt_block() or "").strip()
        except Exception:  # noqa: BLE001 - memory is a convenience, never a blocker
            block = ""
        if block:
            parts.append(block)
    recall = getattr(memory, "recall", None)
    if callable(recall):
        hits: Iterable = []
        try:
            try:
                hits = recall(user_text, 5)
            except TypeError:  # a memory service without a k argument
                hits = recall(user_text)
        except Exception:  # noqa: BLE001 - a failed recall must not fail the turn
            hits = []
        lines: list[str] = []
        for hit in list(hits)[:5]:
            text = getattr(hit, "text", None) or getattr(hit, "content", None)
            if text is None:
                text = str(hit)
            text = " ".join(str(text).split())
            if text:
                lines.append(f"- {text}")
        if lines:
            parts.append("Recalled memories:\n" + "\n".join(lines))
    return "\n\n".join(parts)


def _chunks(text: str, size: int = 48) -> list[str]:
    """Split a reply into a few display-sized pieces (sentence aware)."""
    text = str(text or "")
    if not text:
        return []
    pieces: list[str] = []
    for sentence in _SENTENCE.split(text):
        sentence = sentence.strip()
        if not sentence:
            continue
        while len(sentence) > size:
            cut = sentence.rfind(" ", 0, size)
            if cut < size // 2:
                cut = size
            pieces.append(sentence[:cut])
            sentence = sentence[cut:].lstrip()
        if sentence:
            pieces.append(sentence)
    return pieces or [text]


def _complete(llm, messages: list[ChatMessage], tools: list, deadline: float | None):
    """One buffered model call, clamped to the turn deadline when the llm allows it."""
    try:
        clampable = "timeout_s" in _signature_params(llm.complete)
    except (TypeError, ValueError):
        clampable = False
    kwargs: dict = {"tools": tools}
    if deadline is not None and clampable:
        kwargs["timeout_s"] = max(0.1, deadline - time.monotonic())
    return llm.complete(messages, **kwargs)


def _signature_params(fn) -> set[str]:
    import inspect

    try:
        return set(inspect.signature(fn).parameters)
    except (TypeError, ValueError):
        return set()


def _stream_plain(
    llm,
    messages: list[ChatMessage],
    delta: DeltaCb | None,
    cancelled: CancelCb,
    ran_ok: Iterable[str] = (),
) -> str:
    """Stream a tool-free answer through the llm's plain stream, if it has one.

    Text goes to ``delta`` a sentence at a time, so it appears live and a write
    claim that no tool backs is replaced before it is shown. Returns "" when
    there is no stream or it failed before anything was shown (the caller then
    uses a buffered answer); a later failure raises :class:`AgentTurnError`.
    """
    stream = getattr(llm, "stream", None)
    if not callable(stream):
        return ""
    backed = set(ran_ok)
    shown: list[str] = []
    pending = ""

    def show(piece: str) -> bool:
        """Emit one piece; False when it was an unbacked claim and the reply ends."""
        claimed = claimed_action(piece)
        unbacked = claimed is not None and not backed & _claim_tools(claimed)
        piece = UNBACKED_CLAIM_FALLBACK if unbacked else piece
        if piece:
            shown.append(piece)
            if delta is not None:
                delta(piece)
        return not unbacked

    try:
        chunks = iter(stream(messages))
        while True:
            if cancelled():
                raise TurnCancelled("stopped")
            chunk = next(chunks, None)
            if chunk is None:
                break
            pending += str(chunk)
            ends = [m.end() for m in _SENTENCE.finditer(pending)]
            if ends:
                ready, pending = pending[: ends[-1]], pending[ends[-1] :]
                if not show(ready):
                    return "".join(shown)
    except TurnCancelled:
        raise
    except Exception as exc:  # noqa: BLE001 - reported, never silently dropped
        log.warning("llm stream failed: %s", exc)
        if shown:
            raise AgentTurnError(f"model error: {exc}") from exc
        return ""
    show(pending)
    return "".join(shown)


def run_text_turn(
    *,
    llm,
    registry: ToolRegistry | None,
    user_text: str,
    system_prompt: str = "",
    history: Sequence[ChatMessage] | None = None,
    memory=None,
    delta: DeltaCb | None = None,
    deadline_s: float = 120.0,
    max_iterations: int = 5,
    is_cancelled: CancelCb | None = None,
    stream_final: bool = False,
) -> str:
    """Run one typed turn and return the assistant text.

    Args:
        llm: the same model the voice lane uses (``complete``; ``stream`` when
            there are no tools and the caller wants a token stream).
        registry: the pipeline's :class:`ToolRegistry`, or None for a plain
            single-call turn.
        user_text: what the user typed (already stripped).
        system_prompt: the voice-style system prompt (with
            ``with_turn_context(..., True)``) - tools on.
        history: prior :class:`ChatMessage` objects for this conversation.
        memory: the memory service; optional and never required.
        delta: called with each piece of the reply as it is known.
        deadline_s: a soft wall-clock budget; the loop stops and returns the
            deadline reply instead of running past the caller's watchdog.
        max_iterations: maximum model rounds (model calls + tool rounds).
        is_cancelled: polled between rounds; when True a :class:`TurnCancelled`
            is raised so the window can stop silently.
        stream_final: stream the final answer token-by-token through the llm's
            ``stream`` (one extra model call; callers that prefer a live token
            stream over a buffered answer can opt in).

    Returns:
        The final assistant text (reasoning stripped when the llm/reply carries
        it). Raises :class:`TurnCancelled` when stopped, :class:`AgentTurnError`
        when the model or a tool could not produce an answer.
    """
    started = time.monotonic()
    deadline = started + max(0.5, float(deadline_s))

    def expired() -> bool:
        return time.monotonic() >= deadline

    def cancelled() -> bool:
        return bool(is_cancelled is not None and is_cancelled())

    def emit(text: str) -> None:
        if delta is not None and text:
            delta(text)

    def fail(message: str) -> str:
        # A turn that produced nothing still tells the user why, in one bubble.
        raise AgentTurnError(message)

    # C-OT-06b: an exact timer phrase is answered without the model, as the voice fast path does.
    timers = getattr(registry, "timers", None)
    if isinstance(timers, Timers) and not cancelled():
        reply = timers.handle(user_text)
        if reply is not None:
            emit(reply.text)
            return reply.text

    messages: list[ChatMessage] = []
    block = _memory_block(memory, user_text)
    prompt = system_prompt or ""
    if block:
        prompt = f"{prompt}\n\n{block}" if prompt else block
    if prompt:
        messages.append(ChatMessage(role="system", content=prompt))
    for message in history or []:
        if getattr(message, "role", None) in ("user", "assistant", "system"):
            messages.append(message)
    messages.append(ChatMessage(role="user", content=user_text))

    if registry is None:
        # Plain chat: stream when the llm can, else one buffered call.
        if not stream_final and hasattr(llm, "stream"):
            streamed = _stream_plain(llm, messages, emit, cancelled)
            if streamed.strip():
                return streamed
        reply = _complete(llm, messages, [], deadline)
        if _cancelled_now(cancelled):
            raise TurnCancelled("stopped")
        text = (getattr(reply, "text", "") or "").strip()
        if not text:
            fail("the model returned an empty answer")
        claimed = claimed_action(text)
        if claimed is not None:
            # No tools in this lane: never speak a write that could not run.
            text = UNBACKED_CLAIM_FALLBACK
        for piece in _chunks(text):
            if cancelled():
                raise TurnCancelled("stopped")
            emit(piece)
        return text

    # Tool path: the same loop the voice lane runs (LLM -> tools -> results).
    turn = TurnTools(registry)  # C-OT-09: above the threshold, a core set plus find_tool
    ran_ok: set[str] = set()
    guard = getattr(registry, "loop_guard", None)
    tracker = guard.tracker() if guard is not None else None
    looped = False
    iterations = 0
    last_text = ""
    used_tools = False
    answered = False

    for _ in range(max(1, int(max_iterations))):
        if expired():
            emit(DEADLINE_REPLY)
            return DEADLINE_REPLY
        if cancelled():
            raise TurnCancelled("stopped")
        try:
            reply = _complete(llm, messages, turn.schemas(), deadline)
        except Exception as exc:  # noqa: BLE001 - a broken model is one error bubble
            raise AgentTurnError(f"model error: {exc}") from exc
        if _cancelled_now(cancelled):
            raise TurnCancelled("stopped")
        text = getattr(reply, "text", "") or ""
        tool_calls = getattr(reply, "tool_calls", None) or []
        if not tool_calls:
            last_text = text
            answered = True
            break
        iterations += 1
        used_tools = True
        messages.append(
            ChatMessage(role="assistant", content=text, tool_calls=tool_calls)
        )
        for call in tool_calls:
            if expired() or cancelled():
                messages.append(
                    ChatMessage(role="tool", content="error: skipped, stopped",
                                tool_call_id=getattr(call, "id", None))
                )
                continue
            if looped:
                messages.append(
                    ChatMessage(role="tool", content="error: skipped, repeated tool call stopped",
                                tool_call_id=getattr(call, "id", None))
                )
                continue
            try:
                result = turn.execute(getattr(call, "name", ""), dict(getattr(call, "arguments", {}) or {}))
            except Exception as exc:  # noqa: BLE001 - one bad tool must not kill the turn
                result = f"error: {exc}"
            if not str(result).startswith(_TOOL_ERROR_PREFIX):
                ran_ok.add(getattr(call, "name", ""))
            messages.append(
                ChatMessage(role="tool", content=str(result),
                            tool_call_id=getattr(call, "id", None))
            )
            if tracker is not None and tracker.record(
                getattr(call, "name", ""), getattr(call, "arguments", {}) or {}, str(result)
            ):
                looped = True
        if looped:
            # Same call, same answer again: stop and answer from what we have.
            messages.append(
                ChatMessage(role="user", content="[check] You repeated a tool call. Answer from the results so far.")
            )
            break

    if not answered:
        # Repeated call or iteration cap: tools may already have written, so ask
        # once more without tools rather than report an empty turn (as the voice loop does).
        if expired():
            emit(DEADLINE_REPLY)
            return DEADLINE_REPLY
        if cancelled():
            raise TurnCancelled("stopped")
        try:
            reply = _complete(llm, messages, [], deadline)
        except Exception as exc:  # noqa: BLE001 - a broken model is one error bubble
            raise AgentTurnError(f"model error: {exc}") from exc
        if _cancelled_now(cancelled):
            raise TurnCancelled("stopped")
        last_text = getattr(reply, "text", "") or ""

    # Last line of defence: never speak an unbacked write claim.
    claimed = claimed_action(last_text)
    if claimed is not None and not any(name in ran_ok for name in _claim_tools(claimed)):
        last_text = UNBACKED_CLAIM_FALLBACK

    if not last_text.strip():
        fail("the model returned an empty answer")

    if stream_final and hasattr(llm, "stream") and used_tools:
        # Opt-in live token stream for the final answer (one extra call).
        streamed = _stream_plain(llm, messages, emit, cancelled, ran_ok)
        if streamed.strip():
            return streamed

    for piece in _chunks(last_text):
        if cancelled():
            raise TurnCancelled("stopped")
        emit(piece)
    return last_text


def _cancelled_now(check: CancelCb) -> bool:
    return bool(check is not None and check())


def _claim_tools(kind: str) -> set[str]:
    """The tools that back a claimed action (mirror of tools.py's mapping)."""
    try:
        from .tools import _CLAIM_TOOL

        return set(_CLAIM_TOOL.get(kind, ()))
    except Exception:  # noqa: BLE001 - unknown claim kind: nothing backs it
        return set()