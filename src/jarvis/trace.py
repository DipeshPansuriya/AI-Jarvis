"""Tool-call trace records for the UI trace cards (ledger row 2352 item 3).

Closes the cross-check gap "no per-turn tool trace view". Own design (idea only: OpenJarvis shows
tool-call cards and an X-ray footer; ULTRON is CC BY-NC, no code taken). Stdlib only.

How the UI/pipeline uses it, with no change to tools.py:

    recorder = TraceRecorder()                       # one per app / session
    registry = recorder.wrap(registry)               # drop-in proxy: names/schemas/execute
    ... run the turn (run_tool_loop calls registry.execute as before) ...
    cards = recorder.drain()                         # list of dicts for this turn, then cleared
    conversations.append(cid, "assistant", reply, trace=cards)

Optional wiring (P3-14): ``TraceRecorder(observer=fn)`` gets each drained turn's
cards (the skill-suggestion counter); ``keep_calls=True`` additionally keeps the
raw ``{"name", "arguments"}`` of the last turn in memory for "Save this as a
routine" (``last_turn()``). Raw arguments never enter a card or a conversation row.

Each card: ``id, name, args_summary, result_summary, ok, duration_ms, started_at``.
``ok`` is False when the tool returned the registry's ``error: ...`` text. Arguments and results are
shortened (160 / 240 chars) and scrubbed with ``redact_obj`` / ``redact_text`` so a card never shows a
key or a configured env secret (pass ``env_values=``). The buffer is a thread-safe ring of the latest
``max_records`` cards, so a long session cannot grow without limit.
"""

from __future__ import annotations

import copy
import logging
import threading
import time
from datetime import datetime, timezone

log = logging.getLogger(__name__)

ARGS_LIMIT = 160
RESULT_LIMIT = 240


def _clip(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def summarize_args(args: dict | None, env_values: list[str] | None = None) -> str:
    """``k=v, k2=v2`` with secret-looking keys and env secrets masked, max 160 chars."""
    from .text_redact import redact_value, scrub

    safe = redact_value(dict(args or {}), env_values)
    return _clip(scrub(", ".join(f"{k}={v}" for k, v in safe.items()), env_values), ARGS_LIMIT)


def summarize_result(result: str, env_values: list[str] | None = None) -> str:
    from .text_redact import scrub

    return _clip(scrub(str(result), env_values), RESULT_LIMIT)


class TraceRecorder:
    """Card ring + (opt-in) raw calls for the last finished turn.

    ``observer`` is called with a turn's cards right after ``drain()`` (the
    skill-suggestion counter, P3-14). ``keep_calls=True`` keeps each call's
    raw ``{"name", "arguments"}`` in MEMORY ONLY, for "Save this as a
    routine" (C-FF-10); raw arguments never enter a card, a conversation row
    or a log line.
    """

    def __init__(self, max_records: int = 200, env_values: list[str] | None = None, *,
                 observer=None, keep_calls: bool = False, max_calls: int | None = None):
        self.max_records = max(1, int(max_records))
        self.env_values = list(env_values or [])
        self.observer = observer
        self.keep_calls = bool(keep_calls)
        self.max_calls = max(1, int(max_calls or self.max_records))
        self._cards: list[dict] = []
        self._calls: list[dict] = []
        self._last_turn: dict = {"cards": [], "calls": []}
        self._next_id = 1
        self._lock = threading.Lock()

    def record(self, name: str, args: dict | None, result: str, duration_ms: float, ok: bool | None = None) -> dict:
        text = str(result)
        card = {
            "id": 0,
            "name": name,
            "args_summary": summarize_args(args, self.env_values),
            "result_summary": summarize_result(text, self.env_values),
            "ok": (not text.startswith("error:")) if ok is None else bool(ok),
            "duration_ms": round(float(duration_ms), 3),
            "started_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        }
        with self._lock:
            card["id"] = self._next_id
            self._next_id += 1
            self._cards.append(card)
            del self._cards[: -self.max_records]
            if self.keep_calls:
                self._calls.append({"name": name, "arguments": copy.deepcopy(dict(args or {}))})
                del self._calls[: -self.max_calls]
        return card

    def snapshot(self) -> list[dict]:
        with self._lock:
            return [dict(c) for c in self._cards]

    def last_turn(self) -> dict:
        """The most recent drained turn: ``{"cards": [...], "calls": [...]}`` (copies).

        ``calls`` is empty unless the recorder was built with ``keep_calls=True``.
        This is what "Save this as a routine" reads; it is memory only.
        """
        with self._lock:
            return {"cards": [dict(c) for c in self._last_turn["cards"]],
                    "calls": [copy.deepcopy(c) for c in self._last_turn["calls"]]}

    def drain(self) -> list[dict]:
        with self._lock:
            cards, self._cards = self._cards, []
            calls, self._calls = self._calls, []
            self._last_turn = {"cards": [dict(c) for c in cards], "calls": list(calls)}
        observer = self.observer
        if observer is not None and cards:
            try:  # a side note must never break the turn that produced the cards
                observer([dict(c) for c in cards])
            except Exception:  # noqa: BLE001 - see above
                log.debug("trace observer failed", exc_info=True)
        return cards

    def clear(self) -> None:
        self.drain()

    def wrap(self, registry) -> "TracedRegistry":
        return TracedRegistry(registry, self)


class TracedRegistry:
    """Same surface as ``tools.ToolRegistry``; every ``execute`` leaves a trace card."""

    def __init__(self, inner, recorder: TraceRecorder):
        self._inner = inner
        self.recorder = recorder

    def execute(self, name: str, arguments: dict) -> str:
        started = time.perf_counter()
        try:
            result = self._inner.execute(name, arguments)
        except Exception as exc:  # noqa: BLE001 - record, then let the caller see it
            self.recorder.record(name, arguments, f"error: {type(exc).__name__}: {exc}",
                                 (time.perf_counter() - started) * 1000.0, ok=False)
            raise
        self.recorder.record(name, arguments, result, (time.perf_counter() - started) * 1000.0)
        return result

    def __getattr__(self, attr):  # names(), schemas(), register(), ... pass through
        return getattr(self._inner, attr)
