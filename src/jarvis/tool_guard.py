"""Tool-loop guard and rate limiter (row 2363, crosscheck item 11).

Two cheap defences for an agent that can call tools on its own:

* ``LoopGuard``: a model that keeps making the same call and getting the same
  answer is stuck. ``tracker()`` returns a fresh per-turn counter; the
  ``max_repeats``-th identical (tool, arguments, result) triple trips it and
  ``run_tool_loop`` stops calling tools and forces the final text answer.
* ``RateLimiter``: sliding window, one global budget plus a per-tool budget.
  A denied call is not counted, so a blocked burst cannot extend its own wait.

Both read plain config (``tools.loop_guard`` / ``tools.rate_limit``), have safe
generous defaults, and return ``None`` from ``from_config`` when disabled.
The patterns follow OpenJarvis (Apache-2.0) agents/loop_guard.py and
security/rate_limiter.py; this is a fresh, smaller implementation.

Config (all optional)::

    tools:
      loop_guard: {enabled: true, max_repeats: 3}
      rate_limit:
        enabled: true
        window_s: 60
        global_per_min: 120          # 0 = no global limit
        default_per_tool_per_min: 60 # 0 = no default per-tool limit
        per_tool_per_min: {file_write: 20}
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping

DEFAULT_MAX_REPEATS = 3
MIN_REPEATS = 2  # 1 would trip on the very first call
DEFAULT_WINDOW_S = 60.0
DEFAULT_GLOBAL_PER_MIN = 120
DEFAULT_PER_TOOL_PER_MIN = 60


def loop_guard_defaults() -> dict:
    return {"enabled": True, "max_repeats": DEFAULT_MAX_REPEATS}


def rate_limit_defaults() -> dict:
    return {
        "enabled": True,
        "window_s": DEFAULT_WINDOW_S,
        "global_per_min": DEFAULT_GLOBAL_PER_MIN,
        "default_per_tool_per_min": DEFAULT_PER_TOOL_PER_MIN,
        "per_tool_per_min": {},
    }


def _int(value, default: int, minimum: int = 0) -> int:
    if isinstance(value, bool):
        return default
    try:
        return max(minimum, int(value))
    except (TypeError, ValueError):
        return default


def _float(value, default: float, minimum: float = 0.001) -> float:
    if isinstance(value, bool):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if number >= minimum else default


def _canonical(arguments) -> str:
    try:
        return json.dumps(arguments, sort_keys=True, default=str, ensure_ascii=False)
    except (TypeError, ValueError):
        return repr(arguments)


class LoopTracker:
    """Per-turn counter of identical (tool, arguments, result) triples."""

    def __init__(self, max_repeats: int):
        self.max_repeats = max_repeats
        self._seen: dict[tuple[str, str, str], int] = {}

    def record(self, name: str, arguments, result: str) -> bool:
        """Record one finished call. True when this triple has now repeated ``max_repeats`` times."""
        digest = hashlib.sha256(str(result).encode("utf-8", "replace")).hexdigest()
        key = (str(name), _canonical(arguments), digest)
        count = self._seen.get(key, 0) + 1
        self._seen[key] = count
        return count >= self.max_repeats


class LoopGuard:
    def __init__(self, max_repeats: int = DEFAULT_MAX_REPEATS):
        self.max_repeats = max(MIN_REPEATS, int(max_repeats))

    def tracker(self) -> LoopTracker:
        return LoopTracker(self.max_repeats)

    @classmethod
    def from_config(cls, cfg: Mapping | None) -> "LoopGuard | None":
        cfg = cfg if isinstance(cfg, Mapping) else {}
        if cfg.get("enabled", True) is False:
            return None
        return cls(_int(cfg.get("max_repeats"), DEFAULT_MAX_REPEATS, MIN_REPEATS))


class RateLimiter:
    """Sliding-window limiter: global budget plus per-tool budgets (0 = unlimited)."""

    def __init__(
        self,
        global_per_window: int = 0,
        per_tool_per_window: Mapping[str, int] | None = None,
        default_per_tool_per_window: int = 0,
        window_s: float = DEFAULT_WINDOW_S,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.global_per_window = max(0, int(global_per_window))
        self.per_tool_per_window = {str(k): max(0, int(v)) for k, v in (per_tool_per_window or {}).items()}
        self.default_per_tool_per_window = max(0, int(default_per_tool_per_window))
        self.window_s = float(window_s)
        self._clock = clock
        self._lock = threading.Lock()
        self._all: deque[float] = deque()
        self._per_tool: dict[str, deque[float]] = {}

    def _trim(self, hits: deque, now: float) -> None:
        while hits and now - hits[0] >= self.window_s:
            hits.popleft()

    def check(self, tool: str) -> str | None:
        """None = allowed (and counted); otherwise a short reason string (not counted)."""
        with self._lock:
            now = self._clock()
            self._trim(self._all, now)
            hits = self._per_tool.setdefault(tool, deque())
            self._trim(hits, now)
            if self.global_per_window and len(self._all) >= self.global_per_window:
                return f"global limit of {self.global_per_window} calls per {self.window_s:g}s reached; wait and try later"
            limit = self.per_tool_per_window.get(tool, self.default_per_tool_per_window)
            if limit and len(hits) >= limit:
                return f"{tool} limit of {limit} calls per {self.window_s:g}s reached; wait and try later"
            self._all.append(now)
            hits.append(now)
            return None

    @classmethod
    def from_config(cls, cfg: Mapping | None, clock: Callable[[], float] = time.monotonic) -> "RateLimiter | None":
        cfg = cfg if isinstance(cfg, Mapping) else {}
        if cfg.get("enabled", True) is False:
            return None
        per_tool = cfg.get("per_tool_per_min")
        per_tool = per_tool if isinstance(per_tool, Mapping) else {}
        window = _float(cfg.get("window_s"), DEFAULT_WINDOW_S)
        return cls(
            global_per_window=_int(cfg.get("global_per_min"), DEFAULT_GLOBAL_PER_MIN),
            per_tool_per_window={str(k): _int(v, 0) for k, v in per_tool.items()},
            default_per_tool_per_window=_int(cfg.get("default_per_tool_per_min"), DEFAULT_PER_TOOL_PER_MIN),
            window_s=window,
            clock=clock,
        )
