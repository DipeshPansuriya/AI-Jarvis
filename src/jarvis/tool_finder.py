"""`find_tool(query)` (C-OT-09): a small local model picks badly from a very long tool list.

Above `tools.find_tool.threshold` registered tools, one turn sends the core set plus
`find_tool`; the tools it returns are added to that turn's list. A call still goes through
`registry.execute`, so every confirmation, permission and rate check is unchanged. Only
registered tools are searched: a disabled or blocked tool is never registered (or is left
out of a narrowed view), so it cannot be found. At or below the threshold nothing changes.

Config (all optional)::

    tools:
      find_tool: {enabled: true, threshold: 60, core: [extra, tool, names]}
"""

from __future__ import annotations

import re

FIND_TOOL = "find_tool"
DEFAULT_THRESHOLD = 60
MAX_RESULTS = 8

#: Built-in tools people use daily: always sent.
CORE_TOOLS = frozenset({
    "current_datetime", "add_reminder", "list_reminders", "set_timer", "timer_status", "cancel_timer",
    "add_schedule", "add_task", "list_tasks", "complete_task", "update_task",
    "remember_fact", "recall_memory", "forget_fact",
    "list_calendar_events", "search_calendar", "calendar_add_event",
    "calculate", "convert_units", "weather_now",
    "system_info", "system_open_app", "system_volume_set", "system_volume_change", "system_mute",
    "file_read", "file_list", "use_skill", "agent_capabilities",
})

_SCHEMA = {
    "type": "function",
    "function": {
        "name": FIND_TOOL,
        "description": (
            "Only some tools are listed. When none of them fits the request, call this with a few English "
            "words for what you need; the matching tools are then listed and you can call them. "
            "Do this before saying you cannot do something."
        ),
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "what you need, e.g. 'send email'"}},
            "required": ["query"],
        },
    },
}

_STOPWORDS = frozenset("a an the to of in on for my me and or with is it this that tool please can you".split())


def _terms(text: str) -> set[str]:
    words = re.findall(r"[^\W_]+", str(text or "").lower())
    return {w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words if w not in _STOPWORDS}


class TurnTools:
    """The tool list of ONE turn. Make a new one for every turn."""

    def __init__(self, registry):
        self.registry = registry
        self.active = False
        self._shown: list[str] = []  # core first, then what find_tool added this turn
        self._core_len = 0
        app_cfg = getattr(registry, "app_cfg", None)
        cfg = ((app_cfg.get("tools") or {}).get("find_tool") or {}) if isinstance(app_cfg, dict) else {}
        names = getattr(registry, "names", None)
        if not isinstance(cfg, dict) or cfg.get("enabled", True) is False or not callable(names):
            return
        try:
            threshold = int(cfg.get("threshold", DEFAULT_THRESHOLD))
        except (TypeError, ValueError):
            threshold = DEFAULT_THRESHOLD
        registered = list(names())
        if len(registered) <= max(1, threshold) or FIND_TOOL in registered:
            return
        extra = cfg.get("core")
        core = CORE_TOOLS | ({str(n) for n in extra} if isinstance(extra, (list, tuple)) else set())
        self._shown = [n for n in registered if n in core]
        self._core_len = len(self._shown)
        self.active = True

    def _specs(self) -> dict[str, dict]:
        return {s["function"]["name"]: s for s in self.registry.schemas()}

    def schemas(self) -> list[dict]:
        if not self.active:
            return self.registry.schemas()
        specs = self._specs()
        # found tools go last, so the start of the prompt stays the same within the turn
        shown = [specs[n] for n in self._shown if n in specs]
        return [*shown[: self._core_len], _SCHEMA, *shown[self._core_len :]]

    def execute(self, name: str, arguments: dict) -> str:
        if not self.active:
            return self.registry.execute(name, arguments)
        if name == FIND_TOOL:
            return self._find((arguments or {}).get("query", ""))
        if name not in self._shown:
            return f"error: {name!r} is not listed in this turn; call {FIND_TOOL} first"
        return self.registry.execute(name, arguments)

    def _find(self, query: str) -> str:
        limiter = getattr(self.registry, "rate_limiter", None)
        if limiter is not None:
            reason = limiter.check(FIND_TOOL)
            if reason:
                return f"error: rate limit: {reason}"
        wanted = _terms(query)
        scored: list[tuple[int, str]] = []
        for name, schema in self._specs().items():
            in_name = wanted & _terms(name)
            in_text = wanted & _terms(schema["function"].get("description", ""))
            score = 3 * len(in_name) + len(in_text)
            if score:
                scored.append((-score, name))
        hits = [name for _, name in sorted(scored)[:MAX_RESULTS]]
        if not hits:
            return f"no tool matches {str(query)[:80]!r}; try other English words, or say you cannot do it"
        self._shown += [n for n in hits if n not in self._shown]
        return "now listed, call one of: " + ", ".join(hits)
