"""Tool registry, agent loop, and the phase 2 tool set (ADR Decision 3).

ToolRegistry maps name -> ToolSpec (JSON schema + handler). The registry
never raises for a bad call: execute() returns an "error: ..." string so
the LLM can see and recover from failures inside the loop.

run_tool_loop is the agent loop from the ADR: send the tools schema,
parse tool_calls, execute locally, append role="tool" result messages,
call again. Max iterations (default 5, config `tools.max_iterations`);
when the cap is hit, one final no-tools call forces a text answer so the
voice path always has something to speak. TTS is synthesized only on
that final text (pipeline.py).

Tool set (phase 2): file_read / file_write / file_list (sandboxed),
remember_fact / recall_memory (memory layer), add_reminder /
list_reminders (reminders), generate_image (image backends).
"""

import importlib
import inspect
import logging
import os
import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .stages.base import ChatMessage, LlmReply, ToolCallParseError
from .tool_finder import TurnTools

log = logging.getLogger(__name__)


class ToolError(RuntimeError):
    pass


DEADLINE_REPLY = "Sorry, that took too long. Please try again."

#: Spoken when the model keeps claiming a write that never happened (N-1).
UNBACKED_CLAIM_FALLBACK = "Sorry, I have not saved that yet. Please ask me again."

#: claim kind -> the tools that can back it this turn (any one is enough).
_CLAIM_TOOL = {
    "reminder": ("add_reminder", "calendar_add_event"),
    "memory": ("remember_fact",),
}

#: Task tools whose result says "reminder #N set": they back a "reminder is set" claim like add_reminder does.
_TASK_TOOLS_THAT_SET_REMINDERS = ("add_task", "update_task", "snooze_task")

_REMINDER_TOPIC = re.compile(
    r"reminder|remind\b|alarm|meeting|appointment|schedul|\bevent\b|yaad\s*dila"
    r"|रिमाइंडर|मीटिंग|अलार्म|याद\s*दिला"
)
_DONE = re.compile(
    r"kar\s*(?:di|diya|diye|deti|deta|dete|dungi|dunga|dun|li|liya|lungi|lunga)\b"
    r"|ho\s*gay[ai]"
    r"|\bi(?:['\u2019]?(?:ve|ll|m)|\s+(?:have|will|am))\b[^.!?\n]{0,40}"
    r"\b(?:set|setting|saved?|added?|scheduled?|created?|noted?|stored?)\b"
    r"|\b(?:is|are|been)\s+(?:now\s+)?(?:set|scheduled|saved|added|noted|stored)\b"
    r"|\b(?:set|scheduled|saved|added)\s+(?:for|at)\b"
    r"|कर\s*(?:दी|दिया|दूंगी|दूँगी|दूंगा|दूँगा|देती|देता|लिया|ली)"
)
_MEMORY_CLAIM = re.compile(
    r"yaad\s*rakh(?:ungi|unga|\s*(?:li|liya|lungi|lunga))"
    r"|note\s*kar\s*(?:li|liya|di|diya|lungi|lunga|deti|deta)\b"
    r"|save\s*kar\s*(?:li|liya|di|diya|deti|deta|lungi|lunga)\b"
    r"|likh\s*(?:li|liya|diya|di|leti|lunga|lungi)\b"
    r"|\bi(?:['\u2019]?(?:ve|ll)|\s+(?:have|will))\s+(?:saved|noted|remembered|stored|note|remember|save|store)\b"
    r"|\b(?:added|saved)\s+(?:it\s+)?(?:to|in)\s+(?:my\s+)?memory"
    r"|याद\s*रख(?:ूंगी|ूँगी|ूंगा|ूँगा|\s*(?:ली|लिया))"
)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!\u0964\n])\s*")


def claimed_action(text: str) -> str | None:
    """"reminder" / "memory" when the reply says a write was (or will be) done.

    Questions are skipped ("Kya main reminder set kar dun?"). Deliberately a
    cheap regex on Hinglish, English and Devanagari, not a classifier.
    """
    for sentence in _SENTENCE_SPLIT.split(text or ""):
        low = sentence.lower().strip()
        if not low or low.endswith("?"):
            continue
        if _REMINDER_TOPIC.search(low) and _DONE.search(low):
            return "reminder"
        if _MEMORY_CLAIM.search(low):
            return "memory"
    return None


def action_honesty_line(has_tools: bool) -> str:
    """System-prompt line: never claim a write that no tool performed (N-1)."""
    if has_tools:
        return (
            "Never say a reminder, schedule or memory was saved unless you called the tool "
            "in this turn: use add_reminder for reminders and meetings, remember_fact for "
            "things to remember. If a tool fails or you did not call it, say so plainly."
        )
    return (
        "You cannot set reminders, schedule events or save memory in this chat. "
        "Never say you did or will: say plainly that you cannot do it here."
    )
MAX_FILE_BYTES = 1_000_000


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict  # JSON schema object
    handler: Callable[..., str]
    #: True only for tools that change nothing and send nothing outward. Remote
    #: channels (Telegram etc.) get read-only tools only; default False = fail closed.
    read_only: bool = False

    def schema(self) -> dict:
        """OpenAI/Ollama-compatible function schema (both accept this shape)."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    def __init__(self):
        self._specs: dict[str, ToolSpec] = {}
        #: Optional guards, set by build_tool_registry from config (row 2363).
        #: A bare ToolRegistry() has neither, so older callers behave as before.
        self.loop_guard = None  # tool_guard.LoopGuard
        self.rate_limiter = None  # tool_guard.RateLimiter
        #: Raw app config for plugin providers (mcp_client, connectors).
        self.app_cfg: dict | None = None
        #: UI confirmation callback (action, detail) -> bool; set by build_tool_registry
        #: and read at call time by the tools that change something (row 2398/2399/2479).
        self.confirm = None
        #: timers.Timers when reminders are on; typed chat answers timer phrases from it.
        self.timers = None

    def register(self, spec: ToolSpec) -> None:
        self._specs[spec.name] = spec

    def names(self) -> list[str]:
        return sorted(self._specs)

    def schemas(self) -> list[dict]:
        return [self._specs[n].schema() for n in self.names()]

    def read_only_view(self, allow=None) -> "ToolRegistry":
        """A new registry with only read-only tools (optionally narrowed to ``allow``).

        ``allow=None`` keeps every read-only tool; a list keeps those names AND
        only if flagged read-only, so a config typo can never admit a writer.
        The view shares this registry's guards.
        """
        view = ToolRegistry()
        wanted = None if allow is None else {str(n) for n in allow}
        for name, spec in self._specs.items():
            if spec.read_only and (wanted is None or name in wanted):
                view.register(spec)
        view.loop_guard = self.loop_guard
        view.rate_limiter = self.rate_limiter
        view.app_cfg = self.app_cfg
        view.confirm = self.confirm
        return view

    def execute(self, name: str, arguments: dict) -> str:
        spec = self._specs.get(name)
        if spec is None:
            return f"error: unknown tool {name!r}; known: {self.names()}"
        if self.rate_limiter is not None:
            reason = self.rate_limiter.check(name)
            if reason:
                return f"error: rate limit: {reason}"
        try:
            return str(spec.handler(**(arguments or {})))
        except TypeError as e:
            return f"error: bad arguments for {name}: {e}"
        except Exception as e:  # tool failures must not kill the loop
            return f"error: {name} failed: {e}"


def run_tool_loop(
    llm,
    registry: ToolRegistry,
    messages: list[ChatMessage],
    max_iterations: int = 5,
    deadline: float | None = None,
) -> tuple[LlmReply, int]:
    """Agent loop: LLM -> tool_calls -> execute -> append results -> LLM.

    Returns (final LlmReply, iterations_used). The final reply always has
    text: either the model answered without tools, or the iteration cap
    forced one last no-tools call.

    ``deadline`` is an absolute ``time.monotonic()`` instant. It is checked
    before every LLM call and every tool call; once passed, the loop stops and
    returns a short spoken fallback instead of running past the caller's
    watchdog.
    """
    turn = TurnTools(registry)  # C-OT-09: above the threshold, a core set plus find_tool
    iterations = 0

    def _expired() -> bool:
        return deadline is not None and time.monotonic() >= deadline

    def _timeout_reply() -> LlmReply:
        return LlmReply(text=DEADLINE_REPLY, model="")

    try:
        clampable = "timeout_s" in inspect.signature(llm.complete).parameters
    except (TypeError, ValueError):
        clampable = False

    def _complete(msgs, **kw):
        # R13: one slow call must not run past the turn deadline by up to the socket timeout.
        if deadline is not None and clampable:
            kw["timeout_s"] = max(0.1, deadline - time.monotonic())
        return llm.complete(msgs, **kw)

    # C-FF-14: a model can emit a tool call whose arguments do not parse (a known
    # Ollama failure). The client raises ToolCallParseError instead of running the
    # tool with empty arguments; one extra request is usually well formed. At most
    # one retry per turn, so a model that keeps doing it cannot double every call.
    retried_parse = [False]

    def _complete_parsed(msgs, **kw):
        try:
            return _complete(msgs, **kw)
        except ToolCallParseError as exc:
            if retried_parse[0] or _expired():
                raise
            retried_parse[0] = True
            log.warning("tool call from the LLM was unparseable; retrying once (%s)", exc)
            return _complete(msgs, **kw)

    ran_ok: set[str] = set()  # tools that returned without "error" this turn
    nudged = False
    guard = getattr(registry, "loop_guard", None)
    tracker = guard.tracker() if guard is not None else None
    looped = False

    def _unbacked(text: str) -> str | None:
        kind = claimed_action(text)
        if kind is not None and not any(tool in ran_ok for tool in _CLAIM_TOOL[kind]):
            return kind
        return None

    def _checked(reply: LlmReply) -> LlmReply:
        """Last line of defence: never speak an unbacked write claim."""
        if _unbacked(reply.text) is None:
            return reply
        return LlmReply(text=UNBACKED_CLAIM_FALLBACK, model=reply.model)

    for _ in range(max_iterations):
        if _expired():
            return _timeout_reply(), iterations
        reply = _complete_parsed(messages, tools=turn.schemas())
        if not reply.tool_calls:
            kind = _unbacked(reply.text)
            if kind is not None and not nudged and not _expired():
                # N-1: the model claims a write it never made. One nudge so it can
                # actually call the tool; a second claim is replaced below.
                nudged = True
                messages.append(ChatMessage(role="assistant", content=reply.text or ""))
                messages.append(
                    ChatMessage(
                        role="user",
                        content=(
                            f"[check] You said an action was done but {_CLAIM_TOOL[kind][0]} did not "
                            f"run. Call {_CLAIM_TOOL[kind][0]} now, or tell the user you could not."
                        ),
                    )
                )
                continue
            return _checked(reply), iterations
        iterations += 1
        messages.append(
            ChatMessage(role="assistant", content=reply.text or "", tool_calls=reply.tool_calls)
        )
        for tc in reply.tool_calls:
            if _expired():
                messages.append(
                    ChatMessage(role="tool", content="error: skipped, time limit reached", tool_call_id=tc.id)
                )
                continue
            if looped:
                messages.append(
                    ChatMessage(role="tool", content="error: skipped, repeated tool call stopped", tool_call_id=tc.id)
                )
                continue
            result = turn.execute(tc.name, tc.arguments)
            if not result.startswith("error"):
                ran_ok.add(tc.name)
                if tc.name in _TASK_TOOLS_THAT_SET_REMINDERS and "reminder #" in result:
                    ran_ok.add("add_reminder")  # the task tool really set one (row 2398)
            messages.append(
                ChatMessage(role="tool", content=result, tool_call_id=tc.id)
            )
            if tracker is not None and tracker.record(tc.name, tc.arguments, result):
                looped = True
        if looped:
            # Same call, same answer, again and again: stop and answer from what we have.
            log.warning("tool loop guard: repeated identical call stopped the loop")
            messages.append(
                ChatMessage(
                    role="user",
                    content=(
                        "[check] The same tool call repeated with the same result, so tools are stopped. "
                        "Answer now from what you already have, without calling tools."
                    ),
                )
            )
            break
    # Cap reached: force a text-only answer (no tools sent).
    if _expired():
        return _timeout_reply(), iterations
    final = _complete_parsed(messages)
    return _checked(final), iterations


# ---------- file tools (sandboxed, criterion 5) ----------


class SandboxError(ToolError):
    pass


def _resolve_in_sandbox(root: Path, rel: str) -> Path:
    """Resolve `rel` under `root`; refuse anything that escapes (traversal,
    absolute paths, symlink tricks). Root itself is allowed for listing."""
    root = root.resolve()
    p = (root / rel).resolve()
    if p != root and root not in p.parents:
        raise SandboxError(f"path escapes the sandbox: {rel!r}")
    return p


def build_file_tools(sandbox_dir: str | Path) -> list[ToolSpec]:
    # Resolve ONCE (QA BUG-1): the sandbox path may contain symlinked
    # components (e.g. /tmp -> /private/tmp on macOS). An unresolved root
    # breaks file_list's relative_to() against resolved iterdir() entries.
    # Security semantics are unchanged: _resolve_in_sandbox still resolves
    # every requested path and refuses anything outside the resolved root.
    root = Path(sandbox_dir).expanduser().resolve()

    def file_read(path: str) -> str:
        p = _resolve_in_sandbox(root, path)
        if not p.is_file():
            raise ToolError(f"not a file: {path}")
        with p.open("rb") as handle:
            data = handle.read(MAX_FILE_BYTES + 1)
        text = data[:MAX_FILE_BYTES].decode("utf-8", errors="replace")
        if len(data) > MAX_FILE_BYTES:
            text += f"\n[truncated at {MAX_FILE_BYTES} bytes]"
        return text

    def file_write(path: str, content: str) -> str:
        encoded = str(content).encode("utf-8")
        if len(encoded) > MAX_FILE_BYTES:
            raise ToolError(f"content too large ({len(encoded)} bytes; max {MAX_FILE_BYTES})")
        p = _resolve_in_sandbox(root, path)
        p.parent.mkdir(parents=True, exist_ok=True)
        # Re-check after mkdir (a symlinked parent could have been swapped in),
        # then write atomically: temp file in the same dir + rename.
        p = _resolve_in_sandbox(root, path)
        fd, tmp = tempfile.mkstemp(prefix=".jarvis-write-", dir=str(p.parent))
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(encoded)
            os.replace(tmp, p)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
        return f"wrote {len(encoded)} bytes to {path}"

    def file_list(path: str = ".") -> str:
        p = _resolve_in_sandbox(root, path)
        if not p.is_dir():
            raise ToolError(f"not a directory: {path}")
        entries = sorted(p.iterdir(), key=lambda q: (q.is_file(), q.name))
        if not entries:
            return "(empty directory)"
        return "\n".join(
            f"{'dir ' if q.is_dir() else 'file'} {q.relative_to(root)}" for q in entries
        )

    return [
        ToolSpec(
            name="file_read",
            description="Read a text file inside the Jarvis sandbox directory.",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string", "description": "sandbox-relative path"}},
                "required": ["path"],
            },
            handler=file_read,
            read_only=True,
        ),
        ToolSpec(
            name="file_write",
            description="Write a text file inside the Jarvis sandbox directory (creates parents).",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "sandbox-relative path"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
            handler=file_write,
        ),
        ToolSpec(
            name="file_list",
            description="List files and directories inside the Jarvis sandbox directory.",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string", "description": "sandbox-relative path (default: sandbox root)"}},
            },
            handler=file_list,
            read_only=True,
        ),
    ]


# ---------- memory tools (criterion 3) ----------


def build_memory_tools(
    memory_service, *, confirm: Callable[[str, str], bool] | None = None
) -> list[ToolSpec]:
    def remember_fact(fact: str) -> str:
        remember = getattr(memory_service, "remember_fact", None)
        if callable(remember):
            result = remember(fact)
            if not result.get("stored"):
                return f"error: could not remember: {str(fact)[:120]}"
            if result.get("proposed"):
                return (
                    "saved for review only: this reads like an instruction, so it is not used until "
                    "the user approves it in Settings, What I learned about you"
                )
            suffix = " (duplicate, already known)" if result.get("duplicate") else ""
            return f"remembered: {fact.strip()}{suffix}"
        memory_service.remember(fact)
        return f"remembered: {fact.strip()}"

    def recall_memory(query: str, k: int = 5) -> str:
        recall = getattr(memory_service, "recall_for_turn", None)
        if callable(recall):
            items = recall(query, int(k))
            if items:
                return memory_service.format_recall(items) or "\n".join(str(i.get("text", "")) for i in items)
        hits = memory_service.recall(query, int(k))
        if not hits:
            return f"no matching memories for: {query}"
        return "\n".join(f"- {h.text}" for h in hits)

    def forget_fact(query: str, **_model_args) -> str:
        """Delete facts matching ``query`` once the user says yes.

        The yes comes only from the ``confirm(action, detail)`` callback (the UI
        dialog). Anything else the model sends, ``confirm=true`` included, is ignored.
        """
        forget = getattr(memory_service, "forget", None)
        if not callable(forget):
            return "error: forgetting is unavailable in this build"
        preview = forget(query, False)
        matches = preview.get("matches") or []
        turns = preview.get("turns") or 0
        if not matches and not turns:
            return f"no facts match: {query}"
        lines = [f"Forget {len(matches)} fact(s) matching '{query}'?"]
        lines += [f"- [{m.get('date', '?')}] {m.get('text', '')}" for m in matches]
        if turns:
            lines.append(f"Also remove {turns} saved chat line(s) from memory:")
            lines += [f"- {sample}" for sample in preview.get("turn_samples") or []]
        if confirm is None or confirm("forget_fact", "\n".join(lines)) is not True:
            return "needs explicit user confirmation; nothing was deleted"
        result = forget(query, True)
        chats = f" and {result['turns']} saved chat line(s)" if result.get("turns") else ""
        note = ""
        if result.get("unlinked"):
            note = (". I couldn't find the chat line behind: " + "; ".join(result["unlinked"])
                    + ". A copy of it may still be in my memory of chats")
        return f"forgot {result.get('deleted', 0)} matching fact(s){chats} for: {query}{note}"

    return [
        ToolSpec(
            name="remember_fact",
            description="Append a timestamped fact to long-term memory (MEMORY.md). Use when the user asks you to remember something.",
            parameters={
                "type": "object",
                "properties": {"fact": {"type": "string", "description": "the fact to remember"}},
                "required": ["fact"],
            },
            handler=remember_fact,
        ),
        ToolSpec(
            name="recall_memory",
            description="Search long-term memory (markdown facts + indexed notes). Use when the user asks what you know about something.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "search terms"},
                    "k": {"type": "integer", "description": "max results (default 5)"},
                },
                "required": ["query"],
            },
            handler=recall_memory,
            read_only=True,
        ),
        ToolSpec(
            name="forget_fact",
            description=(
                "Delete facts from long-term memory. The user is shown the matching facts "
                "and must approve before anything is deleted. Use when the user asks to "
                "forget or correct something."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "what the forgotten fact is about"},
                },
                "required": ["query"],
            },
            handler=forget_fact,
        ),
    ]


# ---------- reminder tools (criterion 6) ----------


def build_reminder_tools(store) -> list[ToolSpec]:
    def current_datetime() -> str:
        from datetime import datetime

        now = datetime.now().astimezone()
        return f"{now.strftime('%A %Y-%m-%d %H:%M:%S')} {now.tzname()} (UTC{now.strftime('%z')}); ISO {now.isoformat(timespec='seconds')}"

    def add_reminder(text: str, fire_at: str, recurrence: str = "once", interval_minutes: float | None = None) -> str:
        import math
        from datetime import datetime, timedelta

        from .reminders import ReminderError, to_local_naive

        if not str(text or "").strip():
            return "error: reminder text is required"
        try:
            when = to_local_naive(datetime.fromisoformat(str(fire_at).strip()))
        except ValueError:
            return (
                f"error: fire_at must be ISO 8601 like 2026-12-13T09:00, got {str(fire_at)[:40]!r}; "
                "call current_datetime first to work out the date"
            )
        if when < datetime.now() - timedelta(minutes=1):
            return f"error: fire_at {when.isoformat(timespec='minutes')} is in the past; call current_datetime"
        interval_s = None
        if recurrence == "interval":
            if (
                not isinstance(interval_minutes, (int, float))
                or isinstance(interval_minutes, bool)
                or not math.isfinite(interval_minutes)
                or interval_minutes <= 0
            ):
                return "error: interval_minutes must be a positive number for interval reminders"
            interval_s = float(interval_minutes) * 60
        elif recurrence != "once":
            return "error: recurrence must be 'once' or 'interval'"
        try:
            rid = store.add(text, when, recurrence=recurrence, interval_s=interval_s)
        except ReminderError as exc:
            return f"error: {exc}"
        return f"reminder #{rid} set for {when.isoformat(timespec='minutes')}: {text}"

    def list_reminders() -> str:
        rows = [r for r in store.list_pending() if r.kind != "timer"]
        if not rows:
            return "no pending reminders"
        return "\n".join(
            f"#{r.id} [{r.recurrence}] {r.fire_at}: {r.text}" for r in rows
        )

    return [
        ToolSpec(
            name="current_datetime",
            description="Get the current local date, time and weekday. Call before setting a reminder or answering time/date questions.",
            parameters={"type": "object", "properties": {}},
            handler=current_datetime,
            read_only=True,
        ),
        ToolSpec(
            name="add_reminder",
            description="Set a reminder. fire_at is ISO 8601 local time (e.g. 2026-12-13T09:00). recurrence is 'once' or 'interval' (needs interval_minutes).",
            parameters={
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "fire_at": {"type": "string", "description": "ISO 8601 datetime"},
                    "recurrence": {"type": "string", "enum": ["once", "interval"]},
                    "interval_minutes": {"type": "number"},
                },
                "required": ["text", "fire_at"],
            },
            handler=add_reminder,
        ),
        ToolSpec(
            name="list_reminders",
            description="List pending reminders.",
            parameters={"type": "object", "properties": {}},
            handler=list_reminders,
            read_only=True,
        ),
    ]


# ---------- image tool (criterion 7) ----------


def build_image_tool(backend) -> list[ToolSpec]:
    def generate_image(prompt: str) -> str:
        path = backend.generate(prompt)
        note = " (experimental backend)" if getattr(backend, "experimental", False) else ""
        return f"image saved to {path}{note}"

    return [
        ToolSpec(
            name="generate_image",
            description="Generate an image from a text prompt with the local image backend. Returns the saved file path.",
            parameters={
                "type": "object",
                "properties": {"prompt": {"type": "string", "description": "what to draw"}},
                "required": ["prompt"],
            },
            handler=generate_image,
        ),
    ]


# ---------- research tool (five-stage pipeline) ----------------------------


def build_research_tools(
    llm=None,
    local_roots: list[str | Path] | tuple[str | Path, ...] = (),
    web_source=None,
) -> list[ToolSpec]:
    """Expose the research pipeline as one tool: research_deep(question, sources).

    ``sources`` is a comma-separated list of local/web. With no LLM the
    pipeline synthesizes extractively (still cited/verified); with an LLM it
    may propose a synthesis, but VERIFY still drops unsupported claims.
    """

    def research_deep(
        question: str,
        sources: str = "local",
        local_root: str = "",
        max_docs: int = 6,
        max_claims: int = 5,
    ) -> str:
        from . import research

        configured = [Path(p).expanduser().resolve() for p in local_roots]
        if local_root:
            # Model-controlled: only a sub-folder of a configured root is allowed.
            wanted = Path(local_root).expanduser()
            chosen = None
            for root in configured:
                candidate = (wanted if wanted.is_absolute() else root / wanted).resolve()
                if candidate == root or root in candidate.parents:
                    chosen = candidate
                    break
            if chosen is None:
                return "error: local_root must be inside a configured research root"
            roots = [str(chosen)]
        else:
            roots = [str(p) for p in configured]
        source_list = tuple(
            item.strip().lower() for item in str(sources).split(",") if item.strip()
        ) or ("local",)
        result = research.run_research(
            question,
            sources=source_list,
            local_roots=roots,
            llm=llm,
            web_source=web_source,
            max_docs=max_docs,
            max_claims=max_claims,
        )
        return (
            f"STATUS: {result.status} · confidence {result.confidence:.2f}\n\n"
            + result.render_markdown()
        )

    return [
        ToolSpec(
            name="research_deep",
            description=(
                "Run the 5-stage research pipeline (PLAN/INVESTIGATE/REVIEW/WRITE/VERIFY) "
                "over local docs and/or the web. Returns cited findings with confidence; "
                "unsupported claims are marked, never presented as verified."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "sources": {"type": "string", "description": "comma list: local, web (default local)"},
                    "local_root": {"type": "string", "description": "local docs root (optional)"},
                    "max_docs": {"type": "integer", "description": "default 6"},
                    "max_claims": {"type": "integer", "description": "default 5"},
                },
                "required": ["question"],
            },
            handler=research_deep,
        )
    ]


# ---------- file intelligence tools ----------------------------------------


def build_file_tools_intelligence(root: str | Path | None = None) -> list[ToolSpec]:
    from .file_intelligence import build_file_intelligence_tools

    return build_file_intelligence_tools(root)


# ---------- clipboard + screen tools ---------------------------------------


def build_clipboard_tools_exposed(llm=None) -> list[ToolSpec]:
    from .clipboard import build_clipboard_tools

    return build_clipboard_tools(llm=llm)


def build_screen_tools_exposed(llm=None) -> list[ToolSpec]:
    from .screen import build_screen_tools

    return build_screen_tools(llm=llm)


# ---------- desktop control tools (read-only by default) --------------------


def build_control_tools(
    controller, *, allow_mutations: bool = False, confirm: Callable[[str, str], bool] | None = None
) -> list[ToolSpec]:
    """Expose desktop control as tools.

    Read-only tools are always available. Mutation tools exist only when
    ``allow_mutations=True`` and still need the ``confirm(action, detail)``
    callback (a UI dialog) to return True; the model has no ``confirmed``
    argument, and the voice pipeline registers this with ``allow_mutations=False``.
    """

    def control_windows() -> str:
        return controller.list_windows().as_dict().__str__()

    def control_volume_get() -> str:
        return controller.volume_get().as_dict().__str__()

    def control_brightness_get() -> str:
        return controller.brightness_get().as_dict().__str__()

    def control_wifi_status() -> str:
        return controller.wifi_status().as_dict().__str__()

    def control_power_status() -> str:
        return controller.power_status().as_dict().__str__()

    tools = [
        ToolSpec(
            name="control_windows",
            description="List macOS windows (app, title). Read-only.",
            parameters={"type": "object", "properties": {}},
            handler=control_windows,
            read_only=True,
        ),
        ToolSpec(
            name="control_volume_get",
            description="Read the current output volume percentage. Read-only.",
            parameters={"type": "object", "properties": {}},
            handler=control_volume_get,
            read_only=True,
        ),
        ToolSpec(
            name="control_brightness_get",
            description="Read screen brightness percentage (needs the brightness CLI). Read-only.",
            parameters={"type": "object", "properties": {}},
            handler=control_brightness_get,
            read_only=True,
        ),
        ToolSpec(
            name="control_wifi_status",
            description="Read the current Wi-Fi network, RSSI, security and channel. Read-only.",
            parameters={"type": "object", "properties": {}},
            handler=control_wifi_status,
            read_only=True,
        ),
        ToolSpec(
            name="control_power_status",
            description="Read power source, battery percentage, charging state and remaining time. Read-only.",
            parameters={"type": "object", "properties": {}},
            handler=control_power_status,
            read_only=True,
        ),
    ]

    if allow_mutations:
        def _require_confirmed(action: str, detail: str) -> str | None:
            # Confirmation is NEVER a model-settable argument: it comes only from
            # the controller-supplied callback (e.g. a UI dialog).
            if confirm is not None and confirm(action, detail) is True:
                return None
            return "needs explicit user confirmation; nothing was run"

        def control_volume_set(level: int) -> str:
            blocked = _require_confirmed("volume_set", f"set volume to {level}")
            if blocked:
                return blocked
            return controller.volume_set(level, confirmed=True).as_dict().__str__()

        def control_brightness_set(level: float) -> str:
            blocked = _require_confirmed("brightness_set", f"set brightness to {level}")
            if blocked:
                return blocked
            return controller.brightness_set(level, confirmed=True).as_dict().__str__()

        def control_wifi_power(on: bool) -> str:
            blocked = _require_confirmed("wifi_power", f"turn Wi-Fi {'on' if on else 'off'}")
            if blocked:
                return blocked
            return controller.wifi_power(on, confirmed=True).as_dict().__str__()

        def control_close_window(app: str, window_title: str) -> str:
            blocked = _require_confirmed("close_window", f"close {app} :: {window_title}")
            if blocked:
                return blocked
            return controller.close_window(app, window_title, confirmed=True).as_dict().__str__()

        def control_sleep() -> str:
            blocked = _require_confirmed("sleep", "put the Mac to sleep")
            if blocked:
                return blocked
            return controller.sleep(confirmed=True).as_dict().__str__()

        def control_hotkey(combo: str, app: str = "") -> str:
            blocked = _require_confirmed("send_hotkey", f"send {combo}" + (f" to {app}" if app else ""))
            if blocked:
                return blocked
            return controller.send_hotkey(combo, app=app or None, confirmed=True).as_dict().__str__()

        def undo_last() -> str:
            # Reverses the last reversible desktop action. There is no `confirmed`
            # argument: a step that needs a yes (Wi-Fi) asks through the same
            # UI callback as the action itself; the model cannot supply it.
            # The entry that asked for the yes is passed on, so the confirmed undo
            # can only ever apply to that step (a newer one landing meanwhile is refused).
            entry = getattr(controller, "peek_undo", lambda: None)()
            if entry is not None and getattr(entry, "needs_confirm", False):
                blocked = _require_confirmed("undo_last", entry.description)
                if blocked:
                    return blocked
                return controller.undo_last(confirmed=True, entry=entry).as_dict().__str__()
            return controller.undo_last().as_dict().__str__()

        tools.extend(
            [
                ToolSpec(
                    name="undo_last",
                    description=(
                        "Undo the last reversible desktop action (focus, minimise, opened app, volume, "
                        "mute, brightness, Wi-Fi). Some actions cannot be undone and say so."
                    ),
                    parameters={"type": "object", "properties": {}},
                    handler=undo_last,
                ),
                ToolSpec(
                    name="control_volume_set",
                    description="Set output volume 0-100. Needs UI confirmation.",
                    parameters={
                        "type": "object",
                        "properties": {"level": {"type": "integer"}},
                        "required": ["level"],
                    },
                    handler=control_volume_set,
                ),
                ToolSpec(
                    name="control_brightness_set",
                    description="Set brightness 0-100. Needs UI confirmation.",
                    parameters={
                        "type": "object",
                        "properties": {"level": {"type": "number"}},
                        "required": ["level"],
                    },
                    handler=control_brightness_set,
                ),
                ToolSpec(
                    name="control_wifi_power",
                    description="Turn Wi-Fi on/off. Needs UI confirmation.",
                    parameters={
                        "type": "object",
                        "properties": {"on": {"type": "boolean"}},
                        "required": ["on"],
                    },
                    handler=control_wifi_power,
                ),
                ToolSpec(
                    name="control_close_window",
                    description="Close one named window. Needs UI confirmation.",
                    parameters={
                        "type": "object",
                        "properties": {
                            "app": {"type": "string"},
                            "window_title": {"type": "string"},
                        },
                        "required": ["app", "window_title"],
                    },
                    handler=control_close_window,
                ),
                ToolSpec(
                    name="control_sleep",
                    description="Put the Mac to sleep. Needs UI confirmation.",
                    parameters={"type": "object", "properties": {}},
                    handler=control_sleep,
                ),
                ToolSpec(
                    name="control_hotkey",
                    description="Send a keystroke combo (e.g. cmd+c) optionally to an app. Needs UI confirmation.",
                    parameters={
                        "type": "object",
                        "properties": {
                            "combo": {"type": "string"},
                            "app": {"type": "string"},
                        },
                        "required": ["combo"],
                    },
                    handler=control_hotkey,
                ),
            ]
        )
    return tools


# ---------- plugin hook (row 2363, Lane H1) ----------

#: Providers wired by default. Each is "module:function" and is called as
#: ``function(registry)``; an absent module is skipped silently, so a lane can
#: ship its tools without editing this file again. Never read from user config:
#: importing a module named in config would be code execution.
DEFAULT_PLUGIN_PROVIDERS: tuple[str, ...] = (
    "jarvis.connectors:register_tools",  # Lane H2
    "jarvis.mcp_client:register_tools",  # Lane H1 (default OFF via mcp.enabled)
    "jarvis.tools_calc:register_tools",  # Row 2386 W3: calculate + convert_units (read-only)
    "jarvis.tools_schedule:register_tools",  # Row 2399 K3: add_schedule (two-step: echo, then confirm)
    "jarvis.tasks_tools:register_tools",  # Row 2398 K2: add/list/complete/update/snooze/delete task
    "jarvis.system_access:register_tools",  # Row 2401 K5: system access tiers (reads + reversible always; files/commands/shell only when switched on)
    "jarvis.team_bridge:register_tools",  # Row 2475: team_assign_task (ledger write) + team_status/team_tasks (read-only)
)

_PROVIDER_SPEC = re.compile(r"^[A-Za-z_][\w.]*:[A-Za-z_]\w*$")


def _resolve_provider(provider):
    if callable(provider):
        return provider
    if not isinstance(provider, str) or not _PROVIDER_SPEC.match(provider):
        return None
    module_name, _, func_name = provider.partition(":")
    try:
        module = importlib.import_module(module_name)
    except ImportError:
        return None  # not installed / lane not merged yet: fine
    except Exception as exc:  # a broken plugin must not stop Jarvis starting
        log.warning("plugin %s failed to import (%s)", module_name, type(exc).__name__)
        return None
    func = getattr(module, func_name, None)
    return func if callable(func) else None


def _takes_config(func) -> bool:
    """True when ``func`` accepts a second positional argument (the raw app config)."""
    try:
        params = list(inspect.signature(func).parameters.values())
    except (TypeError, ValueError):
        return False
    positional = [p for p in params if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    return len(positional) >= 2 or any(p.kind is p.VAR_POSITIONAL for p in params)


def register_plugin_tools(registry: ToolRegistry, provider) -> list[str]:
    """Let a plugin add tools: ``provider(registry)`` or ``provider(registry, app_cfg)``,
    or a ``"module:function"`` string for either.

    Returns the names added. Never raises: an absent plugin adds nothing; a
    plugin that raises is rolled back (its error text is not logged, only the
    exception type, in case it carries a secret); a plugin can add new names
    but can never replace a tool that already exists.
    """
    func = _resolve_provider(provider)
    if func is None:
        return []
    before = dict(registry._specs)
    try:
        if _takes_config(func):
            func(registry, registry.app_cfg)  # H2 style: register_tools(registry, cfg.raw)
        else:
            func(registry)
    except Exception as exc:
        registry._specs.clear()
        registry._specs.update(before)
        label = provider if isinstance(provider, str) else getattr(provider, "__name__", "provider")
        log.warning("plugin %s failed (%s); its tools were not added", label, type(exc).__name__)
        return []
    added = []
    for name, spec in list(registry._specs.items()):
        if name in before:
            registry._specs[name] = before[name]  # core tools win
        else:
            added.append(name)
    return added


def _default_app_cfg() -> dict:
    """Shipped config (plus the user override) when the caller passed none; {} on any problem."""
    try:
        from .config import JarvisConfig

        path = Path(__file__).resolve().parents[2] / "config" / "jarvis.yaml"
        return dict(JarvisConfig.load(path).raw) if path.exists() else {}
    except Exception:
        return {}


# ---------- assembly ----------


def build_tool_registry(
    tools_cfg: dict,
    memory=None,
    reminders=None,
    images=None,
    calendar=None,
    media=None,
    email=None,
    browser=None,
    research_llm=None,
    research_local_roots=None,
    research_web_source=None,
    file_root=None,
    clipboard_llm=None,
    screen_llm=None,
    controller=None,
    control_mutations=False,
    control_confirm=None,
    skills=None,
    app_cfg=None,
    app_notes=None,
    plugin_providers=None,
    mcp=None,
    plugins=None,
    skills_roots=None,
) -> ToolRegistry:
    """Build the phase 2/3 registry from config sections + built components.

    ``app_cfg`` is the raw app config (``cfg.raw``) for plugin providers; when
    omitted the shipped config is read. ``plugin_providers`` overrides
    ``DEFAULT_PLUGIN_PROVIDERS`` (tests pass ``()``). ``app_notes`` (P3-08)
    adds the read-only ``app_note`` lookup, only while notes are enabled.

    Row 2479: ``mcp`` / ``plugins`` / ``skills_roots`` inject the managers the
    capability tools summarise (a test seam; production derives an MCP status
    view from the config and the plugin groups from what the providers added).
    Each capability tool exists only while its manager does.
    """
    from .tool_guard import LoopGuard, RateLimiter

    reg = ToolRegistry()
    reg.loop_guard = LoopGuard.from_config(tools_cfg.get("loop_guard"))
    reg.rate_limiter = RateLimiter.from_config(tools_cfg.get("rate_limit"))
    sandbox = tools_cfg.get("sandbox_dir", "~/.jarvis/sandbox")
    for spec in build_file_tools(sandbox):
        reg.register(spec)
    if memory is not None:
        def _ask_user(action: str, detail: str) -> bool:
            # Read at call time: the window attaches its dialog after the build.
            return bool(reg.confirm is not None and reg.confirm(action, detail) is True)

        for spec in build_memory_tools(memory, confirm=_ask_user):
            reg.register(spec)
    if reminders is not None:
        for spec in build_reminder_tools(reminders):
            reg.register(spec)
        from .timers import Timers

        reg.timers = Timers(store=reminders)  # also answers typed timer phrases without the model
        for spec in reg.timers.tool_specs():
            reg.register(spec)
    if images is not None:
        for spec in build_image_tool(images):
            reg.register(spec)
    if calendar is not None:
        from .calendar import build_calendar_tools

        for spec in build_calendar_tools(calendar, registry=reg):
            reg.register(spec)
    if media is not None:
        from .media import build_media_tools

        for spec in build_media_tools(media):
            reg.register(spec)
    if email is not None:
        from .mail import build_email_tools

        for spec in build_email_tools(email):
            reg.register(spec)
    if browser is not None:
        from .browser_guard import build_browser_tools

        for spec in build_browser_tools(browser):
            reg.register(spec)
    for spec in build_research_tools(
            llm=research_llm,
            local_roots=research_local_roots or (),
            web_source=research_web_source,
        ):
            reg.register(spec)
    if file_root is not None:
        for spec in build_file_tools_intelligence(root=file_root):
            reg.register(spec)
    for spec in build_clipboard_tools_exposed(llm=clipboard_llm):
        reg.register(spec)
    for spec in build_screen_tools_exposed(llm=screen_llm):
        reg.register(spec)
    if controller is not None:
        for spec in build_control_tools(controller, allow_mutations=control_mutations, confirm=control_confirm):
            reg.register(spec)
    if skills is not None:
        from .skills import build_skill_tools

        for spec in build_skill_tools(skills):
            reg.register(spec)
    if app_notes is not None:
        # P3-08: a read-only lookup; registered only while app_notes.enabled.
        from .app_notes import build_app_notes_tool

        for spec in build_app_notes_tool(app_notes):
            reg.register(spec)
    reg.app_cfg = app_cfg if isinstance(app_cfg, dict) else _default_app_cfg()
    reg.confirm = control_confirm  # the UI yes/no dialog; task deletes use it too (row 2398)
    provider_groups: dict[str, list[str]] = {}
    for provider in DEFAULT_PLUGIN_PROVIDERS if plugin_providers is None else plugin_providers:
        added = register_plugin_tools(reg, provider)
        if not added:
            continue
        if isinstance(provider, str):
            label = provider.partition(":")[0].rsplit(".", 1)[-1]
        else:
            label = getattr(provider, "__name__", "provider")
        provider_groups.setdefault(label, []).extend(added)
    # Row 2479: capability summary + confirmed skill switches. The MCP view reads
    # config/pins only (no server starts); plugin groups are what just registered.
    from .capability_tools import (
        build_capability_tools,
        mcp_status_from_config,
        skills_roots_from_config,
    )

    cap_mcp = mcp if mcp is not None else mcp_status_from_config(reg.app_cfg)
    cap_plugins = plugins if plugins is not None else (provider_groups or None)
    cap_roots = skills_roots if skills_roots is not None else skills_roots_from_config(reg.app_cfg)
    for spec in build_capability_tools(
        skills=skills, mcp=cap_mcp, plugins=cap_plugins, skills_roots=cap_roots, registry=reg
    ):
        reg.register(spec)
    return reg