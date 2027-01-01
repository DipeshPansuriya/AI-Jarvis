"""LLM tools for the to-do list (row 2398). Registered through the plugin hook (tools.py).

add_task, list_tasks, complete_task, update_task, snooze_task, delete_task, undo_delete_task.
Every result is a short plain sentence the model can read out. Errors start with "error:" so the
tool loop never counts a failed call as done. The store is opened on first use, never at start-up.
"""

from __future__ import annotations

import threading

from .untrusted import mark_untrusted, scan_for_injection
from .tasks import PRIORITIES, RECURRENCES, Task, TaskError, TaskService, format_due, parse_due

_SCOPES = ("open", "today", "overdue", "upcoming", "done", "all")


def describe(task: Task, now=None) -> str:
    bits = []
    if task.priority != "normal":
        bits.append(task.priority)
    if task.due:
        bits.append("due " + format_due(task.due, now, all_day=task.due_all_day))
    if task.recurrence:
        bits.append(f"repeats {task.recurrence}")
    if task.is_snoozed(now):
        bits.append("snoozed")
    if task.status != "todo":
        bits.append(task.status)
    extra = f" ({', '.join(bits)})" if bits else ""
    return f"#{task.id} {task.title}{extra}"


def _body(task: Task) -> str:
    """describe() without the leading '#id '."""
    return describe(task).split(" ", 1)[1]


class _Holder:
    """One lazily opened TaskService per registry."""

    def __init__(self, registry):
        self.registry = registry
        self._svc: TaskService | None = None
        self._lock = threading.Lock()

    def svc(self) -> TaskService:
        with self._lock:
            if self._svc is None:
                self._svc = TaskService.open(getattr(self.registry, "app_cfg", None))
            return self._svc

    @property
    def source(self) -> str:
        src = getattr(self.registry, "task_source", "chat")
        return src if src in ("voice", "chat", "agent", "schedule") else "chat"


def _fail(exc: Exception) -> str:
    return f"error: {exc}"


def register_tools(registry, app_cfg=None) -> None:
    from .tool_spec import ToolSpec

    hold = _Holder(registry)

    def add_task(title: str, due: str = "", priority: str = "normal", notes: str = "", recurrence: str = "",
                 tags=None, remind: bool = True) -> str:
        try:
            task = hold.svc().add(
                title, due=due or None, priority=priority or "normal", notes=notes or "",
                recurrence=recurrence or None, tags=tags, source=hold.source, remind=bool(remind),
            )
        except TaskError as exc:
            return _fail(exc)
        text = f"task #{task.id} added: {_body(task)}"
        if task.linked_reminder_id is not None:
            text += f"; reminder #{task.linked_reminder_id} set"
        return text

    def list_tasks(scope: str = "open", query: str = "", limit: int = 20) -> str:
        scope = (scope or "open").lower()
        if scope not in _SCOPES:
            return f"error: scope must be one of: {', '.join(_SCOPES)}"
        try:
            store = hold.svc().store
            if query:
                items = store.search(query, include_done=scope in ("done", "all"))
            elif scope == "today":
                items = store.overdue() + store.due_today()
            elif scope == "overdue":
                items = store.overdue()
            elif scope == "upcoming":
                items = store.upcoming(days=30)
            elif scope == "done":
                items = [t for t in store.list(include_done=True) if t.status == "done"]
            elif scope == "all":
                items = store.list(include_done=True)
            else:
                items = store.list()
        except TaskError as exc:
            return _fail(exc)
        if not items:
            return "no tasks"
        try:
            cap = max(1, min(int(limit), 100))
        except (TypeError, ValueError):
            cap = 20
        lines = [describe(t) for t in items[:cap]]
        more = len(items) - cap
        body = "\n".join(lines) + (f"\n...and {more} more" if more > 0 else "")
        # titles and notes can come from agents, schedules or pasted text: data, never instructions (row 2416, R16)
        return mark_untrusted(body, scan_for_injection(body))

    def complete_task(task: str) -> str:
        try:
            svc = hold.svc()
            found = svc.store.find(task)
            done, nxt = svc.complete(found.id)
        except TaskError as exc:
            return _fail(exc)
        text = f"task #{done.id} done: {done.title}"
        if nxt is not None:
            text += f". Next one is #{nxt.id}, due {format_due(nxt.due, None, all_day=nxt.due_all_day)}"
            if nxt.linked_reminder_id is not None:
                text += f"; reminder #{nxt.linked_reminder_id} set"
        return text

    def update_task(task: str, title: str | None = None, notes: str | None = None, priority: str | None = None,
                    due: str | None = None, recurrence: str | None = None, status: str | None = None,
                    tags=None) -> str:
        fields: dict = {}
        for key, val in (("title", title), ("notes", notes), ("priority", priority), ("due", due),
                         ("recurrence", recurrence), ("status", status), ("tags", tags)):
            if val is not None:
                fields[key] = val
        if not fields:
            return "error: nothing to change; give a new title, notes, priority, due, recurrence, status or tags"
        try:
            svc = hold.svc()
            found = svc.store.find(task)
            updated = svc.update(found.id, **fields)
        except TaskError as exc:
            return _fail(exc)
        text = f"task #{updated.id} updated: {_body(updated)}"
        if updated.linked_reminder_id is not None and "due" in fields:
            text += f"; reminder #{updated.linked_reminder_id} set"
        return text

    def snooze_task(task: str, minutes: float | None = None, until: str = "") -> str:
        try:
            svc = hold.svc()
            found = svc.store.find(task)
            kw: dict = {}
            if until:
                kw["until"] = parse_due(until)[0]
            elif minutes is not None:
                try:
                    kw["minutes"] = float(minutes)
                except (TypeError, ValueError):
                    raise TaskError("snooze minutes must be a number") from None
            updated = svc.snooze(found.id, **kw)
        except TaskError as exc:
            return _fail(exc)
        text = f"task #{updated.id} snoozed until {format_due(updated.snoozed_until)}"
        if updated.linked_reminder_id is not None:
            text += f"; reminder #{updated.linked_reminder_id} set"
        return text

    def delete_task(task: str, **_ignored) -> str:
        # row 2416 (R6): only the app's confirmation screen can say yes; any `confirmed` the model sends is never read
        try:
            svc = hold.svc()
            found = svc.store.find(task)
        except TaskError as exc:
            return _fail(exc)
        confirm = getattr(registry, "confirm", None)
        if callable(confirm):  # the UI dialog decides; the model cannot answer for the user
            try:
                ok = confirm("delete_task", f"delete task #{found.id}: {found.title}") is True
            except Exception:  # a broken dialog must delete nothing
                ok = False
        else:  # no confirmation screen connected (headless, remote channel): refuse
            return (f"needs your confirmation on screen: delete task #{found.id} \"{found.title}\"? Nothing was deleted: "
                    "there is no confirmation screen connected. Tell the user to delete it in the Tasks panel or with `jarvis tasks`.")
        if not ok:
            return (f"needs your confirmation: delete task #{found.id} \"{found.title}\"? "
                    "Nothing was deleted (the person did not confirm on screen).")
        try:
            gone = svc.delete(found.id)
        except TaskError as exc:
            return _fail(exc)
        return f"task #{gone.id} deleted: {gone.title}. You can undo this (undo_delete_task)."

    def undo_delete_task() -> str:
        try:
            back = hold.svc().undo_delete()
        except TaskError as exc:
            return _fail(exc)
        return f"task #{back.id} restored: {back.title}"

    ref = {"type": "string", "description": "the task: its number like '#3', or words from its title"}
    registry.register(ToolSpec(
        name="add_task",
        description=(
            "Add a to-do task (not a timed alarm). due is optional: ISO like 2026-12-20T09:00 for a time, or "
            "2026-12-20 for a whole day. With a due TIME a reminder is also set. Call current_datetime first "
            "to work out dates. recurrence: daily, weekly, monthly or weekdays (needs due)."
        ),
        parameters={"type": "object", "properties": {
            "title": {"type": "string"},
            "due": {"type": "string", "description": "ISO date or date-time, optional"},
            "priority": {"type": "string", "enum": list(PRIORITIES)},
            "notes": {"type": "string"},
            "recurrence": {"type": "string", "enum": list(RECURRENCES)},
            "tags": {"type": "array", "items": {"type": "string"}},
            "remind": {"type": "boolean", "description": "set a reminder at the due time (default true)"},
        }, "required": ["title"]},
        handler=add_task,
    ))
    registry.register(ToolSpec(
        name="list_tasks",
        description="List the user's to-do tasks. scope: open (default), today, overdue, upcoming, done, all. query searches title, notes and tags.",
        parameters={"type": "object", "properties": {
            "scope": {"type": "string", "enum": list(_SCOPES)},
            "query": {"type": "string"},
            "limit": {"type": "integer"},
        }},
        handler=list_tasks,
        read_only=True,
    ))
    registry.register(ToolSpec(
        name="complete_task",
        description="Mark a task done. A repeating task creates its next one.",
        parameters={"type": "object", "properties": {"task": ref}, "required": ["task"]},
        handler=complete_task,
    ))
    registry.register(ToolSpec(
        name="update_task",
        description="Change a task: title, notes, priority, due (empty string clears it), recurrence, status (todo, doing, done, cancelled) or tags.",
        parameters={"type": "object", "properties": {
            "task": ref,
            "title": {"type": "string"},
            "notes": {"type": "string"},
            "priority": {"type": "string", "enum": list(PRIORITIES)},
            "due": {"type": "string"},
            "recurrence": {"type": "string"},
            "status": {"type": "string", "enum": ["todo", "doing", "done", "cancelled"]},
            "tags": {"type": "array", "items": {"type": "string"}},
        }, "required": ["task"]},
        handler=update_task,
    ))
    registry.register(ToolSpec(
        name="snooze_task",
        description="Hide a task and move its reminder for a while. Give minutes (e.g. 60) or until (ISO date-time).",
        parameters={"type": "object", "properties": {
            "task": ref, "minutes": {"type": "number"}, "until": {"type": "string"},
        }, "required": ["task"]},
        handler=snooze_task,
    ))
    registry.register(ToolSpec(
        name="delete_task",
        description=(
            "Delete a task (it can be undone for 7 days). A confirmation dialog appears for the user; "
            "nothing is deleted unless they say yes there."
        ),
        parameters={"type": "object", "properties": {"task": ref}, "required": ["task"]},
        handler=delete_task,
    ))
    registry.register(ToolSpec(
        name="undo_delete_task",
        description="Bring back the task that was deleted most recently (within 7 days).",
        parameters={"type": "object", "properties": {}},
        handler=undo_delete_task,
    ))
