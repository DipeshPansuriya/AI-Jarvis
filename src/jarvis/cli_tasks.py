"""`jarvis tasks ...` (row 2398). Same shape as cli_mcp.py: ``COMMANDS``, ``register``, ``run``, ``main``.

  jarvis tasks list [--all] [--today|--overdue|--upcoming] [--query Q] [--json]
  jarvis tasks add TITLE [--due "2026-12-20T09:00" | "tomorrow at 5pm"] [--priority P] [--notes N]
                         [--repeat daily|weekly|monthly|weekdays] [--tag T ...] [--no-remind]
  jarvis tasks done REF            REF = '#3' or words from the title
  jarvis tasks snooze REF (--minutes N | --until ISO)
  jarvis tasks delete REF [--yes]  asks first (a typed y/yes), undoable for 7 days
  jarvis tasks undo                bring back the last deleted task
  jarvis tasks history REF         what happened to a task, oldest first
  jarvis tasks export FILE|-       FILE ends in .json or .csv (private 0600); '-' prints (--format json|csv)
  jarvis tasks import-reminders    copy pending reminders in as tasks; the reminders are not touched

Wiring in cli.py: ``cli_tasks.register(sub)`` and ``if args.cmd in cli_tasks.COMMANDS: return cli_tasks.run(args)``.
Errors print one clean ``error: ...`` line and exit 1.
"""

from __future__ import annotations

import argparse
import json
import sys

from . import task_phrases
from .tasks import TaskError, TaskService, TaskStore, format_due, parse_due
from .tasks_tools import describe

COMMANDS = frozenset({"tasks"})


def _service(args) -> TaskService:
    svc = TaskService(TaskStore(args.db) if args.db else TaskStore(), reminders_path=_reminders_path(args))
    return svc


def _reminders_path(args):
    if getattr(args, "reminders_db", None):
        return args.reminders_db
    from .tasks import _reminders_path

    return _reminders_path(None)


def _due(value: str | None):
    """ISO text as is; plain words ('tomorrow at 5pm') through the phrase parser."""
    if not value:
        return None
    try:
        parse_due(value)
        return value
    except TaskError:
        title, due = task_phrases.split_due("x " + value)
        if due is None or title != "x":
            raise
        return due


def _print_tasks(items, as_json: bool) -> None:
    if as_json:
        print(json.dumps([t.to_dict() for t in items], indent=2, ensure_ascii=False))
        return
    if not items:
        print("no tasks")
        return
    for t in items:
        print(describe(t))


def _cmd_list(args) -> int:
    svc = _service(args)
    try:
        store = svc.store
        if args.query:
            items = store.search(args.query, include_done=args.all)
        elif args.today:
            items = store.overdue() + store.due_today()
        elif args.overdue:
            items = store.overdue()
        elif args.upcoming:
            items = store.upcoming(days=30)
        else:
            items = store.list(include_done=args.all)
        _print_tasks(items, args.json)
    finally:
        svc.close()
    return 0


def _cmd_add(args) -> int:
    svc = _service(args)
    try:
        task = svc.add(
            args.title, due=_due(args.due), priority=args.priority, notes=args.notes or "",
            recurrence=args.repeat, tags=args.tag, source="cli", remind=not args.no_remind,
        )
        if args.json:
            print(json.dumps(task.to_dict(), indent=2, ensure_ascii=False))
        else:
            line = f"task #{task.id} added: {describe(task).split(' ', 1)[1]}"
            if task.linked_reminder_id is not None:
                line += f"; reminder #{task.linked_reminder_id} set"
            print(line)
    finally:
        svc.close()
    return 0


def _cmd_done(args) -> int:
    svc = _service(args)
    try:
        found = svc.store.find(args.task)
        done, nxt = svc.complete(found.id)
        line = f"task #{done.id} done: {done.title}"
        if nxt is not None:
            line += f". Next one is #{nxt.id}, due {format_due(nxt.due, None, all_day=nxt.due_all_day)}"
        print(line)
    finally:
        svc.close()
    return 0


def _cmd_snooze(args) -> int:
    svc = _service(args)
    try:
        found = svc.store.find(args.task)
        if args.until:
            updated = svc.snooze(found.id, until=parse_due(args.until)[0])
        elif args.minutes is not None:
            updated = svc.snooze(found.id, minutes=args.minutes)
        else:
            raise TaskError("snooze until when? use --minutes N or --until TIME")
        print(f"task #{updated.id} snoozed until {format_due(updated.snoozed_until)}")
    finally:
        svc.close()
    return 0


def _confirmed(args, prompt: str) -> bool:
    if args.yes:
        return True
    try:
        answer = input(prompt + " [y/N] ")
    except (EOFError, OSError):
        return False
    return answer.strip().lower() in ("y", "yes")


def _cmd_delete(args) -> int:
    svc = _service(args)
    try:
        found = svc.store.find(args.task)
        if not _confirmed(args, f"Delete task #{found.id} \"{found.title}\"?"):
            print(f"needs your confirmation: nothing was deleted (add --yes to confirm)", file=sys.stderr)
            return 1
        gone = svc.delete(found.id)
        print(f"task #{gone.id} deleted: {gone.title}. Undo with: jarvis tasks undo")
    finally:
        svc.close()
    return 0


def _cmd_undo(args) -> int:
    svc = _service(args)
    try:
        back = svc.undo_delete()
        print(f"task #{back.id} restored: {back.title}")
    finally:
        svc.close()
    return 0


def _cmd_history(args) -> int:
    svc = _service(args)
    try:
        found = svc.store.find(args.task) if not args.task.lstrip("#").isdigit() else svc.store._require(
            int(args.task.lstrip("#")), include_deleted=True)
        for e in svc.store.events(found.id):
            print(f"{e['at']}  {e['kind']}  {e['detail']}".rstrip())
    finally:
        svc.close()
    return 0


def _cmd_export(args) -> int:
    svc = _service(args)
    try:
        if args.file == "-":
            fmt = args.format or "json"
            if fmt not in ("json", "csv"):
                raise TaskError("format must be json or csv")
            sys.stdout.write(svc.store.export_json() if fmt == "json" else svc.store.export_csv())
            return 0
        out = svc.store.export_to(args.file)
        print(f"exported to {out}")
    finally:
        svc.close()
    return 0


def _cmd_import(args) -> int:
    svc = _service(args)
    try:
        rem = svc.reminders()
        count = svc.store.import_reminders(rem)
        print(f"imported {count} reminder(s) as tasks; the reminders were not changed")
    finally:
        svc.close()
    return 0


_HANDLERS = {
    "list": _cmd_list, "add": _cmd_add, "done": _cmd_done, "snooze": _cmd_snooze, "delete": _cmd_delete,
    "undo": _cmd_undo, "history": _cmd_history, "export": _cmd_export, "import-reminders": _cmd_import,
}


def register(sub: argparse._SubParsersAction) -> None:
    parser = sub.add_parser("tasks", help="your to-do list: list, add, done, snooze, delete, export")
    parser.add_argument("--db", default=None, help="tasks database (default ~/.jarvis/tasks.db)")
    parser.add_argument("--reminders-db", default=None, help="reminders database (default ~/.jarvis/reminders.db)")
    tsub = parser.add_subparsers(dest="tasks_cmd", required=True)

    lst = tsub.add_parser("list", help="show open tasks")
    lst.add_argument("--all", action="store_true", help="include done and cancelled")
    group = lst.add_mutually_exclusive_group()
    group.add_argument("--today", action="store_true")
    group.add_argument("--overdue", action="store_true")
    group.add_argument("--upcoming", action="store_true")
    lst.add_argument("--query", "-q", default=None)
    lst.add_argument("--json", action="store_true")

    add = tsub.add_parser("add", help="add a task")
    add.add_argument("title")
    add.add_argument("--due", default=None, help="2026-12-20T09:00, 2026-12-20, or words like 'tomorrow at 5pm'")
    add.add_argument("--priority", choices=["low", "normal", "high"], default="normal")
    add.add_argument("--notes", default=None)
    add.add_argument("--repeat", choices=["daily", "weekly", "monthly", "weekdays"], default=None)
    add.add_argument("--tag", action="append", default=None)
    add.add_argument("--no-remind", action="store_true", help="do not set a reminder at the due time")
    add.add_argument("--json", action="store_true")

    done = tsub.add_parser("done", help="mark a task done")
    done.add_argument("task", help="'#3' or words from the title")

    snooze = tsub.add_parser("snooze", help="hide a task for a while")
    snooze.add_argument("task")
    snooze.add_argument("--minutes", type=float, default=None)
    snooze.add_argument("--until", default=None)

    delete = tsub.add_parser("delete", help="delete a task (undoable for 7 days)")
    delete.add_argument("task")
    delete.add_argument("--yes", "-y", action="store_true", help="do not ask")

    tsub.add_parser("undo", help="bring back the last deleted task")

    hist = tsub.add_parser("history", help="what happened to a task")
    hist.add_argument("task")

    exp = tsub.add_parser("export", help="write all tasks and history to a .json or .csv file")
    exp.add_argument("file", help="path ending .json or .csv, or - for the screen")
    exp.add_argument("--format", choices=["json", "csv"], default=None, help="for '-' only")

    tsub.add_parser("import-reminders", help="copy pending reminders in as tasks (reminders stay)")


def run(args: argparse.Namespace) -> int:
    try:
        return _HANDLERS[args.tasks_cmd](args)
    except (TaskError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def main(argv: list[str] | None = None) -> int:
    """Standalone: ``python -m jarvis.cli_tasks list``."""
    parser = argparse.ArgumentParser(prog="jarvis")
    sub = parser.add_subparsers(dest="cmd", required=True)
    register(sub)
    return run(parser.parse_args(["tasks", *(argv if argv is not None else sys.argv[1:])]))


if __name__ == "__main__":
    raise SystemExit(main())
