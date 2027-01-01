"""``jarvis learn``: skill suggestions and saved routines (P3-14, C-OJ-08 / C-FF-10).

Read-only views work all the time; every action that changes something is
refused while the matching flag is off:

    jarvis learn suggestions [list] [--json] [--all]     # proposals from repeated tool use
    jarvis learn suggestions show <id>
    jarvis learn suggestions dismiss <id>
    jarvis learn suggestions forget --yes                # drop every counted sequence/proposal
    jarvis learn routines [list] [--json]                # saved routines
    jarvis learn routines show <id>
    jarvis learn routines run <id>                       # replay now, no LLM
    jarvis learn routines schedule <id> --schedule "daily 07:00" [--disabled]
    jarvis learn routines delete <id> --yes              # also cancels its scheduled job

Nothing here installs a skill. A proposal is a draft you review and install
with ``jarvis skills install`` yourself.
"""

from __future__ import annotations

import argparse
import json
import sys

COMMANDS = frozenset({"learn"})


def _common() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default="config/jarvis.yaml")
    common.add_argument("--json", action="store_true", help="machine-readable output")
    return common


def register(sub: argparse._SubParsersAction) -> None:
    common = _common()
    parser = sub.add_parser("learn", help="skill suggestions and saved routines (P3-14)")
    learn_sub = parser.add_subparsers(dest="learn_cmd", required=True)

    suggestions = learn_sub.add_parser("suggestions", parents=[common],
                                       help="skills proposed from repeated tool sequences")
    sug_sub = suggestions.add_subparsers(dest="suggestions_cmd")
    sug_sub.add_parser("list", parents=[common], help="show open proposals (default)")
    sug_show = sug_sub.add_parser("show", parents=[common], help="print one proposal's draft SKILL.md")
    sug_show.add_argument("id")
    sug_dismiss = sug_sub.add_parser("dismiss", parents=[common], help="never propose this sequence again")
    sug_dismiss.add_argument("id")
    sug_forget = sug_sub.add_parser("forget", parents=[common], help="drop every counted sequence and proposal")
    sug_forget.add_argument("--yes", action="store_true", help="required: this cannot be undone")
    suggestions.set_defaults(suggestions_cmd="list")

    routines = learn_sub.add_parser("routines", parents=[common], help="tasks saved as replayable routines")
    rou_sub = routines.add_subparsers(dest="routines_cmd")
    rou_sub.add_parser("list", parents=[common], help="show saved routines (default)")
    rou_show = rou_sub.add_parser("show", parents=[common], help="print one routine and its steps")
    rou_show.add_argument("id")
    rou_run = rou_sub.add_parser("run", parents=[common], help="replay a routine now (no LLM)")
    rou_run.add_argument("id")
    rou_schedule = rou_sub.add_parser("schedule", parents=[common], help="add a scheduler job that replays it")
    rou_schedule.add_argument("id")
    rou_schedule.add_argument("--schedule", required=True, help="'every 30 minutes' or a 5-field cron")
    rou_schedule.add_argument("--name", default="", help="job name (default: 'Routine: <name>')")
    rou_schedule.add_argument("--disabled", action="store_true", help="save the job but leave it off")
    rou_delete = rou_sub.add_parser("delete", parents=[common], help="delete a routine and cancel its job")
    rou_delete.add_argument("id")
    rou_delete.add_argument("--yes", action="store_true", help="required: this cannot be undone")
    routines.set_defaults(routines_cmd="list")


# -- helpers -------------------------------------------------------------------------------------------


def _raw(args) -> dict:
    from .cli_update import load_raw

    return load_raw(getattr(args, "config", None))


def _suggestions(args):
    from .skill_suggestions import SkillSuggestionService, SuggestionStore, suggestions_cfg

    import os

    cfg = suggestions_cfg(_raw(args))
    path = os.environ.get("JARVIS_SUGGESTIONS_DB") or cfg["db"]
    store = SuggestionStore(path, max_proposals=cfg["max_proposals"])
    return SkillSuggestionService(store, min_repeats=cfg["min_repeats"], max_steps=cfg["max_steps"])


def _routines_store(args):
    from .routines import RoutineStore, _store_path, routines_cfg

    return RoutineStore(_store_path(routines_cfg(_raw(args))))


def _schedule_store(args):
    from . import scheduler

    try:
        raw = _raw(args)
        configured = ((raw.get("schedules") or {}).get("db_path") or "")
    except Exception:  # noqa: BLE001 - a bad config falls back to the default
        configured = ""
    return scheduler.ScheduleStore(configured or scheduler.DEFAULT_DB)


# -- commands ------------------------------------------------------------------------------------------


def _cmd_suggestions(args) -> int:
    from .skill_suggestions import SuggestionError

    try:
        service = _suggestions(args)
        command = args.suggestions_cmd
        if command == "list":
            if not service.store.path.exists():  # never create ~/.jarvis just to print an empty list
                print("No skill suggestions. They appear only while learning_loop.skill_suggestions.enabled is true.")
                return 0
            items = service.proposals(None if args.all else "proposed")
            if args.json:
                print(json.dumps([p.to_dict() for p in items], indent=2, ensure_ascii=False))
                return 0
            if not items:
                print("No skill suggestions. They appear only while learning_loop.skill_suggestions.enabled is true.")
                return 0
            for proposal in items:
                print(f"{proposal.id}  x{proposal.count}  {proposal.name}  "
                      f"[{proposal.status}]  {' -> '.join(proposal.tools)}")
            return 0
        if command == "show":
            proposal = service.get(args.id)
            print(proposal.body)
            return 0
        if command == "dismiss":
            proposal = service.dismiss(args.id)
            print(f"dismissed {proposal.id}; that sequence will not be proposed again")
            return 0
        if command == "forget":
            if not args.yes:
                print("refusing: pass --yes to drop every suggestion", file=sys.stderr)
                return 2
            print(f"dropped {service.store.clear()} proposals and every counted sequence")
            return 0
        print("error: unknown suggestions command", file=sys.stderr)
        return 2
    except (SuggestionError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _cmd_routines(args) -> int:
    from . import routines

    try:
        command = args.routines_cmd
        raw = _raw(args)
        store = _routines_store(args)
        if command == "list":
            if not store.path.exists():  # never create ~/.jarvis just to print an empty list
                print("No saved routines. Save one from the chat's tool trace card: 'Save as a routine'.")
                return 0
            items = store.routines()
            if args.json:
                print(json.dumps([r.to_dict(with_steps=False) for r in items], indent=2, ensure_ascii=False))
                return 0
            if not items:
                print("No saved routines. Save one from the chat's tool trace card: 'Save as a routine'.")
                return 0
            for routine in items:
                print(f"{routine.id}  {routine.name}  {len(routine.steps)} steps  "
                      f"runs={routine.run_count}  last={routine.last_status or '-'}")
            return 0
        if command == "show":
            routine = store.get(args.id)
            if routine is None:
                print(f"error: unknown routine {args.id!r}", file=sys.stderr)
                return 1
            if args.json:
                print(json.dumps(routine.to_dict(), indent=2, ensure_ascii=False))
            else:
                print(f"{routine.name} ({routine.id}), saved {routine.created_at}, {len(routine.steps)} steps")
                for index, step in enumerate(routine.steps, start=1):
                    print(f"  {index}. {step.tool}({json.dumps(step.arguments, ensure_ascii=False)})")
            return 0
        if command == "run":
            result = routines.run_routine(args.id, raw, store=store)
            print(json.dumps(result.to_dict(), indent=2, ensure_ascii=False) if args.json else result.summary)
            return 0 if result.status == "ok" else 1
        if command == "schedule":
            routine = store.get(args.id)
            if routine is None:
                print(f"error: unknown routine {args.id!r}", file=sys.stderr)
                return 1
            job = routines.schedule_job(routine, args.schedule, raw, store=_schedule_store(args),
                                        name=args.name, enabled=not args.disabled)
            print(f"scheduled {job.id}: {job.schedule_label} -> routine {routine.id} "
                  f"({'on' if job.enabled else 'off'})")
            return 0
        if command == "delete":
            if not args.yes:
                print("refusing: pass --yes to delete a routine", file=sys.stderr)
                return 2
            if not store.delete(args.id):
                print(f"error: unknown routine {args.id!r}", file=sys.stderr)
                return 1
            cancelled = 0
            try:  # a deleted routine must not leave a scheduled job that fails every morning
                jobs = _schedule_store(args)
                for job in jobs.list_jobs():
                    if job.runner == "routine" and job.prompt.strip() == args.id and job.enabled:
                        jobs.cancel(job.id)
                        cancelled += 1
            except Exception:  # noqa: BLE001 - the routine is gone; the job note is best effort
                pass
            print(f"deleted {args.id}" + (f" and cancelled {cancelled} scheduled job(s)" if cancelled else ""))
            return 0
        print("error: unknown routines command", file=sys.stderr)
        return 2
    except (routines.RoutineError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def run(args) -> int:
    if getattr(args, "learn_cmd", "") == "suggestions":
        return _cmd_suggestions(args)
    if getattr(args, "learn_cmd", "") == "routines":
        return _cmd_routines(args)
    print("error: use 'jarvis learn suggestions|routines'", file=sys.stderr)
    return 2
