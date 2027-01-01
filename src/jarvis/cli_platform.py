"""Platform CLI commands: skills, presets, init, schedule, eval.

  jarvis skills [list|show|install|sync|import|enable|disable|use]   Agent Skills (agentskills.io)
  jarvis presets [list|show]                          starter configs
  jarvis init --preset NAME [--out F]                 write a validated preset config
  jarvis schedule [list|add|run|cancel|enable|status|daemon]
             persistent scheduled/continuous jobs (SQLite; fake clock in tests)
  jarvis eval [--tasks F] [--agent fake|module:m:callable] [--json]
             local-first eval: accuracy + latency + cost ($) + energy/FLOPs

History (ledger row 2352): these handlers were written in commit 705a94f, but the merge
commit e67d602 kept the older cli.py and silently dropped the wiring (QA BUG-06: `jarvis
eval` "invalid choice"). They live here, as `teams_cli.py` does, so a future merge of
`cli.py` cannot drop them again. `cli.main` calls `register(sub)` and `run(args)`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path

from . import agent_eval, proactive, scheduler, skills
from . import presets as presets_module

COMMANDS = frozenset({"skills", "presets", "init", "schedule", "eval"})

# ---------------------------------------------------------------------------
# skills (agentskills.io): catalog + install/sync/import/use
# ---------------------------------------------------------------------------


def _skills_root(args) -> Path:
    value = getattr(args, "dir", None) or os.environ.get("JARVIS_SKILLS_DIR") or skills.DEFAULT_SKILLS_DIR
    return Path(value).expanduser()


def _skills_config(args) -> dict | None:
    """The app config as a dict (for ``skills.*`` keys and ``requires: config``), or None when none loads."""
    path = getattr(args, "config", None) or "config/jarvis.yaml"
    if not Path(path).expanduser().is_file():
        return None
    try:
        from .config import JarvisConfig

        return dict(JarvisConfig.load(path).raw)
    except Exception:  # noqa: BLE001 - a config that fails full validation still carries its skills: keys
        try:
            import yaml

            data = yaml.safe_load(Path(path).expanduser().read_text())
            return data if isinstance(data, dict) else None
        except Exception:  # noqa: BLE001
            return None


def _load_catalog(args) -> skills.SkillCatalog:
    return skills.SkillCatalog.load([_skills_root(args)], config=_skills_config(args))


def _cmd_skills(args) -> int:
    try:
        if args.skills_cmd == "list":
            catalog = _load_catalog(args)
            if args.search:
                catalog = skills.SkillCatalog(catalog.search(args.search, include_inactive=True))
            if args.json:
                print(json.dumps({
                    "count": len(catalog),
                    "duplicates": list(catalog.duplicates),
                    "skills": [s.to_dict() for s in catalog.all_skills],
                }, indent=2, ensure_ascii=False))
            else:
                if not catalog.all_skills:
                    print(f"No skills in {_skills_root(args)}. Install one with: jarvis skills install <path|git-url>")
                    return 0
                for item in catalog.all_skills:
                    resources = []
                    if item.scripts:
                        resources.append(f"{len(item.scripts)} script(s)")
                    if item.references:
                        resources.append(f"{len(item.references)} reference(s)")
                    if item.assets:
                        resources.append(f"{len(item.assets)} asset(s)")
                    suffix = f"  [{', '.join(resources)}]" if resources else ""
                    state = "" if item.status == "enabled" else f"  <{item.status}>"
                    print(f"{item.name:<24} {item.description}{suffix}{state}")
            return 0
        if args.skills_cmd == "show":
            catalog = _load_catalog(args)
            skill = catalog.get_any(args.name)
            if skill is None:
                print(f"error: unknown skill {args.name!r}; known: {', '.join(catalog.names())}", file=sys.stderr)
                return 1
            if args.json:
                print(json.dumps({
                    "name": skill.name, "description": skill.description,
                    "version": skill.version, "root": str(skill.root),
                    "files": list(skill.files), "digest": skill.digest,
                    "status": skill.status, "source": skill.source,
                    "instructions": skill.instructions,
                }, indent=2, ensure_ascii=False))
            else:
                print(f"# {skill.name}  [{skill.status}]" + (f"  from {skill.source}" if skill.source else ""), file=sys.stderr)
                print(f"{skill.description}\n")
                print(skill.instructions)
            return 0
        if args.skills_cmd == "import":
            report = skills.import_source(
                args.source, _skills_root(args), dry_run=args.dry_run, accept_risk=args.accept_risk,
                conflict=args.conflict, config=_skills_config(args),
            )
            if args.json:
                print(json.dumps({"dest": str(_skills_root(args)), **report.as_dict()}, indent=2, ensure_ascii=False))
            else:
                print(report.render())
                if report.blocked and args.dry_run:
                    print(f"{len(report.blocked)} skill(s) would need --accept-risk to import.")
                elif report.blocked:
                    print(
                        f"error: {len(report.blocked)} skill(s) are medium/high risk and were not imported; "
                        "read the report above, then re-run with --accept-risk to import them (they still start disabled)",
                        file=sys.stderr,
                    )
            if report.blocked and not args.dry_run:
                return 3
            if not report.imported and not report.blocked and not any(i.status in ("unchanged", "skipped") for i in report.items):
                return 1  # everything was rejected
            return 0
        if args.skills_cmd == "enable":
            skill = skills.enable_skill(
                _skills_root(args), args.name, allow_scripts=args.allow_scripts, config=_skills_config(args)
            )
            print(f"enabled {skill.name}" + (" (scripts allowed)" if args.allow_scripts else " (scripts stay blocked; --allow-scripts to allow)"))
            return 0
        if args.skills_cmd == "disable":
            skill = skills.disable_skill(_skills_root(args), args.name)
            print(f"disabled {skill.name}")
            return 0
        if args.skills_cmd == "install":
            report = skills.install_skills(
                args.source, _skills_root(args), conflict=args.conflict
            )
            if args.json:
                print(json.dumps({"source": str(args.source), "dest": str(_skills_root(args)), **report.as_dict()}, indent=2))
            else:
                print(f"installed into {_skills_root(args)}: +{len(report.added)} ~{len(report.updated)} ={len(report.unchanged)} skipped={len(report.skipped)}")
                for name in report.added + report.updated:
                    print(f"  {'+' if name in report.added else '~'} {name}")
                for name, reason in report.skipped:
                    print(f"  ! {name}: {reason}")
            return 0
        if args.skills_cmd == "sync":
            report = skills.sync_skills(
                args.source, _skills_root(args), prune=args.prune, conflict=args.conflict
            )
            if args.json:
                print(json.dumps({"source": str(args.source), "dest": str(_skills_root(args)), **report.as_dict()}, indent=2))
            else:
                print(f"synced into {_skills_root(args)}: +{len(report.added)} ~{len(report.updated)} ={len(report.unchanged)} -{len(report.removed)} skipped={len(report.skipped)}")
            return 0
        if args.skills_cmd == "use":
            catalog = _load_catalog(args)
            script = args.script or ""
            args_list = list(args.args or ())
            if script:
                result = catalog.run_script(args.name, script, args_list, timeout_s=args.timeout)
                sys.stdout.write(result.stdout)
                sys.stderr.write(result.stderr)
                if result.timed_out:
                    return 1
                # Propagate the script's own exit status (3 stays 3) so callers
                # and CI can tell a failed skill script from a usage error.
                return max(0, result.exit_code)
            print(catalog.instructions(args.name))
            return 0
        print("error: unknown skills command", file=sys.stderr)
        return 2
    except (skills.SkillError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


# ---------------------------------------------------------------------------
# presets + init
# ---------------------------------------------------------------------------


def _cmd_presets(args) -> int:
    try:
        if args.presets_cmd == "list":
            presets = presets_module.list_presets()
            if args.json:
                print(json.dumps(presets, indent=2, ensure_ascii=False))
                return 0
            for item in presets:
                print(f"{item['name']:<24} {item['title']}")
                print(f"  {item['summary']}")
                print(f"  channels: {', '.join(item['channels'])} | jobs: {', '.join(item['jobs']) or '-'}")
            return 0
        if args.presets_cmd == "show":
            item = presets_module.describe(args.name)
            if args.json:
                print(json.dumps(item, indent=2, ensure_ascii=False))
                return 0
            print(f"{item['title']} ({item['name']})")
            print(item["summary"])
            print(f"channels: {', '.join(item['channels'])}")
            print(f"jobs: {', '.join(item['jobs']) or '-'}")
            for note in item["notes"]:
                print(f"- {note}")
            return 0
        print("error: unknown presets command", file=sys.stderr)
        return 2
    except presets_module.PresetError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _cmd_init(args) -> int:
    try:
        target = presets_module.install_preset(
            args.preset, args.out, force=args.force, base=args.base
        )
    except presets_module.PresetError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps({"written": str(target), "preset": args.preset}, indent=2))
    else:
        print(f"wrote {target}")
        print(f"run it with: jarvis run --config {target}  (or `jarvis ui --config {target}`)")
    return 0


# ---------------------------------------------------------------------------
# scheduled / continuous agents
# ---------------------------------------------------------------------------


def _schedule_db(args) -> str:
    configured = ""
    config_path = getattr(args, "config", None)
    if config_path:
        try:
            from .config import JarvisConfig

            raw = JarvisConfig.load(config_path, user_config=False).raw
            configured = (raw.get("schedules") or {}).get("db_path") or ""
        except Exception:  # noqa: BLE001 - a bad config falls back to the default
            configured = ""
    return getattr(args, "db", None) or configured or scheduler.DEFAULT_DB


def _build_scheduler(args, *, clock=None, memory=None, speaker=None) -> tuple[scheduler.Scheduler, scheduler.ScheduleStore, object]:
    from .config import JarvisConfig

    config_path = getattr(args, "config", None) or "config/jarvis.yaml"
    cfg = JarvisConfig.load(config_path, user_config=False)
    raw = cfg.raw
    store = scheduler.ScheduleStore(_schedule_db(args), clock=clock)
    clock = clock or scheduler.Clock()
    # Rebind the store clock (it was built before the Clock default above).
    if clock is not None:
        store.clock = clock
    scheduler.ensure_declared(store, raw)
    runner = scheduler.make_runner(config_path, clock=clock)
    outbox = (raw.get("schedules") or {}).get("outbox_dir") or scheduler.DEFAULT_OUTBOX
    sched = scheduler.Scheduler(
        store, runner, clock or scheduler.Clock(), memory=memory, outbox_dir=outbox, speaker=speaker,
        proactive=proactive.from_config(raw, banner=proactive.silent_banner(raw)),  # None while proactive.enabled is false; the scheduler delivers events
    )
    return sched, store, cfg


def _print_outcome(outcome: scheduler.RunOutcome) -> None:
    stamp = (outcome.finished_at or outcome.started_at or "")[:19].replace("T", " ")
    if outcome.status == "ok":
        preview = outcome.output.splitlines()[0][:160] if outcome.output else ""
        print(f"[{stamp}] {outcome.job.id}: ok ({outcome.duration_ms} ms) {preview}")
    elif outcome.status == "skipped":
        print(f"[{stamp}] {outcome.job.id}: skipped ({outcome.skipped_reason})")
    else:
        print(f"[{stamp}] {outcome.job.id}: FAILED ({outcome.duration_ms} ms) {outcome.error}")


def _cmd_schedule(args) -> int:
    try:
        if args.schedule_cmd == "list":
            store = scheduler.ScheduleStore(_schedule_db(args))
            jobs = store.list_jobs()
            if args.json:
                print(json.dumps([job.public_dict() for job in jobs], indent=2, ensure_ascii=False))
                return 0
            if not jobs:
                print("No jobs. Add one with: jarvis schedule add --name N --schedule 'every 30 minutes' --prompt '...'")
                return 0
            for job in jobs:
                state = "on" if job.enabled else "off"
                print(f"{job.id:<24} [{state}] {job.schedule:<22} next={job.next_run_at or '-':<25} runs={job.run_count} last={job.last_status or '-'}")
            return 0
        if args.schedule_cmd == "parse":
            return _cmd_schedule_parse(args)
        if args.schedule_cmd == "add":
            return _cmd_schedule_add(args)
        if args.schedule_cmd == "add-builtin":
            return _cmd_schedule_add_builtin(args)
        if args.schedule_cmd == "delete":
            store = scheduler.ScheduleStore(_schedule_db(args))
            gone = store.delete(args.job_id)
            if gone is None:
                print(f"error: unknown job {args.job_id!r}", file=sys.stderr)
                return 1
            print(f"deleted {gone[0].id} and its {len(gone[1])} history row(s)")
            return 0
        if args.schedule_cmd in ("run", "cancel", "enable"):
            store = scheduler.ScheduleStore(_schedule_db(args))
            if args.schedule_cmd == "run":
                outcome = _run_one(args, store)
                return 0 if outcome.status in ("ok", "skipped") else 1
            if args.schedule_cmd == "cancel":
                job = store.cancel(args.job_id)
                if job is None:
                    print(f"error: unknown job {args.job_id!r}", file=sys.stderr)
                    return 1
                print(f"cancelled {job.id} (kept in history; use `schedule enable` to resume)")
                return 0
            job = store.enable(args.job_id)
            if job is None:
                print(f"error: unknown job {args.job_id!r}", file=sys.stderr)
                return 1
            print(f"enabled {job.id}; next run {job.next_run_at or '-'}")
            return 0
        if args.schedule_cmd == "status":
            store = scheduler.ScheduleStore(_schedule_db(args))
            job = store.get(args.job_id)
            if job is None:
                print(f"error: unknown job {args.job_id!r}", file=sys.stderr)
                return 1
            if args.json:
                print(json.dumps({"job": job.to_dict(), "runs": [r.to_dict() for r in store.runs(args.job_id, args.runs)]}, indent=2, ensure_ascii=False))
                return 0
            print(f"{job.name} ({job.id}) - {'enabled' if job.enabled else 'cancelled'}")
            from . import schedule_parse

            print(f"  schedule: {job.schedule} - {schedule_parse.describe_schedule(job.schedule, tz=job.tz)}")
            print(f"  catch-up: {job.missed or 'run_once (legacy)'}   tries: {job.max_attempts}   retrying now: {job.attempts}")
            print(f"  next: {job.next_run_at or '-'}   last: {job.last_run_at or '-'} ({job.last_status or 'never'})")
            if job.last_error:
                print(f"  last error: {job.last_error}")
            print(f"  runs: {job.run_count}   channels: {', '.join(job.channels)}   runner: {job.runner}")
            for run in store.runs(args.job_id, args.runs):
                mark = "ok" if run.status == "ok" else run.status
                print(f"    - #{run.id} {mark} {run.started_at[:19]} ({run.duration_ms} ms) {run.output.splitlines()[0][:120] if run.output else run.error}")
            return 0
        if args.schedule_cmd == "daemon":
            return _cmd_schedule_daemon(args)
        print("error: unknown schedule command", file=sys.stderr)
        return 2
    except scheduler.ScheduleError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def _cmd_schedule_parse(args) -> int:
    """Show how a phrase is understood; saves nothing."""
    from . import schedule_parse

    result = schedule_parse.parse_when(args.when, lang=args.lang, tz=args.tz)
    if args.json:
        print(json.dumps({"ok": result.ok, "schedule": result.schedule, "echo": result.echo,
                          "assumptions": list(result.assumptions), "error": result.error}, ensure_ascii=False))
        return 0 if result.ok else 1
    if not result.ok:
        print(f"error: {result.error}", file=sys.stderr)
        return 1
    print(f"Understood: {result.echo}")
    print(f"Schedule:   {result.schedule}")
    for note in result.assumptions:
        print(f"Note: {note}")
    return 0


def _cmd_schedule_add(args) -> int:
    from . import schedule_parse

    schedule = args.schedule or ""
    assumptions: tuple[str, ...] = ()
    if args.when:
        if args.schedule:
            print("error: use --when or --schedule, not both", file=sys.stderr)
            return 2
        parsed = schedule_parse.parse_when(args.when, tz=args.tz)
        if not parsed.ok:
            print(f"error: {parsed.error}", file=sys.stderr)
            return 1
        schedule, assumptions = parsed.schedule, parsed.assumptions
        print(f"Understood: {parsed.echo}")
        for note in assumptions:
            print(f"Note: {note}")
        if args.preview:
            print("(preview only: nothing was saved)")
            return 0
        if not args.yes:
            if not sys.stdin.isatty():
                print("error: not saved. Check the line above, then run again with --yes (or use --preview).", file=sys.stderr)
                return 1
            if input("Save this schedule? [y/N] ").strip().lower() not in ("y", "yes"):
                print("not saved")
                return 0
    elif not schedule:
        print("error: give --when 'every weekday at 9' or --schedule 'daily 07:30'", file=sys.stderr)
        return 2
    job = scheduler.Job(
        id=args.id or args.name,
        name=args.name,
        prompt=args.prompt,
        schedule=schedule,
        enabled=not args.disabled,
        channels=tuple(c.strip() for c in args.channels.split(",") if c.strip()),
        runner=args.runner,
        model_profile=args.model_profile or "",
        tz=args.tz,
        missed=args.missed or scheduler.default_missed(args.runner),
        max_attempts=args.retries + 1,
        backoff_s=args.backoff,
    )
    store = scheduler.ScheduleStore(_schedule_db(args))
    saved = store.save(job)
    if args.json:
        print(json.dumps(saved.public_dict(), indent=2, ensure_ascii=False))
    else:
        print(f"added {saved.id} ({saved.schedule}, {saved.tz or 'UTC'}); next run {saved.next_run_at or '-'}")
        print("use `jarvis schedule daemon` to run it, `jarvis service preview` to start it at login, or `jarvis schedule run <id>` now")
    return 0


def _cmd_schedule_add_builtin(args) -> int:
    """Row 2405: add a job Jarvis ships with (for example the weekly 'tidy what I learned'). Off unless --enable."""
    known = scheduler.builtin_jobs()
    if args.list:
        for spec in known.values():
            print(f"{spec['id']:<24} {spec['schedule']:<14} {spec.get('name', '')}")
        return 0
    if not args.job_id:
        print("error: give a built-in job id (see: jarvis schedule add-builtin --list)", file=sys.stderr)
        return 2
    job = scheduler.builtin_job(args.job_id, enabled=args.enable)  # unknown id -> ScheduleError -> error line
    store = scheduler.ScheduleStore(_schedule_db(args))
    if store.get(job.id) is not None:
        print(f"{job.id} already exists; left as it is (turn it on with: jarvis schedule enable {job.id})")
        return 0
    saved = store.save(job)
    state = "enabled" if saved.enabled else "disabled (turn it on with: jarvis schedule enable " + saved.id + ")"
    print(f"added {saved.id} ({saved.schedule}), {state}")
    return 0


def _run_one(args, store: scheduler.ScheduleStore) -> scheduler.RunOutcome:
    from .config import JarvisConfig

    cfg = JarvisConfig.load(getattr(args, "config", None) or "config/jarvis.yaml", user_config=False)
    memory = None
    if (cfg.raw.get("memory") or {}).get("enabled"):
        from .memory import build_memory_service

        memory = build_memory_service(cfg.raw.get("memory") or {})
    clock = scheduler.Clock()
    store.clock = clock
    scheduler.ensure_declared(store, cfg.raw)
    job = store.get(args.job_id)
    outbox = (cfg.raw.get("schedules") or {}).get("outbox_dir") or scheduler.DEFAULT_OUTBOX
    speaker = _make_speaker(cfg, outbox) if (job and "tts" in job.channels) else None
    sched = scheduler.Scheduler(
        store, scheduler.make_runner(args.config or "config/jarvis.yaml", clock=clock),
        clock, memory=memory, outbox_dir=(cfg.raw.get("schedules") or {}).get("outbox_dir") or scheduler.DEFAULT_OUTBOX,
        speaker=speaker,
        proactive=proactive.from_config(cfg.raw, banner=proactive.silent_banner(cfg.raw)),
    )
    outcome = sched.run_job(args.job_id, manual=True)
    _print_outcome(outcome)
    return outcome


def _make_speaker(cfg, outbox: str | Path | None = None) -> Callable[[str], None] | None:
    """Speak by writing a wav to the outbox (no audio device required)."""
    try:
        from .io import write_wav
        from .stages import build_tts

        tts = build_tts(cfg)
        outbox = Path(outbox or scheduler.DEFAULT_OUTBOX).expanduser()
        outbox.mkdir(parents=True, exist_ok=True)
        state = {"tts": None}

        def speak(text: str) -> None:
            if state["tts"] is None:
                state["tts"] = tts
            clip = state["tts"].synthesize(text)
            path = outbox / f"tts-{abs(hash(text)) % 10**12}.wav"
            write_wav(path, clip)
            print(f"spoken: {path}")

        return speak
    except Exception as exc:  # noqa: BLE001 - TTS is optional; log and continue
        print(f"warning: TTS unavailable ({type(exc).__name__}: {exc}); tts channels will skip", file=sys.stderr)
        return None


def _cmd_schedule_daemon(args) -> int:
    from .config import JarvisConfig

    clock = scheduler.Clock()
    cfg = JarvisConfig.load(args.config, user_config=False)
    raw = cfg.raw
    store = scheduler.ScheduleStore(_schedule_db(args), clock=clock)
    scheduler.ensure_declared(store, raw)
    memory = None
    if (raw.get("memory") or {}).get("enabled"):
        from .memory import build_memory_service

        memory = build_memory_service(raw.get("memory") or {})
    speaker = _make_speaker(cfg) if "tts" in _all_channels(store) else None
    from .basics import strict_bool

    triggers = strict_bool(((raw.get("schedules") or {}).get("triggers") or {}).get("enabled", False))
    sched = scheduler.Scheduler(
        store, scheduler.make_runner(args.config, clock=clock), clock,
        memory=memory,
        outbox_dir=(raw.get("schedules") or {}).get("outbox_dir") or scheduler.DEFAULT_OUTBOX,
        speaker=speaker,
        triggers_enabled=triggers,
        proactive=proactive.from_config(raw, banner=proactive.silent_banner(raw)),
    )
    print(f"scheduler: {store.path} ({len(store.list_jobs())} job(s)); Ctrl-C to stop", file=sys.stderr)

    def idle() -> float | None:
        return scheduler.system_idle_seconds() if triggers else None

    started = sched.run_startup()
    for outcome in started:
        _print_outcome(outcome)
    if args.once:
        outcomes = started + sched.tick(idle_seconds=idle())
        for outcome in outcomes[len(started):]:
            _print_outcome(outcome)
        return 0 if all(o.status != "failed" for o in outcomes) else 1
    try:
        while True:
            outcomes = sched.tick(idle_seconds=idle())
            for outcome in outcomes:
                _print_outcome(outcome)
            time.sleep(max(1.0, float(args.interval)))
    except KeyboardInterrupt:
        print("scheduler: stopped", file=sys.stderr)
        return 0


def _all_channels(store: scheduler.ScheduleStore) -> set[str]:
    return {channel for job in store.list_jobs() for channel in job.channels}


# ---------------------------------------------------------------------------
# local-first eval
# ---------------------------------------------------------------------------


def _eval_personal(args, suite, agent, pricing, energy) -> int:
    """`jarvis eval --personal`: my checks (from Chat thumbs) plus the suite, compared with the last run."""
    from .feedback import DEFAULT_DB, FeedbackStore

    from .heard import MisheardLog

    store = FeedbackStore(args.feedback_db or DEFAULT_DB)
    # corrections typed in "What I heard" (opt-in log): reading the file is harmless, rows only exist if it was on
    misheard = MisheardLog(enabled=True)
    history = None if args.no_history else (args.history or agent_eval.DEFAULT_HISTORY)
    run = agent_eval.run_personal(
        store, suite, agent, history_path=history, agent_name=args.agent,
        pricing=pricing, energy=energy, misheard=misheard,
    )
    if args.out:
        agent_eval.write_report(run.report, args.out)
    if args.json:
        print(json.dumps(run.to_dict(), indent=2, ensure_ascii=False))
    else:
        print(agent_eval.render_personal(run))
    if args.fail_under is not None and run.report.accuracy < args.fail_under:
        return 1
    return 0


def _cmd_eval(args) -> int:
    try:
        tasks = agent_eval.load_tasks(args.tasks)
        if args.limit:
            tasks = tasks[: args.limit]
        agent = agent_eval.load_agent(args.agent)
        if args.pricing_source:
            pricing_source = args.pricing_source
        elif args.input_price_per_1k or args.output_price_per_1k:
            pricing_source = "CLI flags"
        else:
            pricing_source = "unset (local models cost $0 in this harness)"
        pricing = agent_eval.Pricing(
            input_per_1k_usd=args.input_price_per_1k,
            output_per_1k_usd=args.output_price_per_1k,
            source=pricing_source,
        )
        energy = agent_eval.EnergyModel(
            params=args.params, joules_per_flop=args.j_per_flop
        )
        if getattr(args, "personal", False):
            return _eval_personal(args, tasks, agent, pricing, energy)
        report = agent_eval.run_eval(
            tasks,
            agent,
            tasks_file=args.tasks,
            agent_name=args.agent,
            pricing=pricing,
            energy=energy,
        )
        payload = report.to_dict()
        if args.out:
            agent_eval.write_report(report, args.out)
            if not args.json:
                print(f"wrote {args.out}")
        if args.json:
            print(json.dumps(payload, indent=2, ensure_ascii=False))
        else:
            print(agent_eval.render_text(report))
        if args.fail_under is not None and report.accuracy < args.fail_under:
            return 1
        return 0
    except (agent_eval.EvalError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1



def register(sub: argparse._SubParsersAction) -> None:
    """Add the skills/presets/init/schedule/eval commands to the CLI parser."""
    skills_parser = sub.add_parser("skills", help="Agent Skills catalog: list/show/install/sync/import/enable/disable/use")
    skills_sub = skills_parser.add_subparsers(dest="skills_cmd", required=True)
    skills_list = skills_sub.add_parser("list", help="list installed skills")
    skills_list.add_argument("--dir", default=None, help="skills root (default $JARVIS_SKILLS_DIR or ~/.jarvis/skills)")
    skills_list.add_argument("--search", default=None, help="only skills matching this text")
    skills_list.add_argument("--json", action="store_true")
    skills_list.add_argument("--config", default=None, help="config file for requires: config keys (default config/jarvis.yaml)")
    skills_show = skills_sub.add_parser("show", help="show one skill's frontmatter/instructions")
    skills_show.add_argument("name")
    skills_show.add_argument("--dir", default=None)
    skills_show.add_argument("--json", action="store_true")
    skills_show.add_argument("--config", default=None)
    skills_install = skills_sub.add_parser("install", help="install skills from a local dir or git URL")
    skills_install.add_argument("source")
    skills_install.add_argument("--dir", default=None, help="destination skills root")
    skills_install.add_argument("--conflict", choices=["skip", "overwrite", "fail"], default="skip")
    skills_install.add_argument("--json", action="store_true")
    skills_import = skills_sub.add_parser(
        "import",
        help="safely import third-party skills (folder, .zip, allowlisted https zip, hermes:<name>, openclaw:<owner>/<name>); they start disabled",
    )
    skills_import.add_argument("source")
    skills_import.add_argument("--dir", default=None)
    skills_import.add_argument("--dry-run", action="store_true", help="scan and report only; write nothing")
    skills_import.add_argument("--accept-risk", action="store_true", help="allow medium/high risk skills (read the report first)")
    skills_import.add_argument("--conflict", choices=["skip", "overwrite", "fail"], default="skip")
    skills_import.add_argument("--config", default=None, help="config file (skills.import_allowed_hosts, skills.sources)")
    skills_import.add_argument("--json", action="store_true")
    skills_enable = skills_sub.add_parser("enable", help="enable an imported skill (refused when it needs something or changed)")
    skills_enable.add_argument("name")
    skills_enable.add_argument("--dir", default=None)
    skills_enable.add_argument("--allow-scripts", action="store_true", help="also let the agent run this skill's scripts")
    skills_enable.add_argument("--config", default=None)
    skills_disable = skills_sub.add_parser("disable", help="hide a skill from the agent without deleting it")
    skills_disable.add_argument("name")
    skills_disable.add_argument("--dir", default=None)
    skills_sync = skills_sub.add_parser("sync", help="make the skills root match a source tree")
    skills_sync.add_argument("source")
    skills_sync.add_argument("--dir", default=None)
    skills_sync.add_argument("--prune", action="store_true", help="remove local skills missing from the source")
    skills_sync.add_argument("--conflict", choices=["skip", "overwrite", "fail"], default="overwrite")
    skills_sync.add_argument("--json", action="store_true")
    skills_use = skills_sub.add_parser("use", help="print a skill's instructions or run its script")
    skills_use.add_argument("name")
    skills_use.add_argument("--dir", default=None)
    skills_use.add_argument("--script", default=None, help="script path inside the skill to run")
    skills_use.add_argument("--args", nargs="*", default=[], help="arguments for the script")
    skills_use.add_argument("--timeout", type=float, default=60.0)
    skills_use.add_argument("--config", default=None)

    presets_parser = sub.add_parser("presets", help="list/show starter configs")
    presets_sub = presets_parser.add_subparsers(dest="presets_cmd", required=True)
    presets_list = presets_sub.add_parser("list", help="list presets")
    presets_list.add_argument("--json", action="store_true")
    presets_show = presets_sub.add_parser("show", help="show one preset")
    presets_show.add_argument("name")
    presets_show.add_argument("--json", action="store_true")

    init = sub.add_parser("init", help="create a config from a starter preset")
    init.add_argument("--preset", required=True, help="preset name (see `jarvis presets list`)")
    init.add_argument("--out", default=None, help="output path (default config/presets/<preset>.yaml)")
    init.add_argument("--base", default=".", help="base dir for the default output path")
    init.add_argument("--force", action="store_true", help="overwrite an existing file")
    init.add_argument("--json", action="store_true")

    schedule = sub.add_parser("schedule", help="scheduled/continuous jobs (persistent SQLite state)")
    schedule_sub = schedule.add_subparsers(dest="schedule_cmd", required=True)
    schedule_list = schedule_sub.add_parser("list", help="list jobs")
    schedule_list.add_argument("--db", default=None)
    schedule_list.add_argument("--json", action="store_true")
    schedule_add = schedule_sub.add_parser("add", help="add a job")
    schedule_add.add_argument("--name", required=True)
    schedule_add.add_argument("--schedule", default=None, help="cron, 'every N minutes', or 'daily HH:MM'")
    schedule_add.add_argument("--when", default=None, help="plain words: 'every weekday at 9', 'roz subah 8 baje'")
    schedule_add.add_argument("--preview", action="store_true", help="with --when: show how it is understood, save nothing")
    schedule_add.add_argument("--yes", action="store_true", help="with --when: save without asking")
    schedule_add.add_argument("--tz", default="local", help="time zone: 'local' (this Mac, default), 'UTC' or e.g. Asia/Kolkata")
    schedule_add.add_argument("--missed", default=None, help="slots missed while down: skip | run_once | run_all:3 (default: run_once for digest, else skip)")
    schedule_add.add_argument("--retries", type=int, default=2, help="extra tries after a failure (default 2, back-off doubles)")
    schedule_add.add_argument("--backoff", type=int, default=60, help="seconds before the first retry (default 60)")
    schedule_add.add_argument("--prompt", required=True)
    schedule_add.add_argument("--channels", default="console", help="comma-separated: console,file,memory,tts")
    schedule_add.add_argument("--runner", choices=["llm", "digest"], default="llm")
    schedule_add.add_argument("--model-profile", default=None)
    schedule_add.add_argument("--id", default=None)
    schedule_add.add_argument("--disabled", action="store_true")
    schedule_add.add_argument("--db", default=None)
    schedule_add.add_argument("--config", default="config/jarvis.yaml")
    schedule_add.add_argument("--json", action="store_true")
    schedule_builtin = schedule_sub.add_parser("add-builtin", help="add a job Jarvis ships with (disabled unless --enable)")
    schedule_builtin.add_argument("job_id", nargs="?", default=None)
    schedule_builtin.add_argument("--list", action="store_true", help="show the built-in jobs")
    schedule_builtin.add_argument("--enable", action="store_true", help="save it switched on (default: off)")
    schedule_builtin.add_argument("--db", default=None)
    schedule_parse_cmd = schedule_sub.add_parser("parse", help="show how a phrase like 'every weekday at 9' is understood")
    schedule_parse_cmd.add_argument("when")
    schedule_parse_cmd.add_argument("--lang", choices=["en", "hi_en"], default="en")
    schedule_parse_cmd.add_argument("--tz", default="local")
    schedule_parse_cmd.add_argument("--json", action="store_true")
    schedule_delete = schedule_sub.add_parser("delete", help="delete a job and its history")
    schedule_delete.add_argument("job_id")
    schedule_delete.add_argument("--db", default=None)
    schedule_run = schedule_sub.add_parser("run", help="run one job now")
    schedule_run.add_argument("job_id")
    schedule_run.add_argument("--db", default=None)
    schedule_run.add_argument("--config", default="config/jarvis.yaml")
    schedule_cancel = schedule_sub.add_parser("cancel", help="disable a job (keeps history)")
    schedule_cancel.add_argument("job_id")
    schedule_cancel.add_argument("--db", default=None)
    schedule_enable = schedule_sub.add_parser("enable", help="re-enable a job")
    schedule_enable.add_argument("job_id")
    schedule_enable.add_argument("--db", default=None)
    schedule_status = schedule_sub.add_parser("status", help="job state + recent runs")
    schedule_status.add_argument("job_id")
    schedule_status.add_argument("--db", default=None)
    schedule_status.add_argument("--runs", type=int, default=10)
    schedule_status.add_argument("--config", default="config/jarvis.yaml")
    schedule_status.add_argument("--json", action="store_true")
    schedule_daemon = schedule_sub.add_parser("daemon", help="run the scheduler loop (or --once for one tick)")
    schedule_daemon.add_argument("--config", default="config/jarvis.yaml")
    schedule_daemon.add_argument("--db", default=None)
    schedule_daemon.add_argument("--interval", type=float, default=30.0, help="seconds between ticks")
    schedule_daemon.add_argument("--once", action="store_true", help="run one tick and exit")

    eval_parser = sub.add_parser("eval", help="local-first eval: accuracy + latency + cost + energy/FLOPs")
    eval_parser.add_argument("--tasks", default=str(agent_eval.DEFAULT_TASKS), help="tasks YAML (default: synthetic benchmark)")
    eval_parser.add_argument("--agent", default="fake", help="fake or module:<module>:<callable>")
    eval_parser.add_argument("--out", default=None, help="write JSON report here")
    eval_parser.add_argument("--json", action="store_true", help="machine-readable report on stdout")
    eval_parser.add_argument("--input-price-per-1k", type=float, default=0.0)
    eval_parser.add_argument("--output-price-per-1k", type=float, default=0.0)
    eval_parser.add_argument("--pricing-source", default=None)
    eval_parser.add_argument("--params", type=float, default=agent_eval.DEFAULT_PARAMS)
    eval_parser.add_argument("--j-per-flop", type=float, default=agent_eval.DEFAULT_JOULES_PER_FLOP)
    eval_parser.add_argument("--limit", type=int, default=None)
    eval_parser.add_argument("--fail-under", type=float, default=None, help="exit 1 when accuracy is below this")
    eval_parser.add_argument("--personal", action="store_true",
                             help="run my checks (turns added in Chat) plus the suite; compare with the last run")
    eval_parser.add_argument("--feedback-db", default=None, help="feedback database (default ~/.jarvis/feedback.db)")
    eval_parser.add_argument("--history", default=None, help="run history file (default ~/.jarvis/eval_history.jsonl)")
    eval_parser.add_argument("--no-history", action="store_true", help="with --personal: do not record this run")


def run(args: argparse.Namespace) -> int:
    """Dispatch an already-parsed platform command."""
    handlers = {
        "skills": _cmd_skills,
        "presets": _cmd_presets,
        "init": _cmd_init,
        "schedule": _cmd_schedule,
        "eval": _cmd_eval,
    }
    return handlers[args.cmd](args)
