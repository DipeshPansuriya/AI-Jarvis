"""Saved routines: capture from a finished turn, replay without the LLM (P3-14, C-FF-10).

No real HOME, no Keychain, no network: paths are temp, the scheduler clock is
fake, and the only tools a routine may replay are local ones.
"""

import json
from datetime import datetime, timezone

import pytest
import yaml

from jarvis import routines
from jarvis.scheduler import (
    FakeClock,
    Job,
    ScheduleError,
    Scheduler,
    ScheduleStore,
    make_runner,
)
from jarvis.tools import ToolRegistry, ToolSpec

FIXED = datetime(2026, 3, 1, 9, 0, tzinfo=timezone.utc)


def raw_cfg(tmp_path, *, enabled=True, sandbox="sandbox"):
    return {
        "learning_loop": {"routines": {"enabled": enabled, "db": str(tmp_path / "routines.db")}},
        "tools": {"enabled": True, "sandbox_dir": str(tmp_path / sandbox),
                  "reminders_db": str(tmp_path / "reminders.db")},
        "memory": {"enabled": False},
    }


def card(name, ok=True, result="ok"):
    return {"name": name, "args_summary": "", "result_summary": result, "ok": ok}


def call(name, **arguments):
    return {"name": name, "arguments": arguments}


TURN_STEPS = [
    call("file_write", path="notes.txt", content="hello from a routine"),
    call("file_read", path="notes.txt"),
]
TURN_CARDS = [card("file_write", result="wrote 22 bytes to notes.txt"), card("file_read", result="hello")]


def stored_routine(tmp_path, raw, *, name="Morning notes", cards=None, calls=None):
    routine = routines.build_routine(cards or TURN_CARDS, calls or TURN_STEPS, name=name, clock=lambda: FIXED)
    routines.RoutineStore(raw["learning_loop"]["routines"]["db"]).save(routine)
    return routine


# -- capture rules -------------------------------------------------------------------------------------


def test_capture_keeps_steps_and_provenance(tmp_path):
    routine = routines.build_routine(TURN_CARDS, TURN_STEPS, name="  Morning   notes ", clock=lambda: FIXED)
    assert routine.name == "Morning notes"
    assert [step.tool for step in routine.steps] == ["file_write", "file_read"]
    assert routine.steps[0].arguments["path"] == "notes.txt"
    assert routine.created_at.startswith("2026-03-01T09:00")
    assert routine.id.startswith("rt-")


def test_capture_refuses_a_failed_or_unconfirmed_turn():
    with pytest.raises(routines.RoutineError):
        routines.build_routine([card("file_read", ok=False)], [call("file_read", path="a")], name="x")
    with pytest.raises(routines.RoutineError):
        routines.build_routine(
            [card("file_read", result="needs explicit user confirmation; nothing was run")],
            [call("file_read", path="a")], name="x",
        )
    with pytest.raises(routines.RoutineError):
        routines.build_routine([], [], name="x")


def test_capture_refuses_tools_that_need_a_person(tmp_path):
    for tool in ("control_volume_set", "control_sleep", "add_schedule", "send_email", "mcp_call"):
        with pytest.raises(routines.RoutineError) as err:
            routines.build_routine([card(tool)], [call(tool, level=5)], name="x")
        assert "cannot be replayed" in str(err.value)


def test_capture_refuses_secret_values_and_secret_argument_names():
    with pytest.raises(routines.RoutineError) as err:
        routines.build_routine([card("file_write")], [call("file_write", path="a", content="password is hunter2")],
                               name="x")
    assert "hunter2" not in str(err.value)  # the message never repeats the value
    with pytest.raises(routines.RoutineError):
        routines.build_routine([card("file_write")], [call("file_write", path="a", api_key="abc123")], name="x")


def test_capture_refuses_too_many_steps():
    calls = [call("file_list") for _ in range(13)]
    cards = [card("file_list") for _ in range(13)]
    with pytest.raises(routines.RoutineError) as err:
        routines.build_routine(cards, calls, name="x", max_steps=12)
    assert "at most 12" in str(err.value)


def test_flag_off_refuses_save_and_replay(tmp_path):
    raw = raw_cfg(tmp_path, enabled=False)
    with pytest.raises(routines.RoutineError) as err:
        routines.save_from_turn(TURN_CARDS, TURN_STEPS, name="x", raw=raw)
    assert "routines are off" in str(err.value)
    with pytest.raises(routines.RoutineError):
        routines.run_routine("rt-whatever", raw)


# -- replay --------------------------------------------------------------------------------------------


def _registry(handlers):
    registry = ToolRegistry()
    for name, result in handlers.items():
        registry.register(ToolSpec(name, "fake", {"type": "object", "properties": {}}, lambda r=result: r))
    return registry


def test_replay_runs_steps_in_order_with_no_model(tmp_path):
    seen = []

    def first():
        seen.append("first")
        return "one"

    def second():
        seen.append("second")
        return "two"

    registry = ToolRegistry()
    registry.register(ToolSpec("file_list", "fake", {"type": "object", "properties": {}}, first))
    registry.register(ToolSpec("current_datetime", "fake", {"type": "object", "properties": {}}, second))
    routine = routines.build_routine([card("file_list"), card("current_datetime")],
                                     [call("file_list"), call("current_datetime")], name="x")
    result = routines.replay(routine, registry)
    assert result.status == "ok" and result.ran == 2
    assert seen == ["first", "second"]
    assert "ran 2 of 2" in result.summary


def test_replay_stops_at_the_first_error():
    registry = _registry({"file_list": "ok", "file_read": "error: file_read failed: not a file"})
    routine = routines.build_routine([card("file_list"), card("file_read")],
                                     [call("file_list"), call("file_read", path="missing")], name="x")
    result = routines.replay(routine, registry)
    assert result.status == "failed" and result.ran == 1 and "step 2" in result.summary


def test_replay_refuses_a_hand_edited_routine_with_a_secret(tmp_path):
    routine = routines.Routine(id="rt-edited", name="edited", created_at=FIXED.isoformat(),
                               steps=[routines.Step("file_write", {"path": "a", "content": "token: abc123xyz"})])
    result = routines.replay(routine, _registry({"file_write": "wrote"}))
    assert result.status == "refused"
    assert "abc123xyz" not in result.summary


def test_replay_refuses_a_tool_that_is_not_in_the_allowlist():
    routine = routines.Routine(id="rt-x", name="x", created_at=FIXED.isoformat(),
                               steps=[routines.Step("control_sleep", {})])
    result = routines.replay(routine, _registry({"control_sleep": "slept"}))
    assert result.status == "refused" and "cannot be replayed" in result.summary


def test_run_routine_uses_sandbox_and_records_the_run(tmp_path):
    raw = raw_cfg(tmp_path)
    routine = stored_routine(tmp_path, raw)
    result = routines.run_routine(routine.id, raw)
    assert result.status == "ok" and result.ran == 2
    written = tmp_path / "sandbox" / "notes.txt"
    assert written.read_text() == "hello from a routine"
    saved = routines.RoutineStore(raw["learning_loop"]["routines"]["db"]).get(routine.id)
    assert saved is not None
    assert saved.run_count == 1 and saved.last_status == "ok"


# -- scheduler wiring ----------------------------------------------------------------------------------


def _write_config(tmp_path, raw):
    path = tmp_path / "jarvis.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_make_job_is_a_routine_runner_job_and_the_store_accepts_it(tmp_path, monkeypatch):
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(tmp_path / "no-user.yaml"))
    raw = raw_cfg(tmp_path)
    routine = stored_routine(tmp_path, raw)
    job = routines.make_job(routine, "every 30 minutes", raw)
    assert job.runner == "routine" and job.prompt == routine.id
    assert job.id == f"routine-{routine.id}"
    store = ScheduleStore(tmp_path / "sched.db", clock=FakeClock(FIXED))
    assert store.save(job).runner == "routine"


def test_a_model_made_job_can_never_be_a_routine(tmp_path):
    store = ScheduleStore(tmp_path / "sched.db", clock=FakeClock(FIXED))
    with pytest.raises(ScheduleError) as err:
        store.save(Job(id="m", name="m", prompt="rt-abc", schedule="every 1 hour",
                       runner="routine", source="model"))
    assert "only run the local model" in str(err.value)


def test_a_routine_job_id_must_be_a_plain_id(tmp_path):
    store = ScheduleStore(tmp_path / "sched.db", clock=FakeClock(FIXED))
    with pytest.raises(ScheduleError):
        store.save(Job(id="bad", name="bad", prompt="../../etc/passwd", schedule="every 1 hour",
                       runner="routine"))


def test_scheduler_replays_a_routine_without_the_llm(tmp_path, monkeypatch):
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(tmp_path / "no-user.yaml"))
    raw = raw_cfg(tmp_path)
    routine = stored_routine(tmp_path, raw)
    config_path = _write_config(tmp_path, raw)
    clock = FakeClock(FIXED)
    store = ScheduleStore(tmp_path / "sched.db", clock=clock)
    job = store.save(routines.make_job(routine, "every 30 minutes", raw))
    scheduler = Scheduler(store, make_runner(config_path, clock=clock), clock, outbox_dir=tmp_path / "out")

    outcome = scheduler.run_job(job.id)

    assert outcome.status == "ok", outcome.error
    assert "ran 2 of 2 steps" in outcome.output
    assert (tmp_path / "sandbox" / "notes.txt").read_text() == "hello from a routine"
    history = store.runs(job.id)
    assert history[0].status == "ok"


def test_scheduler_records_a_failed_replay_as_failed(tmp_path, monkeypatch):
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(tmp_path / "no-user.yaml"))
    raw = raw_cfg(tmp_path)
    # A file the sandbox does not hold: file_read answers "error: ...", so the run stops.
    routine = stored_routine(
        tmp_path, raw, name="missing",
        cards=[card("file_read")], calls=[call("file_read", path="missing.txt")],
    )
    config_path = _write_config(tmp_path, raw)
    clock = FakeClock(FIXED)
    store = ScheduleStore(tmp_path / "sched.db", clock=clock)
    job = store.save(routines.make_job(routine, "every 30 minutes", raw))
    scheduler = Scheduler(store, make_runner(config_path, clock=clock), clock, outbox_dir=tmp_path / "out")

    outcome = scheduler.run_job(job.id)

    assert outcome.status == "failed"
    assert "stopped at step 1" in outcome.error
    assert store.runs(job.id)[0].status == "failed"


def test_routine_flag_off_still_lists_but_refuses_to_schedule(tmp_path):
    raw = raw_cfg(tmp_path, enabled=False)
    with pytest.raises(routines.RoutineError):
        routines.make_job(routines.Routine("rt-x", "x", [], FIXED.isoformat()), "every 1 hour", raw)


def test_routine_round_trips_through_the_store(tmp_path):
    raw = raw_cfg(tmp_path)
    routine = stored_routine(tmp_path, raw)
    store = routines.RoutineStore(raw["learning_loop"]["routines"]["db"])
    loaded = store.get(routine.id)
    assert loaded is not None
    assert loaded.to_dict() == routine.to_dict()
    assert json.loads(json.dumps(loaded.to_dict()))["steps"][0]["tool"] == "file_write"
    assert [r.id for r in store.routines()] == [routine.id]
    got = store.delete(routine.id)
    assert got is True and store.get(routine.id) is None
