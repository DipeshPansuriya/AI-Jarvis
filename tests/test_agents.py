"""Tests for background agents: checkpoints, cancel, resume, listing (no model)."""

import json
import sqlite3
import threading
import time
from pathlib import Path

import pytest

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jarvis.agents import (  # noqa: E402
    BackgroundAgentManager,
    EchoRunner,
    LLMRunner,
)


def wait_status(manager: BackgroundAgentManager, task_id: str, wanted: set[str], timeout=5.0):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = manager.status(task_id)
        if last and last["status"] in wanted:
            return last
        time.sleep(0.02)
    raise AssertionError(f"task {task_id} did not reach {wanted}; last={last}")


def test_echo_runner_completes_and_persists_result(tmp_path):
    db = tmp_path / "agents.db"
    manager = BackgroundAgentManager(db)
    try:
        task_id = manager.submit("do the thing", name="demo", steps=3)
        # submit returns before the conversation/worker finishes.
        final = wait_status(manager, task_id, {"completed"})
        assert final["completed_steps"] == 3
        assert final["result"]["step"] == 3
        assert final["error"] is None
        summaries = manager.list_tasks()
        assert summaries[0]["id"] == task_id
        assert summaries[0]["status"] == "completed"
        assert summaries[0]["completed_steps"] == 3
    finally:
        manager.close()


def test_checkpoint_is_written_after_each_step(tmp_path):
    db = tmp_path / "agents.db"
    calls: list[int] = []
    lock = threading.Lock()

    def runner(prompt, completed_step, checkpoint):
        with lock:
            calls.append(completed_step + 1)
        time.sleep(0.05)
        return {"step": completed_step + 1, "ok": True}

    manager = BackgroundAgentManager(db, runner)
    try:
        task_id = manager.submit("long task", steps=6)
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            snapshot = manager.status(task_id)
            if snapshot and snapshot["completed_steps"] >= 2:
                break
            time.sleep(0.01)
        snapshot = manager.status(task_id)
        assert snapshot["completed_steps"] >= 2
        # The checkpoint on disk (not just memory) shows the progress.
        raw = sqlite3.connect(db).execute(
            "SELECT checkpoint FROM agent_tasks WHERE id = ?", (task_id,)
        ).fetchone()[0]
        assert json.loads(raw)["step"] == snapshot["completed_steps"]
        assert json.loads(raw)["data"]["last"]["ok"] is True
        manager.cancel(task_id)
        wait_status(manager, task_id, {"cancelled"}, timeout=3)
    finally:
        manager.close()


def test_cancel_stops_at_step_boundary(tmp_path):
    db = tmp_path / "agents.db"
    calls: list[int] = []
    lock = threading.Lock()

    def runner(prompt, completed_step, checkpoint):
        with lock:
            calls.append(completed_step + 1)
        time.sleep(0.2)
        return {"step": completed_step + 1}

    manager = BackgroundAgentManager(db, runner)
    try:
        task_id = manager.submit("cancel me", steps=20)
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            snapshot = manager.status(task_id)
            if snapshot and snapshot["completed_steps"] >= 2:
                break
            time.sleep(0.01)
        assert manager.cancel(task_id) is True
        final = wait_status(manager, task_id, {"cancelled"})
        assert final["completed_steps"] < 20
        assert len(calls) < 20
        # Cancelling a finished task is a no-op returning False.
        assert manager.cancel(task_id) is False
    finally:
        manager.close()


def test_resume_after_restart_contains_checkpoints(tmp_path):
    db = tmp_path / "agents.db"
    calls: list[int] = []
    lock = threading.Lock()
    state = {"failed": False}

    def flaky(prompt, completed_step, checkpoint):
        with lock:
            calls.append(completed_step + 1)
        if completed_step + 1 == 2 and not state["failed"]:
            state["failed"] = True
            raise RuntimeError("model exploded mid-task")
        return {"step": completed_step + 1, "ok": True}

    first = BackgroundAgentManager(db, flaky)
    try:
        task_id = first.submit("recover me", steps=4)
        failed = wait_status(first, task_id, {"failed"})
        assert failed["completed_steps"] == 1
        assert "model exploded" in failed["error"]
        # Checkpoint says step 1; the failed step 2 was not completed.
        raw = sqlite3.connect(db).execute(
            "SELECT checkpoint, status FROM agent_tasks WHERE id = ?", (task_id,)
        ).fetchone()
        assert json.loads(raw[0])["step"] == 1
        assert raw[1] == "failed"
    finally:
        first.close()

    second = BackgroundAgentManager(db, flaky, auto_resume=False)
    try:
        assert second.resume(task_id) == task_id
        final = wait_status(second, task_id, {"completed"})
        assert final["completed_steps"] == 4
        # Step 2 is retried once, then 3 and 4 run; no step is skipped.
        assert sorted(calls) == [1, 2, 2, 3, 4]
    finally:
        second.close()


def test_resume_all_resumes_stale_running_task(tmp_path):
    db = tmp_path / "agents.db"
    schema_manager = BackgroundAgentManager(db, auto_resume=False)
    task_id = "manual-running-0001"
    try:
        with sqlite3.connect(db) as conn:
            conn.execute(
                "INSERT INTO agent_tasks (id, name, prompt, status, total_steps, checkpoint, "
                "result, error, created_at, updated_at, finished_at) "
                "VALUES (?, 'stale', 'do it', 'running', 3, "
                "'{\"step\": 1, \"data\": {}}', NULL, NULL, "
                "'2026-01-01T00:00:00', '2026-01-01T00:00:00', NULL)",
                (task_id,),
            )
    finally:
        schema_manager.close()

    manager = BackgroundAgentManager(db, auto_resume=False)
    try:
        assert task_id in manager.resume_all()
        final = wait_status(manager, task_id, {"completed"})
        assert final["completed_steps"] == 3
    finally:
        manager.close()


def test_resume_completed_task_is_rejected(tmp_path):
    manager = BackgroundAgentManager(tmp_path / "agents.db")
    try:
        task_id = manager.submit("done", steps=1)
        wait_status(manager, task_id, {"completed"})
        with pytest.raises(Exception):
            manager.resume(task_id)
    finally:
        manager.close()


def test_resume_all_picks_up_pending_task_on_startup(tmp_path):
    db = tmp_path / "agents.db"
    schema_manager = BackgroundAgentManager(db, auto_resume=False)
    task_id = "manual-pending-0001"
    try:
        with sqlite3.connect(db) as conn:
            conn.execute(
                "INSERT INTO agent_tasks (id, name, prompt, status, total_steps, checkpoint, "
                "result, error, created_at, updated_at, finished_at) "
                "VALUES (?, 'queued', 'do it', 'pending', 2, '{}', NULL, NULL, "
                "'2026-01-01T00:00:00', '2026-01-01T00:00:00', NULL)",
                (task_id,),
            )
    finally:
        schema_manager.close()

    second = BackgroundAgentManager(db, auto_resume=False)
    try:
        assert task_id in second.resume_all()
        final = wait_status(second, task_id, {"completed"})
        assert final["completed_steps"] == 2
    finally:
        second.close()


def test_llm_runner_stores_text_and_resume_does_not_repeat_it(tmp_path):
    db = tmp_path / "agents.db"
    calls: list[str] = []

    def complete(prompt, context):
        calls.append(prompt)
        return f"answer for step {context['completed_step'] + 1}"

    # A previous process died after step 1; the checkpoint is on disk.
    schema_manager = BackgroundAgentManager(db, auto_resume=False)
    try:
        with sqlite3.connect(db) as conn:
            conn.execute(
                "INSERT INTO agent_tasks (id, name, prompt, status, total_steps, checkpoint, "
                "result, error, created_at, updated_at, finished_at) "
                "VALUES ('llm-failed-0001', 'research', 'research it', 'failed', 3, "
                "'{\"step\": 1, \"data\": {}}', NULL, 'simulated crash', "
                "'2026-01-01T00:00:00', '2026-01-01T00:00:00', '2026-01-01T00:00:01')"
            )
    finally:
        schema_manager.close()

    second = BackgroundAgentManager(db, LLMRunner(complete), auto_resume=False)
    try:
        second.resume("llm-failed-0001")
        final = wait_status(second, "llm-failed-0001", {"completed"})
        assert final["completed_steps"] == 3
        # Steps 2 and 3 only; step 1 is not repeated.
        assert len(calls) == 2
    finally:
        second.close()


def test_callable_runner_is_adapted(tmp_path):
    manager = BackgroundAgentManager(
        tmp_path / "agents.db", lambda prompt, step, checkpoint: {"step": step + 1}
    )
    try:
        task_id = manager.submit("x", steps=2)
        final = wait_status(manager, task_id, {"completed"})
        assert final["result"]["step"] == 2
    finally:
        manager.close()


def test_invalid_task_is_rejected(tmp_path):
    manager = BackgroundAgentManager(tmp_path / "agents.db")
    try:
        with pytest.raises(ValueError):
            manager.submit("")
        with pytest.raises(ValueError):
            manager.submit("x", steps=0)
        with pytest.raises(Exception):
            manager.resume("does-not-exist")
    finally:
        manager.close()


def test_echo_runner_is_the_default_and_is_deterministic(tmp_path):
    manager = BackgroundAgentManager(tmp_path / "agents.db")
    try:
        task_id = manager.submit("same prompt", steps=2)
        final = wait_status(manager, task_id, {"completed"})
        assert final["result"]["last"]["note"] == "echo step 2"
    finally:
        manager.close()