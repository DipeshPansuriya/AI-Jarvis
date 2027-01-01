"""Background agents: tasks that run without the conversation and survive restart.

A background agent is a named, persisted task with N steps. The manager runs
each task on a daemon thread, writing a checkpoint (JSON) to SQLite after every
step. Because the checkpoint is on disk:

* ``list`` / ``status`` work while the task runs and after it finishes;
* ``cancel`` asks the worker to stop at the next step boundary (a running step
  is not killed mid-flight; it finishes and the task stops before the next);
* a new manager instance on the same database can ``resume`` a failed or stale
  "running" task from its checkpoint, and ``resume_all`` does this for every
  unfinished task on startup.

The runner is injected (``runner.run_step(prompt, completed_step, checkpoint)
-> dict``). The default ``EchoRunner`` is a deterministic stub for tests/smoke;
production wiring passes an LLM or tool runner. Nothing here calls a model or
network unless the injected runner does.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol


class AgentError(RuntimeError):
    """Invalid task transition or a task that cannot be resumed."""


Runner = Callable[[str, int, dict], dict]


@dataclass
class Task:
    id: str
    name: str
    prompt: str
    status: str
    total_steps: int
    checkpoint: dict
    result: str | None
    error: str | None
    created_at: str
    updated_at: str
    finished_at: str | None = None

    @property
    def completed_steps(self) -> int:
        return int(self.checkpoint.get("step", 0))


class RunnerProtocol(Protocol):
    def run_step(self, prompt: str, completed_step: int, checkpoint: dict) -> dict:
        """Run the next step and return the new checkpoint."""


class EchoRunner:
    """Deterministic stub runner: records progress, never calls a model."""

    def __init__(self, prefix: str = "echo"):
        self.prefix = prefix

    def run_step(self, prompt: str, completed_step: int, checkpoint: dict) -> dict:
        step = completed_step + 1
        return {
            "step": step,
            "note": f"{self.prefix} step {step}",
            "prompt_head": prompt[:200],
        }


class LLMRunner:
    """Runner that asks a caller-supplied completion function for each step.

    ``complete(prompt, step_context)`` must return text; the text is stored in
    the checkpoint so resume does not repeat completed steps.
    """

    def __init__(self, complete: Callable[[str, dict], str]):
        self.complete = complete

    def run_step(self, prompt: str, completed_step: int, checkpoint: dict) -> dict:
        context = dict(checkpoint.get("data") or {})
        context["completed_step"] = completed_step
        text = self.complete(prompt, context)
        return {"step": completed_step + 1, "output": text}


class _CallableRunner:
    """Adapt a plain ``fn(prompt, completed_step, checkpoint) -> dict``."""

    def __init__(self, fn: Runner):
        self.fn = fn

    def run_step(self, prompt: str, completed_step: int, checkpoint: dict) -> dict:
        return self.fn(prompt, completed_step, checkpoint)


SCHEMA = """
CREATE TABLE IF NOT EXISTS agent_tasks (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    prompt TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN
        ('pending', 'running', 'cancelling', 'completed', 'failed', 'cancelled')),
    total_steps INTEGER NOT NULL CHECK (total_steps > 0),
    checkpoint TEXT NOT NULL DEFAULT '{}',
    result TEXT,
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    finished_at TEXT
);
CREATE INDEX IF NOT EXISTS agent_tasks_status_idx ON agent_tasks(status);
"""


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())


def _new_id() -> str:
    return time.strftime("%Y%m%dT%H%M%S") + "-" + f"{threading.get_ident() % 100000:05d}"


def _loads(raw: str | None) -> dict:
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def _row_to_task(row: sqlite3.Row) -> Task:
    return Task(
        id=row["id"],
        name=row["name"],
        prompt=row["prompt"],
        status=row["status"],
        total_steps=int(row["total_steps"]),
        checkpoint=_loads(row["checkpoint"]),
        result=row["result"],
        error=row["error"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        finished_at=row["finished_at"],
    )


class BackgroundAgentManager:
    """Persistent task queue with step checkpoints and resumable workers."""

    def __init__(
        self,
        db_path: str | Path,
        runner: RunnerProtocol | Runner | None = None,
        *,
        auto_resume: bool = True,
    ):
        self.db_path = Path(db_path).expanduser()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.conn.commit()
        if runner is None:
            self.runner: RunnerProtocol | Runner = EchoRunner()
        elif hasattr(runner, "run_step"):
            self.runner = runner
        elif callable(runner):
            self.runner = _CallableRunner(runner)
        else:
            raise TypeError("runner must expose run_step() or be callable")
        self._lock = threading.RLock()
        self._cancel_events: dict[str, threading.Event] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._closed = False
        if auto_resume:
            self.resume_all()

    # -- lifecycle ---------------------------------------------------------

    def close(self) -> None:
        with self._lock:
            self._closed = True
        self.conn.close()

    def _launch(self, task_id: str) -> bool:
        """Start (or restart) the worker for a pending/running task."""
        with self._lock:
            row = self.conn.execute(
                "SELECT status FROM agent_tasks WHERE id = ?", (task_id,)
            ).fetchone()
            if row is None:
                raise AgentError(f"unknown task {task_id!r}")
            if row["status"] in ("completed", "cancelled", "failed"):
                # A failed task is only resumable explicitly; never auto-restart.
                if row["status"] == "failed":
                    raise AgentError(f"task {task_id!r} failed; use resume() to retry")
                return False
            thread = self._threads.get(task_id)
            if thread is not None and thread.is_alive():
                return False
            event = threading.Event()
            self._cancel_events[task_id] = event
            self.conn.execute(
                "UPDATE agent_tasks SET status = 'running', updated_at = ? WHERE id = ?",
                (_now(), task_id),
            )
            self.conn.commit()
            thread = threading.Thread(
                target=self._worker, args=(task_id, event), name=f"agent-{task_id}", daemon=True
            )
            self._threads[task_id] = thread
            thread.start()
            return True

    def _worker(self, task_id: str, cancel_event: threading.Event) -> None:
        with self._lock:
            row = self.conn.execute(
                "SELECT * FROM agent_tasks WHERE id = ?", (task_id,)
            ).fetchone()
        if row is None:
            return
        task = _row_to_task(row)
        checkpoint = dict(task.checkpoint)
        completed = int(checkpoint.get("step", 0))
        try:
            while completed < task.total_steps:
                if cancel_event.is_set():
                    self._finish(task_id, "cancelled", None, "cancelled by user")
                    return
                try:
                    output = self.runner.run_step(task.prompt, completed, checkpoint)
                except Exception as exc:  # noqa: BLE001 - a failed step is a task failure
                    self._finish(task_id, "failed", None, f"{type(exc).__name__}: {exc}")
                    return
                completed += 1
                checkpoint = {
                    "step": completed,
                    "data": {**(checkpoint.get("data") or {}), "last": output},
                    "updated_at": _now(),
                }
                with self._lock:
                    self.conn.execute(
                        "UPDATE agent_tasks SET checkpoint = ?, status = 'running', "
                        "updated_at = ? WHERE id = ?",
                        (json.dumps(checkpoint), _now(), task_id),
                    )
                    self.conn.commit()
                if cancel_event.is_set():
                    self._finish(task_id, "cancelled", None, "cancelled by user")
                    return
            payload = dict(checkpoint.get("data") or {})
            payload["step"] = checkpoint.get("step", completed)
            self._finish(task_id, "completed", json.dumps(payload), None)
        except Exception as exc:  # noqa: BLE001 - never leave a task stuck "running"
            self._finish(task_id, "failed", None, f"{type(exc).__name__}: {exc}")

    def _finish(self, task_id: str, status: str, result: str | None, error: str | None) -> None:
        with self._lock:
            self.conn.execute(
                "UPDATE agent_tasks SET status = ?, result = ?, error = ?, finished_at = ?, "
                "updated_at = ? WHERE id = ?",
                (status, result, error, _now(), _now(), task_id),
            )
            self.conn.commit()
            self._cancel_events.pop(task_id, None)

    # -- public API --------------------------------------------------------

    def submit(
        self,
        prompt: str,
        name: str | None = None,
        steps: int = 3,
        runner: RunnerProtocol | Runner | None = None,
        *,
        start: bool = True,
    ) -> str:
        """Queue a task and return its id immediately.

        With ``start=False`` the task is left pending (no thread); use this
        when a supervisor process will launch the worker, so the queueing
        process can exit without closing the worker's database connection.
        """
        prompt = str(prompt or "").strip()
        if not prompt:
            raise ValueError("prompt must not be empty")
        steps = int(steps)
        if steps < 1:
            raise ValueError("steps must be >= 1")
        task_id = _new_id()
        now = _now()
        with self._lock:
            self.conn.execute(
                "INSERT INTO agent_tasks (id, name, prompt, status, total_steps, checkpoint, "
                "result, error, created_at, updated_at, finished_at) "
                "VALUES (?, ?, ?, 'pending', ?, '{}', NULL, NULL, ?, ?, NULL)",
                (task_id, name or prompt[:60], prompt, steps, now, now),
            )
            self.conn.commit()
        if start:
            self._launch(task_id)
        return task_id

    def resume(self, task_id: str) -> str:
        """Resume a failed/stale task from its checkpoint; idempotent if running."""
        with self._lock:
            row = self.conn.execute(
                "SELECT * FROM agent_tasks WHERE id = ?", (task_id,)
            ).fetchone()
        if row is None:
            raise AgentError(f"unknown task {task_id!r}")
        task = _row_to_task(row)
        if task.status in ("completed", "cancelled"):
            raise AgentError(f"task {task_id!r} is {task.status}; nothing to resume")
        if task.status == "running":
            if self._threads.get(task_id) and self._threads[task_id].is_alive():
                return task_id
            # Stale running (worker died): fall through and relaunch.
        if task.completed_steps >= task.total_steps:
            raise AgentError(f"task {task_id!r} already completed {task.total_steps} steps")
        with self._lock:
            self.conn.execute(
                "UPDATE agent_tasks SET status = 'running', updated_at = ? WHERE id = ?",
                (_now(), task_id),
            )
            self.conn.commit()
        self._launch(task_id)
        return task_id

    def resume_all(self) -> list[str]:
        """Resume every pending/failed/stale-running task that has steps left."""
        resumed: list[str] = []
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM agent_tasks WHERE status IN ('pending', 'running')"
            ).fetchall()
        for row in rows:
            task = _row_to_task(row)
            if task.completed_steps >= task.total_steps:
                continue
            try:
                self.resume(task.id)
                resumed.append(task.id)
            except AgentError:
                continue
        return resumed

    def cancel(self, task_id: str) -> bool:
        """Ask a task to stop at the next step boundary. False if already done."""
        with self._lock:
            row = self.conn.execute(
                "SELECT status FROM agent_tasks WHERE id = ?", (task_id,)
            ).fetchone()
            if row is None:
                raise AgentError(f"unknown task {task_id!r}")
            if row["status"] in ("completed", "cancelled"):
                return False
            if row["status"] == "pending":
                self.conn.execute(
                    "UPDATE agent_tasks SET status = 'cancelled', finished_at = ?, "
                    "updated_at = ? WHERE id = ?",
                    (_now(), _now(), task_id),
                )
                self.conn.commit()
                self._cancel_events.pop(task_id, None)
                return True
            self.conn.execute(
                "UPDATE agent_tasks SET status = 'cancelling', updated_at = ? WHERE id = ?",
                (_now(), task_id),
            )
            self.conn.commit()
            event = self._cancel_events.get(task_id)
            if event is not None:
                event.set()
            return True

    def status(self, task_id: str) -> dict | None:
        with self._lock:
            row = self.conn.execute(
                "SELECT * FROM agent_tasks WHERE id = ?", (task_id,)
            ).fetchone()
        if row is None:
            return None
        task = _row_to_task(row)
        return {
            "id": task.id,
            "name": task.name,
            "status": task.status,
            "total_steps": task.total_steps,
            "completed_steps": task.completed_steps,
            "checkpoint": task.checkpoint,
            "result": _loads(task.result) if task.result else None,
            "error": task.error,
            "created_at": task.created_at,
            "updated_at": task.updated_at,
            "finished_at": task.finished_at,
        }

    def list_tasks(self, status: str | None = None, limit: int = 50) -> list[dict]:
        sql = "SELECT * FROM agent_tasks"
        params: tuple = ()
        if status:
            sql += " WHERE status = ?"
            params = (status,)
        sql += " ORDER BY created_at DESC, id DESC LIMIT ?"
        params = (*params, int(limit))
        with self._lock:
            rows = self.conn.execute(sql, params).fetchall()
        return [self._summary(_row_to_task(row)) for row in rows]

    @staticmethod
    def _summary(task: Task) -> dict:
        return {
            "id": task.id,
            "name": task.name,
            "status": task.status,
            "completed_steps": task.completed_steps,
            "total_steps": task.total_steps,
            "error": task.error,
            "finished_at": task.finished_at,
        }