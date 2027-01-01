"""Row 2486 / F-01: goal -> roadmap engine. No network, no LLM, tmp files only."""

import json
import os
import socket
import stat
from datetime import date

import pytest

from jarvis.goals import (
    MAX_GOALS,
    MAX_MILESTONES,
    GoalError,
    GoalNotFoundError,
    GoalStore,
    HeuristicPlanner,
    Milestone,
    Progress,
    extract_due,
)


class RecordingPlanner:
    """A stand-in for an injected planner; records exactly what the store asked."""

    def __init__(self, steps):
        self.steps = list(steps)
        self.calls = []

    def plan(self, goal_text, due):
        self.calls.append((goal_text, due))
        return list(self.steps)


class FakeAdapter:
    def __init__(self):
        self.calls = []
        self._next = 1

    def add(self, title, note):
        task_id = f"task-{self._next}"
        self._next += 1
        self.calls.append((title, note, task_id))
        return task_id


def make_store(tmp_path, name="goals.json", **kw):
    return GoalStore(tmp_path / name, **kw)


# ------------------------------------------------------------------ heuristic


def test_heuristic_planner_is_deterministic_and_concrete():
    planner = HeuristicPlanner()
    first = planner.plan("Launch the beta", "2027-03-15")
    second = planner.plan("Launch the beta", "2027-03-15")
    assert first == second
    assert 4 <= len(first) <= 8
    lowered = " ".join(first).lower()
    for word in ("research", "break", "first draft", "review", "ship"):
        assert word in lowered
    assert "2027" in " ".join(first)  # the deadline is visible in the roadmap


def test_heuristic_planner_normalises_whitespace():
    planner = HeuristicPlanner()
    assert planner.plan("  Launch\n the   beta ", None) == planner.plan("Launch the beta", None)


# --------------------------------------------------------------------- dates


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Launch the beta by 2027-03-15", "2027-03-15"),
        ("Ship it before 15 March 2027", "2027-03-15"),
        ("Finish by March 15, 2027", "2027-03-15"),
        ("Finish by the 15th of March 2027", "2027-03-15"),
        ("Finish by March the 15th, 2027", "2027-03-15"),
        ("Plan the offsite due 2027-12-01", "2027-12-01"),
        ("Read 3 books", None),
        ("No date in this sentence", None),
    ],
)
def test_extract_due(text, expected):
    assert extract_due(text) == expected


def test_extract_due_yearless_rolls_to_next_year_and_relative_forms():
    today = date(2026, 12, 19)
    assert extract_due("Ship by 5 Jan", today=today) == "2027-01-05"
    assert extract_due("Ship by 25 Dec", today=today) == "2026-12-25"
    assert extract_due("Ship by tomorrow", today=today) == "2026-12-20"
    assert extract_due("Ship by end of month", today=today) == "2026-12-31"
    assert extract_due("Ship in 2 weeks", today=today) is None  # needs by/due/before/on
    assert extract_due("Ship by in 2 weeks", today=today) == "2027-01-02"


def test_add_goal_extracts_the_date_and_builds_ordered_milestones(tmp_path):
    store = make_store(tmp_path)
    goal = store.add_goal("Launch the beta by 2027-03-15")
    assert goal.id == 1
    assert goal.title == "Launch the beta by 2027-03-15"
    assert goal.due == "2027-03-15"
    assert goal.status == "active"
    assert 4 <= len(goal.milestones) <= 8
    assert [m.id for m in goal.milestones] == list(range(1, len(goal.milestones) + 1))
    assert [m.order for m in goal.milestones] == list(range(1, len(goal.milestones) + 1))
    assert all(not m.done for m in goal.milestones)


def test_explicit_due_wins_and_accepts_date_or_iso_datetime(tmp_path):
    store = make_store(tmp_path)
    assert store.add_goal("Launch", due=date(2027, 1, 31)).due == "2027-01-31"
    assert store.add_goal("Launch", due="2027-02-01T09:30:00").due == "2027-02-01"
    assert store.add_goal("Launch", due="15 March 2027").due == "2027-03-15"


def test_injected_planner_is_used_with_the_goal_text_and_due(tmp_path):
    planner = RecordingPlanner(["a", "b", "c"])
    store = make_store(tmp_path)
    goal = store.add_goal("Grow the team", due="2027-01-31", planner=planner)
    assert planner.calls == [("Grow the team", "2027-01-31")]
    assert [m.title for m in goal.milestones] == ["a", "b", "c"]


def test_store_level_planner_is_the_default(tmp_path):
    planner = RecordingPlanner(["only step"])
    store = make_store(tmp_path, planner=planner)
    goal = store.add_goal("One step")
    assert [m.title for m in goal.milestones] == ["only step"]
    assert planner.calls == [("One step", None)]


def test_planner_blank_steps_are_dropped(tmp_path):
    goal = make_store(tmp_path).add_goal("Tidy the garage", planner=RecordingPlanner(["a", "  ", "b"]))
    assert [m.title for m in goal.milestones] == ["a", "b"]


# ------------------------------------------------------------------ progress


def test_progress_math_and_next_step(tmp_path):
    store = make_store(tmp_path)
    goal = store.add_goal("Ship a thing", planner=RecordingPlanner(["one", "two", "three", "four"]))

    progress = store.progress(goal.id)
    assert isinstance(progress, Progress)
    assert (progress.pct, progress.done, progress.total, progress.next_step) == (0, 0, 4, "one")
    assert tuple(progress) == (0, "one")

    store.complete(goal.id, goal.milestones[0].id)
    store.complete(goal.id, goal.milestones[1].id)
    progress = store.progress(goal.id)
    assert (progress.pct, progress.done, progress.total, progress.next_step) == (50, 2, 4, "three")
    assert tuple(progress) == (50, "three")

    for milestone in goal.milestones[2:]:
        store.complete(goal.id, milestone.id)
    progress = store.progress(goal.id)
    assert (progress.pct, progress.next_step) == (100, None)
    assert store.get(goal.id).status == "done"


def test_progress_rounds_and_completion_is_idempotent(tmp_path):
    store = make_store(tmp_path)
    goal = store.add_goal("Three steps", planner=RecordingPlanner(["one", "two", "three"]))
    store.complete(goal.id, goal.milestones[0].id)
    assert store.progress(goal.id).pct == 33
    again = store.complete(goal.id, goal.milestones[0].id)
    assert again.milestones[0].done is True
    assert store.progress(goal.id).pct == 33


# ---------------------------------------------------------------------- caps


def test_goal_cap_is_fifty(tmp_path):
    store = make_store(tmp_path)
    for index in range(MAX_GOALS):
        store.add_goal(f"Goal {index}")
    with pytest.raises(GoalError, match=str(MAX_GOALS)):
        store.add_goal("One too many")
    assert len(store.list_goals()) == MAX_GOALS


def test_milestone_cap_is_twelve_and_nothing_is_added(tmp_path):
    store = make_store(tmp_path)
    too_many = RecordingPlanner([f"step {index}" for index in range(MAX_MILESTONES + 1)])
    with pytest.raises(GoalError, match=str(MAX_MILESTONES)):
        store.add_goal("Too many steps", planner=too_many)
    assert store.list_goals() == []
    assert not store.path.exists()


@pytest.mark.parametrize("text", ["", "   ", "\n\t "])
def test_empty_titles_are_refused(tmp_path, text):
    store = make_store(tmp_path)
    with pytest.raises(GoalError, match="title"):
        store.add_goal(text)
    assert store.list_goals() == []


# --------------------------------------------------------------------- disk


def test_atomic_save_and_load_round_trip(tmp_path):
    path = tmp_path / "goals.json"
    store = GoalStore(path)
    goal = store.add_goal("Launch by 2027-03-15")
    store.complete(goal.id, goal.milestones[0].id)

    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["version"] == 1
    assert len(raw["goals"]) == 1
    assert raw["goals"][0]["due"] == "2027-03-15"
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert not list(tmp_path.glob(".goals-*"))

    reopened = GoalStore(path)
    loaded = reopened.get(goal.id)
    assert loaded == store.get(goal.id)
    assert loaded.milestones[0].done is True
    assert reopened.progress(goal.id).done == 1


def test_failed_save_leaves_the_old_file_and_memory_intact(tmp_path, monkeypatch):
    store = make_store(tmp_path)
    store.add_goal("First goal")
    before = store.path.read_bytes()

    def boom(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("jarvis.goals.os.replace", boom)
    with pytest.raises(OSError):
        store.add_goal("Second goal")

    assert store.path.read_bytes() == before
    assert [goal.title for goal in store.list_goals()] == ["First goal"]
    assert not list(tmp_path.glob(".goals-*"))
    assert json.loads(before)["goals"][0]["title"] == "First goal"


def test_missing_file_is_empty_and_load_never_writes(tmp_path):
    path = tmp_path / "nothing-here.json"
    store = GoalStore(path)
    assert store.list_goals() == []
    assert not path.exists()


def test_damaged_file_is_refused_untouched(tmp_path):
    path = tmp_path / "goals.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(GoalError, match="damaged"):
        GoalStore(path)
    assert path.read_text(encoding="utf-8") == "{not json"


def test_file_from_a_newer_jarvis_is_refused_untouched(tmp_path):
    path = tmp_path / "goals.json"
    path.write_text(json.dumps({"version": 99, "goals": []}), encoding="utf-8")
    with pytest.raises(GoalError, match="newer Jarvis"):
        GoalStore(path)
    assert json.loads(path.read_text(encoding="utf-8"))["version"] == 99


# ------------------------------------------------------------------- refusal


def test_unknown_goal_is_refused_by_every_operation(tmp_path):
    store = make_store(tmp_path)
    adapter = FakeAdapter()
    for call in (
        lambda: store.progress(99),
        lambda: store.complete(99, 1),
        lambda: store.delete(99),
        lambda: store.create_tasks(99, adapter),
        lambda: store.create_tasks(99, None),
    ):
        with pytest.raises(GoalNotFoundError):
            call()
    assert store.list_goals() == []
    assert adapter.calls == []


def test_unknown_milestone_is_refused(tmp_path):
    store = make_store(tmp_path)
    goal = store.add_goal("A goal")
    with pytest.raises(GoalNotFoundError, match="milestone"):
        store.complete(goal.id, 999)
    assert store.progress(goal.id).pct == 0


# --------------------------------------------------------------------- tasks


def test_create_tasks_uses_the_adapter_and_skips_done_milestones(tmp_path):
    store = make_store(tmp_path)
    goal = store.add_goal("Launch by 2027-03-15", planner=RecordingPlanner(["a", "b", "c"]))
    store.complete(goal.id, goal.milestones[0].id)

    adapter = FakeAdapter()
    created = store.create_tasks(goal.id, adapter)

    assert created == ["task-1", "task-2"]
    assert [call[0] for call in adapter.calls] == ["b", "c"]
    assert all("Launch by 2027-03-15" in call[1] for call in adapter.calls)
    assert [call[2] for call in adapter.calls] == ["task-1", "task-2"]


def test_create_tasks_without_an_adapter_has_no_side_effects(tmp_path):
    store = make_store(tmp_path)
    goal = store.add_goal("A goal")
    before = store.path.read_bytes()
    assert store.create_tasks(goal.id, None) == []
    assert store.path.read_bytes() == before
    assert store.progress(goal.id).done == 0


def test_create_tasks_rejects_an_adapter_without_add(tmp_path):
    store = make_store(tmp_path)
    goal = store.add_goal("A goal")
    with pytest.raises(GoalError, match="add"):
        store.create_tasks(goal.id, object())


def test_deleted_goal_is_gone(tmp_path):
    store = make_store(tmp_path)
    goal = store.add_goal("Temporary")
    got = store.delete(goal.id)
    assert got.id == goal.id
    assert store.get(goal.id) is None
    assert store.list_goals() == []


# ------------------------------------------------------------------- network


def test_goal_engine_never_touches_the_network(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)

    store = make_store(tmp_path)
    goal = store.add_goal("Launch the beta by 2027-03-15")
    assert isinstance(goal.milestones[0], Milestone)
    assert store.progress(goal.id).pct == 0
