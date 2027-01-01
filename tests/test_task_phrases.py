"""Instant task phrases for the fast path (row 2398). match() is pure text; execute() talks to the service."""

from datetime import datetime, timezone

import pytest

from jarvis.reminders import ReminderStore
from jarvis.task_phrases import TaskAction, execute, match
from jarvis.tasks import TaskService, TaskStore

NOW = datetime(2026, 12, 16, 9, 0, tzinfo=timezone.utc)  # a Wednesday


@pytest.fixture(autouse=True)
def utc(monkeypatch):
    monkeypatch.setenv("TZ", "UTC")


@pytest.mark.parametrize("text, title", [
    ("add task buy milk", "buy milk"),
    ("Add a task to buy milk.", "buy milk"),
    ("hey jarvis, add task call the bank", "call the bank"),
    ("please add a new task: renew passport", "renew passport"),
    ("new task water the plants", "water the plants"),
    ("create a task send the invoice", "send the invoice"),
    ("add buy milk to my to-do list", "buy milk"),
    ("put buy milk on my task list", "buy milk"),
    ("todo: buy milk", "buy milk"),
])
def test_add_phrases(text, title):
    a = match(text, now=NOW)
    assert isinstance(a, TaskAction) and a.kind == "add" and a.title == title and a.due is None


def test_add_with_due_and_priority():
    a = match("add task call mum tomorrow at 5pm", now=NOW)
    assert (a.title, a.due) == ("call mum", "2026-12-17T17:00")
    a = match("add task submit report today", now=NOW)
    assert (a.title, a.due) == ("submit report", "2026-12-16")
    a = match("add task pay rent on friday", now=NOW)
    assert a.title == "pay rent" and a.due == "2026-12-18"
    a = match("add task stretch at 6:30 pm", now=NOW)
    assert a.title == "stretch" and a.due == "2026-12-16T18:30"
    a = match("add task early call at 7am", now=NOW)  # 7am already passed today
    assert a.due == "2026-12-17T07:00"
    a = match("add a high priority task fix the sink", now=NOW)
    assert a.title == "fix the sink" and a.priority == "high"


@pytest.mark.parametrize("text, scope", [
    ("what are my tasks", "open"),
    ("what's on my to-do list?", "open"),
    ("show my tasks", "open"),
    ("list my tasks", "open"),
    ("what tasks do i have today", "today"),
    ("what do i have to do today", "today"),
    ("any overdue tasks", "overdue"),
    ("what tasks are overdue", "overdue"),
    ("mere tasks dikhao", "open"),
])
def test_list_phrases(text, scope):
    a = match(text, now=NOW)
    assert a and a.kind == "list" and a.scope == scope


@pytest.mark.parametrize("text, ref", [
    ("mark buy milk done", "buy milk"),
    ("mark buy milk as done", "buy milk"),
    ("mark task buy milk as complete", "buy milk"),
    ("complete task buy milk", "buy milk"),
    ("finish the task buy milk", "buy milk"),
    ("tick off buy milk", "buy milk"),
    ("mark task 3 done", "#3"),
])
def test_done_phrases(text, ref):
    a = match(text, now=NOW)
    assert a and a.kind == "done" and a.title == ref


def test_snooze_phrase():
    a = match("snooze task buy milk for 30 minutes", now=NOW)
    assert (a.kind, a.title, a.minutes) == ("snooze", "buy milk", 30)
    assert match("snooze task buy milk for an hour", now=NOW).minutes == 60


@pytest.mark.parametrize("text", [
    "", "hello there", "what time is it", "what's the weather", "add 2 and 3", "set a reminder for 5pm",
    "remind me to call mum", "add task", "mark it", "what are my plans", "I have a lot of tasks at work today",
    "delete task buy milk", "the task force met today",
])
def test_ordinary_speech_is_not_a_task_phrase(text):
    assert match(text, now=NOW) is None


@pytest.fixture()
def svc(tmp_path):
    s = TaskService(TaskStore(tmp_path / "t.db"), ReminderStore(tmp_path / "r.db"))
    yield s
    s.close()


def test_execute_add_list_done(svc):
    r = execute(match("add task call mum tomorrow at 5pm", now=NOW), svc, now=NOW)
    assert "call mum" in r and "added" in r.lower()
    assert svc.reminders().list_pending()  # the reminder was set too
    r = execute(match("what are my tasks", now=NOW), svc, now=NOW)
    assert "call mum" in r
    r = execute(match("mark call mum done", now=NOW), svc, now=NOW)
    assert "done" in r.lower()
    assert execute(match("what are my tasks", now=NOW), svc, now=NOW) == "You have no tasks."


def test_execute_unknown_or_ambiguous_asks_instead_of_guessing(svc):
    svc.add("Buy milk", now=NOW)
    svc.add("Buy bread", now=NOW)
    r = execute(match("mark buy done", now=NOW), svc, now=NOW)
    assert "which" in r.lower()
    r = execute(match("mark zebra done", now=NOW), svc, now=NOW)
    assert "could not find" in r.lower()


def test_execute_reads_back_a_short_spoken_list(svc):
    for i in range(7):
        svc.add(f"task number {i}", now=NOW)
    r = execute(match("what are my tasks", now=NOW), svc, now=NOW)
    assert "7 tasks" in r and r.count("\n") == 0 and "more" in r


# ---- row 2416 (R14): word boundaries, and done phrases only claim a real task ------------------------------------

@pytest.mark.parametrize("text", [
    "make a taskbar icon", "create a tasklist app", "add a taskforce", "create a taskbar widget for the dock",
    "new tasklist please", "make taskmaster notes", "add taskbar icon",
])
def test_words_that_only_start_with_task_are_not_a_task_phrase(text):
    assert match(text, now=NOW) is None


@pytest.mark.parametrize("text, title", [("make a task: taskbar icon", "taskbar icon"), ("add task: tasklist app", "tasklist app"),
                                          ("add task, buy milk", "buy milk")])
def test_a_real_task_word_still_adds_even_if_the_title_has_task_words(text, title):
    a = match(text, now=NOW)
    assert a and a.kind == "add" and a.title == title


def test_done_phrase_is_claimed_only_when_find_resolves_a_real_task(svc):
    svc.add("Buy milk", now=NOW)
    assert match("mark the email as done", now=NOW, service=svc) is None  # not a task: leave it to the model
    assert match("check off the list", now=NOW, service=svc) is None
    assert match("tick off the shopping", now=NOW, service=svc) is None
    a = match("mark buy milk done", now=NOW, service=svc)
    assert a and a.kind == "done" and a.title == "buy milk"
    a = match("mark task 1 done", now=NOW, service=svc)
    assert a and a.title == "#1"
    assert match("mark task 99 done", now=NOW, service=svc) is None


def test_ambiguous_task_is_still_claimed_so_jarvis_can_ask_which(svc):
    svc.add("Buy milk", now=NOW)
    svc.add("Buy bread", now=NOW)
    a = match("mark buy done", now=NOW, service=svc)
    assert a and a.kind == "done"
    assert "which" in execute(a, svc, now=NOW).lower()


def test_snooze_phrase_also_needs_a_real_task_when_a_service_is_given(svc):
    svc.add("Buy milk", now=NOW)
    assert match("snooze the email for 30 minutes", now=NOW, service=svc) is None
    assert match("snooze task buy milk for 30 minutes", now=NOW, service=svc).kind == "snooze"
