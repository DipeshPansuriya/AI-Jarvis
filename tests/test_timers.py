"""C-OT-06b: named timers on the reminder store, fast path, typed lane, notification."""

from datetime import datetime, timedelta

import pytest

from conftest import CONFIG_PATH
from jarvis.agent_turn import run_text_turn
from jarvis.config import JarvisConfig
from jarvis.fast_path import FastPath
from jarvis.reminders import ReminderPoller, ReminderStore, notify_fired
from jarvis.timers import Timers, parse
from jarvis.tools import build_reminder_tools, build_tool_registry

NOW = datetime(2030, 1, 1, 12, 0, 0)


class Clock:
    def __init__(self):
        self.now = NOW

    def __call__(self):
        return self.now


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def timers(tmp_path, clock):
    return Timers(tmp_path / "reminders.db", clock=clock)


@pytest.mark.parametrize("text,seconds,name", [
    ("Set a timer for 10 minutes", 600, ""),
    ("Jarvis, please set a 10 minute timer", 600, ""),
    ("set a timer for ten minutes", 600, ""),
    ("set a pasta timer for 10 minutes", 600, "pasta"),
    ("set a timer for 10 minutes called eggs", 600, "eggs"),
    ("timer for 90 seconds", 90, ""),
    ("set a timer for 1 hour and 30 minutes", 5400, ""),
    ("set a timer for half an hour", 1800, ""),
    ("set a timer for an hour and a half", 5400, ""),
    ("set a timer for 1.5 hours", 5400, ""),
    ("10 minute ka timer lagao", 600, ""),
    ("das minute ka timer laga do", 600, ""),
    ("chai ka timer 5 minute ka lagao", 300, "chai"),
    ("10 minute ke liye timer set karo", 600, ""),
    ("dedh ghante ka timer lagao", 5400, ""),
    ("१० मिनट का टाइमर लगाओ", 600, ""),
    ("पाँच मिनट का टाइमर लगा दो", 300, ""),
])
def test_set_phrases(text, seconds, name):
    cmd = parse(text)
    assert cmd is not None and (cmd.action, cmd.seconds, cmd.name) == ("set", seconds, name)


@pytest.mark.parametrize("text", [
    "set a timer for 10 minutes and then email Ravi",
    "how long is left in the meeting with Ravi",
    "what is a timer",
    "set a reminder for 10 minutes",
    "set a timer",
    "set a timer for 0 minutes",
    "stop the music",
    "cancel my subscription",
])
def test_other_requests_are_left_to_the_model(text, timers):
    assert timers.handle(text) is None


def test_set_status_cancel_roundtrip(timers, clock):
    assert timers.handle("set a timer for 10 minutes").text == "Timer set for 10 minutes."
    clock.now += timedelta(minutes=4, seconds=10)
    assert "5 minutes 50 seconds left" in timers.handle("how long is left?").text
    assert timers.handle("cancel the timer").text.startswith("Cancelled")
    assert timers.handle("how long is left on the timer").text == "No timer is running."
    assert timers.handle("how long is left?") is None  # nothing running: the model answers


def test_timer_survives_restart_and_fires_once(tmp_path, clock):
    Timers(tmp_path / "r.db", clock=clock).handle("set a tea timer for 3 minutes")
    store = ReminderStore(tmp_path / "r.db")  # "restart"
    (row,) = store.list_pending()
    assert (row.kind, row.text) == ("timer", "tea")
    seen = []
    poller = ReminderPoller(store, on_fire=lambda text, r: seen.append((text, r.kind)))
    assert poller.poll_once(NOW + timedelta(minutes=2)) == []
    poller.poll_once(NOW + timedelta(minutes=3))
    poller.poll_once(NOW + timedelta(minutes=4))
    assert seen == [("tea", "timer")]


def test_ambiguous_cancel_asks_then_cancels_the_named_one(timers):
    timers.handle("set a pasta timer for 10 minutes")
    timers.handle("set a eggs timer for 5 minutes")
    reply = timers.handle("cancel the timer").text
    assert "Which one" in reply and "pasta" in reply and "eggs" in reply
    assert len(timers.running()) == 2
    assert timers.handle("the pasta one").text == "Cancelled the pasta timer."
    assert [t.text for t in timers.running()] == ["eggs"]


def test_follow_up_expires_and_named_cancel_and_all(timers, clock):
    timers.handle("set a pasta timer for 10 minutes")
    timers.handle("set a eggs timer for 5 minutes")
    timers.handle("cancel the timer")
    clock.now += timedelta(minutes=1)
    assert timers.handle("pasta") is None
    assert timers.handle("cancel the eggs timer").text == "Cancelled the eggs timer."
    timers.handle("set a timer for 2 minutes")
    assert "2 timers" in timers.handle("cancel all timers").text
    assert timers.running() == []


def test_same_length_timers_get_distinct_names(timers):
    timers.handle("set a timer for 5 minutes")
    timers.handle("set a timer for 5 minutes")
    assert [t.text for t in timers.running()] == ["5 minute", "5 minute 2"]


def test_hindi_replies(timers):
    assert "टाइमर" in timers.handle("10 minute ka timer lagao").text
    assert "बचे" in timers.handle("kitna time bacha hai").text
    assert "बंद" in timers.handle("timer band karo").text


def test_fast_path_voice(tmp_path, clock):
    cfg = JarvisConfig.load(CONFIG_PATH, user_config=False)
    raw = dict(cfg.raw, tools={**cfg.raw["tools"], "enabled": True, "reminders_db": str(tmp_path / "r.db")})
    fast = FastPath.from_config(raw, clock=clock)
    assert not (tmp_path / "r.db").exists()  # nothing is opened until a timer phrase
    hit = fast.handle("set a timer for 10 minutes")
    assert (hit.intent, hit.reply) == ("timer", "Timer set for 10 minutes.")
    assert "10 minutes left" in fast.handle("how long is left?").reply
    assert fast.handle("set a timer for 10 minutes and call mum") is None


class _NoLlm:
    def complete(self, *a, **k):
        raise AssertionError("the model must not be called")


def test_typed_chat_uses_the_no_llm_path(tmp_path):
    reg = build_tool_registry({"sandbox_dir": str(tmp_path / "s")}, reminders=ReminderStore(tmp_path / "r.db"),
                              app_cfg={}, plugin_providers=())
    out = []
    text = run_text_turn(llm=_NoLlm(), registry=reg, user_text="set a timer for 10 minutes", delta=out.append)
    assert text == "Timer set for 10 minutes." == "".join(out)


def test_model_tools_and_reminder_list_stay_apart(tmp_path):
    store = ReminderStore(tmp_path / "r.db")
    tools = {t.name: t for t in [*build_reminder_tools(store), *Timers(store=store).tool_specs()]}
    assert tools["set_timer"].handler(minutes=5, name="tea").startswith("timer 'tea' set")
    tools["set_timer"].handler(seconds=30, name="egg")
    assert "Nothing was cancelled" in tools["cancel_timer"].handler()
    assert "tea" in tools["timer_status"].handler()
    assert tools["set_timer"].handler().startswith("error")
    assert tools["list_reminders"].handler() == "no pending reminders"
    assert tools["timer_status"].read_only and not tools["cancel_timer"].read_only


def test_timers_are_not_imported_as_tasks(tmp_path, clock):
    from jarvis.tasks import TaskStore

    store = ReminderStore(tmp_path / "r.db")
    Timers(store=store, clock=clock).handle("set a timer for 10 minutes")
    assert TaskStore(tmp_path / "t.db").import_reminders(store) == 0


def test_notification_passes_text_as_arguments_not_script(tmp_path):
    store = ReminderStore(tmp_path / "r.db")
    store.add('x" & do shell script "id', NOW, kind="timer")
    calls = []
    notify_fired(store.list_pending()[0].text, store.list_pending()[0], runner=lambda argv: calls.append(argv),
                 platform="darwin")
    (argv,) = calls
    assert argv[0] == "osascript" and argv[-2] == 'x" & do shell script "id timer is done'
    assert not any("do shell script" in part for part in argv[:-2])


def test_started_poller_notifies_by_default(tmp_path, monkeypatch):
    from jarvis import reminders as rem

    seen = []
    monkeypatch.setattr(rem, "notify_fired", lambda text, r: seen.append(text))
    store = ReminderStore(tmp_path / "r.db")
    store.add("stand up", datetime.now() - timedelta(seconds=1))
    poller = ReminderPoller(store, poll_interval_s=0.01)
    poller.start()
    for _ in range(200):
        if seen:
            break
        poller._stop.wait(0.01)
    poller.stop()
    assert seen == ["stand up"]
