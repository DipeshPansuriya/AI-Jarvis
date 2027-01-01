"""Row 2385 W2 item 2: Esc-twice kill switch. Fake clock, fake actions, no real key or audio."""

import threading

import pytest

from jarvis import killswitch
from jarvis.desktop_control import ActingLock, CommandResult, DesktopController
from jarvis.killswitch import KillSwitch


class Clock:
    def __init__(self):
        self.t = 10.0

    def __call__(self):
        return self.t


def make(**kw):
    clock = kw.pop("clock", Clock())
    kw.setdefault("lock", ActingLock())
    return KillSwitch(clock=clock, **kw), clock


def test_one_esc_does_nothing_two_inside_the_window_trigger():
    ks, clock = make()
    hits = []
    ks.register_listener(hits.append)
    assert ks.on_esc() is False
    clock.t += 1.0
    assert ks.on_esc() is True
    assert len(hits) == 1 and hits[0]["reason"] == "esc-twice"


def test_two_esc_too_far_apart_do_not_trigger():
    ks, clock = make()
    hits = []
    ks.register_listener(hits.append)
    ks.on_esc()
    clock.t += 1.6
    assert ks.on_esc() is False  # this press is the new first one
    clock.t += 1.0
    assert ks.on_esc() is True
    assert len(hits) == 1


def test_a_third_esc_starts_a_new_count_not_a_second_trigger():
    ks, clock = make()
    hits = []
    ks.register_listener(hits.append)
    ks.on_esc(); clock.t += 0.5; ks.on_esc()
    clock.t += 0.5
    assert ks.on_esc() is False
    assert len(hits) == 1


def test_key_repeat_bounce_is_not_a_double_press():
    ks, clock = make()
    ks.on_esc()
    clock.t += 0.01  # a held key repeating
    assert ks.on_esc() is False
    clock.t += 0.5
    assert ks.on_esc() is True


def test_trigger_works_without_esc_and_returns_a_report():
    ks, _ = make()
    report = ks.trigger("manual")
    assert report["reason"] == "manual" and "at" in report
    assert ks.generation == 1


def test_trigger_stops_playback_cancels_turn_and_releases_the_acting_lock():
    ks, _ = make()
    seen = []
    ks.register_action("stop_playback", lambda: seen.append("stop"))
    ks.register_action("cancel_turn", lambda: seen.append("turn"))
    ks.register_action("cancel_actions", lambda: seen.append("agent"))
    lease = ks.lock.acquire("agent open_app")
    report = ks.trigger("test")
    assert seen == ["stop", "turn", "agent"]
    assert report["released_owner"] == "agent open_app"
    assert report["actions"] == {"stop_playback": True, "cancel_turn": True, "cancel_actions": True}
    assert ks.lock.holder() is None
    ks.lock.release(lease)


def test_one_failing_action_does_not_stop_the_rest():
    ks, _ = make()
    seen = []

    def bad():
        raise RuntimeError("player is gone")

    ks.register_action("stop_playback", bad)
    ks.register_action("cancel_turn", lambda: seen.append("turn"))
    ks.register_listener(lambda e: seen.append("listener"))
    report = ks.trigger()
    assert seen == ["turn", "listener"]
    assert report["actions"]["stop_playback"] is False and report["actions"]["cancel_turn"] is True


def test_a_failing_listener_does_not_stop_other_listeners():
    ks, _ = make()
    seen = []

    def bad(event):
        raise ValueError("ui closed")

    ks.register_listener(bad)
    ks.register_listener(lambda e: seen.append(e["reason"]))
    ks.trigger("x")
    assert seen == ["x"]


def test_unregister_listener_and_replace_action():
    ks, _ = make()
    seen = []
    off = ks.register_listener(lambda e: seen.append("a"))
    off()
    ks.register_action("stop_playback", lambda: seen.append("old"))
    ks.register_action("stop_playback", lambda: seen.append("new"))
    ks.trigger()
    assert seen == ["new"]


def test_register_listener_rejects_non_callables():
    ks, _ = make()
    with pytest.raises(TypeError):
        ks.register_listener("nope")
    with pytest.raises(TypeError):
        ks.register_action("x", None)


def test_disabled_switch_ignores_esc_but_trigger_still_works():
    ks, clock = make(enabled=False)
    hits = []
    ks.register_listener(hits.append)
    ks.on_esc(); clock.t += 0.5
    assert ks.on_esc() is False
    assert hits == []
    ks.trigger("manual")
    assert len(hits) == 1


def test_cancelled_since_lets_long_loops_poll():
    ks, _ = make()
    start = ks.generation
    assert ks.cancelled_since(start) is False
    ks.trigger()
    assert ks.cancelled_since(start) is True
    assert ks.cancelled_since(ks.generation) is False


def test_listener_called_off_lock_so_it_may_call_back_in():
    ks, clock = make()
    ks.register_listener(lambda e: ks.on_esc())  # must not deadlock
    ks.on_esc(); clock.t += 0.5
    ks.on_esc()


def test_trigger_from_another_thread_while_a_desktop_sequence_runs():
    lock = ActingLock()
    ks, _ = make(lock=lock)
    started, go = threading.Event(), threading.Event()
    state = {"first": True}

    def runner(argv, timeout=20.0):
        if state.pop("first", False):
            started.set()
            go.wait(5)
        return CommandResult(list(argv), 0, "output volume 30, output muted false")

    c = DesktopController(runner=runner, acting_lock=lock, acting_wait_s=0.05, sleep=lambda s: None)
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("r", c.volume_set(50)))
    t.start()
    assert started.wait(2)
    ks.trigger("esc-twice")
    go.set()
    t.join(3)
    assert out["r"].ok is False and "cancelled by kill switch" in out["r"].detail


def test_configure_reads_the_killswitch_section_and_bad_values_fall_back():
    ks, _ = make()
    ks.configure({"killswitch": {"enabled": False, "window_s": 0.8}})
    assert ks.enabled is False and ks.window_s == 0.8
    ks.configure({"killswitch": {"enabled": "maybe", "window_s": "fast"}})
    assert ks.enabled is True and ks.window_s == 1.5
    ks.configure({"killswitch": {"window_s": 99}})
    assert ks.window_s == 5.0
    ks.configure({})
    assert ks.window_s == 1.5


def test_get_killswitch_is_a_singleton_on_the_process_lock():
    from jarvis.desktop_control import ACTING_LOCK

    assert killswitch.get_killswitch() is killswitch.get_killswitch()
    assert killswitch.get_killswitch().lock is ACTING_LOCK


# ---- wave-1 review fixes (row 2395: rows 8 and 12) ----

import time  # noqa: E402


def test_a_hung_stop_action_never_blocks_the_trigger(monkeypatch):
    monkeypatch.setattr(killswitch, "ACTION_TIMEOUT_S", 0.3)
    ks, _ = make()
    seen, gate = [], threading.Event()
    ks.register_action("stop_playback", lambda: gate.wait(10))  # player.stop hangs
    ks.register_action("cancel_turn", lambda: seen.append("turn"))
    ks.register_action("cancel_actions", lambda: seen.append("agent"))
    ks.register_listener(lambda e: seen.append("listener"))
    t0 = time.monotonic()
    report = ks.trigger("test")
    took = time.monotonic() - t0
    gate.set()
    assert took < 1.5, took  # the UI thread is not frozen
    assert seen == ["turn", "agent", "listener"]  # the rest still ran and the listener was told
    assert report["actions"]["stop_playback"] is False and report["actions"]["cancel_turn"] is True
    assert report["timed_out"] == ["stop_playback"]


def test_a_hung_listener_never_blocks_the_trigger(monkeypatch):
    monkeypatch.setattr(killswitch, "ACTION_TIMEOUT_S", 0.3)
    ks, _ = make()
    gate, seen = threading.Event(), []
    ks.register_listener(lambda e: gate.wait(10))
    ks.register_listener(lambda e: seen.append("second"))
    t0 = time.monotonic()
    report = ks.trigger("x")
    gate.set()
    assert time.monotonic() - t0 < 1.5
    assert seen == ["second"] and "listener" in " ".join(report["timed_out"])


def test_actions_run_off_the_calling_thread_and_in_registration_order():
    ks, _ = make()
    threads, order = [], []
    ks.register_action("a", lambda: (threads.append(threading.current_thread()), order.append("a")))
    ks.register_action("b", lambda: order.append("b"))
    ks.trigger()
    assert order == ["a", "b"] and threads[0] is not threading.current_thread()


def test_many_hung_actions_share_one_time_budget(monkeypatch):
    monkeypatch.setattr(killswitch, "ACTION_TIMEOUT_S", 0.3)
    ks, _ = make()
    gate = threading.Event()
    for name in ("a", "b", "c", "d"):
        ks.register_action(name, lambda: gate.wait(10))
    t0 = time.monotonic()
    report = ks.trigger()
    gate.set()
    assert time.monotonic() - t0 < 1.5  # not 4 x the timeout
    assert sorted(report["timed_out"]) == ["a", "b", "c", "d"]


def test_trigger_terminates_the_child_command_of_the_running_action():
    """Row 12: force_release used to free the lock while the old osascript still ran (two actors)."""
    from jarvis.desktop_control import run_command

    out = {}

    def act():
        out["res"] = run_command(["sleep", "30"], timeout=60)  # stands in for a slow osascript

    t = threading.Thread(target=act)
    t.start()
    deadline = time.monotonic() + 5
    from jarvis import desktop_control

    while not desktop_control.running_commands() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert desktop_control.running_commands() == 1
    ks, _ = make()
    report = ks.trigger("test")
    t.join(8)
    assert not t.is_alive(), "the child was not terminated"
    assert report["terminated"] == 1
    res = out["res"]
    assert res.ok is False and res.error == "cancelled by kill switch"
    assert desktop_control.running_commands() == 0


def test_trigger_with_no_child_commands_reports_zero():
    ks, _ = make()
    assert ks.trigger()["terminated"] == 0


def test_run_command_still_reports_normal_results_and_timeouts():
    from jarvis.desktop_control import run_command

    ok = run_command(["echo", "hi"])
    assert ok.ok and ok.stdout.strip() == "hi"
    slow = run_command(["sleep", "5"], timeout=0.3)
    assert slow.returncode == 124 and slow.error == "timed out"
    assert run_command(["definitely-not-a-binary-xyz"]).returncode == 127
