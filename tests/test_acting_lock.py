"""Row 2385 W2 item 3: one desktop action sequence at a time (ActingLock) and kill-switch release.

All with fake runners and threads; no real app, key or volume is touched.
"""

import threading

import pytest

from jarvis.desktop_control import (
    ACTING_LOCK, ActingBusy, ActingLock, CommandResult, DesktopController,
)


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


# ---------- the lock itself ----------


def test_acquire_release_and_owner_label():
    lock = ActingLock()
    lease = lock.acquire("voice open_app")
    assert lock.holder()[0] == "voice open_app"
    lock.release(lease)
    assert lock.holder() is None


def test_second_thread_gets_busy_with_the_owner_name():
    lock = ActingLock()
    lock.acquire("voice open_app")
    box = {}

    def other():
        try:
            lock.acquire("agent send_hotkey", wait_s=0.05)
        except ActingBusy as exc:
            box["owner"] = exc.owner

    t = threading.Thread(target=other)
    t.start()
    t.join(2)
    assert box["owner"] == "voice open_app"


def test_same_thread_may_nest_and_only_the_outer_release_frees_it():
    lock = ActingLock()
    outer = lock.acquire("a")
    inner = lock.acquire("a inner")
    lock.release(inner)
    assert lock.holder() is not None
    lock.release(outer)
    assert lock.holder() is None


def test_waiter_gets_the_lock_when_the_holder_finishes():
    lock = ActingLock()
    lease = lock.acquire("first")
    got = {}

    def waiter():
        got["lease"] = lock.acquire("second", wait_s=2.0)

    t = threading.Thread(target=waiter)
    t.start()
    lock.release(lease)
    t.join(3)
    assert got["lease"] is not None and lock.holder()[0] == "second"


def test_stale_holder_is_taken_over_and_cancelled():
    clock = Clock()
    lock = ActingLock(clock=clock, max_hold_s=60)
    stuck = lock.acquire("stuck")
    clock.t += 61
    box = {}

    def taker():
        box["lease"] = lock.acquire("fresh")
        box["owner"] = lock.holder()[0]

    t = threading.Thread(target=taker)
    t.start()
    t.join(2)
    assert box["owner"] == "fresh"
    assert lock.cancelled() is True  # the stuck thread (this one) is told to stop
    lock.release(stuck)  # a late release by the old holder must not free the new one
    assert lock.holder()[0] == "fresh"


def test_force_release_frees_the_lock_and_cancels_the_holder_only():
    lock = ActingLock()
    lease = lock.acquire("agent")
    assert lock.force_release() == "agent"
    assert lock.holder() is None
    assert lock.cancelled() is True
    new = {}

    def other():
        new["lease"] = lock.acquire("voice")
        new["cancelled"] = lock.cancelled()

    t = threading.Thread(target=other)
    t.start()
    t.join(2)
    assert new["cancelled"] is False
    lock.release(lease)  # the cancelled holder finishing does not free the new owner's lock
    assert lock.holder()[0] == "voice"


def test_a_cancelled_thread_cannot_start_another_step():
    lock = ActingLock()
    lock.acquire("agent")
    lock.force_release()
    with pytest.raises(ActingBusy) as err:
        lock.acquire("agent step 2")
    assert "kill switch" in err.value.owner


def test_force_release_when_nobody_holds_it():
    assert ActingLock().force_release() is None


def test_hold_context_manager_releases_on_error():
    lock = ActingLock()
    with pytest.raises(ValueError):
        with lock.hold("x"):
            raise ValueError("boom")
    assert lock.holder() is None


# ---------- the controller ----------


class BlockingRunner:
    """First osascript call blocks until released; every call succeeds."""

    def __init__(self):
        self.started = threading.Event()
        self.go = threading.Event()
        self.calls = []
        self.block_first = True

    def __call__(self, argv, timeout=20.0):
        self.calls.append(list(argv))
        if self.block_first:
            self.block_first = False
            self.started.set()
            self.go.wait(5)
        script = argv[-1] if argv else ""
        if "get volume settings" in script:
            return CommandResult(list(argv), 0, "output volume 30, output muted false")
        return CommandResult(list(argv), 0, "")


def make_controller(runner, lock, **kw):
    return DesktopController(runner=runner, acting_lock=lock, acting_wait_s=0.05, sleep=lambda s: None, **kw)


def test_second_desktop_action_gets_a_plain_busy_result():
    lock = ActingLock()
    runner = BlockingRunner()
    first = make_controller(runner, lock, owner="voice")
    second = make_controller(lambda argv, t=20.0: CommandResult(list(argv), 0, ""), lock, owner="agent")
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("first", first.volume_set(40)))
    t.start()
    assert runner.started.wait(2)
    res = second.mute_set(True)
    assert res.ok is False and res.outcome == "failed"
    assert res.detail.startswith("busy: voice volume_set")
    assert res.plain.startswith("Failed: busy:")
    runner.go.set()
    t.join(3)
    assert "first" in out


def test_every_mutating_method_is_gated_and_reads_are_not():
    lock = ActingLock()
    held = lock.acquire("someone")  # held by this thread? use another thread to hold it
    lock.release(held)
    box = {}
    ready, done = threading.Event(), threading.Event()

    def holder():
        box["lease"] = lock.acquire("other agent")
        ready.set()
        done.wait(5)

    t = threading.Thread(target=holder)
    t.start()
    ready.wait(2)
    calls = []

    def runner(argv, timeout=20.0):
        calls.append(list(argv))
        return CommandResult(list(argv), 0, "output volume 30, output muted false\n")

    c = make_controller(runner, lock)
    gated = [
        lambda: c.focus_window("Safari"),
        lambda: c.close_window("Safari", "Docs", confirmed=True),
        lambda: c.minimise_window("Safari", "Docs"),
        lambda: c.open_app("Safari"),
        lambda: c.open_url("https://example.com"),
        lambda: c.send_hotkey("cmd+c", confirmed=True),
        lambda: c.volume_set(10),
        lambda: c.volume_step(5),
        lambda: c.mute_set(True),
        lambda: c.brightness_set(50),
        lambda: c.wifi_power(True, confirmed=True),
        lambda: c.sleep(confirmed=True),
        lambda: c.undo_last(),
    ]
    for call in gated:
        res = call()
        assert res.ok is False and res.detail.startswith("busy: other agent"), res.detail
    assert calls == []  # nothing ran behind the busy answer
    assert c.volume_get().ok is True  # a read still works while someone acts
    done.set()
    t.join(3)


def test_kill_switch_release_cancels_the_running_sequence_and_frees_the_lock():
    lock = ActingLock()
    runner = BlockingRunner()
    c = make_controller(runner, lock, owner="agent")
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("res", c.volume_set(40)))
    t.start()
    assert runner.started.wait(2)
    assert lock.force_release() == "agent volume_set"
    runner.go.set()
    t.join(3)
    res = out["res"]
    assert res.ok is False and "cancelled by kill switch" in res.detail
    after = len(runner.calls)
    # nothing after the cancel point reached the OS, and the lock is free for the next request
    assert all("set volume output volume 40" not in " ".join(call) for call in runner.calls[after - 1:])
    other = make_controller(lambda argv, t=20.0: CommandResult(list(argv), 0, "output volume 40"), lock)
    assert other.volume_get().ok is True
    assert lock.holder() is None


def test_busy_result_carries_data_for_the_ui():
    lock = ActingLock()
    lock.acquire("voice open_app")
    box = {}
    t = threading.Thread(target=lambda: box.setdefault("r", make_controller(BlockingRunner(), lock).sleep(confirmed=True)))
    t.start()
    t.join(3)
    assert box["r"].data == {"busy": True, "owner": "voice open_app"}


def test_default_controller_uses_the_process_wide_lock():
    assert DesktopController()._acting_lock is ACTING_LOCK


def test_undo_of_a_gated_action_does_not_deadlock_on_itself():
    lock = ActingLock()
    state = {"vol": 30}

    def runner(argv, timeout=20.0):
        script = argv[-1]
        if "get volume settings" in script:
            return CommandResult(list(argv), 0, f"output volume {state['vol']}, output muted false")
        if "set volume output volume" in script:
            state["vol"] = int(script.split("output volume")[-1])
        return CommandResult(list(argv), 0, "")

    c = make_controller(runner, lock)
    assert c.volume_set(60).ok
    assert c.undo_last().ok
    assert state["vol"] == 30
