"""Honest outcomes (verified / unverified / failed) and the undo stack for desktop control.

All with a fake command runner: nothing here touches the real machine.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from jarvis.desktop_control import CommandResult, ControlResult, DesktopController  # noqa: E402
from test_desktop_control import FakeRunner  # noqa: E402


class RichRunner(FakeRunner):
    """FakeRunner plus: running apps, frontmost app, mute, minimised windows, app launch/quit.

    Volume answers use the REAL macOS format (`output volume:50, ... output muted:false`).
    """

    def __init__(self, *, running=("Finder", "Safari"), front="Safari", muted=False, **kw):
        super().__init__(**kw)
        self.running = list(running)
        self.front = front
        self.muted = muted
        self.minimised: set[tuple[str, str]] = set()
        self.launch_fails = False
        self.never_appears = False
        self.quit_blocked = False
        self.opened: list[list[str]] = []

    def __call__(self, argv, timeout=20.0):
        argv = list(argv)
        if argv[:2] == ["open", "-a"]:
            self.calls.append(argv)
            if self.launch_fails:
                return CommandResult(argv, 1, stderr="Unable to find application named 'Nope'")
            if not self.never_appears:
                if argv[2] not in self.running:
                    self.running.append(argv[2])
                self.front = argv[2]
            return CommandResult(argv, 0)
        if argv[:1] == ["open"]:
            self.calls.append(argv)
            self.opened.append(argv)
            return CommandResult(argv, 0)
        if argv[:2] == ["osascript", "-e"]:
            script = argv[2]
            if "get name of every application process" in script:
                self.calls.append(argv)
                return CommandResult(argv, 0, ", ".join(self.running))
            if "get name of first application process" in script:
                self.calls.append(argv)
                return CommandResult(argv, 0, self.front)
            if script.strip().endswith("to quit"):
                self.calls.append(argv)
                app = script.split('"')[1]
                if not self.quit_blocked and app in self.running:
                    self.running.remove(app)
                    if self.front == app:
                        self.front = "Finder"
                return CommandResult(argv, 0)
            if "AXMinimized" in script:
                self.calls.append(argv)
                app = script.split('process "')[1].split('"')[0]
                title = script.split('window "')[1].split('"')[0]
                if script.lstrip().startswith("tell application \"System Events\" to get"):
                    return CommandResult(argv, 0, "true" if (app, title) in self.minimised else "false")
                if script.strip().endswith("true"):
                    self.minimised.add((app, title))
                else:
                    self.minimised.discard((app, title))
                return CommandResult(argv, 0)
            if "set volume output muted" in script:
                self.calls.append(argv)
                self.muted = script.strip().endswith("true")
                return CommandResult(argv, 0)
            if "get volume settings" in script:
                self.calls.append(argv)
                return CommandResult(
                    argv, 0,
                    f"output volume:{self.volume}, input volume:75, alert volume:100, "
                    f"output muted:{str(self.muted).lower()}",
                )
            if "set volume output volume" in script:
                self.calls.append(argv)
                self.volume = int(script.split("output volume")[-1])
                return CommandResult(argv, 0)
            if "to activate" in script and "keystroke" not in script:
                self.calls.append(argv)
                self.front = script.split('"')[1]
                return CommandResult(argv, 0)
        return super().__call__(argv, timeout)


def make(**kw):
    runner = RichRunner(**kw)
    return DesktopController(runner, sleep=lambda s: None), runner


# -- item 1: honest outcomes ---------------------------------------------------


def test_outcome_words_and_json():
    ok_v = ControlResult("a", True, True, "x")
    ok_u = ControlResult("a", True, False, "x")
    bad = ControlResult("a", False, False, "x")
    cancelled = ControlResult("a", False, False, "x", cancelled=True)
    assert [r.outcome for r in (ok_v, ok_u, bad, cancelled)] == [
        "verified", "unverified", "failed", "cancelled"]
    assert ok_v.plain.startswith("Verified:")
    assert ok_u.plain.startswith("Not verified:")
    assert bad.plain.startswith("Failed:")
    assert cancelled.plain.startswith("Cancelled:")
    payload = ok_u.as_dict()
    assert payload["outcome"] == "unverified" and payload["plain"].startswith("Not verified")


def test_volume_reads_the_real_macos_answer_format():
    controller, runner = make(volume=33)
    assert controller.volume_get().detail == "output volume 33%"
    done = controller.volume_set(45)
    assert done.ok and done.verified and runner.volume == 45


def test_focus_verified_only_when_the_app_is_really_in_front():
    controller, runner = make(front="Mail")
    # the fake honours "activate", so Safari really comes to the front
    res = controller.focus_window("Safari", "Docs")
    assert res.outcome == "verified" and runner.front == "Safari"

    # app activates but something else keeps the front: do not claim success
    runner2 = RichRunner(front="Mail")
    ctl2 = DesktopController(runner2, sleep=lambda s: None)
    orig = runner2.__call__

    def stubborn(argv, timeout=20.0):
        res = orig(argv, timeout)
        runner2.front = "Mail"
        return res

    ctl2.runner = stubborn
    res2 = ctl2.focus_window("Safari", "Docs")
    assert res2.ok and not res2.verified and res2.outcome == "unverified"
    assert "Mail" in res2.detail  # tells the truth about what is in front

    missing = ctl2.focus_window("Safari", "No such window")
    assert missing.outcome == "failed"


def test_open_app_verified_when_running_and_in_front():
    controller, runner = make(running=("Finder",), front="Finder")
    res = controller.open_app("Notes")
    assert res.outcome == "verified" and "Notes" in res.detail
    assert res.data["launched_by_us"] is True
    assert ["open", "-a", "Notes"] in runner.calls


def test_open_app_failure_and_unverified_are_never_called_success():
    controller, runner = make()
    runner.launch_fails = True
    failed = controller.open_app("Nope")
    assert failed.outcome == "failed" and "Unable to find" in failed.detail

    runner.launch_fails = False
    runner.never_appears = True
    unseen = controller.open_app("Ghost")
    assert unseen.ok and unseen.outcome == "unverified"
    assert "could not see" in unseen.detail
    assert unseen.plain.startswith("Not verified")


def test_open_app_rejects_hostile_names():
    controller, runner = make()
    for bad in ('Safari"; do shell script "id', "-n", "", "a" * 90, "../x"):
        assert controller.open_app(bad).outcome == "failed", bad
    assert not any(c[:2] == ["open", "-a"] for c in runner.calls)


def test_open_url_is_honestly_unverified_and_http_only():
    controller, runner = make()
    res = controller.open_url("https://example.com/a?b=1")
    assert res.ok and res.outcome == "unverified"
    assert "cannot see" in res.detail and res.reversible is False
    assert runner.opened == [["open", "https://example.com/a?b=1"]]
    for bad in ("file:///etc/passwd", "javascript:alert(1)", "ftp://x", "https://a b", "", "https://x\n.com"):
        assert controller.open_url(bad).outcome == "failed", bad
    assert len(runner.opened) == 1


def test_close_window_says_up_front_it_cannot_be_undone():
    controller, runner = make(windows=[("Safari", "Docs")])
    res = controller.close_window("Safari", "Docs", confirmed=True)
    assert res.outcome == "verified" and res.reversible is False
    assert "cannot be undone" in res.undo_note.lower()
    assert controller.undo_policy("close_window")[0] is False
    assert controller.undo_policy("volume_set")[0] is True


# -- item 2: undo ----------------------------------------------------------------


def test_nothing_to_undo_is_a_clean_failure():
    controller, _ = make()
    res = controller.undo_last()
    assert res.outcome == "failed" and "nothing to undo" in res.detail.lower()
    assert controller.can_undo() is False


def test_focus_undo_brings_the_previous_app_back():
    controller, runner = make(front="Mail", windows=[("Safari", "Docs"), ("Mail", "Inbox")])
    assert controller.focus_window("Safari", "Docs").outcome == "verified"
    assert runner.front == "Safari" and controller.can_undo()
    res = controller.undo_last()
    assert res.action == "undo_last" and res.outcome == "verified"
    assert runner.front == "Mail"
    assert not controller.can_undo()  # an undo is not itself undoable


def test_open_app_undo_quits_only_what_we_launched():
    controller, runner = make(running=("Finder", "Safari"), front="Safari")
    controller.open_app("Notes")
    assert "Notes" in runner.running
    res = controller.undo_last()
    assert res.outcome == "verified" and "Notes" not in runner.running
    assert "quit" in res.detail.lower()

    # already open before: we did not launch it, so we never quit it
    again = controller.open_app("Safari")
    assert again.data["launched_by_us"] is False
    assert "already" in again.detail.lower()
    assert controller.can_undo() is False
    assert "Safari" in runner.running


def test_open_app_undo_reports_when_the_app_refuses_to_quit():
    controller, runner = make(front="Safari")
    controller.open_app("Notes")
    runner.quit_blocked = True
    res = controller.undo_last()
    assert res.outcome == "failed" and "still running" in res.detail
    assert "Notes" in runner.running


def test_volume_and_mute_undo_restore_the_old_values():
    controller, runner = make(volume=30)
    assert controller.volume_set(80).verified
    assert controller.mute_set(True).outcome == "verified" and runner.muted is True
    assert controller.undo_last().outcome == "verified" and runner.muted is False
    assert controller.undo_last().outcome == "verified" and runner.volume == 30
    assert controller.undo_last().outcome == "failed"  # stack empty


def test_brightness_undo_restores_the_old_value():
    controller, runner = make(brightness=0.4)
    assert controller.brightness_set(80).outcome == "verified"
    assert controller.undo_last().outcome == "verified"
    assert round(runner.brightness * 100) == 40


def test_minimise_and_undo():
    controller, runner = make(windows=[("Safari", "Docs")])
    res = controller.minimise_window("Safari", "Docs")
    assert res.outcome == "verified" and ("Safari", "Docs") in runner.minimised
    assert controller.minimise_window("Safari", "").outcome == "failed"
    assert controller.undo_last().outcome == "verified"
    assert ("Safari", "Docs") not in runner.minimised


def test_irreversible_action_leaves_a_barrier_so_undo_never_undoes_something_older():
    controller, runner = make(volume=30, windows=[("Safari", "Docs")])
    controller.volume_set(60)
    controller.close_window("Safari", "Docs", confirmed=True)
    res = controller.undo_last()
    assert res.outcome == "failed" and "cannot be undone" in res.detail.lower()
    assert "close" in res.detail.lower()
    assert runner.volume == 60  # the older volume change was NOT silently reverted
    # F4 (round 2): the barrier is NOT a one-shot. A second undo never reaches
    # the older volume change behind it.
    again = controller.undo_last()
    assert again.outcome == "failed" and runner.volume == 60
    assert controller.undo_last().outcome == "failed" and runner.volume == 60
    assert controller.can_undo() is False  # nothing reversible is on top any more


def test_wifi_undo_needs_confirmation_the_model_cannot_supply():
    runner = RichRunner(wifi_power="On")
    asked = []
    controller = DesktopController(runner, confirm=lambda a, t: asked.append((a, t)) or False,
                                   sleep=lambda s: None)
    assert controller.wifi_power(False, confirmed=True).outcome == "verified"
    blocked = controller.undo_last()
    assert blocked.cancelled and runner.wifi_power == "Off"
    assert asked and asked[0][0] == "undo_last"
    assert controller.can_undo()  # still there, waiting for a real yes
    done = controller.undo_last(confirmed=True)
    assert done.outcome == "verified" and runner.wifi_power == "On"
    # a bare False from a caller is a refusal, never a pass
    controller.wifi_power(False, confirmed=True)
    assert controller.undo_last(confirmed=False).cancelled


def test_peek_and_stack_cap():
    controller, _ = make(volume=10)
    for i in range(30):
        controller.volume_set(11 + i)
    assert len(controller.undo_stack) == 20
    peek = controller.peek_undo()
    assert peek is not None and "volume" in peek.description.lower()
    assert peek.needs_confirm is False


# -- round 2 (row 2376): F4 F15 F16 F17 ------------------------------------------


def test_second_undo_after_a_barrier_never_reverts_an_older_action():
    controller, runner = make(volume=30, windows=[("Safari", "Docs")])
    controller.volume_set(60)
    controller.close_window("Safari", "Docs", confirmed=True)
    assert "cannot be undone" in controller.undo_last().detail.lower()
    second = controller.undo_last()
    assert second.outcome == "failed" and runner.volume == 60
    assert controller.undo_stack == [] or all(e.irreversible for e in controller.undo_stack)


def test_undoing_flag_is_per_thread_so_a_concurrent_action_keeps_its_undo_entry():
    import threading

    from jarvis.desktop_control import UndoEntry

    controller, runner = make(volume=30)
    inside, release = threading.Event(), threading.Event()

    def slow_undo():
        inside.set()
        release.wait(5)
        return ControlResult("noop", True, True, "done", [], False, False, None)

    controller.undo_stack.append(UndoEntry("focus_window", "slow", slow_undo))
    worker = threading.Thread(target=controller.undo_last)
    worker.start()
    assert inside.wait(5)
    # another thread's action while the undo runs. (A real second action would now answer "busy" because
    # of the one-acting-agent lock; this test is about the per-thread undoing flag, so push its entry.)
    controller._push(UndoEntry("volume_set", "set volume back to 30%", lambda: None))
    release.set()
    worker.join(5)
    assert any("volume" in e.description.lower() for e in controller.undo_stack)


def test_undo_for_a_changed_top_entry_is_refused_not_applied_to_another_entry():
    runner = RichRunner(wifi_power="On", volume=30)
    controller = DesktopController(runner, sleep=lambda s: None)
    controller.wifi_power(False, confirmed=True)
    seen = controller.peek_undo()
    controller.volume_set(80)  # something else lands before the confirmed undo
    res = controller.undo_last(confirmed=True, entry=seen)
    assert res.outcome == "failed" and "changed" in res.detail.lower()
    assert runner.volume == 80 and runner.wifi_power == "Off"  # nothing was reverted
    assert controller.peek_undo() is not seen  # the newer entry is still on top


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_open_app_undo_expires_after_a_few_minutes():
    clock = Clock()
    runner = RichRunner(running=("Finder", "Safari"), front="Safari")
    controller = DesktopController(runner, sleep=lambda s: None, clock=clock)
    controller.open_app("Notes")
    runner.front = "Safari"
    clock.now += 6 * 60
    res = controller.undo_last()
    assert res.outcome == "failed" and "too long ago" in res.detail.lower()
    assert "Notes" in runner.running  # never quit late


def test_open_app_undo_skips_the_quit_when_the_app_is_in_front_and_in_use():
    clock = Clock()
    runner = RichRunner(running=("Finder", "Safari"), front="Safari")
    controller = DesktopController(runner, sleep=lambda s: None, clock=clock)
    controller.open_app("Notes")
    assert runner.front == "Notes"
    clock.now += 120  # two minutes later you are still working in it
    res = controller.undo_last()
    assert res.outcome == "failed" and "in use" in res.detail.lower()
    assert "Notes" in runner.running
