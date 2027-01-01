"""Hold-to-talk hotkey: key text, state machine, fake event source, Quartz seam, Qt filter (row 2365, H3 item 3).

No real keyboard, no Quartz, no audio: everything goes through fakes.
"""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest  # noqa: E402

from jarvis import hotkey as hk  # noqa: E402
from jarvis.hotkey import (  # noqa: E402
    HoldToTalk, HotkeyConfig, HotkeyStatus, KeyEvent, QuartzEventSource, SystemHotkey,
    open_privacy_pane, parse_key,
)


# -- key text and config -------------------------------------------------------


def test_parse_key_accepts_combos_and_normalises():
    assert parse_key("Ctrl+Option+Space").text == "ctrl+alt+space"
    assert parse_key("cmd+shift+k").mods == frozenset({"cmd", "shift"})
    assert parse_key("F6").text == "f6"
    assert parse_key("alt+enter").key == "return"


@pytest.mark.parametrize("bad", ["", "+", "ctrl+", "bogus+space", "k", "5", "esc", "ctrl+esc", "ctrl+??", "ctrl+f21"])
def test_parse_key_rejects_what_would_break_typing_or_stop(bad):
    with pytest.raises(ValueError):
        parse_key(bad)


def test_config_defaults_are_safe_and_off_for_system_wide():
    cfg = HotkeyConfig.from_raw({})
    assert cfg.in_app is True and cfg.system_wide is False
    assert cfg.mode == "hold" and cfg.key == hk.DEFAULT_KEY and cfg.problems == ()


def test_config_bad_values_fall_back_and_are_reported():
    cfg = HotkeyConfig.from_raw({"hotkey": {"key": "k", "mode": "double", "system_wide": "yes", "in_app": 1}})
    assert cfg.key == hk.DEFAULT_KEY and cfg.mode == "hold"
    assert cfg.system_wide is False and cfg.in_app is True
    assert len(cfg.problems) == 4
    good = HotkeyConfig.from_raw({"hotkey": {"key": "F5", "mode": "TOGGLE", "system_wide": True}})
    assert (good.key, good.mode, good.system_wide) == ("f5", "toggle", True)
    assert HotkeyConfig.from_raw(None).key == hk.DEFAULT_KEY  # junk never raises


def test_shipped_config_has_the_hotkey_section_default_off():
    import yaml

    raw = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "jarvis.yaml").read_text())
    section = raw["hotkey"]
    assert section["system_wide"] is False and section["in_app"] is True
    assert HotkeyConfig.from_raw(raw).problems == ()


# -- state machine ----------------------------------------------------------------


class Rig:
    def __init__(self, mode="hold", state="idle", guard=False):
        self.calls: list[str] = []
        self.state = state
        self.guard = guard
        self.hold = HoldToTalk(
            mode=mode,
            start=lambda: (self.calls.append("start"), setattr(self, "state", "listening")),
            finish=lambda: (self.calls.append("finish"), setattr(self, "state", "thinking")),
            stop=lambda: self.calls.append("stop"),
            state=lambda: self.state,
            guard_active=lambda: self.guard,
        )


def test_hold_press_starts_release_finishes_and_repeat_is_ignored():
    rig = Rig()
    assert rig.hold.on_press() == "started"
    assert rig.hold.on_press() == "ignored" and rig.hold.on_press() == "ignored"  # auto-repeat
    assert rig.hold.on_release() == "finished"
    assert rig.calls == ["start", "finish"]
    assert rig.hold.on_release() == "ignored"  # stray release


def test_hold_does_not_finish_a_turn_the_orb_started():
    rig = Rig(state="listening")
    assert rig.hold.on_press() == "ignored"
    assert rig.hold.on_release() == "ignored"
    assert rig.calls == []


def test_press_while_speaking_or_inside_echo_tail_only_stops_never_opens_the_mic():
    for kwargs in ({"state": "speaking"}, {"state": "idle", "guard": True}):
        rig = Rig(**kwargs)
        assert rig.hold.on_press() == "stopped"
        assert rig.hold.on_release() == "ignored"
        assert rig.calls == ["stop"]  # no "start": we would hear ourselves


def test_press_while_thinking_is_ignored():
    rig = Rig(state="thinking")
    assert rig.hold.on_press() == "ignored" and rig.calls == []


def test_toggle_mode_press_starts_and_next_press_finishes():
    rig = Rig(mode="toggle")
    assert rig.hold.on_press() == "started"
    assert rig.hold.on_release() == "ignored"
    assert rig.hold.on_press() == "finished"
    assert rig.calls == ["start", "finish"]


# -- system-wide layer with a fake event source ---------------------------------


class FakeSource:
    def __init__(self, status=None):
        self.status = status or HotkeyStatus("ok", "")
        self.started = 0
        self.stopped = 0
        self.emit = None

    def start(self, on_event):
        self.started += 1
        self.emit = on_event
        return self.status

    def stop(self):
        self.stopped += 1


def make_system(rig, *, system_wide=True, status=None, key="ctrl+alt+space"):
    cfg = HotkeyConfig(key=key, system_wide=system_wide)
    source = FakeSource(status)
    return SystemHotkey(cfg, rig.hold, source), source


def test_system_wide_is_off_by_default_and_never_touches_the_source():
    rig = Rig()
    sysk, source = make_system(rig, system_wide=False)
    status = sysk.start()
    assert status.state == "off" and source.started == 0
    assert "inside this app" in status.message


def test_fake_source_drives_hold_to_talk_end_to_end():
    rig = Rig()
    sysk, source = make_system(rig)
    assert sysk.start().state == "ok" and "hold ctrl+alt+space" in sysk.status.message
    mods = frozenset({"ctrl", "alt"})
    source.emit(KeyEvent("down", "space", frozenset({"ctrl"})))       # wrong modifiers
    source.emit(KeyEvent("down", "k", mods))                          # wrong key
    assert rig.calls == []
    source.emit(KeyEvent("down", "space", mods))
    source.emit(KeyEvent("down", "space", mods, repeat=True))         # auto-repeat
    source.emit(KeyEvent("up", "space", frozenset()))                 # modifiers released first
    assert rig.calls == ["start", "finish"]
    sysk.stop()
    assert source.stopped == 1 and sysk.status.state == "off"


def test_permission_missing_is_a_plain_status_not_a_crash():
    rig = Rig()
    needs = hk.status_needs_permission()
    sysk, source = make_system(rig, status=needs)
    status = sysk.start()
    assert status.needs_permission and status.message.startswith("Needs permission:")
    assert "Privacy" in status.message and "Accessibility" in status.message
    assert status.pane == "accessibility"
    sysk.stop()  # stopping something that never ran is fine
    assert source.stopped == 0


def test_dispatch_hook_lets_the_app_hop_to_its_own_thread():
    rig = Rig()
    queued = []
    cfg = HotkeyConfig(system_wide=True)
    source = FakeSource()
    sysk = SystemHotkey(cfg, rig.hold, source, dispatch=queued.append)
    sysk.start()
    source.emit(KeyEvent("down", "space", frozenset({"ctrl", "alt"})))
    assert rig.calls == [] and len(queued) == 1  # nothing ran on the source thread
    queued[0]()
    assert rig.calls == ["start"]


# -- the Quartz seam (fake module: PyObjC is not installed in this venv) ----------


def fake_quartz(*, allowed=True, tap=True):
    calls = SimpleNamespace(requested=0, created=0, enabled=[], run=0, stopped=0)

    def request(*_a, **_k):  # must NEVER be called: it would pop the macOS permission prompt
        calls.requested += 1
        raise AssertionError("permission was requested")

    def create(*_a, **_k):
        calls.created += 1
        return object() if tap else None

    q = SimpleNamespace(
        CGPreflightListenEventAccess=lambda: allowed,
        CGRequestListenEventAccess=request,
        kCGEventKeyDown=10, kCGEventKeyUp=11, kCGSessionEventTap=1, kCGHeadInsertEventTap=0,
        kCGEventTapOptionListenOnly=1, kCGKeyboardEventKeycode=9, kCGKeyboardEventAutorepeat=8,
        kCGEventTapDisabledByTimeout=0xFFFFFFFE, kCGEventTapDisabledByUserInput=0xFFFFFFFF,
        kCFRunLoopCommonModes="common",
        CGEventTapCreate=create,
        CFMachPortCreateRunLoopSource=lambda *a: "source",
        CFRunLoopGetCurrent=lambda: "loop",
        CFRunLoopAddSource=lambda *a: None,
        CGEventTapEnable=lambda tap_, on: calls.enabled.append(on),
        CFRunLoopRun=lambda: setattr(calls, "run", calls.run + 1),
        CFRunLoopStop=lambda loop: setattr(calls, "stopped", calls.stopped + 1),
        CFMachPortInvalidate=lambda tap_: setattr(calls, "invalidated", getattr(calls, "invalidated", 0) + 1),
        CGEventGetIntegerValueField=lambda ev, field: ev[field],
        CGEventGetFlags=lambda ev: ev["flags"],
    )
    return q, calls


def test_missing_pyobjc_is_unavailable_not_a_crash():
    def boom():
        raise ModuleNotFoundError("No module named 'Quartz'")

    status = QuartzEventSource(boom).start(lambda e: None)
    assert status.state == "unavailable" and "inside this app" in status.message


def test_quartz_without_permission_reports_it_and_never_prompts():
    q, calls = fake_quartz(allowed=False)
    status = QuartzEventSource(lambda: q).start(lambda e: None)
    assert status.needs_permission and calls.created == 0 and calls.requested == 0
    q2, calls2 = fake_quartz(allowed=True, tap=False)  # preflight true but the tap is refused
    assert QuartzEventSource(lambda: q2).start(lambda e: None).needs_permission
    assert calls2.requested == 0


def test_quartz_events_are_translated_to_key_events():
    q, calls = fake_quartz()
    got = []
    source = QuartzEventSource(lambda: q)
    assert source.start(got.append).state == "ok"
    ev = {9: 49, 8: 0, "flags": 0x40000 | 0x80000}  # space, ctrl+alt
    source._callback(None, q.kCGEventKeyDown, ev, None)
    source._callback(None, q.kCGEventKeyUp, {9: 49, 8: 0, "flags": 0}, None)
    source._callback(None, q.kCGEventKeyDown, {9: 999, 8: 0, "flags": 0}, None)  # unknown key
    assert got == [KeyEvent("down", "space", frozenset({"ctrl", "alt"}), False),
                   KeyEvent("up", "space", frozenset(), False)]
    source._callback(None, q.kCGEventTapDisabledByTimeout, None, None)  # macOS paused the tap
    assert calls.enabled[-1] is True
    source.stop()
    assert calls.stopped == 1 and False in calls.enabled


def test_open_privacy_pane_uses_the_right_url_and_survives_failure():
    seen = []
    assert open_privacy_pane("accessibility", seen.append) is True
    assert seen[0][0] == "open" and seen[0][1].endswith("Privacy_Accessibility")
    open_privacy_pane("input_monitoring", seen.append)
    assert seen[1][1].endswith("Privacy_ListenEvent")
    open_privacy_pane("nonsense", seen.append)
    assert seen[2][1].endswith("Privacy_Accessibility")

    def boom(argv):
        raise OSError("no open")

    assert open_privacy_pane("accessibility", boom) is False


# -- the in-app Qt filter -------------------------------------------------------------


@pytest.fixture(scope="module")
def qapp():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def key_event(kind, key, mods, repeat=False):
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QKeyEvent

    typ = QEvent.Type.KeyPress if kind == "down" else QEvent.Type.KeyRelease
    return QKeyEvent(typ, key, mods, "", repeat, 1)


def test_qt_filter_presses_releases_and_consumes_only_our_key(qapp):
    from PySide6.QtCore import QObject, Qt

    rig = Rig()
    flt = hk.make_qt_filter(parse_key("ctrl+space"), rig.hold)
    ctrl = Qt.KeyboardModifier.MetaModifier if sys.platform == "darwin" else Qt.KeyboardModifier.ControlModifier
    target = QObject()
    # unrelated key / wrong modifiers pass through untouched (typing is never eaten)
    assert flt.eventFilter(target, key_event("down", Qt.Key.Key_A, Qt.KeyboardModifier.NoModifier)) is False
    assert flt.eventFilter(target, key_event("down", Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier)) is False
    assert rig.calls == []
    assert flt.eventFilter(target, key_event("down", Qt.Key.Key_Space, ctrl)) is True
    assert flt.eventFilter(target, key_event("down", Qt.Key.Key_Space, ctrl, repeat=True)) is True
    assert flt.eventFilter(target, key_event("up", Qt.Key.Key_Space, ctrl, repeat=True)) is True  # repeat release
    assert rig.calls == ["start"]
    assert flt.eventFilter(target, key_event("up", Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier)) is True
    assert rig.calls == ["start", "finish"]
    # a space release with no hold in progress belongs to the text field
    assert flt.eventFilter(target, key_event("up", Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier)) is False
    flt.enabled = False
    assert flt.eventFilter(target, key_event("down", Qt.Key.Key_Space, ctrl)) is False


# -- round 2 (row 2376): F18 F19 F7 -----------------------------------------------


def test_missing_preflight_function_means_unavailable_and_no_tap_is_created():
    q, calls = fake_quartz()
    del q.CGPreflightListenEventAccess  # an older bridge: we cannot check without prompting
    status = QuartzEventSource(lambda: q).start(lambda e: None)
    assert status.state == "unavailable"
    assert calls.created == 0 and calls.requested == 0


def test_start_is_ok_only_when_the_run_thread_signals_success():
    q, calls = fake_quartz()

    def boom(*_a):
        raise RuntimeError("no run loop source")

    q.CFMachPortCreateRunLoopSource = boom
    source = QuartzEventSource(lambda: q)
    status = source.start(lambda e: None)
    assert status.state == "error" and "RuntimeError" in status.message
    assert source._tap is None  # nothing half-started is left behind


def test_stop_invalidates_the_mach_port_and_joins_the_thread():
    q, calls = fake_quartz()
    source = QuartzEventSource(lambda: q)
    assert source.start(lambda e: None).state == "ok"
    thread = source._thread
    source.stop()
    assert getattr(calls, "invalidated", 0) == 1
    assert thread is not None and not thread.is_alive()
    assert source._thread is None
    source.stop()  # a second stop is harmless
    assert getattr(calls, "invalidated", 0) == 1


def test_hold_reset_finishes_a_held_press_so_the_mic_never_stays_open():
    rig = Rig()
    assert rig.hold.on_press() == "started"
    assert rig.hold.reset() == "finished"
    assert rig.calls == ["start", "finish"]
    assert rig.hold.reset() == "ignored"  # nothing held: nothing to do
    # a later release of the same physical key does nothing twice
    assert rig.hold.on_release() == "ignored" and rig.calls == ["start", "finish"]


def test_qt_filter_resets_a_held_key_on_focus_loss(qapp):
    from PySide6.QtCore import QEvent, QObject, Qt

    rig = Rig()
    flt = hk.make_qt_filter(parse_key("space"), rig.hold)
    target = QObject()
    nomod = Qt.KeyboardModifier.NoModifier
    assert flt.eventFilter(target, key_event("down", Qt.Key.Key_Space, nomod)) is True
    assert rig.calls == ["start"]
    flt.eventFilter(target, QEvent(QEvent.Type.WindowDeactivate))
    assert rig.calls == ["start", "finish"]
    # the app going to the background does the same
    rig.state = "idle"
    assert flt.eventFilter(target, key_event("down", Qt.Key.Key_Space, nomod)) is True
    flt.app_state_changed(Qt.ApplicationState.ApplicationInactive)
    assert rig.calls == ["start", "finish", "start", "finish"]


def test_qt_filter_max_hold_watchdog_releases_a_stuck_key(qapp):
    from PySide6.QtCore import QObject, Qt

    rig = Rig()
    flt = hk.make_qt_filter(parse_key("space"), rig.hold, max_hold_ms=50)
    assert flt.eventFilter(QObject(), key_event("down", Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier)) is True
    assert flt.watchdog.isActive()
    flt.watchdog.timeout.emit()  # the timer firing, without waiting for real time
    assert rig.calls == ["start", "finish"]
    assert not flt.watchdog.isActive()
    # a normal release stops the watchdog
    flt.eventFilter(QObject(), key_event("down", Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier))
    rig.state = "listening"
    flt.eventFilter(QObject(), key_event("up", Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier))
    assert not flt.watchdog.isActive()
