"""Row 2385 W2 item 2: system-wide Esc rides on the optional key tap (default off, never prompts)."""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from jarvis import hotkey as hk  # noqa: E402
from jarvis.desktop_control import ActingLock  # noqa: E402
from jarvis.hotkey import HoldToTalk, HotkeyConfig, HotkeyStatus, KeyEvent, QuartzEventSource, SystemHotkey  # noqa: E402
from jarvis.killswitch import KillSwitch  # noqa: E402


class Clock:
    t = 5.0

    def __call__(self):
        return self.t


class FakeSource:
    def __init__(self):
        self.started = 0
        self.emit = None

    def start(self, on_event):
        self.started += 1
        self.emit = on_event
        return HotkeyStatus("ok", "")

    def stop(self):
        pass


def rig(system_wide=True, killswitch=True):
    clock = Clock()
    ks = KillSwitch(clock=clock, lock=ActingLock())
    hits = []
    ks.register_listener(hits.append)
    hold = HoldToTalk(start=lambda: None, finish=lambda: None, stop=lambda: None, state=lambda: "idle")
    source = FakeSource()
    sysk = SystemHotkey(HotkeyConfig(system_wide=system_wide), hold, source, killswitch=ks if killswitch else None)
    return sysk, source, ks, hits, clock


def test_two_system_wide_escapes_trigger_the_kill_switch():
    sysk, source, ks, hits, clock = rig()
    assert sysk.start().state == "ok"
    source.emit(KeyEvent("down", "escape", frozenset()))
    source.emit(KeyEvent("up", "escape", frozenset()))
    clock.t += 0.4
    source.emit(KeyEvent("down", "escape", frozenset()))
    assert len(hits) == 1 and hits[0]["reason"] == "esc-twice"


def test_key_repeat_escape_is_not_a_second_press():
    sysk, source, ks, hits, clock = rig()
    sysk.start()
    source.emit(KeyEvent("down", "escape", frozenset()))
    clock.t += 0.4
    source.emit(KeyEvent("down", "escape", frozenset(), repeat=True))
    assert hits == []


def test_system_wide_off_means_no_tap_and_no_kill_switch_from_it():
    sysk, source, ks, hits, clock = rig(system_wide=False)
    sysk.start()
    assert source.started == 0 and sysk.status.state == "off"


def test_escape_with_modifiers_is_not_the_kill_key():
    sysk, source, ks, hits, clock = rig()
    sysk.start()
    source.emit(KeyEvent("down", "escape", frozenset({"cmd"})))
    clock.t += 0.3
    source.emit(KeyEvent("down", "escape", frozenset({"cmd"})))
    assert hits == []


def test_without_a_kill_switch_escape_is_ignored_as_before():
    sysk, source, ks, hits, clock = rig(killswitch=False)
    sysk.start()
    source.emit(KeyEvent("down", "escape", frozenset()))
    clock.t += 0.3
    source.emit(KeyEvent("down", "escape", frozenset()))
    assert hits == []


def test_a_broken_kill_switch_never_breaks_the_talk_key():
    sysk, source, ks, hits, clock = rig()
    sysk.killswitch = SimpleNamespace(on_esc=lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    sysk.start()
    source.emit(KeyEvent("down", "escape", frozenset()))  # must not raise into the tap thread


def test_quartz_escape_keycode_is_translated():
    assert hk._KEYCODES[53] == "escape"
    calls = SimpleNamespace(enabled=[])
    q = SimpleNamespace(
        CGPreflightListenEventAccess=lambda: True, kCGEventKeyDown=10, kCGEventKeyUp=11,
        kCGSessionEventTap=1, kCGHeadInsertEventTap=2, kCGEventTapOptionListenOnly=3,
        CGEventTapCreate=lambda *a: object(), CFMachPortCreateRunLoopSource=lambda *a: object(),
        CFRunLoopGetCurrent=lambda: object(), CFRunLoopAddSource=lambda *a: None, kCFRunLoopCommonModes=0,
        CGEventTapEnable=lambda tap, on: calls.enabled.append(on), CFRunLoopRun=lambda: None,
        CFRunLoopStop=lambda loop: None,
        kCGKeyboardEventKeycode=9, kCGKeyboardEventAutorepeat=8,
        CGEventGetIntegerValueField=lambda ev, field: ev[field], CGEventGetFlags=lambda ev: ev["flags"],
    )
    got = []
    source = QuartzEventSource(lambda: q)
    assert source.start(got.append).state == "ok"
    source._callback(None, q.kCGEventKeyDown, {9: 53, 8: 0, "flags": 0}, None)
    assert got == [KeyEvent("down", "escape", frozenset(), False)]
    source.stop()
