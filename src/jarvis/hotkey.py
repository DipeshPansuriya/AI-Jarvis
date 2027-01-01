"""Hold-to-talk hotkey (row 2365, lane H3).

Two layers, so the app works without any macOS permission:

1. **In-app key** (default on): a Qt event filter on this app only. It sees
   keys while one of our windows is focused. No permission needed.
2. **System-wide key** (default OFF, optional): a listen-only macOS event tap
   (Quartz). It needs the user to allow this app in System Settings > Privacy &
   Security (Accessibility or Input Monitoring). This module NEVER triggers the
   macOS permission prompt: it only checks (``CGPreflightListenEventAccess``)
   and reports a plain status so Settings can explain and offer a button.

The system-wide tap can also forward Esc key-downs to the kill switch (``killswitch.py``, row 2385):
two Esc presses stop speech, the turn and desktop actions. It only exists while the tap runs, so it
is off by default and never prompts; inside our windows the UI calls ``KillSwitch.on_esc()`` itself.

Both layers feed one small state machine, :class:`HoldToTalk`, which calls the
same start / finish / stop actions as the orb. It honours the echo guard (never
opens the mic while we are speaking) and Stop.

Everything that touches the OS is behind an injectable seam (``EventSource``,
``opener``) so the tests use a fake event source and never touch the keyboard.
"""

from __future__ import annotations

import importlib
import subprocess
import threading
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Protocol

DEFAULT_KEY = "ctrl+alt+space"
MODES = ("hold", "toggle")
DEFAULT_MODE = "hold"

PRIVACY_PANES = {
    "accessibility": "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility",
    "input_monitoring": "x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent",
}

_MOD_ALIASES = {
    "ctrl": "ctrl", "control": "ctrl",
    "alt": "alt", "option": "alt", "opt": "alt",
    "cmd": "cmd", "command": "cmd",
    "shift": "shift",
}
_NAMED_KEYS = {"space", "tab", "return", "enter", "escape", "esc"}
_FKEYS = {f"f{i}" for i in range(1, 21)}


# ---------------------------------------------------------------------------
# key text
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KeySpec:
    mods: frozenset[str]
    key: str

    @property
    def text(self) -> str:
        order = ("ctrl", "alt", "shift", "cmd")
        return "+".join([m for m in order if m in self.mods] + [self.key])

    def matches_down(self, key: str, mods: Iterable[str]) -> bool:
        return key == self.key and frozenset(mods) == self.mods

    def matches_up(self, key: str) -> bool:
        # Modifiers are often let go first; the key release alone ends the hold.
        return key == self.key


def parse_key(text: str) -> KeySpec:
    """``"ctrl+alt+space"`` -> KeySpec. Raises ValueError with a plain reason."""
    parts = [p.strip().casefold() for p in str(text or "").split("+") if p.strip()]
    if not parts:
        raise ValueError("the key is empty")
    key = parts[-1]
    mods: set[str] = set()
    for part in parts[:-1]:
        if part not in _MOD_ALIASES:
            raise ValueError(f"unknown modifier {part!r}")
        mods.add(_MOD_ALIASES[part])
    if key == "enter":
        key = "return"
    if key == "esc":
        key = "escape"
    is_plain = len(key) == 1 and key.isalnum()
    if not (is_plain or key in _NAMED_KEYS or key in _FKEYS):
        raise ValueError(f"unsupported key {key!r} (use a letter, digit, space, tab, return or F1-F20)")
    if key == "escape":
        raise ValueError("Esc is reserved for Stop")
    if is_plain and not mods:
        raise ValueError("a plain letter or digit needs a modifier (ctrl, alt, cmd or shift), "
                         "or it would fire while you type")
    return KeySpec(frozenset(mods), key)


@dataclass(frozen=True)
class HotkeyConfig:
    in_app: bool = True
    key: str = DEFAULT_KEY
    mode: str = DEFAULT_MODE
    system_wide: bool = False
    problems: tuple[str, ...] = ()

    @property
    def spec(self) -> KeySpec:
        return parse_key(self.key)

    @classmethod
    def from_raw(cls, raw: dict | None) -> "HotkeyConfig":
        """Read the ``hotkey:`` section. Never raises: a bad value falls back and is reported."""
        section = (raw or {}).get("hotkey") if isinstance(raw, dict) else None
        section = section if isinstance(section, dict) else {}
        problems: list[str] = []

        def flag(name: str, default: bool) -> bool:
            value = section.get(name, default)
            if isinstance(value, bool):
                return value
            problems.append(f"hotkey.{name} must be true or false; using {default}")
            return default

        key = str(section.get("key") or DEFAULT_KEY)
        try:
            parse_key(key)
        except ValueError as exc:
            problems.append(f"hotkey.key {key!r}: {exc}; using {DEFAULT_KEY}")
            key = DEFAULT_KEY
        mode = str(section.get("mode") or DEFAULT_MODE).strip().casefold()
        if mode not in MODES:
            problems.append(f"hotkey.mode {mode!r} is not one of {MODES}; using {DEFAULT_MODE}")
            mode = DEFAULT_MODE
        return cls(
            in_app=flag("in_app", True),
            key=parse_key(key).text,
            mode=mode,
            system_wide=flag("system_wide", False),
            problems=tuple(problems),
        )


# ---------------------------------------------------------------------------
# the state machine (same actions as the orb)
# ---------------------------------------------------------------------------


class HoldToTalk:
    """Press / release -> the orb's start, finish and stop actions.

    ``state()`` returns the voice state ("idle", "listening", "thinking",
    "speaking"); ``guard_active()`` is the echo guard. While we are speaking or
    inside the echo tail a press only STOPS playback: opening the microphone
    then would listen to our own voice.
    """

    def __init__(
        self,
        *,
        mode: str = DEFAULT_MODE,
        start: Callable[[], None],
        finish: Callable[[], None],
        stop: Callable[[], None],
        state: Callable[[], str],
        guard_active: Callable[[], bool] = lambda: False,
    ):
        self.mode = mode if mode in MODES else DEFAULT_MODE
        self._start, self._finish, self._stop = start, finish, stop
        self._state, self._guard = state, guard_active
        self._down = False
        self._started = False  # this press is the one that opened the mic

    def on_press(self) -> str:
        if self._down:
            return "ignored"  # key auto-repeat while held
        self._down = True
        state = self._state()
        if state == "thinking":
            return "ignored"
        if state == "speaking" or self._guard():
            self._stop()
            return "stopped"
        if self.mode == "toggle":
            if state == "listening":
                self._finish()
                return "finished"
            self._start()
            return "started"
        if state == "listening":
            return "ignored"  # the orb already opened the mic; do not fight it
        self._start()
        self._started = True
        return "started"

    def reset(self) -> str:
        """Focus lost or the key is stuck: treat it as a release so the mic is never left open."""
        return self.on_release()

    def on_release(self) -> str:
        was_down, self._down = self._down, False
        started, self._started = self._started, False
        if not was_down or self.mode != "hold" or not started:
            return "ignored"
        if self._state() == "listening":
            self._finish()
            return "finished"
        return "ignored"


# ---------------------------------------------------------------------------
# system-wide layer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KeyEvent:
    kind: str  # "down" | "up"
    key: str
    mods: frozenset[str] = frozenset()
    repeat: bool = False


@dataclass(frozen=True)
class HotkeyStatus:
    """Plain status for Settings. state: off | ok | needs_permission | unavailable | error."""

    state: str
    message: str
    pane: str = ""

    @property
    def needs_permission(self) -> bool:
        return self.state == "needs_permission"


class EventSource(Protocol):
    """Anything that can report key events (Quartz in the app, a fake in tests)."""

    def start(self, on_event: Callable[[KeyEvent], None]) -> HotkeyStatus:
        """Start reporting key events to ``on_event``."""

    def stop(self) -> None:
        """Stop reporting key events."""


def status_off(_spec_text: str = DEFAULT_KEY) -> HotkeyStatus:
    return HotkeyStatus("off", "System-wide key is off. The talk key works inside this app only.")


def status_ok(spec_text: str) -> HotkeyStatus:
    return HotkeyStatus("ok", f"System-wide key is on: hold {spec_text} anywhere on this Mac.")


def status_needs_permission() -> HotkeyStatus:
    return HotkeyStatus(
        "needs_permission",
        "Needs permission: open System Settings > Privacy & Security > Accessibility "
        "(or Input Monitoring), allow this app, then turn this on again.",
        pane="accessibility",
    )


def status_unavailable() -> HotkeyStatus:
    return HotkeyStatus(
        "unavailable",
        "The system-wide key is not available in this build (the macOS Quartz bridge is not installed). "
        "The talk key still works inside this app.",
    )


# macOS virtual key codes (kVK_*) for the keys parse_key accepts.
_KEYCODES: dict[int, str] = {
    0: "a", 1: "s", 2: "d", 3: "f", 4: "h", 5: "g", 6: "z", 7: "x", 8: "c", 9: "v", 11: "b",
    12: "q", 13: "w", 14: "e", 15: "r", 16: "y", 17: "t", 18: "1", 19: "2", 20: "3", 21: "4",
    22: "6", 23: "5", 25: "9", 26: "7", 28: "8", 29: "0", 31: "o", 32: "u", 34: "i", 35: "p",
    37: "l", 38: "j", 40: "k", 45: "n", 46: "m", 36: "return", 48: "tab", 49: "space", 53: "escape",
    122: "f1", 120: "f2", 99: "f3", 118: "f4", 96: "f5", 97: "f6", 98: "f7", 100: "f8",
    101: "f9", 109: "f10", 103: "f11", 111: "f12", 105: "f13", 107: "f14", 113: "f15",
    106: "f16", 64: "f17", 79: "f18", 80: "f19", 90: "f20",
}
_FLAG_MASKS = {"shift": 0x20000, "ctrl": 0x40000, "alt": 0x80000, "cmd": 0x100000}


def mods_from_flags(flags: int) -> frozenset[str]:
    return frozenset(name for name, mask in _FLAG_MASKS.items() if int(flags) & mask)


class QuartzEventSource:
    """Listen-only key tap. Never asks macOS for permission; it only checks.

    ``quartz_loader`` is injectable for tests. A missing PyObjC Quartz module is
    the status ``unavailable``, a missing permission is ``needs_permission``;
    neither raises.
    """

    def __init__(self, quartz_loader: Callable[[], Any] | None = None):
        self._load = quartz_loader or (lambda: importlib.import_module("Quartz"))
        self._q: Any = None
        self._tap: Any = None
        self._loop: Any = None
        self._thread: threading.Thread | None = None
        self._run_error: str | None = None
        self._on_event: Callable[[KeyEvent], None] | None = None

    def start(self, on_event: Callable[[KeyEvent], None]) -> HotkeyStatus:
        try:
            q = self._load()
        except Exception:  # noqa: BLE001 - ImportError or a broken bridge: same plain answer
            return status_unavailable()
        try:
            preflight = getattr(q, "CGPreflightListenEventAccess", None)
            if not callable(preflight):
                # Without the check, creating the tap could pop the permission prompt. Never do that.
                return status_unavailable()
            if not preflight():
                return status_needs_permission()
            self._q, self._on_event = q, on_event
            mask = (1 << q.kCGEventKeyDown) | (1 << q.kCGEventKeyUp)
            tap = q.CGEventTapCreate(
                q.kCGSessionEventTap, q.kCGHeadInsertEventTap, q.kCGEventTapOptionListenOnly,
                mask, self._callback, None,
            )
            if tap is None:
                return status_needs_permission()
            self._tap = tap
            self._run_error = None
            ready = threading.Event()
            self._thread = threading.Thread(target=self._run, args=(ready,), name="hotkey-tap", daemon=True)
            self._thread.start()
            if not ready.wait(2.0) or self._run_error is not None:
                reason = self._run_error or "it did not start in time"
                self.stop()
                return HotkeyStatus("error", f"The system-wide key could not start: {reason}")
            return HotkeyStatus("ok", "")
        except Exception as exc:  # noqa: BLE001 - never crash the app over a hotkey
            return HotkeyStatus("error", f"The system-wide key could not start: {type(exc).__name__}: {exc}")

    def _run(self, ready: threading.Event) -> None:
        q = self._q
        try:
            source = q.CFMachPortCreateRunLoopSource(None, self._tap, 0)
            self._loop = q.CFRunLoopGetCurrent()
            q.CFRunLoopAddSource(self._loop, source, q.kCFRunLoopCommonModes)
            q.CGEventTapEnable(self._tap, True)
            ready.set()  # success is signalled only after the tap is really on
            q.CFRunLoopRun()
        except Exception as exc:  # noqa: BLE001 - the thread just ends, start() reports why
            self._run_error = f"{type(exc).__name__}: {exc}"
            ready.set()

    def _callback(self, proxy, event_type, event, refcon):  # noqa: ANN001 - Quartz signature
        q = self._q
        try:
            if event_type in (getattr(q, "kCGEventTapDisabledByTimeout", -1),
                              getattr(q, "kCGEventTapDisabledByUserInput", -2)):
                q.CGEventTapEnable(self._tap, True)  # macOS pauses slow taps; turn it back on
                return event
            code = int(q.CGEventGetIntegerValueField(event, q.kCGKeyboardEventKeycode))
            name = _KEYCODES.get(code)
            if name and self._on_event is not None:
                repeat = bool(q.CGEventGetIntegerValueField(event, q.kCGKeyboardEventAutorepeat))
                self._on_event(KeyEvent(
                    "down" if event_type == q.kCGEventKeyDown else "up",
                    name, mods_from_flags(q.CGEventGetFlags(event)), repeat,
                ))
        except Exception:  # noqa: BLE001 - a callback must never raise into CoreFoundation
            pass
        return event

    def stop(self) -> None:
        q, loop, tap, thread = self._q, self._loop, self._tap, self._thread
        self._on_event = None
        try:
            if q is not None and tap is not None:
                q.CGEventTapEnable(tap, False)
                invalidate = getattr(q, "CFMachPortInvalidate", None)
                if callable(invalidate):
                    invalidate(tap)  # releases the mach port so no tap lingers after stop
            if q is not None and loop is not None:
                q.CFRunLoopStop(loop)
        except Exception:  # noqa: BLE001
            pass
        if thread is not None and thread is not threading.current_thread():
            thread.join(2.0)
        self._tap = self._loop = self._thread = None


class SystemHotkey:
    """The optional system-wide layer. Default off; starting it never prompts."""

    def __init__(
        self,
        config: HotkeyConfig,
        hold: HoldToTalk,
        source: EventSource | None = None,
        *,
        dispatch: Callable[[Callable[[], None]], None] | None = None,
        killswitch: Any = None,
    ):
        self.config = config
        self.hold = hold
        self.killswitch = killswitch  # anything with on_esc(); called on the tap thread, so it must be thread-safe
        self.source: EventSource = source or QuartzEventSource()
        # Quartz calls us on its own thread; the app passes a "run on the Qt thread" dispatcher.
        self._dispatch = dispatch or (lambda fn: fn())
        self.status: HotkeyStatus = status_off(config.key)
        self._running = False

    def start(self) -> HotkeyStatus:
        if not self.config.system_wide:
            self.status = status_off(self.config.key)
            return self.status
        if self._running:
            return self.status
        try:
            self.config.spec
        except ValueError as exc:
            self.status = HotkeyStatus("error", f"The talk key is not valid: {exc}")
            return self.status
        got = self.source.start(self._on_event)
        if got.state == "ok":
            self._running = True
            got = status_ok(self.config.key)
        self.status = got
        return got

    def stop(self) -> None:
        if self._running:
            try:
                self.source.stop()
            except Exception:  # noqa: BLE001
                pass
        self._running = False
        self.status = status_off(self.config.key)

    def _on_event(self, event: KeyEvent) -> None:
        if event.key == "escape":
            # Esc is the kill key: plain Esc only (Cmd+Esc etc. are other shortcuts), repeats dropped,
            # called directly (not via ``dispatch``) so a busy UI thread cannot hold the stop back.
            if self.killswitch is not None and event.kind == "down" and not event.repeat and not event.mods:
                try:
                    self.killswitch.on_esc()
                except Exception:  # noqa: BLE001 - never raise into the tap thread
                    pass
            return
        spec = self.config.spec
        if event.kind == "down" and not event.repeat and spec.matches_down(event.key, event.mods):
            self._dispatch(self.hold.on_press)
        elif event.kind == "up" and spec.matches_up(event.key):
            self._dispatch(self.hold.on_release)


def open_privacy_pane(pane: str = "accessibility", opener: Callable[[list[str]], Any] | None = None) -> bool:
    """Open the System Settings Privacy pane. True when the open command was issued."""
    url = PRIVACY_PANES.get(pane) or PRIVACY_PANES["accessibility"]
    run = opener or (lambda argv: subprocess.run(argv, check=False, timeout=10))
    try:
        run(["open", url])
        return True
    except Exception:  # noqa: BLE001
        return False


# ---------------------------------------------------------------------------
# in-app layer (Qt event filter; needs no macOS permission)
# ---------------------------------------------------------------------------


def qt_key_name(qt_key: int) -> str | None:
    """Qt key code -> our key name (None when we do not handle that key)."""
    from PySide6.QtCore import Qt

    k = Qt.Key
    table = {k.Key_Space: "space", k.Key_Tab: "tab", k.Key_Return: "return", k.Key_Enter: "return"}
    for i in range(1, 21):
        table[getattr(k, f"Key_F{i}")] = f"f{i}"
    if qt_key in table:
        return table[qt_key]
    if int(k.Key_A) <= qt_key <= int(k.Key_Z):
        return chr(qt_key).lower()
    if int(k.Key_0) <= qt_key <= int(k.Key_9):
        return chr(qt_key)
    return None


def qt_mods(modifiers) -> frozenset[str]:
    """Qt modifiers -> ours. On macOS Qt swaps the names: ControlModifier is Cmd, MetaModifier is Ctrl."""
    import sys

    from PySide6.QtCore import Qt

    m = Qt.KeyboardModifier
    out: set[str] = set()
    if modifiers & m.AltModifier:
        out.add("alt")
    if modifiers & m.ShiftModifier:
        out.add("shift")
    mac = sys.platform == "darwin"
    if modifiers & m.ControlModifier:
        out.add("cmd" if mac else "ctrl")
    if modifiers & m.MetaModifier:
        out.add("ctrl" if mac else "cmd")
    return frozenset(out)


def make_qt_filter(spec: KeySpec, hold: HoldToTalk, parent=None, *, max_hold_ms: int = 30000):
    """A QObject event filter for the app. Install with ``app.installEventFilter(f)``.

    A held key is released (and the mic closed) when the window or the app loses
    focus, and after ``max_hold_ms`` as a last resort: a key-up that never arrives
    must not leave the microphone open.
    """
    from PySide6.QtCore import QEvent, QObject, QTimer
    from PySide6.QtWidgets import QApplication

    class HotkeyFilter(QObject):
        def __init__(self) -> None:
            super().__init__(parent)
            self.spec, self.hold = spec, hold
            self.enabled = True
            self.watchdog = QTimer(self)
            self.watchdog.setSingleShot(True)
            self.watchdog.setInterval(int(max_hold_ms))
            self.watchdog.timeout.connect(self.release_stuck)
            app = QApplication.instance()
            if app is not None:
                app.applicationStateChanged.connect(self.app_state_changed)

        def release_stuck(self) -> None:
            self.watchdog.stop()
            try:
                self.hold.reset()
            except Exception:  # noqa: BLE001 - a reset must never raise into Qt
                pass

        def app_state_changed(self, state) -> None:
            from PySide6.QtCore import Qt

            if state != Qt.ApplicationState.ApplicationActive:
                self.release_stuck()

        def eventFilter(self, obj, event):  # noqa: N802 - Qt API
            try:
                kind = event.type()
                if kind in (QEvent.Type.WindowDeactivate, QEvent.Type.ApplicationDeactivate):
                    if self.hold._down:
                        self.release_stuck()
                    return False
                if not self.enabled or kind not in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease):
                    return False
                name = qt_key_name(event.key())
                if name != self.spec.key:
                    return False
                if kind == QEvent.Type.KeyPress:
                    if not self.spec.matches_down(name, qt_mods(event.modifiers())):
                        return False
                    if not event.isAutoRepeat():
                        self.hold.on_press()
                        if self.hold._down:
                            self.watchdog.start()
                    return True  # consume, also repeats, so a held key never types
                if self.hold._down:  # a release only matters if our press began it
                    if not event.isAutoRepeat():  # Qt sends repeat releases while the key is held
                        self.watchdog.stop()
                        self.hold.on_release()
                    return True
                return False
            except Exception:  # noqa: BLE001 - never let a key filter break typing
                return False

    return HotkeyFilter()
