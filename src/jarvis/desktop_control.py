"""Safe desktop control: windows, hotkeys, volume, brightness, Wi-Fi, power.

Everything is a thin, explicit operation over macOS tools (osascript/System
Events, networksetup, pmset, optional ``brightness`` CLI). The controller:

* takes an injectable command runner, so tests never touch the real machine;
* separates reads from mutations; mutations that can lose work or disconnect
  the machine (close window, sleep, Wi-Fi power, keystroke injection) require
  explicit confirmation, either from the caller (``confirmed=True`` after a UI
  dialog) or an injected ``confirm(action, target) -> bool`` callback;
* reports verification honestly: ``verified=True`` only when the controller
  re-read state and confirmed it (window list, volume level, Wi-Fi power).
  Keystrokes and sleep are command-success but not state-observable, so they
  return ``verified=False`` with that reason instead of pretending.
* rejects AppleScript metacharacters in app/window names before building
  scripts, so a name cannot break out of a quoted string.

* every result carries one plain outcome word: ``verified`` (the effect was
  re-read and matches), ``unverified`` (the command ran but the effect cannot
  be seen) or ``failed``; ``cancelled`` when the user did not confirm. Never a
  confident success without a check.
* keeps an undo stack for reversible actions (``undo_last``); irreversible
  ones say so up front (``undo_policy``) and leave a barrier so "undo" never
  silently reverts something older.

* resolves a spoken app name to a real app (row 2385): ``resolve_app`` matches against the running
  apps and the installed ``.app`` list (case, spacing, small typos, Hindi/Hinglish names). A name that
  fits more than one app returns the candidates instead of guessing; the safe-name check stays.
* one acting agent at a time (row 2385): every mutating method takes the process-wide
  ``ACTING_LOCK`` (owner label, short wait, stale takeover). A second request gets a plain
  ``busy: <owner>`` result. The kill switch (``killswitch.py``) force-releases the lock; the
  sequence that held it is cancelled at its next command ("cancelled by kill switch").

This module never sends keys to the wrong app by default: keystroke injection
requires a confirmation and can name a target app (it activates it first).
"""

from __future__ import annotations

import difflib
import functools
import math
import os
import re
import subprocess
import shutil
import signal
import threading
import time
import unicodedata
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable, Sequence

Runner = Callable[[list[str], float], "CommandResult"]


@dataclass
class CommandResult:
    argv: list[str]
    returncode: int
    stdout: str = ""
    stderr: str = ""
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and self.error is None


_LIVE_COMMANDS: set = set()  # child processes of run_command that are running now (row 2395, row 12)
_TERMINATED: set = set()  # the ones the kill switch asked to stop
_GROUP_KILLERS: dict = {}  # proc -> killpg callable, for children that run in their own process group (system access)
_LIVE_LOCK = threading.Lock()
KILL_GRACE_S = 1.0  # SIGTERM first; SIGKILL if the child is still there after this


def running_commands() -> int:
    """How many child commands (osascript, open, ...) run_command has running right now."""
    with _LIVE_LOCK:
        return len(_LIVE_COMMANDS)


def _signal_group(proc, sig: int) -> None:
    """Signal the whole process group of a tracked child that leads its own group (never raises)."""
    with _LIVE_LOCK:
        killpg = _GROUP_KILLERS.get(proc)
    pid = getattr(proc, "pid", None)
    if killpg is None or not isinstance(pid, int) or pid <= 1:
        return
    try:
        killpg(pid, sig)
    except (ProcessLookupError, PermissionError, OSError):
        pass  # the process already exited or is not ours


def terminate_running_commands() -> int:
    """Stop the child commands of the running desktop action (kill switch). Returns how many were signalled.

    The acting lock is force-released by the kill switch, so the old action's thread no longer owns the
    desktop; without this its osascript could still click or type while the next action starts (two
    actors for one command). The child gets SIGTERM, then SIGKILL after `KILL_GRACE_S`; its
    `run_command` call returns a result with ``error="cancelled by kill switch"``. A child that leads its own
    process group (system access commands) is signalled as a group so its helpers die with it. Never raises.
    """
    with _LIVE_LOCK:
        procs = list(_LIVE_COMMANDS)
        _TERMINATED.update(procs)
    signalled = 0
    for proc in procs:
        _signal_group(proc, signal.SIGTERM)
        try:
            proc.terminate()
            signalled += 1
        except OSError:
            continue

        def reap(proc=proc) -> None:
            try:
                proc.wait(KILL_GRACE_S)
            except subprocess.TimeoutExpired:
                _signal_group(proc, signal.SIGKILL)
                try:
                    proc.kill()
                except OSError:
                    pass  # already exited
            except Exception:  # noqa: BLE001
                pass

        threading.Thread(target=reap, name="kill-reap", daemon=True).start()
    return signalled


def track_command(proc, killpg: Callable | None = None) -> None:
    """Register a child process (system access, row 2401) so the kill switch can stop it like an osascript.

    Pass ``killpg`` when the child leads its own process group: the kill switch then signals the group."""
    with _LIVE_LOCK:
        _LIVE_COMMANDS.add(proc)
        if killpg is not None:
            _GROUP_KILLERS[proc] = killpg


def untrack_command(proc) -> bool:
    """Forget a child process; True when the kill switch had asked it to stop."""
    with _LIVE_LOCK:
        stopped = proc in _TERMINATED
        _LIVE_COMMANDS.discard(proc)
        _TERMINATED.discard(proc)
        _GROUP_KILLERS.pop(proc, None)
    return stopped


def run_command(argv: Sequence[str], timeout: float = 20.0) -> CommandResult:
    try:
        proc = subprocess.Popen(
            list(argv), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace"
        )
    except FileNotFoundError as exc:
        return CommandResult(list(argv), 127, error=f"not found: {exc.filename}")
    except OSError as exc:
        return CommandResult(list(argv), 126, error=str(exc))
    with _LIVE_LOCK:
        _LIVE_COMMANDS.add(proc)
    try:
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            return CommandResult(list(argv), 124, error="timed out")
        with _LIVE_LOCK:
            was_terminated = proc in _TERMINATED
        if was_terminated:
            return CommandResult(list(argv), 130, stdout or "", stderr or "", error="cancelled by kill switch")
        return CommandResult(list(argv), proc.returncode, stdout or "", stderr or "")
    finally:
        with _LIVE_LOCK:
            _LIVE_COMMANDS.discard(proc)
            _TERMINATED.discard(proc)


@dataclass(frozen=True)
class Window:
    app: str
    title: str


@dataclass
class ControlResult:
    action: str
    ok: bool
    verified: bool
    detail: str
    evidence: list[str] = field(default_factory=list)
    confirmed: bool = False
    cancelled: bool = False
    command: list[str] | None = None
    data: dict | None = None
    reversible: bool | None = None  # None = read-only, or no undo information
    undo_note: str = ""

    def __post_init__(self) -> None:
        # Say up front what Undo can do, but only for actions that really ran.
        if self.ok and self.reversible is None and self.action in UNDO_POLICY:
            self.reversible, note = UNDO_POLICY[self.action]
            if not self.undo_note:
                self.undo_note = note

    @property
    def outcome(self) -> str:
        """verified | unverified | failed | cancelled, in that exact vocabulary."""
        if self.cancelled:
            return "cancelled"
        if not self.ok:
            return "failed"
        return "verified" if self.verified else "unverified"

    @property
    def plain(self) -> str:
        """One plain sentence that cannot be mistaken for a confident success."""
        label = {
            "verified": "Verified",
            "unverified": "Not verified",
            "failed": "Failed",
            "cancelled": "Cancelled",
        }[self.outcome]
        return f"{label}: {self.detail}"

    def as_dict(self) -> dict:
        return {
            "action": self.action,
            "ok": self.ok,
            "verified": self.verified,
            "detail": self.detail,
            "evidence": list(self.evidence),
            "confirmed": self.confirmed,
            "cancelled": self.cancelled,
            "command": self.command,
            "data": self.data or {},
            "outcome": self.outcome,
            "plain": self.plain,
            "reversible": self.reversible,
            "undo_note": self.undo_note,
        }


@dataclass
class WifiInfo:
    ssid: str | None
    rssi_dbm: int | None
    security: str | None
    channel: str | None
    raw: str


@dataclass
class PowerInfo:
    source: str | None
    battery_percent: int | None
    charging: bool | None
    remaining: str | None
    raw: str


# What "Undo" can do per action, shown BEFORE the action runs (confirm dialog)
# and again in the result. (reversible, plain sentence)
UNDO_POLICY: dict[str, tuple[bool, str]] = {
    "focus_window": (True, "Undo brings the app that was in front back."),
    "minimise_window": (True, "Undo shows the window again."),
    "open_app": (True, "Undo quits it only if I launched it; an app that was already open stays open."),
    "volume_set": (True, "Undo puts the old volume back."),
    "volume_step": (True, "Undo puts the old volume back."),
    "mute_set": (True, "Undo puts the old mute setting back."),
    "brightness_set": (True, "Undo puts the old brightness back."),
    "wifi_power": (True, "Undo switches Wi-Fi back, and asks you first."),
    "close_window": (False, "Cannot be undone: a closed window cannot be reopened reliably, "
                            "and unsaved work in it can be lost."),
    "send_hotkey": (False, "Cannot be undone: I cannot see what the keystroke did."),
    "sleep": (False, "Cannot be undone: the Mac goes to sleep."),
    "open_url": (False, "Cannot be undone: the page opens in your browser; close the tab yourself."),
}
UNDO_STACK_LIMIT = 20


OPEN_APP_UNDO_SECONDS = 5 * 60  # an "opened it, so quit it" undo is stale after this
OPEN_APP_UNDO_GRACE_SECONDS = 30.0  # inside this, undo quits even if the app is in front


@dataclass
class UndoEntry:
    """One step on the undo stack. ``undo`` is None for an irreversible barrier."""

    action: str
    description: str
    undo: Callable[[], "ControlResult"] | None = None
    needs_confirm: bool = False
    note: str = ""
    expires_at: float | None = None  # clock() time after which the undo is refused (F17)

    @property
    def irreversible(self) -> bool:
        return self.undo is None


_SAFE_NAME = re.compile(r"^[A-Za-z0-9 ._&()'\-]{1,80}$")
_MODIFIERS = {
    "cmd": "command down",
    "command": "command down",
    "ctrl": "control down",
    "control": "control down",
    "alt": "option down",
    "option": "option down",
    "shift": "shift down",
}
_SPECIAL_KEYS = {
    "return": "return",
    "enter": "return",
    "tab": "tab",
    "escape": "escape",
    "esc": "escape",
    "space": "space",
    "delete": "delete",
    "backspace": "delete",
    "left": "left",
    "right": "right",
    "up": "up",
    "down": "down",
    "home": "home",
    "end": "end",
    "pageup": "pageup",
    "pagedown": "pagedown",
}


# AppleScript `key code` values for non-printing keys (keystroke would type letters).
_KEY_CODES = {
    "return": 36, "tab": 48, "escape": 53, "space": 49, "delete": 51,
    "left": 123, "right": 124, "down": 125, "up": 126,
    "home": 115, "end": 119, "pageup": 116, "pagedown": 121,
}
_PLAIN_KEY = re.compile(r"^[a-z0-9]$")


def _safe_name(value: str, label: str) -> str:
    name = str(value or "").strip()
    if not _SAFE_NAME.fullmatch(name):
        raise ValueError(f"{label} contains characters that are not allowed: {value!r}")
    return name.replace("\\", "\\\\").replace('"', '\\"')


def _ok(
    action: str,
    detail: str,
    *,
    evidence: list[str] | None = None,
    verified: bool = False,
    confirmed: bool = False,
    command: list[str] | None = None,
    data: dict | None = None,
) -> ControlResult:
    return ControlResult(action, True, verified, detail, list(evidence or []), confirmed, False, command, data)


def _fail(
    action: str,
    detail: str,
    *,
    evidence: list[str] | None = None,
    confirmed: bool = False,
    command: list[str] | None = None,
) -> ControlResult:
    return ControlResult(action, False, False, detail, list(evidence or []), confirmed, False, command)


def _cancelled(action: str, detail: str) -> ControlResult:
    return ControlResult(action, False, False, detail, [], False, True, None)

# ---------------------------------------------------------------------------
# spoken app name -> real app (row 2385; idea from ULTRON's process-table matching, own code)
# ---------------------------------------------------------------------------

_DEVANAGARI = re.compile(r"[\u0900-\u097F]")
_SPOKEN_OK = re.compile(r"^[A-Za-z0-9 ._&()'\-\u0900-\u097F\u200c\u200d]{1,80}$")
MIN_FUZZY_CHARS = 3
FUZZY_RATIO = 0.8
MAX_CANDIDATES = 5
INSTALLED_CACHE_S = 60.0
APP_DIRS = ("/Applications", "/Applications/Utilities", "/System/Applications",
            "/System/Applications/Utilities", "~/Applications")


def _norm_app(text: str) -> str:
    """Case, spacing, punctuation and nukta folded away; Devanagari vowel signs are kept."""
    value = unicodedata.normalize("NFC", str(text or "")).strip().casefold()
    if value.endswith(".app"):
        value = value[:-4]
    value = value.replace("\u093c", "")  # nukta: ज़ == ज
    return "".join(ch for ch in value if ch.isalnum() or unicodedata.category(ch).startswith("M"))


# Hindi / Hinglish spoken names -> the app's real name. Keys are normalised at import.
_APP_ALIASES_RAW: dict[str, tuple[str, ...]] = {
    "Safari": ("सफारी", "सफ़ारी", "सफारि"),
    "Google Chrome": ("क्रोम", "गूगल क्रोम", "गूगल क्रोम", "क्रोम ब्राउज़र", "chrome browser"),
    "Firefox": ("फायरफॉक्स", "फ़ायरफ़ॉक्स", "फायरफाक्स", "firefox browser"),
    "Mail": ("मेल", "ईमेल"),
    "Messages": ("मैसेज", "मैसेजेस", "संदेश"),
    "WhatsApp": ("व्हाट्सएप", "व्हाट्सऐप", "वाट्सएप", "वॉट्सऐप", "वाट्सऐप", "व्हाट्सएप्प", "watsapp", "whatsap", "vhatsapp"),
    "Telegram": ("टेलीग्राम", "टेलिग्राम"),
    "Spotify": ("स्पॉटिफाई", "स्पोटिफाई", "स्पॉटीफाई", "स्पोटीफाई"),
    "Music": ("म्यूजिक", "म्यूज़िक", "संगीत"),
    "Notes": ("नोट्स", "नोटस", "नोट"),
    "Calendar": ("कैलेंडर", "कैलेण्डर", "कैलंडर"),
    "Reminders": ("रिमाइंडर", "रिमाइंडर्स", "रिमाइन्डर"),
    "Finder": ("फाइंडर", "फ़ाइंडर"),
    "Terminal": ("टर्मिनल",),
    "Maps": ("मैप्स", "मैप", "नक्शा"),
    "Photos": ("फोटोज", "फ़ोटोज़", "फोटो", "फ़ोटो"),
    "FaceTime": ("फेसटाइम", "फ़ेसटाइम", "फेस टाइम"),
    "Slack": ("स्लैक",),
    "zoom.us": ("ज़ूम", "जूम"),
    "Discord": ("डिस्कॉर्ड", "डिस्कोर्ड"),
    "Microsoft Teams": ("टीम्स", "माइक्रोसॉफ्ट टीम्स"),
    "Notion": ("नोशन",),
    "Obsidian": ("ओब्सीडियन", "ऑब्सिडियन"),
    "Calculator": ("कैलकुलेटर", "कैल्कुलेटर", "कैलक्युलेटर"),
    "System Settings": ("सेटिंग्स", "सेटिंग", "सिस्टम सेटिंग्स", "सिस्टम सेटिंग"),
    "Preview": ("प्रीव्यू", "प्रिव्यू"),
    "TextEdit": ("टेक्स्टएडिट", "टेक्स्ट एडिट"),
    "Xcode": ("एक्सकोड", "एक्स कोड"),
    "Visual Studio Code": ("वीएस कोड", "विज़ुअल स्टूडियो कोड", "विजुअल स्टूडियो कोड", "vs code", "vscode"),
    "Microsoft Word": ("वर्ड", "माइक्रोसॉफ्ट वर्ड", "ms word"),
    "Microsoft Excel": ("एक्सेल", "माइक्रोसॉफ्ट एक्सेल", "ms excel"),
    "Microsoft PowerPoint": ("पावरपॉइंट", "पावर पॉइंट", "ms powerpoint"),
    "Pages": ("पेजेस", "पेज"),
    "Numbers": ("नंबर्स",),
    "Keynote": ("कीनोट",),
    "Contacts": ("कॉन्टैक्ट्स", "संपर्क"),
    "App Store": ("ऐप स्टोर", "एप स्टोर"),
    "Activity Monitor": ("एक्टिविटी मॉनिटर", "एक्टिविटी मॉनीटर"),
}
_APP_ALIASES: dict[str, str] = {
    _norm_app(alias): canonical for canonical, aliases in _APP_ALIASES_RAW.items() for alias in aliases
}


# Helper and background processes show up in the running-apps list ("Code Helper (Renderer)",
# "Google Chrome Helper (GPU)"). They are never something the user means (row 2395, QA low finding).
_HELPER_NAME = re.compile(r"\bhelper\b|\((?:renderer|gpu|plugin|alerts)\)|\brenderer$|\bgpu helper\b", re.IGNORECASE)

# Verbs that must hit exactly the app that was named: a partial or misheard name is never enough
# (row 2395, row 13). Open / focus may still pick the one close match.
DESTRUCTIVE_VERBS = frozenset({"close", "quit", "close_window", "quit_app", "force_quit", "kill"})


def _is_helper_name(name) -> bool:
    return bool(_HELPER_NAME.search(str(name or "")))


@dataclass(frozen=True)
class AppMatch:
    """``kind``: exact (same name), fuzzy (one close app), alias (a known Hindi/Hinglish name, app not seen
    in the lists), ambiguous (``candidates``, nothing chosen) or none."""

    kind: str
    name: str = ""
    candidates: tuple[str, ...] = ()
    spoken: str = ""


def resolve_app(spoken: str, running: Sequence[str] | None, installed: Sequence[str] | None = None,
                *, verb: str = "open") -> AppMatch:
    """Resolve a spoken name against running + installed app names. Never guesses between several apps.

    ``verb`` close / quit (see ``DESTRUCTIVE_VERBS``) needs an exact or alias match: a partial name or a
    typo that matches one or more apps comes back ``ambiguous`` ("which one?"), never as a choice made
    for the user. Helper processes ("Code Helper (Renderer)") are never candidates for any verb.
    """
    original = str(spoken or "")
    wanted = _norm_app(original)
    if not wanted:
        return AppMatch("none", spoken=original)
    alias = _APP_ALIASES.get(wanted)
    if alias:
        wanted = _norm_app(alias)
    destructive = str(verb or "").strip().lower() in DESTRUCTIVE_VERBS
    running = [n for n in (running or []) if not _is_helper_name(n)]
    installed = [n for n in (installed or []) if not _is_helper_name(n)]
    running_set = {_norm_app(n) for n in running if _safe_pool_name(n)}
    pool: dict[str, str] = {}
    for name in [*running, *installed]:
        if _safe_pool_name(name):
            pool.setdefault(_norm_app(name), str(name).strip())  # running names come first: real case kept
    if wanted in pool:
        return AppMatch("exact", pool[wanted], spoken=original)
    if len(wanted) >= MIN_FUZZY_CHARS and not _DEVANAGARI.search(wanted):
        close = [
            key for key in pool
            if key.startswith(wanted) or wanted in key
            or difflib.SequenceMatcher(None, wanted, key).ratio() >= FUZZY_RATIO
        ]
        if destructive and close:  # close / quit never act on a partial or misheard name: ask
            return AppMatch("ambiguous", candidates=tuple(sorted(pool[k] for k in close)[:MAX_CANDIDATES]),
                            spoken=original)
        if len(close) > 1:
            live = [key for key in close if key in running_set]
            if len(live) == 1:  # exactly one of them is running: that is the one meant
                close = live
        if len(close) == 1:
            return AppMatch("fuzzy", pool[close[0]], spoken=original)
        if close:
            return AppMatch("ambiguous", candidates=tuple(sorted(pool[k] for k in close)[:MAX_CANDIDATES]), spoken=original)
    if alias:
        return AppMatch("alias", alias, spoken=original)
    return AppMatch("none", spoken=original)


def _safe_pool_name(name) -> bool:
    return bool(_SAFE_NAME.fullmatch(str(name or "").strip()))


_INSTALLED_CACHE: tuple[float, list[str]] | None = None


def installed_apps(dirs: Sequence[str] = APP_DIRS, *, clock: Callable[[], float] = time.monotonic) -> list[str]:
    """Names of ``.app`` bundles in the usual folders (read-only, capped, cached for a minute)."""
    global _INSTALLED_CACHE
    now = clock()
    if _INSTALLED_CACHE is not None and now - _INSTALLED_CACHE[0] < INSTALLED_CACHE_S:
        return list(_INSTALLED_CACHE[1])
    found: list[str] = []
    for folder in dirs:
        try:
            for entry in os.listdir(os.path.expanduser(folder)):
                if entry.endswith(".app"):
                    found.append(entry[:-4])
        except OSError:
            continue
    found = sorted(set(found))[:1000]
    _INSTALLED_CACHE = (now, found)
    return list(found)


# ---------------------------------------------------------------------------
# one acting agent at a time (row 2385, idea from Freefall safety/acting.py; own code)
# ---------------------------------------------------------------------------

ACTING_WAIT_S = 1.0  # how long a second request waits for the lock before it is told "busy"
ACTING_MAX_HOLD_S = 120.0  # a holder older than this is treated as stuck and may be taken over
KILL_SWITCH_OWNER = "kill switch"


class ActingBusy(RuntimeError):
    """Another desktop action sequence holds the lock; ``owner`` is its plain label."""

    def __init__(self, owner: str):
        super().__init__(f"busy: {owner}")
        self.owner = owner


@dataclass
class Lease:
    gen: int
    owner: str


class ActingLock:
    """Process-wide lock for desktop action sequences, with an owner label.

    * ``acquire(owner, wait_s)`` raises ``ActingBusy(holder)`` when it cannot get the lock in time.
    * The same thread may nest (an undo inside an action); only the outermost release frees it.
    * ``force_release()`` (the kill switch) frees it at once and bumps a generation: the thread that
      held it sees ``cancelled()`` and can neither start another step nor free the next owner's lock.
    * A holder older than ``max_hold_s`` is stale (a hung osascript): the next request takes over.
    """

    def __init__(self, *, clock: Callable[[], float] | None = None, max_hold_s: float | None = None):
        self._clock = clock or time.monotonic
        self.max_hold_s = float(ACTING_MAX_HOLD_S if max_hold_s is None else max_hold_s)
        self._cond = threading.Condition()
        self._owner: str | None = None
        self._depth = 0
        self._since = 0.0
        self._gen = 0
        self._tls = threading.local()

    def _stack(self) -> list:
        stack = getattr(self._tls, "stack", None)
        if stack is None:
            stack = self._tls.stack = []
        return stack

    def _stale(self) -> bool:
        return self._owner is not None and self._clock() - self._since > self.max_hold_s

    def acquire(self, owner: str, wait_s: float = 0.0) -> Lease:
        deadline = time.monotonic() + max(0.0, float(wait_s))
        with self._cond:
            stack = self._stack()
            if stack:
                top = stack[-1]
                if top.gen != self._gen:
                    raise ActingBusy(KILL_SWITCH_OWNER)  # this sequence was cancelled: no more steps
                self._depth += 1
                stack.append(top)
                return top
            while self._owner is not None and not self._stale():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ActingBusy(self._owner)
                self._cond.wait(min(remaining, 0.25))
            if self._owner is not None:  # stale: take over, the old holder is cancelled
                self._gen += 1
            self._owner, self._depth, self._since = owner, 1, self._clock()
            lease = Lease(self._gen, owner)
            stack.append(lease)
            return lease

    def release(self, lease: Lease) -> None:
        with self._cond:
            stack = self._stack()
            if stack:
                stack.pop()
            if lease.gen != self._gen:
                return  # force-released or taken over: the lock is not ours any more
            self._depth -= 1
            if self._depth <= 0:
                self._owner, self._depth = None, 0
                self._cond.notify_all()

    def force_release(self) -> str | None:
        """Free the lock now (kill switch). Returns the label of the holder that was cancelled."""
        with self._cond:
            owner = self._owner
            self._gen += 1
            self._owner, self._depth = None, 0
            self._cond.notify_all()
            return owner

    def cancelled(self) -> bool:
        """True when the calling thread's sequence was force-released or taken over."""
        stack = getattr(self._tls, "stack", None)
        return bool(stack) and stack[-1].gen != self._gen

    def holder(self) -> tuple[str, float] | None:
        """(owner label, seconds held) or None when free."""
        with self._cond:
            if self._owner is None:
                return None
            return self._owner, max(0.0, self._clock() - self._since)

    @contextmanager
    def hold(self, owner: str, wait_s: float = 0.0):
        lease = self.acquire(owner, wait_s)
        try:
            yield lease
        finally:
            self.release(lease)


ACTING_LOCK = ActingLock()


def configure_acting(section: dict | None) -> None:
    """Apply ``killswitch.acting_wait_s`` / ``acting_max_hold_s`` (bad values keep the defaults)."""
    global ACTING_WAIT_S
    section = section if isinstance(section, dict) else {}

    def number(key: str, default: float, low: float) -> float:
        value = section.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or (isinstance(value, float) and math.isnan(value)) or value < low:
            return default
        return float(value)

    ACTING_WAIT_S = number("acting_wait_s", 1.0, 0.0)
    ACTING_LOCK.max_hold_s = number("acting_max_hold_s", 120.0, 1.0)


def _busy(action: str, owner: str) -> "ControlResult":
    res = ControlResult(action, False, False, f"busy: {owner} (one desktop action at a time; try again in a moment)")
    res.data = {"busy": True, "owner": owner}
    return res


def _acting(method):
    """Run a mutating controller method under the acting lock; a busy lock is a plain failed result."""

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        wait = ACTING_WAIT_S if self._acting_wait_s is None else self._acting_wait_s
        try:
            lease = self._acting_lock.acquire(f"{self.owner} {method.__name__}", wait)
        except ActingBusy as busy:
            return _busy(method.__name__, busy.owner)
        try:
            return method(self, *args, **kwargs)
        finally:
            self._acting_lock.release(lease)

    return wrapper


class DesktopController:
    """Explicit, confirmation-gated desktop operations with re-read verification."""

    def __init__(
        self,
        runner: Runner | None = None,
        confirm: Callable[[str, str], bool] | None = None,
        *,
        enable_brightness_tool: bool = True,
        sleep: Callable[[float], None] | None = None,
        clock: Callable[[], float] | None = None,
        owner: str = "desktop",
        acting_lock: ActingLock | None = None,
        acting_wait_s: float | None = None,
        app_lister: Callable[[], Sequence[str]] | None = None,
    ):
        self.owner = str(owner or "desktop")
        self._acting_lock = acting_lock or ACTING_LOCK
        self._acting_wait_s = acting_wait_s
        # installed apps for name matching: the real folders only with the real runner (tests stay hermetic)
        self._app_lister = app_lister or (installed_apps if runner is None else (lambda: []))
        self.runner: Runner = runner or run_command
        self.confirm = confirm
        self.enable_brightness_tool = enable_brightness_tool
        self._sleep = sleep or time.sleep
        self.undo_stack: list[UndoEntry] = []
        self._undo_lock = threading.RLock()
        self._clock = clock or time.monotonic
        self._local = threading.local()  # per-thread: one thread's undo never hides another's action
        self.launch_checks = 6  # polls (0.5 s apart) while waiting for an app to appear

    # -- undo ---------------------------------------------------------------

    @property
    def _undoing(self) -> bool:
        return bool(getattr(self._local, "undoing", False))

    @_undoing.setter
    def _undoing(self, value: bool) -> None:
        self._local.undoing = bool(value)

    @staticmethod
    def undo_policy(action: str) -> tuple[bool | None, str]:
        """(reversible, plain sentence) for an action; (None, '') when unknown/read-only."""
        policy = UNDO_POLICY.get(action)
        return policy if policy else (None, "")

    def _push(self, entry: UndoEntry) -> None:
        if self._undoing:
            return  # an undo is never itself undoable
        with self._undo_lock:
            self.undo_stack.append(entry)
            del self.undo_stack[:-UNDO_STACK_LIMIT]

    def push_undo(self, entry: UndoEntry) -> None:
        """Let another module (system access files, row 2401) put its undo step on the shared stack."""
        self._push(entry)

    def _barrier(self, action: str, description: str) -> None:
        """Mark an irreversible action so Undo never reverts something older behind it."""
        self._push(UndoEntry(action, description, None, note=UNDO_POLICY[action][1]))

    def can_undo(self) -> bool:
        with self._undo_lock:
            return bool(self.undo_stack) and not self.undo_stack[-1].irreversible

    def peek_undo(self) -> UndoEntry | None:
        with self._undo_lock:
            return self.undo_stack[-1] if self.undo_stack else None

    @_acting
    def undo_last(self, *, confirmed: bool | None = None, entry: UndoEntry | None = None) -> ControlResult:
        """Reverse the most recent reversible action, with a real check afterwards.

        Confirmation is never a model-settable argument: an undo that needs one
        (Wi-Fi) goes through the same gate as the action itself. ``entry`` is the
        step the caller saw and asked a yes for: if something newer landed
        meanwhile, nothing is undone (the yes was for a different step).
        """
        with self._undo_lock:
            top = self.undo_stack[-1] if self.undo_stack else None
        if entry is not None and entry is not top:
            return _fail("undo_last", "the last action changed while I was asking; nothing was undone. Ask again.")
        entry = top
        if entry is None:
            return _fail("undo_last", "nothing to undo")
        if entry.irreversible:
            # The barrier says what happened; nothing older is reachable behind it,
            # so the whole stack goes (a second undo must never revert an older step).
            with self._undo_lock:
                self.undo_stack.clear()
            return _fail("undo_last", f"the last action ({entry.description}) cannot be undone. {entry.note}".strip())
        if entry.expires_at is not None and self._clock() > entry.expires_at:
            with self._undo_lock:
                if self.undo_stack and self.undo_stack[-1] is entry:
                    self.undo_stack.pop()
            return _fail("undo_last", f"too long ago to undo safely ({entry.description}); I left it alone")
        if entry.needs_confirm:
            blocked = self._guard("undo_last", entry.description, confirmed)
            if blocked is not None:
                return blocked
        with self._undo_lock:
            if not self.undo_stack or self.undo_stack[-1] is not entry:
                return _fail("undo_last", "the last action changed while I was asking; nothing was undone. Ask again.")
            self.undo_stack.pop()
        self._undoing = True
        try:
            inner = entry.undo()  # type: ignore[misc]
        except Exception as exc:  # noqa: BLE001 - an undo crash is a failed result
            return _fail("undo_last", f"undo failed: {type(exc).__name__}: {exc}")
        finally:
            self._undoing = False
        return ControlResult(
            "undo_last", inner.ok, inner.verified, f"undo: {inner.detail}", list(inner.evidence),
            inner.confirmed, inner.cancelled, inner.command, inner.data, reversible=False,
            undo_note="An undo is not undoable.",
        )

    # -- helpers -----------------------------------------------------------

    def _frontmost(self) -> str | None:
        result = self._execute(
            ["osascript", "-e",
             'tell application "System Events" to get name of first application process whose frontmost is true']
        )
        name = result.stdout.strip() if result.ok else ""
        return name or None

    def _running_apps(self) -> list[str] | None:
        result = self._execute(
            ["osascript", "-e",
             ('tell application "System Events" to get name of every application process '
             "whose background only is false")]
        )
        if not result.ok:
            return None
        return [name.strip() for name in result.stdout.strip().split(", ") if name.strip()]

    @staticmethod
    def _has_app(names: list[str] | None, app: str) -> bool:
        wanted = app.casefold().removesuffix(".app")
        return any(n.casefold() == wanted for n in (names or []))

    def _execute(self, argv: Sequence[str], *, timeout: float = 20.0) -> CommandResult:
        if self._acting_lock.cancelled():
            return CommandResult(list(argv), 130, error="cancelled by kill switch")
        try:
            return self.runner(list(argv), timeout)
        except Exception as exc:  # noqa: BLE001 - runner failures are results
            return CommandResult(list(argv), 126, error=f"{type(exc).__name__}: {exc}")

    def _guard(self, action: str, target: str, confirmed: bool | None) -> ControlResult | None:
        """Return a cancelled result when confirmation is required and absent."""
        if confirmed is True:
            return None
        if confirmed is False:
            return _cancelled(action, f"{action} needs explicit user confirmation; nothing was run")
        if self.confirm is not None:
            try:
                if self.confirm(action, target):
                    return None
            except Exception:  # noqa: BLE001 - a broken callback must not execute
                return _cancelled(action, "confirmation callback failed; nothing was run")
        return _cancelled(action, f"{action} needs explicit user confirmation; nothing was run")

    def _list_windows(self) -> tuple[list[Window] | None, ControlResult | None]:
        script = """
set out to ""
tell application "System Events"
  repeat with p in (get processes whose background only is false)
    set pn to name of p
    repeat with w in (get windows of p)
      set wn to name of w
      set out to out & pn & "\\t" & wn & "\\n"
    end repeat
  end repeat
end tell
return out
"""
        result = self._execute(["osascript", "-e", script])
        if not result.ok:
            return None, _fail(
                "list_windows",
                "cannot list windows (Accessibility permission may be denied): "
                f"{result.stderr or result.error or 'unknown error'}",
                command=list(result.argv),
            )
        windows: list[Window] = []
        for line in result.stdout.splitlines():
            if "\t" in line:
                app, title = line.split("\t", 1)
                if app.strip():
                    windows.append(Window(app.strip(), title.strip()))
        return windows, None

    def _format_windows(self, windows: list[Window] | None, limit: int = 5) -> str:
        if not windows:
            return "(none)"
        return ", ".join(f"{w.app} :: {w.title}" for w in windows[:limit])

    # -- windows -----------------------------------------------------------

    def list_windows(self) -> ControlResult:
        windows, error = self._list_windows()
        if error is not None or windows is None:
            return error or _fail("list_windows", "could not list windows")
        return _ok(
            "list_windows",
            f"found {len(windows)} window(s): {self._format_windows(windows, 5)}",
            evidence=[f"{w.app} :: {w.title}" for w in windows[:50]],
            verified=True,
        )

    @_acting
    def focus_window(
        self,
        app: str,
        window_title: str | None = None,
        *,
        confirmed: bool | None = False,
    ) -> ControlResult:
        real, note = self._resolve_target("focus_window", app)
        if real is None:
            return note
        try:
            safe_app = _safe_name(real, "app")
            safe_title = _safe_name(window_title, "window title") if window_title else None
        except ValueError as exc:
            return _fail("focus_window", str(exc))
        target = f"{real}" + (f" / {window_title}" if window_title else "")
        previous_front = self._frontmost()
        script = f'tell application "{safe_app}" to activate\n'
        script += "tell application \"System Events\"\n"
        script += f'  tell process "{safe_app}"\n'
        script += "    set frontmost to true\n"
        if safe_title:
            script += f'    if exists window "{safe_title}" then\n'
            script += f'      tell window "{safe_title}" to perform action "AXRaise"\n'
            script += "    end if\n"
        script += "  end tell\nend tell\n"
        result = self._execute(["osascript", "-e", script])
        if not result.ok:
            return _fail(
                "focus_window",
                f"focus command failed (Accessibility permission?): {result.stderr or result.error}",
                confirmed=True,
                command=list(result.argv),
            )
        windows, list_error = self._list_windows()
        if list_error is not None or windows is None:
            return _fail("focus_window", "focus sent but windows could not be re-read", confirmed=True)
        matches = [
            w for w in windows
            if w.app.casefold() == safe_app.casefold()
            and (safe_title is None or w.title.casefold() == safe_title.casefold())
        ]
        if matches:
            front = self._frontmost()
            evidence = ([note] if note else []) + [f"{w.app} :: {w.title}" for w in matches[:10]]
            if front is not None:
                evidence.append(f"frontmost: {front}")
            in_front = front is not None and front.casefold() == safe_app.casefold()
            if in_front:
                detail = f"focused {matches[0].app} :: {matches[0].title} (it is the front app)"
            elif front is None:
                detail = (f"asked for {matches[0].app} :: {matches[0].title}; the window exists "
                          "but I could not read which app is in front")
            else:
                detail = (f"asked for {matches[0].app} :: {matches[0].title}; the window exists "
                          f"but {front} is still in front")
            if previous_front and previous_front.casefold() != safe_app.casefold():
                prev = previous_front
                self._push(UndoEntry("focus_window", f"focus {prev} again",
                                     lambda: self.focus_window(prev, confirmed=True)))
            return _ok(
                "focus_window",
                detail,
                evidence=evidence,
                verified=in_front,
                confirmed=True,
                command=list(result.argv),
            )
        return _fail(
            "focus_window",
            f"could not verify focus for {target}; windows currently: "
            f"{self._format_windows(windows, 10)}",
            confirmed=True,
            command=list(result.argv),
        )

    @_acting
    def close_window(
        self,
        app: str,
        window_title: str,
        *,
        confirmed: bool | None = None,
    ) -> ControlResult:
        """Close one named window. A title is required to avoid closing every window."""
        if not str(window_title or "").strip():
            return _fail("close_window", "a window title is required; refusing to close all windows")
        real, note = self._resolve_target("close_window", app)
        if real is None:
            return note
        try:
            safe_app = _safe_name(real, "app")
            safe_title = _safe_name(window_title, "window title")
        except ValueError as exc:
            return _fail("close_window", str(exc))
        if not safe_title:
            return _fail("close_window", "a window title is required; refusing to close all windows")
        target = f"{real} / {window_title}"
        blocked = self._guard("close_window", target, confirmed)
        if blocked is not None:
            return blocked
        before, list_error = self._list_windows()
        if list_error is not None or before is None:
            return list_error or _fail("close_window", "could not read windows before closing")
        script = f'tell application "{safe_app}" to close window "{safe_title}"\n'
        result = self._execute(["osascript", "-e", script])
        if not result.ok:
            return _fail(
                "close_window",
                f"close command failed: {result.stderr or result.error}",
                confirmed=True,
                command=list(result.argv),
            )
        after, list_error2 = self._list_windows()
        if list_error2 is not None or after is None:
            return _fail(
                "close_window",
                "close command succeeded but windows could not be re-read",
                confirmed=True,
                command=list(result.argv),
            )
        remaining = [
            w for w in (after or [])
            if w.app.casefold() == safe_app.casefold()
            and w.title.casefold() == safe_title.casefold()
        ]
        if remaining:
            return _fail(
                "close_window",
                f"close command succeeded but {safe_app} :: {safe_title} is still present",
                evidence=[f"{w.app} :: {w.title}" for w in remaining[:10]],
                confirmed=True,
                command=list(result.argv),
            )
        self._barrier("close_window", f"close window {safe_app} :: {safe_title}")
        return _ok(
            "close_window",
            f"closed {safe_app} :: {safe_title} (verified absent)",
            evidence=([note] if note else []) + [f"before: {w.app} :: {w.title}" for w in (before or []) if w.app == safe_app][:10],
            verified=True,
            confirmed=True,
            command=list(result.argv),
        )

    def _minimised_script(self, safe_app: str, safe_title: str, *, write: bool | None = None) -> list[str]:
        target = f'attribute "AXMinimized" of window "{safe_title}" of process "{safe_app}"'
        if write is None:
            body = f'tell application "System Events" to get value of {target}'
        else:
            body = f'tell application "System Events" to set value of {target} to {"true" if write else "false"}'
        return ["osascript", "-e", body]

    def _set_minimised(self, app: str, window_title: str, minimised: bool) -> ControlResult:
        action = "minimise_window" if minimised else "restore_window"
        try:
            safe_app = _safe_name(app, "app")
            if not str(window_title or "").strip():
                return _fail(action, "a window title is required; refusing to touch every window")
            safe_title = _safe_name(window_title, "window title")
        except ValueError as exc:
            return _fail(action, str(exc))
        result = self._execute(self._minimised_script(safe_app, safe_title, write=minimised))
        if not result.ok:
            return _fail(action, f"window change failed (Accessibility permission?): "
                                 f"{result.stderr or result.error}", command=list(result.argv))
        check = self._execute(self._minimised_script(safe_app, safe_title))
        word = "minimised" if minimised else "shown again"
        if not check.ok:
            return _ok(action, f"{safe_app} :: {safe_title} {word} command sent; I could not re-read it",
                       command=list(result.argv))
        is_min = check.stdout.strip().casefold() == "true"
        if is_min != minimised:
            return _fail(action, f"asked to have {safe_app} :: {safe_title} {word} but it is "
                                 f"{'minimised' if is_min else 'not minimised'}",
                         evidence=[check.stdout.strip()], command=list(result.argv))
        return _ok(action, f"{safe_app} :: {safe_title} {word} (verified)",
                   evidence=[f"AXMinimized = {check.stdout.strip()}"], verified=True,
                   command=list(result.argv))

    @_acting
    def minimise_window(self, app: str, window_title: str, *, confirmed: bool | None = None) -> ControlResult:
        """Minimise one named window (reversible, so no confirmation needed)."""
        result = self._set_minimised(app, window_title, True)
        if result.ok:
            self._push(UndoEntry("minimise_window", f"show {app} :: {window_title} again",
                                 lambda: self._set_minimised(app, window_title, False)))
        return result

    # -- apps and links -------------------------------------------------------

    def resolve_app(self, spoken: str, running: list[str] | None = None, *, verb: str = "open") -> AppMatch:
        """Match a spoken app name to a real app. ``none`` with a name means "use it as given" (safe names only).

        ``verb`` close / quit needs an exact or alias match (see the module function)."""
        text = str(spoken or "").strip()
        if not _SPOKEN_OK.fullmatch(text):
            return AppMatch("invalid", spoken=text)
        if running is None:
            running = self._running_apps()
        try:
            installed = list(self._app_lister())
        except Exception:  # noqa: BLE001 - an unreadable folder just means fewer candidates
            installed = []
        match = resolve_app(text, running, installed, verb=verb)
        if match.kind == "none" and _SAFE_NAME.fullmatch(text):
            return AppMatch("none", text, spoken=text)  # not found in the lists: macOS gets the name as given
        return match

    def _resolve_target(self, action: str, app: str, running: list[str] | None = None):
        """(real app name, evidence note) or (None, failed ControlResult). Safe-name validation always runs on the result."""
        match = self.resolve_app(app, running, verb=action)
        if match.kind == "invalid":
            try:
                _safe_name(app, "app")  # raises the same plain error as before
            except ValueError as exc:
                return None, _fail(action, str(exc))
            return None, _fail(action, f"app contains characters that are not allowed: {app!r}")
        if match.kind == "ambiguous":
            res = _fail(action, f"{app!r} could mean {', '.join(match.candidates)}; which one?")
            res.data = {"candidates": list(match.candidates)}
            return None, res
        name = match.name or str(app or "").strip()
        note = f"matched {str(app).strip()!r} to {name}" if name.casefold() != str(app).strip().casefold() else ""
        try:
            self._check_app_name(name)
        except ValueError as exc:
            return None, _fail(action, str(exc))
        return name, note

    def _check_app_name(self, app: str) -> str:
        safe = _safe_name(app, "app")
        if safe.startswith("-") or safe.startswith("."):
            raise ValueError(f"app name may not start with {safe[0]!r}: {app!r}")
        return safe

    def is_app_running(self, app: str) -> bool | None:
        """True / False, or None when the app list cannot be read."""
        try:
            safe = self._check_app_name(app)
        except ValueError:
            return None
        names = self._running_apps()
        return None if names is None else self._has_app(names, safe)

    @_acting
    def open_app(self, app: str) -> ControlResult:
        """Open an app, then check it is really running (and in front)."""
        before = self._running_apps()
        safe, note = self._resolve_target("open_app", app, before)
        if safe is None:
            return note
        was_running = None if before is None else self._has_app(before, safe)
        result = self._execute(["open", "-a", safe])
        if not result.ok:
            return _fail("open_app", f"could not open {safe}: {(result.stderr or result.error or '').strip()}",
                         command=list(result.argv))
        launched = self.adopt_launch(safe, was_running, command=list(result.argv))
        if note:
            launched.evidence.insert(0, note)
        return launched

    @_acting
    def adopt_launch(self, app: str, was_running: bool | None, *, command: list[str] | None = None) -> ControlResult:
        """Check an app launch (done by us or by the agent page) and arm the undo.

        ``was_running`` is what ``is_app_running`` said BEFORE the launch. Undo
        will quit the app only when it was False, so an app the user already had
        open is never closed by Undo.
        """
        try:
            safe = self._check_app_name(app)
        except ValueError as exc:
            return _fail("open_app", str(exc))
        names: list[str] | None = None
        for attempt in range(max(1, self.launch_checks)):
            names = self._running_apps()
            if names is None or self._has_app(names, safe):
                break
            if attempt + 1 < self.launch_checks:
                self._sleep(0.5)
        if names is None:
            return _ok("open_app", f"asked macOS to open {safe}; I could not read the app list to check it",
                       command=command, data={"launched_by_us": None})
        if not self._has_app(names, safe):
            return _ok(
                "open_app",
                f"macOS accepted the request to open {safe}, but I could not see it running "
                "(its process name may differ)",
                command=command, data={"launched_by_us": None},
            )
        front = self._frontmost()
        in_front = front is not None and front.casefold() == safe.casefold()
        launched = was_running is False
        launched_at = self._clock()
        if was_running is True:
            detail = f"{safe} was already open" + ("; it is now in front" if in_front else "")
            note = "It was already open before, so Undo will leave it open."
        elif launched:
            detail = f"opened {safe}; it is running" + (" and in front" if in_front else "")
            note = ""
        else:
            detail = f"{safe} is running; I could not tell if it was already open"
            note = "I could not tell if it was open before, so Undo will not quit it."
        if launched:
            self._push(UndoEntry(
                "open_app", f"quit {safe} (I launched it)", lambda: self._quit_launched_app(safe, launched_at),
                expires_at=launched_at + OPEN_APP_UNDO_SECONDS,
            ))
        res = _ok("open_app", detail, evidence=[f"running apps include {safe}"] +
                  ([f"frontmost: {front}"] if front else []), verified=True, command=command)
        res.data = {"launched_by_us": was_running is False if was_running is not None else None}
        if note:
            res.undo_note = note
        return res

    def _quit_launched_app(self, safe: str, launched_at: float) -> ControlResult:
        """Undo of open_app: never quit an app you are working in (F17).

        Right after the launch you are reacting to what we did, so the quit is fine;
        later, an app that is in front is in use and is left open.
        """
        if self._clock() - launched_at > OPEN_APP_UNDO_GRACE_SECONDS:
            front = self._frontmost()
            if front is not None and front.casefold() == safe.casefold():
                return _fail("quit_app", f"left {safe} open: it is in use (in front) now")
        return self._quit_app(safe)

    def _quit_app(self, safe: str) -> ControlResult:
        result = self._execute(["osascript", "-e", f'tell application "{safe}" to quit'])
        if not result.ok:
            return _fail("quit_app", f"could not quit {safe}: {(result.stderr or result.error or '').strip()}",
                         command=list(result.argv))
        names: list[str] | None = None
        for attempt in range(max(1, self.launch_checks)):
            names = self._running_apps()
            if names is None or not self._has_app(names, safe):
                break
            if attempt + 1 < self.launch_checks:
                self._sleep(0.5)
        if names is None:
            return _ok("quit_app", f"asked {safe} to quit; I could not read the app list to check",
                       command=list(result.argv))
        if self._has_app(names, safe):
            return _fail("quit_app", f"{safe} is still running (it may be asking to save something)",
                         command=list(result.argv))
        return _ok("quit_app", f"quit {safe} (it is no longer running)", verified=True,
                   command=list(result.argv))

    _URL_OK = re.compile(r"^https?://[A-Za-z0-9][^\s\x00-\x1f\x7f\"'<>\\`]{0,2000}$", re.I)

    @_acting
    def open_url(self, url: str) -> ControlResult:
        """Open an http(s) link in the default browser. Page load cannot be observed."""
        value = str(url or "").strip()
        if not self._URL_OK.fullmatch(value):
            return _fail("open_url", "only plain http(s) links without spaces or quotes can be opened")
        result = self._execute(["open", value])
        if not result.ok:
            return _fail("open_url", f"could not open the link: {(result.stderr or result.error or '').strip()}",
                         command=list(result.argv))
        self._barrier("open_url", f"open {value}")
        return _ok("open_url",
                   "asked macOS to open the link in your default browser; I cannot see whether the page loaded",
                   evidence=[f"open {value} -> exit 0"], command=list(result.argv))

    # -- keyboard ----------------------------------------------------------

    def _parse_hotkey(self, combo: str) -> tuple[str, str]:
        """Return (AppleScript key command, using-clause). Key always validated."""
        parts = [part.strip().casefold() for part in str(combo or "").split("+") if part.strip()]
        if not parts:
            raise ValueError("hotkey is empty")
        modifiers: list[str] = []
        key = parts[-1]
        for part in parts[:-1]:
            if part not in _MODIFIERS:
                raise ValueError(f"unknown modifier {part!r} in {combo!r}")
            modifiers.append(_MODIFIERS[part])
        if key in _SPECIAL_KEYS:
            command = f"key code {_KEY_CODES[_SPECIAL_KEYS[key]]}"
        elif _PLAIN_KEY.match(key):
            command = f'keystroke "{key}"'
        else:
            raise ValueError(f"unsupported key {key!r} in {combo!r}")
        using = (" using {" + ", ".join(modifiers) + "}") if modifiers else ""
        return command, using

    @_acting
    def send_hotkey(
        self,
        combo: str,
        *,
        app: str | None = None,
        confirmed: bool | None = None,
    ) -> ControlResult:
        try:
            command, using = self._parse_hotkey(combo)
            safe_app = _safe_name(app, "app") if app else None
        except ValueError as exc:
            return _fail("send_hotkey", str(exc))
        target = f"{combo}" + (f" in {app}" if app else "")
        blocked = self._guard("send_hotkey", target, confirmed)
        if blocked is not None:
            return blocked
        script = 'tell application "System Events"\n'
        script += f"  {command}{using}\n"
        script += "end tell\n"
        if safe_app:
            script = f'tell application "{safe_app}" to activate\n' + script
        argv = ["osascript", "-e", script]
        result = self._execute(argv)
        if not result.ok:
            return _fail(
                "send_hotkey",
                f"keystroke failed (Accessibility permission?): {result.stderr or result.error}",
                confirmed=True,
                command=argv,
            )
        verified = False
        detail = "keystroke sent; the effect depends on the focused app and is not observable"
        evidence = [f"sent {combo}" + (f" to {app}" if app else "")]
        if app:
            front = self._execute(
                ["osascript", "-e",
                 'tell application "System Events" to get name of first application process whose frontmost is true']
            )
            if front.ok:
                front_name = front.stdout.strip()
                evidence.append(f"frontmost: {front_name}")
                if front_name.casefold() == (safe_app or "").casefold():
                    detail = "hotkey sent; target app frontmost verified, keystroke effect not observable"
                    verified = False
        self._barrier("send_hotkey", f"send {combo}")
        return ControlResult(
            action="send_hotkey",
            ok=True,
            verified=verified,
            detail=detail,
            evidence=evidence,
            confirmed=True,
            cancelled=False,
            command=argv,
        )

    # -- volume ------------------------------------------------------------

    def _volume_state(self) -> tuple[int | None, bool | None, str]:
        """(level, muted, raw). Real macOS prints ``output volume:50, ... output muted:false``."""
        result = self._execute(["osascript", "-e", "get volume settings"])
        if not result.ok:
            return None, None, result.stderr or result.error or "unknown error"
        match = re.search(r"output volume[:\s]+(\d+)", result.stdout, re.I)
        if not match:
            return None, None, f"could not parse volume from: {result.stdout.strip()!r}"
        muted_match = re.search(r"output muted[:\s]+(true|false)", result.stdout, re.I)
        muted = None if muted_match is None else muted_match.group(1).lower() == "true"
        return int(match.group(1)), muted, result.stdout.strip()

    def _volume_level(self) -> tuple[int | None, str]:
        level, _muted, raw = self._volume_state()
        return level, raw

    def volume_get(self) -> ControlResult:
        level, muted, raw = self._volume_state()
        if level is None:
            return _fail("volume_get", f"cannot read volume: {raw}")
        return _ok("volume_get", f"output volume {level}%" + (" (muted)" if muted else ""),
                   evidence=[raw], verified=True)

    @_acting
    def volume_set(self, level: int, *, confirmed: bool | None = None) -> ControlResult:
        try:
            value = int(level)
        except (TypeError, ValueError):
            return _fail("volume_set", f"level must be an integer 0-100, got {level!r}")
        if not 0 <= value <= 100:
            return _fail("volume_set", f"level must be 0-100, got {value}")
        # Volume changes are low-risk; no confirmation required. Verification
        # is mandatory: re-read the level and compare.
        before, _m, _raw = self._volume_state()
        result = self._execute(["osascript", "-e", f"set volume output volume {value}"])
        if not result.ok:
            return _fail("volume_set", f"set volume failed: {result.stderr or result.error}",
                        command=list(result.argv))
        after, _muted, raw = self._volume_state()
        if after != value:
            return _fail("volume_set", f"set volume to {value} but re-read {after}%", evidence=[raw],
                        command=list(result.argv))
        if before is not None and before != value:
            self._push(UndoEntry("volume_set", f"set volume back to {before}%",
                                 lambda: self.volume_set(before)))
        return _ok("volume_set", f"volume set to {value}% (verified)", evidence=[raw], verified=True,
                   command=list(result.argv))

    @_acting
    def volume_step(self, delta: int, *, confirmed: bool | None = None) -> ControlResult:
        current, _ = self._volume_level()
        if current is None:
            return _fail("volume_step", "cannot read current volume")
        return self.volume_set(max(0, min(100, current + int(delta))))

    @_acting
    def mute_set(self, muted: bool, *, confirmed: bool | None = None) -> ControlResult:
        if not isinstance(muted, bool):
            return _fail("mute_set", f"muted must be true or false, got {muted!r}")
        _lvl, before, _raw = self._volume_state()
        word = "true" if muted else "false"
        result = self._execute(["osascript", "-e", f"set volume output muted {word}"])
        if not result.ok:
            return _fail("mute_set", f"mute change failed: {result.stderr or result.error}",
                        command=list(result.argv))
        _lvl2, after, raw = self._volume_state()
        if after is None:
            return _ok("mute_set", f"mute {word} sent; I could not re-read the mute state",
                       evidence=[raw], command=list(result.argv))
        if after != muted:
            return _fail("mute_set", f"asked for muted={word} but the Mac reports muted={str(after).lower()}",
                        evidence=[raw], command=list(result.argv))
        if before is not None and before != muted:
            self._push(UndoEntry("mute_set", f"set mute back to {str(before).lower()}",
                                 lambda: self.mute_set(before)))
        return _ok("mute_set", f"{'muted' if muted else 'unmuted'} (verified)", evidence=[raw],
                   verified=True, command=list(result.argv))

    # -- brightness ---------------------------------------------------------

    def brightness_get(self) -> ControlResult:
        if not self.enable_brightness_tool:
            return _fail("brightness_get", "brightness control is disabled in this build")
        if shutil.which("brightness") is None and self.runner is run_command:
            return _fail(
                "brightness_get",
                "the `brightness` CLI is not installed (brew install brightness); "
                "or use System Settings > Displays. Nothing was changed.",
            )
        result = self._execute(["brightness"])
        if not result.ok:
            return _fail("brightness_get", f"brightness read failed: {result.stderr or result.error}",
                        command=list(result.argv))
        raw = result.stdout.strip()
        match = re.search(r"(\d+(?:\.\d+)?)", raw)
        if not match:
            return _fail("brightness_get", f"could not parse brightness from {raw!r}")
        value = float(match.group(1))
        percent = round(value * 100) if value <= 1.5 else round(value)
        found = _ok("brightness_get", f"brightness {percent}%", evidence=[raw], verified=True)
        found.data = {"percent": percent}
        return found

    @_acting
    def brightness_set(self, level: float, *, confirmed: bool | None = None) -> ControlResult:
        if not self.enable_brightness_tool:
            return _fail("brightness_set", "brightness control is disabled in this build")
        try:
            value = float(level)
        except (TypeError, ValueError):
            return _fail("brightness_set", f"level must be 0-100, got {level!r}")
        if not 0 <= value <= 100:
            return _fail("brightness_set", f"level must be 0-100, got {value}")
        if shutil.which("brightness") is None and self.runner is run_command:
            return _fail(
                "brightness_set",
                "the `brightness` CLI is not installed (brew install brightness); "
                "nothing was changed",
            )
        previous = self.brightness_get()
        before = (previous.data or {}).get("percent") if previous.ok else None
        result = self._execute(["brightness", "set", str(int(round(value)))])
        if not result.ok:
            return _fail("brightness_set", f"brightness set failed: {result.stderr or result.error}",
                        command=list(result.argv))
        after = self.brightness_get()
        if not after.ok or "brightness" not in after.detail:
            return _fail("brightness_set", "brightness set command succeeded but could not be re-read",
                        command=list(result.argv))
        if before is not None and before != round(value):
            self._push(UndoEntry("brightness_set", f"set brightness back to {before}%",
                                 lambda: self.brightness_set(before)))
        return _ok("brightness_set", f"brightness set to {round(value)}% (verified)",
                   evidence=after.evidence, verified=True, command=list(result.argv))

    # -- Wi-Fi --------------------------------------------------------------

    def _wifi_device(self) -> str:
        """BSD name of the Wi-Fi interface (en0 on most Macs, en1 on some); en0 if unknown."""
        listing = self._execute(["networksetup", "-listallhardwareports"])
        if listing.ok:
            match = re.search(r"Hardware Port:\s*(?:Wi-?Fi|AirPort)\s*\n\s*Device:\s*(\w+)",
                              listing.stdout or "", re.I)
            if match:
                return match.group(1)
        return "en0"

    def wifi_status(self) -> ControlResult:
        # `airport -I` was removed in macOS 14.4; networksetup is the supported route.
        device = self._wifi_device()
        result = self._execute(["networksetup", "-getairportnetwork", device])
        if not result.ok:
            return _fail("wifi_status", f"cannot read Wi-Fi: {result.stderr or result.error}",
                        command=list(result.argv))
        raw = (result.stdout or "").strip()
        match = re.search(r"Current (?:Wi-?Fi|AirPort) Network:\s*(.+)", raw)
        ssid = match.group(1).strip() if match else None
        if ssid is None and re.search(r"not associated|not connected|power is off", raw, re.I):
            detail = f"Wi-Fi ({device}) is not connected to a network"
        elif ssid is None:
            return _fail("wifi_status", f"cannot read Wi-Fi: {raw[:120] or 'empty answer'}",
                        command=list(result.argv))
        else:
            detail = f"Wi-Fi {ssid} on {device}"
        return _ok("wifi_status", detail, evidence=[raw], verified=True, command=list(result.argv))

    @_acting
    def wifi_power(self, on: bool, *, confirmed: bool | None = None) -> ControlResult:
        target = "on" if on else "off"
        if not confirmed:
            return _cancelled(
                "wifi_power",
                "turning Wi-Fi on/off changes connectivity and needs explicit confirmation",
            )
        device = self._wifi_device()
        prior = self._execute(["networksetup", "-getairportpower", device])
        was_on = None
        if prior.ok:
            was_on = "on" in prior.stdout.casefold().split(":")[-1]
        result = self._execute(["networksetup", "-setairportpower", device, target])
        if not result.ok:
            return _fail("wifi_power", f"could not set Wi-Fi power: {result.stderr or result.error}",
                        confirmed=True, command=list(result.argv))
        check = self._execute(["networksetup", "-getairportpower", device])
        if not check.ok:
            return _fail("wifi_power", "set command succeeded but Wi-Fi power could not be re-read",
                        confirmed=True, command=list(result.argv))
        expected = "On" if on else "Off"
        actual = check.stdout.strip()
        if expected.casefold() not in actual.casefold():
            return _fail("wifi_power", f"set Wi-Fi {target} but re-read: {actual}",
                        confirmed=True, command=list(result.argv))
        if was_on is not None and was_on != on:
            self._push(UndoEntry("wifi_power", f"turn Wi-Fi {'on' if was_on else 'off'} again",
                                 lambda: self.wifi_power(was_on, confirmed=True), needs_confirm=True))
        return _ok("wifi_power", f"Wi-Fi power {target} (verified)", evidence=[actual],
                   verified=True, confirmed=True, command=list(result.argv))

    # -- power ---------------------------------------------------------------

    def power_status(self) -> ControlResult:
        ps = self._execute(["pmset", "-g", "ps"])
        batt = self._execute(["pmset", "-g", "batt"])
        if not ps.ok:
            return _fail("power_status", f"cannot read power: {ps.stderr or ps.error}",
                        command=list(ps.argv))
        raw = (ps.stdout or "") + "\n" + (batt.stdout or "")
        source_match = re.search(r"Current Power Source:\s*(.+)", ps.stdout or "", re.I)
        source = source_match.group(1).strip() if source_match else None
        battery_match = re.search(r"(\d+)%", batt.stdout or "")
        battery = int(battery_match.group(1)) if battery_match else None
        charging = None
        drawing = re.search(r"Now drawing from\s*'([^']+)'", batt.stdout or "")
        if drawing:
            charging = "Battery" not in drawing.group(1)
        remaining_match = re.search(r"(\d+:\d+ remaining)", batt.stdout or "")
        remaining = remaining_match.group(1) if remaining_match else None
        return _ok(
            "power_status",
            f"power: {source or 'unknown'}; battery {battery if battery is not None else '?'}%; "
            f"charging {'yes' if charging else 'no' if charging is not None else '?'}; "
            f"remaining {remaining or 'unknown'}",
            evidence=[line for line in raw.splitlines() if line.strip()][:20],
            verified=True,
            command=list(ps.argv),
        )

    @_acting
    def sleep(self, *, confirmed: bool | None = None) -> ControlResult:
        if not confirmed:
            return _cancelled("sleep", "putting the Mac to sleep needs explicit confirmation")
        result = self._execute(["pmset", "sleepnow"])
        if not result.ok:
            return _fail("sleep", f"sleep command failed: {result.stderr or result.error}",
                        confirmed=True, command=list(result.argv))
        # Sleep is not observable from this process once it sleeps; report the
        # command result honestly instead of claiming verified state.
        self._barrier("sleep", "put the Mac to sleep")
        return ControlResult(
            action="sleep",
            ok=True,
            verified=False,
            detail="sleep requested (exit 0); machine state is not observable from here",
            evidence=["pmset sleepnow -> exit 0"],
            confirmed=True,
            cancelled=False,
            command=list(result.argv),
        )