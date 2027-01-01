"""Esc-twice kill switch (row 2385, W2). Idea from Freefall ``safety/killswitch.py`` (MIT); own code.

Two Esc presses within ``window_s`` (default 1.5 s), or a call to ``trigger()``, stop everything we do on
our own: voice playback, the running turn, running agent/desktop actions; free the acting lock; and tell
every listener (the UI shows "stopped").

API::

    from jarvis.killswitch import get_killswitch
    ks = get_killswitch()                     # one per process, sits on desktop_control.ACTING_LOCK
    ks.on_esc()                               # call on every Esc key-down (drop key auto-repeat first);
                                              #   True on the press that triggered
    ks.trigger("button")                      # stop everything now; returns a report dict
    off = ks.register_listener(cb)            # cb(report) after the actions ran; off() unregisters
    ks.register_action("stop_playback", player.stop)       # who does what is wired by the owner of each part:
    ks.register_action("cancel_turn", pipeline_cancel)     #   playback (UI/W4), turn (pipeline/W1),
    ks.register_action("cancel_actions", agent_cancel)     #   agent loops (tools/agent owners)
    gen = ks.generation; ...; ks.cancelled_since(gen)      # long loops poll this to stop at the next step

Built in, always: the acting lock is force-released (``released_owner`` in the report), the desktop
sequence that held it is cancelled at its next command, and the child command it was running (an
``osascript``) is terminated (``terminated`` in the report), so the old action cannot keep clicking
while the next one starts. The report is
``{"reason", "at", "generation", "released_owner", "terminated", "timed_out", "actions": {name: ok}}``.

Each action and each listener runs on its own daemon worker thread and is waited for at most
``ACTION_TIMEOUT_S`` (1 s, shared) so a hung ``player.stop`` can never block ``cancel_turn``, the UI
thread, or the other actions. An action that has not finished by then is reported ``False`` and its
name is listed in ``timed_out``; it keeps running in the background.

System-wide Esc: only through the existing optional key tap in ``hotkey.py`` (``hotkey.system_wide``,
default off, never prompts). ``SystemHotkey(..., killswitch=ks)`` forwards Esc key-downs to ``on_esc``.
Inside our own windows the UI calls ``on_esc()`` from its key handler (Lane W4).

Config: ``killswitch:`` in config/jarvis.yaml (``enabled``, ``window_s``, ``acting_wait_s``,
``acting_max_hold_s``). Everything is thread-safe; actions and listeners run outside the lock, each in its
own try/except and its own thread, so one broken or hung part never stops the rest.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from datetime import datetime, timezone
from typing import Callable

from .desktop_control import ACTING_LOCK, ActingLock, configure_acting, terminate_running_commands

log = logging.getLogger(__name__)

ACTION_TIMEOUT_S = 1.0  # all stop actions share this budget; a hung one is left behind, never waited for
LISTENER_TIMEOUT_S = 1.0  # same for the listeners (the UI "stopped" banner)
MIN_JOIN_S = 0.1  # an action that comes after a hung one still gets a short moment to finish
DEFAULT_WINDOW_S = 1.5
MIN_WINDOW_S, MAX_WINDOW_S = 0.2, 5.0
MIN_GAP_S = 0.05  # presses closer than this are key repeat or bounce, not a second press


class KillSwitch:
    def __init__(
        self,
        *,
        window_s: float = DEFAULT_WINDOW_S,
        enabled: bool = True,
        clock: Callable[[], float] | None = None,
        lock: ActingLock | None = None,
    ):
        self.window_s = _window(window_s)
        self.enabled = bool(enabled)
        self.lock = lock if lock is not None else ACTING_LOCK
        self._clock = clock or time.monotonic
        self._mutex = threading.Lock()
        self._last_esc: float | None = None
        self._generation = 0
        self._listeners: list[Callable[[dict], None]] = []
        self._actions: dict[str, Callable[[], None]] = {}
        self.last_report: dict | None = None

    # -- wiring -----------------------------------------------------------
    def register_listener(self, callback: Callable[[dict], None]) -> Callable[[], None]:
        if not callable(callback):
            raise TypeError("a kill switch listener must be callable")
        with self._mutex:
            self._listeners.append(callback)

        def unregister() -> None:
            with self._mutex:
                if callback in self._listeners:
                    self._listeners.remove(callback)

        return unregister

    def register_action(self, name: str, action: Callable[[], None]) -> None:
        """A named stop step (``stop_playback``, ``cancel_turn``, ``cancel_actions``...). Same name replaces."""
        if not callable(action):
            raise TypeError("a kill switch action must be callable")
        with self._mutex:
            self._actions[str(name)] = action

    def configure(self, raw_cfg) -> None:
        """Apply the ``killswitch:`` section; bad values fall back to the defaults, never raises."""
        section = raw_cfg.get("killswitch") if isinstance(raw_cfg, dict) else None
        section = section if isinstance(section, dict) else {}
        enabled = section.get("enabled", True)
        self.enabled = enabled if isinstance(enabled, bool) else True
        self.window_s = _window(section.get("window_s", DEFAULT_WINDOW_S))
        configure_acting(section)

    # -- the key ------------------------------------------------------------
    def on_esc(self) -> bool:
        """Call on every Esc key-down. True when this press was the second one and the switch fired."""
        if not self.enabled:
            return False
        now = self._clock()
        with self._mutex:
            last = self._last_esc
            if last is not None and now - last < MIN_GAP_S:
                return False
            if last is not None and now - last <= self.window_s:
                self._last_esc = None
                fire = True
            else:
                self._last_esc = now
                fire = False
        if fire:
            self.trigger("esc-twice")
        return fire

    # -- the stop -----------------------------------------------------------
    @property
    def generation(self) -> int:
        return self._generation

    def cancelled_since(self, generation: int) -> bool:
        return self._generation != generation

    def trigger(self, reason: str = "manual") -> dict:
        """Stop everything now. Never raises; returns what was done."""
        with self._mutex:
            self._generation += 1
            generation = self._generation
            self._last_esc = None
            actions = list(self._actions.items())
            listeners = list(self._listeners)
        try:
            released = self.lock.force_release()
        except Exception:  # noqa: BLE001
            log.warning("kill switch: could not release the acting lock", exc_info=True)
            released = None
        try:
            terminated = terminate_running_commands()  # the old action's osascript must not outlive the lock
        except Exception:  # noqa: BLE001
            log.warning("kill switch: could not stop the running desktop command", exc_info=True)
            terminated = 0
        results: dict[str, bool] = {}
        timed_out: list[str] = []
        deadline = time.monotonic() + ACTION_TIMEOUT_S
        for name, action in actions:
            ok = self._run_bounded(f"action {name}", action, (), deadline)
            results[name] = bool(ok)
            if ok is None:
                timed_out.append(name)
        report = {
            "reason": str(reason),
            "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "generation": generation,
            "released_owner": released,
            "terminated": terminated,
            "timed_out": timed_out,
            "actions": results,
        }
        self.last_report = report
        deadline = time.monotonic() + LISTENER_TIMEOUT_S
        for index, callback in enumerate(listeners):
            if self._run_bounded(f"listener {index}", callback, (dict(report),), deadline) is None:
                timed_out.append(f"listener {index}")
        return report

    @staticmethod
    def _run_bounded(label: str, fn, args: tuple, deadline: float):
        """Run ``fn(*args)`` on a daemon thread. True = done, False = it raised, None = still running at the deadline."""
        box: dict[str, bool] = {}

        def work() -> None:
            try:
                fn(*args)
                box["ok"] = True
            except Exception:  # noqa: BLE001 - one broken part must not stop the rest
                log.warning("kill switch %s failed", label, exc_info=True)
                box["ok"] = False

        worker = threading.Thread(target=work, name=f"killswitch-{label}", daemon=True)
        worker.start()
        worker.join(max(MIN_JOIN_S, deadline - time.monotonic()))
        if worker.is_alive():
            log.warning("kill switch %s did not finish in time; not waiting for it", label)
            return None
        return box.get("ok", False)


def _window(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or (isinstance(value, float) and math.isnan(value)):
        return DEFAULT_WINDOW_S
    return min(MAX_WINDOW_S, max(MIN_WINDOW_S, float(value)))


_KILLSWITCH = KillSwitch()


def get_killswitch() -> KillSwitch:
    """The process-wide kill switch (sits on ``desktop_control.ACTING_LOCK``)."""
    return _KILLSWITCH
