"""Splash unload/restore for the voice session.

The spike's coexistence answer is unambiguous: Haru 8-bit with Splash loaded
grew swap (2.72→6.48 GB / 6.23→7.38 GB) and hit p95 129 ms / max 159-2884 ms
against the 133 ms frame budget. Splash is the Qwen4-35B server on port 8000
and must be quit for the voice session, then restarted when the session ends.

This module is deliberately a small, injectable process controller, not a
general service manager. The app calls ``stop()`` before starting Haru and
``restore()`` in a finally path (stop, error, fallback, app shutdown). If
restart fails the user gets a clear banner; the text pipeline stays usable
only after Splash is back, and the log says exactly what to run.

Default action is ``quit`` because that is the approved pilot configuration.
``app.haru.splash.action: none`` is available for a machine where Splash is
already unloaded or for someone who does not want the app touching it.
"""

from __future__ import annotations

import socket
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

SPLASH_APP = "/Applications/Splash.app"
SPLASH_PATTERN = "/Applications/Splash.app/Contents/MacOS/Splash"


@dataclass
class SplashResult:
    action: str
    ok: bool
    message: str


class Runner(Protocol):
    def __call__(self, args: list[str], timeout_s: float = 10.0) -> subprocess.CompletedProcess:
        """Run a command and return its result."""


def _subprocess_runner(args: list[str], timeout_s: float = 10.0) -> subprocess.CompletedProcess:
    return subprocess.run(args, capture_output=True, text=True, timeout=timeout_s, check=False)


class SplashController:
    def __init__(
        self,
        action: str = "quit",
        relaunch: bool = True,
        port: int = 8000,
        runner: Runner | None = None,
        port_open: Callable[[int], bool] | None = None,
        logger: Callable[[str], None] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        app_path: str = SPLASH_APP,
    ) -> None:
        self.action = action
        self.relaunch = bool(relaunch)
        self.port = int(port)
        self._runner = runner or _subprocess_runner
        self._port_open = port_open or _port_open
        self._logger = logger or (lambda _message: None)
        self._sleep = sleep
        self.app_path = app_path

    # ---------------------------------------------------------------- public

    def stop(self) -> SplashResult:
        if self.action != "quit":
            return SplashResult("none", True, "Splash action is 'none'; leaving it running")
        pids = self._pids()
        if not pids:
            return SplashResult("quit", True, "Splash is not running (nothing to unload)")
        if self._run(["osascript", "-e", 'tell application "Splash" to quit'], timeout_s=10.0).returncode != 0:
            # Fall back to terminating the engine process directly; the app
            # bundle is the parent and usually exits with it.
            self._logger(f"haru: osascript quit failed ({self._last_stderr}); terminating {pids}")
            self._run(["pkill", "-TERM", "-f", SPLASH_PATTERN], timeout_s=5.0)
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            if not self._pids() and not self._port_open(self.port):
                return SplashResult("quit", True, "Splash unloaded for the Haru voice session")
            self._sleep(0.2)
        # Last resort: ask again, then report. Do not kill -9 a GUI app from
        # the voice path without telling the user.
        self._run(["pkill", "-TERM", "-f", SPLASH_PATTERN], timeout_s=5.0)
        self._sleep(1.0)
        if self._pids() or self._port_open(self.port):
            return SplashResult("quit", False, "Splash did not stop; check it manually")
        return SplashResult("quit", True, "Splash unloaded (forced)")

    def restore(self) -> SplashResult:
        if self.action != "quit":
            return SplashResult("none", True, "Splash action is 'none'; leaving it stopped")
        if self._port_open(self.port):
            return SplashResult("restore", True, "Splash is already serving on port 8000")
        if not self.relaunch:
            return SplashResult("restore", False, "relaunch disabled; start Splash manually")
        if not Path(self.app_path).exists():
            return SplashResult("restore", False, f"Splash app not found at {self.app_path}")
        result = self._run(["open", "-a", self.app_path], timeout_s=15.0)
        if result.returncode != 0:
            return SplashResult("restore", False, f"could not open Splash: {result.stderr.strip()}")
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            if self._port_open(self.port):
                return SplashResult("restore", True, "Splash restored and serving on port 8000")
            self._sleep(0.5)
        return SplashResult("restore", False, "Splash did not come back on port 8000; start it manually")

    # ---------------------------------------------------------------- internals

    def _pids(self) -> list[str]:
        try:
            result = self._runner(["pgrep", "-f", SPLASH_PATTERN], timeout_s=3.0)
        except Exception:  # noqa: BLE001 - pgrep missing/no match
            return []
        if result.returncode != 0:
            return []
        return [line.strip() for line in (result.stdout or "").splitlines() if line.strip()]

    def _run(self, args: list[str], timeout_s: float = 10.0) -> subprocess.CompletedProcess:
        try:
            result = self._runner(args, timeout_s=timeout_s)
        except Exception as exc:  # noqa: BLE001 - surface a clear message
            self._last_stderr = str(exc)
            return subprocess.CompletedProcess(args, 1, "", str(exc))
        self._last_stderr = (getattr(result, "stderr", "") or "").strip()
        return result

    _last_stderr: str = ""


def _port_open(port: int, host: str = "127.0.0.1", timeout_s: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, int(port)), timeout=timeout_s):
            return True
    except OSError:
        return False


def splash_status(port: int = 8000) -> dict:
    """Read-only status for the pilot script / doctor output."""
    running = bool(_pids_running())
    return {"splash_running": running, "port_open": _port_open(port)}


def _pids_running() -> bool:
    try:
        result = subprocess.run(["pgrep", "-f", SPLASH_PATTERN], capture_output=True, text=True, check=False)
        return result.returncode == 0 and bool(result.stdout.strip())
    except OSError:
        return False