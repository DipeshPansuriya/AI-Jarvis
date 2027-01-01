"""Errors for the Haru pilot.

The app needs to distinguish "Haru is not configured / not installed" (fall
back quietly but explain) from "Haru crashed" (fall back and say so) from
"resource guard tripped" (stop, restore Splash, fall back). All of those are
runtime conditions, not programming errors, so they share one base class and
carry a stable ``code`` plus a human-readable ``message``.
"""

from __future__ import annotations


class HaruError(RuntimeError):
    """Base class for expected Haru pilot failures."""

    code = "haru_error"

    def __init__(self, message: str, *, code: str | None = None, retryable: bool = True):
        super().__init__(message)
        if code:
            self.code = code
        self.retryable = retryable


class HaruUnavailable(HaruError):
    """The helper could not be reached, started or loaded.

    The app should fall back to the standard voice pipeline and tell the user
    why. Usually configuration or a missing model/venv, not a model bug.
    """


class HaruProtocolError(HaruError):
    """The helper sent or received a malformed message."""


class HaruCrashed(HaruError):
    """The helper process died or the socket closed mid-session."""

    code = "haru_crashed"


class HaruResourceGuard(HaruError):
    """The helper exceeded the configured memory/RSS guard."""

    code = "resource_guard"


class HaruSessionError(HaruError):
    """The helper rejected a session action (bad state, busy, bad config)."""