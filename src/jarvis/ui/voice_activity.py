"""What the assistant is doing right now, read from the window and the chat dock.

One answer for every screen that shows it: ``idle``, ``listening``, ``thinking``,
``speaking`` or ``error``, or why the mic does not work.
"""

from __future__ import annotations

BUSY_STATES = ("listening", "thinking", "speaking")
#: ``window._mic_permission`` -> the state shown while the mic does not work.
MIC_TROUBLE = {"denied": "needs_permission", "silent": "mic_silent", "no_device": "no_mic"}

#: state -> (state line, short hint). Plain English in every language mode.
STATE_TEXT: dict[str, tuple[str, str]] = {
    "idle": ("Tap the mic and speak", "Or type your message in the chat."),
    "listening": ("Listening…", "Tap the mic when you finish."),
    "thinking": ("Thinking…", "One moment."),
    "speaking": ("Speaking…", "Tap the mic to interrupt."),
    "error": ("Something went wrong", "Please try again."),
    "needs_permission": ("Microphone needs permission", "Or type your message in the chat."),
    "mic_silent": ("I can't hear your microphone", "Or type your message in the chat."),
    "no_mic": ("No microphone found", "Or type your message in the chat."),
}


def activity(window) -> str:
    """The voice state first, then a running typed turn, then the last failure."""
    dock = getattr(window, "chat_dock", None)
    voice = getattr(window, "_voice_state", None) or getattr(dock, "voice_state", lambda: "idle")()
    if voice in BUSY_STATES:
        return voice
    if getattr(dock, "is_busy", lambda: False)():
        return "thinking"
    trouble = MIC_TROUBLE.get(getattr(window, "_mic_permission", ""))
    if trouble:
        return trouble
    if getattr(window, "_last_turn_failed", False) or getattr(dock, "last_failed", lambda: False)():
        return "error"
    return "idle"
