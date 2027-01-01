"""Offscreen screenshots for docs/ui/ (no window server, no browser, no sound).

    QT_QPA_PLATFORM=offscreen .venv/bin/python -u scripts/capture_ui.py

Writes the talk-first home, the History panel, the nine orb states, the Helpful / Not helpful thumbs,
the "Where is my data going?" panel (this Mac only, and with example hosts), the kill-switch "Stopped" moment, the
Command Center (Advanced on), the Things page, the AI Agent page (assistant renamed to Mira via a
temporary override), Settings, and the first-run welcome. The panels render
what the local config and mic probe report on this machine, so the PNGs are
honest. Nothing is spoken: the greeting is switched off for the capture, and
conversations/config go to a temp folder, never to ~/.jarvis.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["JARVIS_NO_QSETTINGS"] = "1"
os.environ["JARVIS_NO_ONBOARDING"] = "1"

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

TMP = Path(tempfile.mkdtemp(prefix="jarvis-capture-"))
os.environ["JARVIS_USER_CONFIG"] = str(TMP / "config.yaml")
os.environ["JARVIS_VOICE_DIR"] = str(TMP / "voice")
os.environ["JARVIS_CONVERSATIONS_DB"] = str(TMP / "conversations.db")

from jarvis import desktop_qt  # noqa: E402
from jarvis.ui import orb as orb_mod  # noqa: E402

desktop_qt.DesktopWindow._speak_greeting = lambda self, force=False: None  # no sound


def pump(app, seconds: float) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.02)


def make_window(app, config_name: str | None = None):
    window = desktop_qt.DesktopWindow(
        config_path=str(REPO / "config" / "jarvis.yaml"),
        app_log=str(TMP / "app.log"),
        voice_log=str(TMP / "voice.log"),
        enable_wake=False,
    )
    window.resize(1180, 760)
    window.show()
    pump(app, 4.0)  # let the mic probe / self-check workers answer
    return window


def save(window, out: Path, name: str) -> None:
    window.grab().save(str(out / name))
    print(f"wrote {out / name}", flush=True)


def orb_states(app, out: Path) -> None:
    from PySide6.QtWidgets import QGridLayout, QLabel, QVBoxLayout, QWidget

    host = QWidget()
    host.setObjectName("body")
    grid = QGridLayout(host)
    grid.setContentsMargins(24, 20, 24, 20)
    grid.setSpacing(18)
    tokens = desktop_qt.THEMES["dark"]
    for index, state in enumerate(orb_mod.STATES):
        cell = QWidget()
        box = QVBoxLayout(cell)
        orb = orb_mod.VoiceOrb(lambda: tokens, 132)
        orb.set_state(state)
        orb.set_reduced_motion(True)  # a still frame
        caption = QLabel(orb_mod.LABELS[state])
        caption.setObjectName("voiceHint")
        caption.setAlignment(desktop_qt.Qt.AlignmentFlag.AlignCenter)
        box.addWidget(orb, 0, desktop_qt.Qt.AlignmentFlag.AlignCenter)
        box.addWidget(caption)
        grid.addWidget(cell, index // 4, index % 4)
    host.resize(760, 560)
    host.show()
    pump(app, 0.6)
    host.grab().save(str(out / "orb-states.png"))
    print(f"wrote {out / 'orb-states.png'}", flush=True)
    host.close()


def feedback_and_stop(app, window, out: Path) -> None:
    """Thumbs under a reply (one rated, the "my checks" line open), then the kill switch moment."""
    from jarvis.killswitch import KillSwitch

    window.history_panel.setVisible(False)
    window._new_conversation()
    window._append_chat("user", "What is the capital of Australia?")
    window._append_chat("assistant", "The capital of Australia is Sydney.")
    pump(app, 0.5)
    from jarvis.ui.feedback_bar import FeedbackBar

    bar = window.transcript_host.findChildren(FeedbackBar)[-1]
    bar.down.click()
    bar.reason.setText("It is Canberra")
    bar.reason.editingFinished.emit()
    bar.check.click()
    bar.expected.setText("Canberra")
    bar.expected.editingFinished.emit()
    window._append_chat("user", "And of New Zealand?")
    window._append_chat("assistant", "Wellington.")
    window.transcript_host.findChildren(FeedbackBar)[-1].up.click()
    pump(app, 0.8)
    save(window, out, "talk-feedback.png")

    switch = KillSwitch()
    window.wire_killswitch(switch)
    switch.trigger("capture")
    pump(app, 0.8)
    save(window, out, "killswitch-stopped.png")
    window._clear_stopped()
    window.wire_killswitch()


def privacy(app, window, out: Path) -> None:
    """The data panel: everything local, then with example hosts (recorded in this process only)."""
    from PySide6.QtWidgets import QScrollArea

    from jarvis import egress

    egress.reset()
    window.show_panel("settings")
    pump(app, 0.8)
    window.privacy_panel.refresh()
    area = window.panels["settings"].findChild(QScrollArea)
    area.verticalScrollBar().setValue(0)
    pump(app, 0.4)
    save(window, out, "settings-privacy-local.png")

    for _ in range(3):
        egress.record_egress("llm", "https://api.example.com/v1/chat", sent=900, received=400, purpose="chat")
    egress.record_egress("stt", "https://speech.example.net/v1/listen", sent=20000, received=300,
                         purpose="speech", ok=False)
    egress.record_egress("web", "https://en.wikipedia.org/wiki/Canberra", sent=300, received=9000,
                         purpose="look up")
    egress.record_egress("llm", "http://127.0.0.1:8000/v1/chat", sent=10, received=10, purpose="chat")
    window.privacy_panel.refresh()
    pump(app, 0.4)
    save(window, out, "settings-privacy.png")
    egress.reset()
    window.privacy_panel.refresh()


def main() -> int:
    out = REPO / "docs" / "ui"
    out.mkdir(parents=True, exist_ok=True)
    app = desktop_qt.ensure_app()
    window = make_window(app)

    window.show_panel("chat")
    pump(app, 1.0)
    save(window, out, "talk.png")

    store = window.conversation_store()
    for title, reply in (("What is on my calendar tomorrow?", "You have a stand-up at 10:00."),
                         ("Remind me to call the dentist", "Done. I will remind you at 9.")):
        cid = store.create()
        store.append(cid, "user", title)
        store.append(cid, "assistant", reply)
    window.history_button.setChecked(True)
    pump(app, 0.8)
    save(window, out, "talk-history.png")
    window.history_button.setChecked(False)

    feedback_and_stop(app, window, out)

    orb_states(app, out)

    window.advanced_toggle.setChecked(True)
    window.show_panel("command")
    pump(app, 2.5)
    save(window, out, "command.png")
    window.advanced_toggle.setChecked(False)

    window.show_panel("settings")
    pump(app, 1.5)
    save(window, out, "settings.png")

    # Lower part of Settings: Hindi voice, voice character and the talk key.
    from PySide6.QtWidgets import QScrollArea

    area = window.panels["settings"].findChild(QScrollArea)
    area.ensureWidgetVisible(window.hotkey_group, 0, 40)
    pump(app, 0.6)
    save(window, out, "settings-voice-talk-key.png")
    area.verticalScrollBar().setValue(0)

    # Advanced on: every group, for comparison with the basic view above.
    window.advanced_toggle.setChecked(True)
    pump(app, 0.8)
    save(window, out, "settings-advanced.png")
    window.advanced_toggle.setChecked(False)

    privacy(app, window, out)

    window.show_panel("things")
    window.things.select("tasks")
    pump(app, 1.2)
    save(window, out, "things.png")

    dialog = window.show_onboarding()
    pump(app, 0.6)
    dialog.grab().save(str(out / "onboarding.png"))
    print(f"wrote {out / 'onboarding.png'}", flush=True)
    dialog.close()
    window.close()
    pump(app, 0.3)

    # Second window with the assistant renamed, to prove the name reaches the
    # agent page and the Settings field (writes only the temp override).
    (TMP / "config.yaml").write_text("# capture override: demo the configurable name\napp:\n  name: Mira\n")
    named = make_window(app)
    print(f"window title: {named.windowTitle()!r} brand: {named.brand_label.text()!r}")
    named.show_panel("agent")
    pump(app, 1.5)
    named.agent_input.setText("show system status")
    pump(app, 0.5)
    save(named, out, "agent.png")

    named.show_panel("settings")
    pump(app, 1.0)
    named.settings_filter.setText("Assistant name")
    pump(app, 0.5)
    save(named, out, "settings-name.png")
    named.close()
    pump(app, 0.3)

    # Offscreen capture: the mic autodetect thread can outlive the event loop
    # and abort interpreter cleanup ("QThread: Destroyed while thread is still
    # running"). Every image is written by here, so exit deterministically.
    os._exit(0)


if __name__ == "__main__":
    main()  # ends the process itself with os._exit
