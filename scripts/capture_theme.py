"""Light and dark screenshots of the real window, offscreen (row 2477).

    QT_QPA_PLATFORM=offscreen .venv/bin/python -u scripts/capture_theme.py

Writes ``docs/ui/theme-<dark|light>-<page>.png`` for the voice home, Things,
Settings and the Command Center. Both themes are the same window, switched
through the shipped ``apply_theme`` path, so the pairs prove parity rather
than two hand-made mockups. Nothing is spoken and every file the run writes
(config, conversations, logs) goes to a temp folder.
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
# No microphone in a headless run: the app says "Microphone is off" instead of
# raising a diagnostic banner that has nothing to do with the theme.
os.environ["JARVIS_QT_NO_MIC"] = "1"

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

TMP = Path(tempfile.mkdtemp(prefix="jarvis-theme-"))
os.environ["JARVIS_USER_CONFIG"] = str(TMP / "config.yaml")
os.environ["JARVIS_VOICE_DIR"] = str(TMP / "voice")
os.environ["JARVIS_CONVERSATIONS_DB"] = str(TMP / "conversations.db")

from jarvis import desktop_qt  # noqa: E402

desktop_qt.DesktopWindow._speak_greeting = lambda self, force=False: None  # no sound

PAGES = (
    ("talk", "chat"),
    ("things", "things"),
    ("settings", "settings"),
    ("command", "command"),
)


def pump(app, seconds: float) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.02)


def make_window(app):
    window = desktop_qt.DesktopWindow(
        config_path=str(REPO / "config" / "jarvis.yaml"),
        app_log=str(TMP / "app.log"),
        voice_log=str(TMP / "voice.log"),
        enable_wake=False,
    )
    window.resize(1180, 760)
    window.show()
    pump(app, 3.0)
    return window


def main() -> int:
    out = REPO / "docs" / "ui"
    out.mkdir(parents=True, exist_ok=True)
    app = desktop_qt.ensure_app()
    window = make_window(app)

    # A couple of real turns so the transcript has content in both themes.
    window._append_chat("user", "What is on my calendar tomorrow?")
    window._append_chat("assistant", "You have a stand-up at 10:00 and a review at 15:00.")
    pump(app, 0.5)

    for theme in ("dark", "light"):
        resolved = window._apply_theme_to_window(theme)
        print(f"theme {theme} -> {resolved}", flush=True)
        for name, page in PAGES:
            window.show_panel(page)
            pump(app, 1.0)
            path = out / f"theme-{theme}-{name}.png"
            # A headless run has no microphone, so the probe raises its
            # diagnostic banner: environment noise, not design.
            window.banner.setVisible(False)
            window.grab().save(str(path))
            print(f"wrote {path}", flush=True)
    window.close()
    pump(app, 0.3)
    # The mic probe thread can outlive the loop; every image is written.
    os._exit(0)


if __name__ == "__main__":
    main()  # ends the process itself with os._exit
