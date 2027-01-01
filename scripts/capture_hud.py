"""Screenshots of the shipped HUD pages, offscreen, for the UI update note.

    QT_QPA_PLATFORM=offscreen .venv/bin/python -u scripts/capture_hud.py
    QT_QPA_PLATFORM=offscreen .venv/bin/python -u scripts/capture_hud.py --themes
    QT_QPA_PLATFORM=offscreen .venv/bin/python -u scripts/capture_hud.py --themes --name Mira

Writes ``docs/ui/update/<page>.png``. With ``--themes`` it writes only the
Command Center pair (``command-center-dark.png`` / ``-light.png``) plus the
full-window pairs for the Command Center and the Workspace
(``<page>-dark-window.png`` / ``-light-window.png``) through the shipped theme
switch, so the pair proves the HUD follows the active theme and the rail and
the page share it (rows 2508, 2511). ``--name`` writes an ``app.name``
override first and suffixes every capture with the slug, which is how the
renamed screenshots prove the brand and the wake line come from config.
Config, conversations and logs go to a temp folder; the memory database is
only read (read-only sqlite). Nothing is spoken and no microphone is opened.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["JARVIS_NO_QSETTINGS"] = "1"
os.environ["JARVIS_NO_ONBOARDING"] = "1"
os.environ["JARVIS_QT_NO_MIC"] = "1"

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

TMP = Path(tempfile.mkdtemp(prefix="jarvis-hud-"))
os.environ["JARVIS_USER_CONFIG"] = str(TMP / "config.yaml")
os.environ["JARVIS_VOICE_DIR"] = str(TMP / "voice")
os.environ["JARVIS_CONVERSATIONS_DB"] = str(TMP / "conversations.db")

OUT = REPO / "docs" / "ui" / "update"

from jarvis import desktop_qt  # noqa: E402

desktop_qt.DesktopWindow._speak_greeting = lambda self, force=False: None

PAGES = (
    ("hud", "command-center"),
    ("hud-projects", "projects-team"),
    ("hud-workspace", "workspace"),
    ("hud-memory", "memory"),
    ("hud-calendar", "calendar"),
    ("hud-jobs", "jobs"),
)

#: The pages the theme pairs capture as a full window (the rails included).
WINDOW_PAGES = (("hud", "command-center"), ("hud-workspace", "workspace"))


def slug(text: str) -> str:
    return "-".join(str(text).strip().lower().split())


def write_name_override(name: str) -> None:
    """Point the temp config at a renamed install (a plain user override).

    A renamed app is a name-wake install, so the override names the wake mode
    too: that is what Settings writes when you pick "Wake mode: name", and it
    is what makes the wake subtitle follow the name (row 2511).
    """
    (TMP / "config.yaml").write_text(
        f"app:\n  name: {name}\nwake:\n  mode: name\n", encoding="utf-8"
    )


def pump(app, seconds: float) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.02)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--themes",
        action="store_true",
        help="write only the themed Command Center and Workspace pairs (rows 2507/2511)",
    )
    parser.add_argument(
        "--name",
        default="",
        help="capture under this app.name (writes the user override; file names get the slug)",
    )
    args = parser.parse_args(argv)
    suffix = f"-{slug(args.name)}" if args.name.strip() else ""
    if args.name.strip():
        write_name_override(args.name.strip())

    from PySide6.QtWidgets import QApplication

    OUT.mkdir(parents=True, exist_ok=True)
    app = QApplication.instance() or QApplication([])
    window = desktop_qt.DesktopWindow(
        config_path=str(REPO / "config" / "jarvis.yaml"),
        app_log=str(TMP / "app.log"),
        voice_log=str(TMP / "voice.log"),
        enable_wake=False,
    )
    window.resize(1440, 900)
    window.show()
    pump(app, 1.0)

    if args.themes:
        for theme in ("dark", "light"):
            resolved = window._apply_theme_to_window(theme)
            for key, name in WINDOW_PAGES:
                window.show_panel(key)
                pump(app, 1.0)
                target = OUT / f"{name}-{theme}-window{suffix}.png"
                window.grab().save(str(target))
                print(f"{key} window ({resolved}) -> {target}")
                if key == "hud":
                    # The page itself, not the full window: the theme pair
                    # proves the HUD canvas, not the host chrome around it.
                    page_target = OUT / f"{name}-{theme}{suffix}.png"
                    window.hud_page.grab().save(str(page_target))
                    print(f"{key} ({resolved}) -> {page_target}")
        window.shutdown()
        return 0

    for key, name in PAGES:
        try:
            window.show_panel(key)
        except Exception as exc:  # noqa: BLE001 - one page must not stop the run
            print(f"skip {key}: {exc}")
            continue
        pump(app, 1.8)
        pixmap = window.grab()
        target = OUT / f"{name}{suffix}.png"
        pixmap.save(str(target))
        print(f"{key} -> {target} ({pixmap.width()}x{pixmap.height()})")

    window.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
