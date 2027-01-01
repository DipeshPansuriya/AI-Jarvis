"""Page builders extracted from desktop_qt.py into ui/ (row 2369, H3b).

`tests/fixtures/ui_pages_before.json` is the structure of the five pages captured
from the code BEFORE the extraction. Every page must still match it exactly:
same widgets, names, texts, focus, window attributes and i18n bindings.
Regenerate only on purpose: `JARVIS_REGEN_PAGES=1 pytest tests/test_ui_pages.py`.

The delegation check reads `desktop_qt.py` as text, never through
`inspect.getsource`: that path serves a stale linecache when the file changed
during the run, which used to make five of these tests read another method (J-43).
"""

import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from pathlib import Path  # noqa: E402

from test_desktop_qt import win, qapp, pump, _fake_keychain, _fresh_mic_session  # noqa: E402,F401
from ui_page_snapshot import PAGE_KEYS, snapshot_all, snapshot_page  # noqa: E402

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "ui_pages_before.json"
DESKTOP_QT = Path(__file__).resolve().parents[1] / "src" / "jarvis" / "desktop_qt.py"


def window_method_body(method: str) -> list[str]:
    """Source lines of `DesktopWindow.<method>`, read from the file text by name.

    Line numbers are never used: the anchor is the `def` line and the body ends at
    the first following non-blank line indented less than two levels.
    """
    lines = DESKTOP_QT.read_text(encoding="utf-8").splitlines()
    anchor = f"    def {method}("
    starts = [i for i, line in enumerate(lines) if line.startswith(anchor)]
    assert len(starts) == 1, f"expected exactly one {anchor!r} in desktop_qt.py, found {len(starts)}"
    body: list[str] = []
    for line in lines[starts[0] + 1 :]:
        if line.strip() and not line.startswith("        "):
            break
        body.append(line)
    return [line for line in body if line.strip()]


def test_capture_before_state_when_asked(qapp, win):
    if not os.environ.get("JARVIS_REGEN_PAGES"):
        pytest.skip("only runs with JARVIS_REGEN_PAGES=1")
    FIXTURE.write_text(json.dumps(snapshot_all(win), indent=1, sort_keys=True) + "\n")


@pytest.mark.parametrize("key", PAGE_KEYS)
def test_page_matches_the_state_before_extraction(qapp, win, key):
    win.advanced_toggle.setChecked(True)  # the fixture is the Advanced view
    expected = json.loads(FIXTURE.read_text())[key]
    got = json.loads(json.dumps(snapshot_page(win, key)))
    assert len(got) == len(expected), f"{key}: widget count changed"
    assert got == expected


def test_before_state_is_not_empty():
    data = json.loads(FIXTURE.read_text())
    assert set(data) == set(PAGE_KEYS)
    assert all(len(rows) >= 3 for rows in data.values())
    assert any(r["attrs"] for r in data["memory"])  # window attributes are tracked
    assert any(r["name"] for r in data["teams"])  # a11y names are tracked


# page key -> (module, builder, window method that must only delegate)
EXTRACTED = {
    "teams": ("jarvis.ui.teams_page", "build_teams_page", "_build_teams"),
    "core": ("jarvis.ui.core_page", "build_core_page", "_build_core"),
    "browser": ("jarvis.ui.browser_page", "build_browser_page", "_build_browser"),
    "media": ("jarvis.ui.media_page", "build_media_page", "_build_media"),
    "memory": ("jarvis.ui.memory_page", "build_memory_page", "_build_memory"),
    "things": ("jarvis.ui.things_page", "build_things_page", "_build_things"),
    "chat": ("jarvis.ui.chat_page", "build_chat_page", "_build_chat"),
    "settings": ("jarvis.ui.settings_page", "build_settings_page", "_build_settings"),
    "agent": ("jarvis.ui.agent_page", "build_agent_page", "_build_agent"),
    "command": ("jarvis.ui.command_page", "build_command_page", "_build_command"),
    "hud": ("jarvis.ui.hud_command", "build_page", "_build_hud"),
    "approvals": ("jarvis.ui.approvals_page", "build_approvals_page", "_build_approvals"),
    "calendar": ("jarvis.ui.calendar_page", "build_calendar_page", "_build_calendar"),
}


@pytest.mark.parametrize("key", sorted(EXTRACTED))
def test_builder_lives_in_ui_and_the_window_only_delegates(qapp, win, key):
    import importlib

    module, builder, method = EXTRACTED[key]
    assert callable(getattr(importlib.import_module(module), builder))
    assert window_method_body(method) == [f"        return {builder}(self)"], "window method must be a thin call"


def test_builder_check_survives_a_file_change_during_the_run():
    """A stale linecache (desktop_qt.py changed mid-run) must not shift what we read (J-43)."""
    import linecache

    from jarvis import desktop_qt

    path = str(Path(desktop_qt.__file__))
    real = linecache.getlines(path)
    linecache.cache[path] = (len(real), None, ["# one extra line shifts every line number\n"] + list(real), path)
    try:
        for _module, builder, method in EXTRACTED.values():
            assert window_method_body(method) == [f"        return {builder}(self)"]
    finally:
        linecache.cache.pop(path, None)
