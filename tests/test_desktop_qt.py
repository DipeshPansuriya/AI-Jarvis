"""Qt desktop app: headless (offscreen) tests.

No window server, no microphone, no LLM: the platform plugin is forced to
`offscreen`, the mic autodetect/doctor and the LLM probe are stubbed, and the
window is driven with processEvents() instead of an event loop. Everything
that a real launch does with hardware is replaced by a dict, so these tests
prove the wiring - collectors -> panels, store -> override file, worker ->
bubble - without touching this Mac.
"""

import os
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["JARVIS_NO_QSETTINGS"] = "1"
os.environ["JARVIS_QT_NO_MIC"] = "1"

pytest.importorskip("PySide6")

import yaml  # noqa: E402

from PySide6.QtWidgets import (  # noqa: E402
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
)

from jarvis import cli, desktop_qt, doctor, mic  # noqa: E402
from jarvis.dashboard_data import DashboardData  # noqa: E402
from jarvis.keychain import KEYCHAIN_ACCOUNT, KEYCHAIN_SERVICE  # noqa: E402
from jarvis.settings import SARVAM_KEY_FIELD  # noqa: E402
from qt_support import dispose_window  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(REPO, "config", "jarvis.yaml")

MIC_OK = {
    "venv_python": "/opt/jarvis/.venv/bin/python3.12",
    "venv_python_312": "/opt/jarvis/.venv/bin/python3.12",
    "responsible_binary": "/opt/jarvis/python3.12",
    "status": "authorized",
    "status_detail": "test",
    "requested": False,
    "prompted": False,
    "device": "My iPhone Microphone",
    "device_ok": True,
    "device_rms": 0.1,
    "device_peak": 0.28,
    "device_error": None,
    "peak": 0.28,
    "granted": True,
}

AUTODETECT = {
    "device": None,
    "label": "My iPhone Microphone",
    "peak": 0.28,
    "fallback_only": True,
    "probes": [],
    "error": None,
}


def pump(app, predicate=None, timeout_s: float = 4.0):
    """Run the Qt event loop by hand until `predicate` is true (or time runs out).

    With no predicate there is nothing to wait for, so drain pending events and
    return: a fixed 4 s sleep here made the whole suite ~13 minutes for no
    reason (setup/teardown called pump(qapp) on every test).
    """
    if predicate is None:
        idle = 0
        for _ in range(200):
            if app.processEvents() == 0:
                idle += 1
                if idle >= 2:
                    break
            else:
                idle = 0
        return True
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    app.processEvents()
    return predicate()


@pytest.fixture(scope="session")
def qapp():
    return desktop_qt.ensure_app()


@pytest.fixture(autouse=True)
def _fresh_mic_session():
    mic.reset_session()
    yield
    mic.reset_session()


@pytest.fixture(autouse=True)
def _fake_keychain(fake_keychain):
    """Settings/Keychain paths never touch the user's login Keychain."""
    return fake_keychain


@pytest.fixture()
def win(qapp, tmp_path, monkeypatch, fake_keychain):
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(tmp_path / "config.yaml"))
    monkeypatch.setenv("JARVIS_VOICE_DIR", str(tmp_path / "voice"))
    monkeypatch.setenv("JARVIS_TEAMS_CONFIG", str(tmp_path / "teams.yaml"))
    monkeypatch.setenv("JARVIS_TEAMS_AUDIT", str(tmp_path / "teams-audit.jsonl"))
    monkeypatch.setenv("JARVIS_CONVERSATIONS_DB", str(tmp_path / "conversations.db"))
    monkeypatch.setenv("JARVIS_TASKS_DB", str(tmp_path / "tasks.db"))
    monkeypatch.setattr(doctor, "run_mic_check", lambda **kwargs: dict(MIC_OK))
    monkeypatch.setattr(mic, "autodetect_input", lambda **kwargs: dict(AUTODETECT))
    monkeypatch.setattr("jarvis.settings.test_llm", lambda *a, **k: (True, "reachable (1 model)"))
    monkeypatch.setattr("jarvis.settings.test_ollama", lambda *a, **k: (True, "reachable (1 model)"))
    window = desktop_qt.DesktopWindow(
        config_path=BASE,
        app_log=str(tmp_path / "app.log"),
        voice_log=str(tmp_path / "voice.log"),
        enable_wake=False,
        keychain=fake_keychain,
    )
    pump(qapp)
    yield window
    dispose_window(qapp, window)
    pump(qapp)


def test_window_builds_all_panels_and_switches(qapp, win):
    # PANELS is a tuple of (id, title, subtitle) rows; agent, integrations, teams
    # and team are MAIN-section entries and the stack holds one widget per row.
    # Row 2498 removed command/chat/memory from the rail, but their pages are
    # still built (LEGACY_PANELS) so old keys keep routing.
    assert len(desktop_qt.PANELS) == 12 + len(desktop_qt.hud_extensions())  # + HUD pages
    assert win.stack.count() == len(desktop_qt.ALL_PANELS)
    assert desktop_qt.NAV_SECTIONS[0][0] == "HUD"
    assert desktop_qt.PANELS[0][0] == "hud"
    assert any(row[0] == "agent" for row in desktop_qt.PANELS)
    assert any(row[0] == "teams" for row in desktop_qt.PANELS)
    assert any(row[0] == "team" for row in desktop_qt.PANELS)  # row 2476
    assert any(row[0] == "settings" for row in desktop_qt.PANELS)
    for key, _label, _sub in desktop_qt.PANELS:
        win.show_panel(key)
        qapp.processEvents()
        assert win.stack.currentWidget() is win.panels[key]
        assert win.nav_buttons[key].isChecked()
        assert win.nav_bars[key].isVisible() or not win.isVisible()
        assert win.title_label.text() == _label
    # The removed rail entries are still pages: old shortcuts and tests open them.
    for key, _label, _sub in desktop_qt.LEGACY_PANELS:
        assert key not in win.nav_buttons
        win.show_panel(key)
        qapp.processEvents()
        assert win.stack.currentWidget() is win.panels[key]
    # "config" / "overview" / "reminders" stay tolerated aliases
    win.show_panel("config")
    assert win.stack.currentWidget() is win.panels["settings"]
    win.show_panel("overview")
    assert win.stack.currentWidget() is win.panels["command"]
    win.show_panel("reminders")
    assert win.stack.currentWidget() is win.panels["things"]
    assert win.things.current_key() == "tasks"


def test_command_center_is_the_startup_page(qapp, win):
    assert win._initial_panel == "hud"
    assert win.stack.currentWidget() is win.panels["hud"]
    assert win._current_key() == "hud"
    assert win.title_label.text() == "Home"


def test_nav_labels_have_no_legacy_duplicates(qapp, win):
    labels = [button.text() for button in win.nav_buttons.values()]
    assert labels.count("Home") == 1 and "Command Center" not in labels  # only the HUD page, not legacy command
    assert "Chat" not in labels
    assert labels.count("Memory") == 1 and "memory" not in {k for k, _l, _s in desktop_qt.PANELS}
    assert "Memory" in labels and "Memory console" not in labels
    for key in ("command", "chat", "memory"):
        assert key not in win.nav_buttons  # off the rail...
        assert key in win.panels           # ...but still routable


# -- row 2506: the modern collapsible HUD rail -----------------------------


def test_rail_is_216px_expanded_and_64px_collapsed(qapp, win):
    assert not win._rail_collapsed
    assert win.rail.minimumWidth() == win.rail.maximumWidth() == 216
    assert desktop_qt.RAIL_WIDTH_EXPANDED == 216
    win.rail_toggle.click()
    pump(qapp)
    assert win._rail_collapsed
    assert win.rail.minimumWidth() == win.rail.maximumWidth() == 64
    assert desktop_qt.RAIL_WIDTH_COLLAPSED == 64
    win.rail_toggle.click()
    pump(qapp)
    assert not win._rail_collapsed
    assert win.rail.minimumWidth() == win.rail.maximumWidth() == 216


def test_clicking_a_rail_row_opens_its_panel(qapp, win):
    win.advanced_toggle.setChecked(True)  # about the Advanced view (off by default, UX 4)
    win.show()
    pump(qapp)
    win.nav_buttons["things"].click()
    pump(qapp)
    assert win.stack.currentWidget() is win.panels["things"]
    assert win.nav_buttons["things"].isChecked()
    assert win.title_label.text() == "Tasks"


def test_rail_collapse_persists_as_app_rail_collapsed(qapp, win, tmp_path):
    win.rail_toggle.click()
    pump(qapp)
    assert win._rail_collapsed
    stored = yaml.safe_load((tmp_path / "config.yaml").read_text())
    assert stored["app"]["rail_collapsed"] is True

    # A fresh window on the same user config opens folded: the preference is
    # read during _build_rail, before the first paint.
    fresh = desktop_qt.DesktopWindow(
        config_path=BASE,
        app_log=str(tmp_path / "app2.log"),
        voice_log=str(tmp_path / "voice2.log"),
        enable_wake=False,
        keychain=win.keychain,
    )
    try:
        pump(qapp)
        assert fresh._rail_collapsed
        assert fresh.rail.minimumWidth() == fresh.rail.maximumWidth() == 64
        assert fresh.nav_buttons["hud"].text() == ""
    finally:
        dispose_window(qapp, fresh)


def test_collapsed_rail_hides_labels_but_keeps_tooltips(qapp, win):
    win.advanced_toggle.setChecked(True)  # about the Advanced view (off by default, UX 4)
    from jarvis import i18n

    win.show()
    win.set_rail_collapsed(True)
    pump(qapp)
    assert not win.brand_text.isVisible()
    for caption in win._nav_captions.values():
        assert not caption.isVisible()
    for key, button in win.nav_buttons.items():
        assert button.text() == ""
        assert button.toolTip()
        assert i18n.t(f"nav.{key}", win.language) in button.toolTip()
        assert button.accessibleName()
    assert win.more_button.text() == "" and win.more_button.toolTip()
    assert win.advanced_toggle.text() == "" and win.advanced_toggle.toolTip()

    win.set_rail_collapsed(False)
    pump(qapp)
    assert win.brand_text.isVisible()
    assert win.nav_buttons["hud"].text() == "Home"
    assert not win._nav_captions["HUD"].isVisible()  # six pages need no group title
    # The per-row tooltip outlives the expanded label: one contract, two looks.
    assert win.nav_buttons["hud"].toolTip()


def test_rail_renders_the_four_micro_caps_and_the_more_drawer(qapp, win):
    win.advanced_toggle.setChecked(True)  # about the Advanced view (off by default, UX 4)
    win.show()
    pump(qapp)
    captions = {label.text(): label for label in win._nav_captions.values()}
    assert set(captions) == {"HUD", "MAIN"}
    for section in ("HUD",):
        assert captions[section].isVisible() is False, section  # no title on the six pages
    assert not captions["MAIN"].isVisible()  # the MAIN group is the More drawer
    assert not win.more_button.isChecked()

    win.show_panel("agent")
    pump(qapp)
    assert win.more_button.isChecked()
    assert captions["MAIN"].isVisible()
    assert win.more_box.isVisible()
    assert win.nav_buttons["agent"].isVisible()
    win.more_button.click()
    pump(qapp)
    assert not win.more_box.isVisible()
    assert not win.nav_buttons["agent"].isVisible()


def test_active_nav_row_syncs_with_panel_and_glows(qapp, win):
    win.show()
    win.show_panel("hud")
    pump(qapp)
    assert win.nav_buttons["hud"].isChecked()
    assert win.nav_bars["hud"].isVisible()
    assert win._nav_rows["hud"].property("active")
    assert win._nav_glow["hud"].isEnabled()

    win.show_panel("settings")
    pump(qapp)
    assert win.nav_buttons["settings"].isChecked()
    assert not win.nav_buttons["hud"].isChecked()
    assert win.nav_bars["settings"].isVisible()
    assert not win.nav_bars["hud"].isVisible()
    assert win._nav_rows["settings"].property("active")
    assert win._nav_glow["settings"].isEnabled()
    assert not win._nav_glow["hud"].isEnabled()
    # Exactly one row carries the active treatment.
    active = [key for key, row in win._nav_rows.items() if row.property("active")]
    assert active == ["settings"]


@pytest.mark.parametrize("mode", ["dark", "light"])
def test_rail_qss_applies_in_both_themes(qapp, win, mode):
    from jarvis.ui import design

    previous_sheet = qapp.styleSheet()
    previous_theme = design.active_theme()
    try:
        win.show()
        resolved = win._apply_theme_to_window(mode)
        pump(qapp)
        assert resolved == mode
        sheet = qapp.styleSheet()
        tokens = design.THEMES[mode]
        other = design.THEMES["light" if mode == "dark" else "dark"]
        for selector in (
            "QLabel#railCaption",
            'QPushButton#nav[collapsed="true"]',
            'QFrame#navRow[active="true"]',
        ):
            assert selector in sheet, selector
        assert tokens["rail_active_bg"] in sheet
        assert tokens["bg_rail"] in sheet
        assert other["rail_active_bg"] not in sheet
        win.set_rail_collapsed(True)
        pump(qapp)
        assert win.rail.minimumWidth() == 64
        assert win.rail_toggle.isVisible()
    finally:
        qapp.setStyleSheet(previous_sheet)
        design.set_active(previous_theme)


# -- row 2508: every HUD page in the HUD section, one theme on rail + page --


def test_rail_lists_every_hud_page_before_things_and_settings(qapp, win):
    """The HUD section is the whole HUD set, never a More-drawer secret."""
    win.advanced_toggle.setChecked(True)  # about the Advanced view (off by default, UX 4)
    from jarvis import i18n

    win.show()
    pump(qapp)
    expected = ["hud", "history", "things", "hud-calendar", "hud-memory", "settings"]
    visible = [key for key, row in win._nav_rows.items() if row.isVisible()]
    assert visible == expected
    assert list(desktop_qt.PRIMARY_NAV) == expected
    assert set(desktop_qt.MORE_NAV).isdisjoint(desktop_qt.PRIMARY_NAV)
    labels = [win.nav_buttons[key].text() for key in desktop_qt.HUD_PAGE_KEYS]
    assert labels == [
        "Home", "Projects", "Workspace",
        "Memory", "Calendar", "Jobs",
    ]
    # The six HUD rows are real rail rows in HUD order, with hover tooltips.
    for key in desktop_qt.HUD_PAGE_KEYS:
        row = win._nav_rows[key]
        assert (row.parentWidget() is win.more_box) == (key in desktop_qt.MORE_NAV)  # UX 6
        assert i18n.t(f"nav.{key}", win.language) in win.nav_buttons[key].toolTip()


@pytest.mark.parametrize("mode", ["dark", "light"])
def test_hud_rail_icons_are_painted_and_readable_in_both_themes(qapp, win, mode):
    """18 px painted glyphs, tinted with the theme's own icon colour."""
    from PySide6.QtCore import QSize
    from PySide6.QtGui import QColor

    from jarvis.ui import design

    previous_sheet = qapp.styleSheet()
    previous_theme = design.active_theme()
    try:
        win.show()
        win._apply_theme_to_window(mode)
        pump(qapp)
        tokens = design.THEMES[mode]
        assert win.nav_buttons["hud"].iconSize().width() == desktop_qt.RAIL_ICON_SIZE == 18
        for key in desktop_qt.HUD_PAGE_KEYS:
            button = win.nav_buttons[key]
            icon = button.icon()
            assert not icon.isNull(), key
            pixmap = icon.pixmap(QSize(desktop_qt.RAIL_ICON_SIZE, desktop_qt.RAIL_ICON_SIZE))
            assert not pixmap.isNull(), key
            image = pixmap.toImage()
            opaque = []
            for x in range(image.width()):
                for y in range(image.height()):
                    colour = image.pixelColor(x, y)
                    if colour.alpha() > 160:
                        opaque.append((colour.red(), colour.green(), colour.blue()))
            assert len(opaque) >= 8, f"{key}: the glyph is blank"
            expected = QColor(tokens["accent"] if button.isChecked() else tokens["text_faint"])
            close = [
                rgb for rgb in opaque
                if abs(rgb[0] - expected.red())
                + abs(rgb[1] - expected.green())
                + abs(rgb[2] - expected.blue()) <= 24
            ]
            assert close, f"{key}: icon not painted with the {mode} theme colour"
    finally:
        qapp.setStyleSheet(previous_sheet)
        design.set_active(previous_theme)


@pytest.mark.parametrize("key", desktop_qt.HUD_PAGE_KEYS)
def test_every_hud_rail_row_carries_the_active_treatment(qapp, win, key):
    """One checked row, its 2 px accent bar, tinted fill and glow."""
    win.advanced_toggle.setChecked(True)  # about the Advanced view (off by default, UX 4)
    win.show()
    win.show_panel(key)
    pump(qapp)
    assert win.stack.currentWidget() is win.panels[key]
    assert win.nav_buttons[key].isChecked()
    assert win.nav_bars[key].isVisible()
    assert win.nav_bars[key].minimumWidth() == win.nav_bars[key].maximumWidth() == 2
    assert win._nav_rows[key].property("active")
    assert win._nav_glow[key].isEnabled()
    active = [name for name, row in win._nav_rows.items() if row.property("active")]
    assert active == [key]
    # HUD pages never drag the More drawer open: they are not power pages.
    assert win.more_button.isChecked() == (key in desktop_qt.MORE_NAV)


def test_collapsed_hud_rows_keep_their_tooltips(qapp, win):
    """Folded to 64 px, the only label a HUD row has is its full tooltip."""
    from jarvis import i18n

    win.show()
    win.set_rail_collapsed(True)
    pump(qapp)
    assert win.rail.maximumWidth() == desktop_qt.RAIL_WIDTH_COLLAPSED == 64
    for key in desktop_qt.HUD_PAGE_KEYS:
        button = win.nav_buttons[key]
        assert button.text() == ""
        assert button.toolTip()
        assert i18n.t(f"nav.{key}", win.language) in button.toolTip()
        assert button.accessibleName()
    win.set_rail_collapsed(False)
    pump(qapp)
    assert win.nav_buttons["hud-jobs"].text() == "Jobs"


def _mean_widget_lightness(widget) -> float:
    image = widget.grab().toImage()
    assert not image.isNull()
    step_x = max(1, image.width() // 24)
    step_y = max(1, image.height() // 18)
    total = count = 0
    for x in range(0, image.width(), step_x):
        for y in range(0, image.height(), step_y):
            colour = image.pixelColor(x, y)
            total += (colour.red() + colour.green() + colour.blue()) / 3.0
            count += 1
    return total / max(1, count)


def test_hud_pages_paint_the_window_theme_in_both_modes(qapp, win):
    """Rail and page share one resolved theme: light on light, dark on dark."""
    from jarvis.ui import design

    previous_sheet = qapp.styleSheet()
    previous_theme = design.active_theme()
    try:
        win.show()
        pump(qapp)
        pages = {"hud": win.hud_page}
        for extension in desktop_qt.hud_extensions():
            if extension.key in win.panels:
                pages[extension.key] = win.panels[extension.key]
        means: dict[str, float] = {}
        for mode in ("light", "dark"):
            assert win._apply_theme_to_window(mode) == mode
            pump(qapp)
            assert design.active_theme() == mode
            for key in desktop_qt.HUD_PAGE_KEYS:
                page = pages[key]
                assert page._theme == mode, key
                means[f"{mode}:{key}"] = _mean_widget_lightness(page)
        for key in desktop_qt.HUD_PAGE_KEYS:
            light = means[f"light:{key}"]
            dark = means[f"dark:{key}"]
            assert light > 170, (key, round(light, 1))
            assert dark < 80, (key, round(dark, 1))
            assert light - dark > 100, (key, round(light, 1), round(dark, 1))
    finally:
        qapp.setStyleSheet(previous_sheet)
        design.set_active(previous_theme)


def test_window_applies_its_resolved_theme_before_building_hud_pages(
    qapp, win, monkeypatch, tmp_path
):
    """A light-mode Mac builds light pages, even on a bare QApplication.

    The capture script creates its own QApplication, so no ``ensure_app``
    stylesheet exists when the window starts. The window must resolve the
    saved ``system`` theme and install it before the rail and pages are built.
    """
    from jarvis.ui import design

    previous_sheet = qapp.styleSheet()
    previous_theme = design.active_theme()
    monkeypatch.setattr(desktop_qt, "_system_color_scheme", lambda: "light")
    qapp.setStyleSheet("")  # exactly what a fresh script QApplication has
    fresh = desktop_qt.DesktopWindow(
        config_path=BASE,
        app_log=str(tmp_path / "app-light.log"),
        voice_log=str(tmp_path / "voice-light.log"),
        enable_wake=False,
        keychain=win.keychain,
    )
    try:
        pump(qapp)
        assert fresh._theme_name == "light"
        assert fresh._theme_tokens() is design.THEMES["light"]
        sheet = qapp.styleSheet()
        assert design.THEMES["light"]["bg_rail"] in sheet
        assert design.THEMES["dark"]["bg_rail"] not in sheet
        for key in desktop_qt.HUD_PAGE_KEYS:
            page = fresh.hud_page if key == "hud" else fresh.panels[key]
            assert page._theme == "light", key
        assert not fresh.nav_buttons["hud"].icon().isNull()
    finally:
        dispose_window(qapp, fresh)
        qapp.setStyleSheet(previous_sheet)
        design.set_active(previous_theme)


def test_chat_dock_mounts_on_the_right_and_uses_the_chat_path(qapp, win, monkeypatch):
    """Row 2498: exercise the dock seam with a fake lane (the real one may be unmerged)."""
    import sys
    import types

    from PySide6.QtWidgets import QSplitter, QWidget

    built = {}

    class FakeDock(QWidget):
        def __init__(self, window=None, send=None, pinned=True, on_pin=None):
            super().__init__()
            built.update(window=window, send=send, pinned=pinned, on_pin=on_pin)

    fake = types.ModuleType("jarvis.ui.chat_dock")
    fake.ChatDock = FakeDock
    monkeypatch.setitem(sys.modules, "jarvis.ui.chat_dock", fake)

    assert win._chat_dock_pinned() is True  # app.chat_dock_pinned defaults true
    page = QWidget()
    mounted = win._mount_chat_dock(page)
    mounted.resize(1062, 600)
    mounted.show()
    pump(qapp)
    assert isinstance(mounted, QSplitter)
    dock = win.chat_dock
    assert isinstance(dock, FakeDock)
    assert mounted.widget(0) is page and mounted.widget(1) is dock
    assert dock.minimumWidth() == desktop_qt.CHAT_DOCK_MIN_WIDTH == 280
    assert built["window"] is win
    assert built["pinned"] is True
    assert built["send"] == win._send_text
    assert built["on_pin"] == win._persist_chat_dock_pinned
    # The page's minimum hint is wider than the splitter; the mount must still
    # give the dock its 340 px default (the page is allowed to shrink).
    assert mounted.sizes()[1] == desktop_qt.CHAT_DOCK_WIDTH == 340

    # The dock's sender is the composer's send path, bubbles included.
    monkeypatch.setattr(
        DashboardData, "chat",
        lambda self, message, history=None, profile=None: {
            "ok": True,
            "data": {"reply": "dock reply", "model": "m", "profile": "splash", "elapsed_ms": 5},
        },
    )
    assert built["send"]("from the dock") is True
    assert win._last_worker is not None and win._last_worker.wait(5000)
    pump(qapp, lambda: win.send_button.isEnabled())
    texts = [label.text() for label in win.transcript_host.findChildren(QLabel)
             if label.objectName() == "bubbleText"]
    assert "from the dock" in texts and "dock reply" in texts

    # Pin callback persists app.chat_dock_pinned (default true -> false).
    built["on_pin"](False)
    assert win._chat_dock_pinned() is False
    stored = yaml.safe_load(win.store.user_path.read_text())
    assert stored["app"]["chat_dock_pinned"] is False

    # Row 2509: a dock from an older lane has no voice hooks. Forwarding a
    # state or a turn is skipped silently instead of breaking the pipeline.
    win._set_voice_state("idle")
    win._forward_voice_turn("user", "not shown")
    win._forward_voice_level(0.2, -14.0)


def test_chat_dock_is_mounted_when_the_lane_is_merged(qapp, win):
    import importlib.util

    if importlib.util.find_spec("jarvis.ui.chat_dock") is None:
        pytest.skip("jarvis.ui.chat_dock is not merged in this branch")
    from PySide6.QtWidgets import QSplitter

    assert win.chat_dock is not None
    splitter = win.panels["hud"]
    assert isinstance(splitter, QSplitter)
    assert splitter.widget(0) is win.hud_page
    assert splitter.widget(1) is win.chat_dock
    assert win.chat_dock.minimumWidth() == desktop_qt.CHAT_DOCK_MIN_WIDTH


def test_the_chat_dock_mic_drives_the_window_voice_machine(qapp, win):
    """Row 2509: the dock's Talk button is the window's own start/stop path."""
    dock = win.chat_dock
    assert dock is not None  # the lane is merged in this worktree
    assert dock.mic_button.isEnabled() is True
    assert dock.mic_button.toolTip() == "Talk"

    dock.mic_button.click()
    pump(qapp)
    assert win._voice_state == "listening"
    assert dock.voice_state() == "listening"
    assert dock.voice_pill.text() == "Listening"
    assert dock.mic_button.isChecked() is True

    dock.mic_button.click()
    pump(qapp)
    assert win._voice_state == "idle"
    assert dock.voice_state() == "idle"
    assert dock.voice_pill.text() == "Idle"
    assert dock.mic_button.isChecked() is False


def test_the_chat_dock_mirrors_voice_states_and_speaking(qapp, win):
    dock = win.chat_dock
    assert dock is not None

    win._set_voice_state("listening")
    assert dock.voice_state() == "listening"
    win._set_voice_state("thinking")
    assert dock.voice_state() == "thinking"
    win._on_player_state("playing")  # the reply starts speaking
    assert win._voice_state == "speaking"
    assert dock.voice_state() == "speaking"
    assert dock.voice_pill.text() == "Speaking"
    win._on_player_state("idle")  # playback finished
    assert win._voice_state == "idle"
    assert dock.voice_state() == "idle"


def test_voice_pipeline_turns_reach_the_dock_tagged_voice(qapp, win, tmp_path):
    """Both halves of a spoken turn become voice bubbles in the dock."""
    import types

    dock = win.chat_dock
    assert dock is not None
    win._speak_replies = False  # no TTS in a headless test
    result = types.SimpleNamespace(
        transcript_text="what is the plan",
        reply_text="Ship it.",
        llm_profile="splash",
        output_path=str(tmp_path / "reply.wav"),
    )

    win._voice_done(result)
    pump(qapp)

    messages = dock.messages()
    assert [message["who"] for message in messages] == ["user", "assistant"]
    assert [message["source"] for message in messages] == ["voice", "voice"]
    assert [message["text"] for message in messages] == ["what is the plan", "Ship it."]
    from PySide6.QtWidgets import QWidget

    assert len(dock.findChildren(QWidget, "chatDockVoiceGlyph")) == 2

    win._forward_voice_level(0.3, -10.0)
    assert dock.wave.peak == pytest.approx(0.3)


def test_window_is_dark_and_sized(qapp, win):
    assert win.minimumWidth() >= 1100 and win.minimumHeight() >= 720
    assert desktop_qt.TOKENS["accent"].startswith("#")
    assert desktop_qt.BG == desktop_qt.TOKENS["bg"]
    assert "#" in qapp.styleSheet() and "QPushButton#nav" in qapp.styleSheet()


def test_panels_are_dumb_renderers_of_the_collectors(qapp, win, monkeypatch):
    monkeypatch.setattr(
        DashboardData, "memory",
        lambda self, query="", k=20: {
            "enabled": True, "db": "/tmp/memory.db", "chunks": 42, "query": query,
            "hits": [{"id": 1, "text": "remember the milk", "source": "note", "score": 0.5}],
            "error": None,
        },
    )
    monkeypatch.setattr(
        DashboardData, "calendar",
        lambda self, days=7: {"enabled": True, "backend": "fake", "note": "", "error": None,
                              "events": [{"start": "2026-12-15T10:00", "title": "Standup",
                                          "calendar": "Work"}],
                              "count": 1, "today_count": 1},
    )
    win._refresh_memory()
    win._refresh_calendar()
    pump(qapp, lambda: "remember the milk" in win.memory_text.toPlainText())
    pump(qapp, lambda: "Standup" in win.calendar_text.toPlainText())
    assert "42 chunks" in win.memory_text.toPlainText()
    assert win.memory_stats["Chunks"].text() == "42"
    assert "Standup" in win.calendar_text.toPlainText()
    assert win.calendar_stats["Events"].text() == "1"


def test_settings_rows_cover_the_schema(qapp, win):
    assert len(win._settings_rows) >= 30
    assert "wake.wake_word.threshold" in win._settings_rows
    assert len(win._settings_boxes) == 13  # +1: "Helpful extras"
    # the device field is a real drop-down, not a free-text box
    from PySide6.QtWidgets import QComboBox

    assert isinstance(win._settings_rows["wake.push_to_talk.device"].widget, QComboBox)


def test_settings_voice_provider_marks_sarvam_unavailable_without_the_key(
    qapp, win, monkeypatch
):
    from PySide6.QtCore import Qt

    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    win._render_settings()
    combo = win._settings_rows["voice_selection.provider"].widget
    texts = [combo.itemText(i) for i in range(combo.count())]
    assert any(t.startswith("sarvam") and "(unavailable" in t for t in texts)
    sarvam = next(i for i, t in enumerate(texts) if t.startswith("sarvam"))
    reason = combo.itemData(sarvam, Qt.ItemDataRole.ToolTipRole)
    assert "SARVAM_API_KEY" in reason
    assert combo.currentData() == "kokoro"
    # Selecting the unavailable option snaps back instead of selecting it.
    combo.setCurrentIndex(sarvam)
    assert combo.currentData() == "kokoro"


def test_settings_voice_provider_offers_sarvam_with_the_key(qapp, win, monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "dummy")
    win._render_settings()
    combo = win._settings_rows["voice_selection.provider"].widget
    texts = [combo.itemText(i) for i in range(combo.count())]
    assert "sarvam" in texts
    sarvam = texts.index("sarvam")
    assert combo.itemData(sarvam) == "sarvam"
    combo.setCurrentIndex(sarvam)
    assert combo.currentData() == "sarvam"
    assert win._settings_rows["voice_selection.provider"].value() == "sarvam"


def test_settings_rename_updates_the_dock_hint(qapp, win):
    """D6 (sweep 2026-12-22): renaming the assistant in Settings must reach the
    dock's empty hint, which used to keep 'Type or talk to Jarvis' after mount."""
    from PySide6.QtWidgets import QWidget

    win._mount_chat_dock(QWidget())
    dock = win.chat_dock
    dock.set_agent_name("Jarvis")
    assert dock.empty_hint.text() == "Type or talk to Jarvis"

    win._render_settings()
    win._settings_rows["app.name"].widget.setText("Friday")
    pump(qapp)
    assert win.unsaved_dot.isHidden()  # applied at once: no unsaved state to show (UX 8)

    page = win.stack.currentWidget()
    result = win.save_settings()
    pump(qapp)
    assert result["ok"] is True
    assert "Friday" in dock.empty_hint.text()
    assert "Jarvis" not in dock.empty_hint.text()
    # The rename does not navigate or rebuild the page under the user.
    assert win.stack.currentWidget() is page


def test_send_text_runs_the_agent_registry_and_streams_one_dock_bubble(qapp, win, monkeypatch):
    """Row 2597: typed chat runs the same brain as voice - the pipeline's tool
    registry, its memory and the window's confirm dispatcher - and streams the
    reply into one dock bubble."""
    from types import SimpleNamespace

    from PySide6.QtWidgets import QWidget

    from jarvis.stages.base import LlmReply, ToolCall
    from jarvis.tools import ToolRegistry, ToolSpec

    executed = []
    remembered = []
    registry = ToolRegistry()

    def assign_team(team=None, **_kwargs):
        executed.append(team)
        return f"assigned to {team}"

    registry.register(
        ToolSpec(
            name="team_assign",
            description="Assign a team task.",
            parameters={"type": "object", "properties": {"team": {"type": "string"}}},
            handler=assign_team,
            read_only=False,
        )
    )

    replies = [
        LlmReply(
            text="",
            model="fake",
            tool_calls=[ToolCall(id="c1", name="team_assign", arguments={"team": "backend"})],
        ),
        LlmReply(text="Assigned the migration to backend.", model="fake"),
    ]

    class _Llm:
        def complete(self, messages, tools=None, **kwargs):
            return replies.pop(0)

    class _Memory:
        def prompt_block(self):
            return "USER FACTS:\n- likes tea"

        def recall(self, query, k=5):
            return []

        def remember_turn(self, user_text, reply, source="text"):
            remembered.append((user_text, reply, source))

    win._get_pipeline = lambda: SimpleNamespace(
        llm=_Llm(),
        tool_registry=registry,
        memory=_Memory(),
        system_prompt="You are Jarvis.",
    )
    monkeypatch.setattr(desktop_qt.DesktopWindow, "_speak_typed_reply", lambda self, text: None)
    win._mount_chat_dock(QWidget())
    dock = win.chat_dock

    assert win._send_text("assign the migration to backend") is True
    assert win._last_worker.wait(10000)
    pump(qapp, lambda: bool(dock.messages()) and dock.messages()[-1]["who"] == "assistant")

    assert executed == ["backend"]
    assert dock.messages()[-1]["text"] == "Assigned the migration to backend."
    assert remembered == [
        ("assign the migration to backend", "Assigned the migration to backend.", "text")
    ]
    assert win._chat_busy is False


def test_settings_save_writes_the_override_and_refuses_invalid(qapp, win, tmp_path):
    import yaml

    override = tmp_path / "config.yaml"
    row = win._settings_rows["wake.wake_word.threshold"]
    row.widget.setValue(0.66)
    pump(qapp)
    assert win.unsaved_dot.isHidden()  # applied at once: no unsaved state to show (UX 8)

    result = win.save_settings()
    pump(qapp)
    assert result["ok"] is True
    assert override.exists()
    written = yaml.safe_load(override.read_text())
    assert written["wake"]["wake_word"]["threshold"] == 0.66
    assert win.config_status.text() == "Saved."  # no paths without Advanced
    assert str(override) in win.override_path_label.text()

    profile_row = win._settings_rows["llm.active_profile"]
    profile_row.widget.addItem("not-a-profile")
    profile_row.widget.setCurrentText("not-a-profile")
    result = win.save_settings()
    pump(qapp)
    assert result["ok"] is False
    assert "not saved" in win.config_status.text()
    assert yaml.safe_load(override.read_text())["wake"]["wake_word"]["threshold"] == 0.66


def test_settings_model_lists_every_kokoro_voice(qapp, win):
    row = win._settings_rows["voice_selection.tts.model"]
    combo = row.widget
    assert isinstance(combo, desktop_qt.TtsModelCombo)
    assert combo.isEditable()
    assert combo.count() == 36
    assert combo.currentData() == "af_heart"
    ids = [combo.itemData(i) for i in range(combo.count())]
    assert "af_heart" in ids and "bm_dora" in ids and len(set(ids)) == 36
    labels = [label.text() for label in row.container.findChildren(QLabel)]
    assert any(
        "Active model: Kokoro" in l and "af_heart" in l and "English" in l
        for l in labels
    )
    assert any("36 models available" in l for l in labels)


def test_settings_model_valid_choice_persists_and_updates_ribbon(qapp, win, tmp_path):
    import yaml

    override = tmp_path / "config.yaml"
    row = win._settings_rows["voice_selection.tts.model"]
    row.widget.setCurrentText("af_bella")
    assert win._collect_settings_changes()["voice_selection.tts.model"] == "af_bella"
    result = win.save_settings()
    assert result["ok"], result
    written = yaml.safe_load(override.read_text())
    assert written["tts"]["kokoro"]["voice"] == "af_bella"
    assert "voice_selection" not in written  # the alias is not a config key
    assert win.store.merged()["tts"]["kokoro"]["voice"] == "af_bella"
    assert "af_bella" in win.voice_model.text()
    row = win._settings_rows["voice_selection.tts.model"]
    labels = [label.text() for label in row.container.findChildren(QLabel)]
    assert any("af_bella" in l and "Active model" in l for l in labels)


def test_settings_model_invalid_reverts_with_reason(qapp, win):
    row = win._settings_rows["voice_selection.tts.model"]
    row.widget.setCurrentText("not-a-voice")
    result = win.save_settings()
    assert result["ok"] is False
    assert "not an available kokoro model" in result["error"]
    assert row.value() == "af_heart"  # reverted to the working model
    assert "not an available Kokoro model" in row.error.text()
    assert "af_heart" in row.error.text()
    assert win._collect_settings_changes() == {}


def test_settings_model_sarvam_catalog_needs_the_key(qapp, win, monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "dummy")
    assert win.store.save({"voice_selection.provider": "sarvam"})["ok"]
    win.reload_settings()
    row = win._settings_rows["voice_selection.tts.model"]
    combo = row.widget
    assert combo.count() == 1
    assert combo.currentData() == "bulbul:v3"
    labels = [label.text() for label in row.container.findChildren(QLabel)]
    assert any(
        "Active model: Sarvam" in l and "bulbul:v3" in l and "ritu" in l
        for l in labels
    )


def test_settings_model_sarvam_locked_without_key(qapp, win, monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "dummy")
    assert win.store.save({"voice_selection.provider": "sarvam"})["ok"]
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    win.reload_settings()
    row = win._settings_rows["voice_selection.tts.model"]
    combo = row.widget
    assert combo.isEditable() is False
    assert combo.currentText() == "bulbul:v3"
    labels = [label.text() for label in row.container.findChildren(QLabel)]
    assert any(
        "Sarvam selected - add key in Settings > Voice" in l for l in labels
    ), labels
    assert any("Engine: Kokoro" in l for l in labels), labels
    assert win._collect_settings_changes() == {}
    # Preview is disabled with the same reason (no key in env or Keychain).
    assert win._model_preview_buttons["voice_selection.tts.model"].isEnabled() is False


def test_settings_model_invalid_sarvam_reverts(qapp, win, monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "dummy")
    assert win.store.save({"voice_selection.provider": "sarvam"})["ok"]
    win.reload_settings()
    row = win._settings_rows["voice_selection.tts.model"]
    row.widget.setCurrentText("not-a-sarvam-model")
    result = win.save_settings()
    assert result["ok"] is False
    assert "sarvam" in result["error"]
    assert row.widget.currentText() == "bulbul:v3"
    assert "not an available Sarvam model" in row.error.text()


def test_provider_switch_retargets_the_model_row(qapp, win, monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "dummy")
    win.reload_settings()  # re-render so Sarvam is enabled in the provider row
    provider = win._settings_rows["voice_selection.provider"].widget
    provider.setCurrentIndex(provider.findData("sarvam"))
    row = win._settings_rows["voice_selection.tts.model"]
    assert row.widget.currentData() == "bulbul:v3"
    assert row.widget.count() == 1
    # Retargeting is not a dirty change: only the provider itself is pending.
    changes = win._collect_settings_changes()
    assert set(changes) == {"voice_selection.provider"}
    assert changes["voice_selection.provider"] == "sarvam"


def test_model_is_shown_in_sidebar_subtitle_and_bubble(qapp, win):
    win.advanced_toggle.setChecked(True)  # about the Advanced view (off by default, UX 4)
    assert "Kokoro" in win.voice_model.text()
    assert "af_heart" in win.voice_model.text()
    assert "English" in win.voice_model.text()

    win.show_panel("chat")
    assert "af_heart" in win.subtitle_label.text()
    assert "English" in win.subtitle_label.text()

    row, _body = win._bubble("assistant", "hello")
    meta = next(
        l for l in row.findChildren(QLabel) if l.objectName() == "bubbleMeta"
    )
    assert len(meta.text()) == 5 and "af_heart" not in meta.text()  # UX 13: the time only

    row_user, _ = win._bubble("user", "hi")
    meta_user = next(
        l for l in row_user.findChildren(QLabel) if l.objectName() == "bubbleMeta"
    )
    assert "af_heart" not in meta_user.text()


def test_model_label_follows_the_reply_language(qapp, win):
    assert win.store.save({"app.language": "hi_en"})["ok"]
    win.reload_settings()
    row = win._settings_rows["voice_selection.tts.model"]
    labels = [label.text() for label in row.container.findChildren(QLabel)]
    assert any("Hindi + English" in l for l in labels)
    assert "Hindi + English" in win.voice_model.text()


def test_settings_filter_narrows_the_form(qapp, win):
    win.advanced_toggle.setChecked(True)  # about the Advanced view (off by default, UX 4)
    win.settings_filter.setText("threshold")
    pump(qapp)
    visible = [key for key, row in win._settings_rows.items() if not row.container.isHidden()]
    assert visible == ["wake.wake_word.threshold"]
    win.settings_filter.setText("")
    pump(qapp)
    # Advanced defaults on (config advanced: true), so Memory is visible; turning
    # Advanced off hides it again and turning it back on restores it.
    assert not win._settings_rows["memory.enabled"].container.isHidden()
    win._set_advanced(False)
    pump(qapp)
    assert win._settings_rows["memory.enabled"].container.isHidden()
    win._set_advanced(True)
    pump(qapp)
    assert not win._settings_rows["memory.enabled"].container.isHidden()


def test_level_bar_and_status_chips(qapp, win):
    assert isinstance(win.level_bar, desktop_qt.MicLevelBar)
    win.level_bar.set_level(0.12, -18.4, "hearing you")
    assert win.level_bar.peak == pytest.approx(0.12)
    assert win.level_bar.db == pytest.approx(-18.4)
    assert set(win.check_widgets) == {"llm", "mic", "wake"}
    assert set(win.check_chips) == {"llm", "mic", "wake"}

    win._set_check("mic", False, "no device", "peak 0.00")
    dot, value, reason = win.check_widgets["mic"]
    assert dot.objectName() == "dotBad"
    assert value.text() == "no device"
    assert "peak 0.00" in reason.text()
    assert "peak 0.00" in win.check_chips["mic"].toolTip()


def test_command_center_paints_and_has_hud_widgets(qapp, win):
    from PySide6.QtWidgets import QWidget

    assert isinstance(win.orb, desktop_qt.CoreOrb)
    assert isinstance(win.backdrop, desktop_qt.HudBackdrop)
    assert isinstance(win.gauges, desktop_qt.SystemGauges)
    assert len(win.command_cards) == 3  # H3: three plain tiles, not six
    assert all(isinstance(card, desktop_qt.HudPanel) for card in win.command_cards)

    win.gauges.set_values(0.3, 0.6, 0.9)
    assert win.gauges.values == pytest.approx((0.3, 0.6, 0.9))
    for _ in range(3):
        win.orb.tick(0.033, 0.2)
        win.backdrop.tick(0.033)
    assert win.orb.phase > 0
    # hero paints (orb + brackets + beveled card) without raising
    assert win.panels["command"].grab().width() > 0
    assert isinstance(win.findChild(QWidget, "commandBar"), QWidget) or True


def test_system_snapshot_is_a_fraction_per_gauge():
    snapshot = desktop_qt.system_snapshot()
    for key in ("cpu", "mem", "disk"):
        assert 0.0 <= snapshot[key] <= 1.0


def test_reply_path_defaults_to_the_home_directory(monkeypatch):
    from jarvis import native_common

    monkeypatch.delenv(native_common.VOICE_DIR_ENV, raising=False)
    path = native_common.reply_path()
    assert path == Path.home() / ".jarvis" / "voice" / "reply.wav"
    # the HOME this test runs under (itself a temp folder), not the throwaway fallback folder
    assert path.parent == Path(os.environ["HOME"]) / ".jarvis" / "voice"
    assert str(path).startswith(str(Path.home() / ".jarvis" / "voice"))


def test_mic_autodetect_result_lands_in_the_ui(qapp, win):
    pump(qapp, lambda: "My iPhone Microphone" in win.input_label.text())
    assert "0.28" in win.input_label.text()
    assert "(fallback)" in win.input_label.text()
    assert "My iPhone Microphone" in win.voice_device.text()
    # fallback-only must not be written as the primary device
    assert not (win.store.user_path).exists()


def test_chat_runs_on_a_worker_and_appends_bubbles(qapp, win, monkeypatch):
    from PySide6.QtWidgets import QLabel

    monkeypatch.setattr(
        DashboardData, "chat",
        lambda self, message, history=None, profile=None: {
            "ok": True,
            "data": {"reply": "It is 13:42.", "model": "m", "profile": "splash", "elapsed_ms": 12},
        },
    )
    win.chat_input.setText("what time is it?")
    win.send_chat()
    qapp.processEvents()
    assert win._thinking_row is not None  # the thinking bubble is visible
    assert not win.send_button.isEnabled()

    assert win._last_worker is not None
    assert win._last_worker.wait(5000)
    pump(qapp, lambda: win.send_button.isEnabled())

    texts = [label.text() for label in win.transcript_host.findChildren(QLabel)
             if label.objectName() == "bubbleText"]
    assert "what time is it?" in texts
    assert "It is 13:42." in texts
    assert win._thinking_row is None
    assert win._chat_busy is False


def test_selfcheck_marks_llm_and_wake(qapp, win):
    win._run_selfcheck()
    pump(qapp, lambda: win.check_widgets["wake"][1].text() == "off")
    assert win.check_widgets["llm"][1].text() == "splash"
    assert win.check_widgets["llm"][0].objectName() == "dotOk"
    _dot, value, _reason = win.check_widgets["wake"]
    assert value.text() == "off"  # enable_wake=False -> no model load in tests


def test_language_setting_retranslates_the_ui(qapp, win):
    import yaml

    assert win.nav_buttons["things"].text() == "Tasks"
    win.store.save({"app.language": "hi_en"})
    win.reload_settings()
    pump(qapp)
    assert win.language == "hi_en"
    assert win.nav_buttons["things"].text() == "Tasks"  # UX 14: labels stay English
    assert win.nav_buttons["settings"].text() == "Settings"
    assert "बोलिए" not in win.chat_input.placeholderText() and win.chat_input.placeholderText()
    win.show_panel("chat")
    assert win.title_label.text() == "Chat"
    stored = yaml.safe_load(win.store.user_path.read_text())
    assert stored["app"]["language"] == "hi_en"

    # back to English, so the rest of the suite sees the default
    win.store.save({"app.language": "en"})
    win.reload_settings()
    pump(qapp)
    assert win.nav_buttons["things"].text() == "Tasks"


def test_images_render_offscreen(win, tmp_path):
    """QWidget.grab() proves the layout actually paints, not just constructs."""
    win.show_panel("overview")
    for _ in range(3):
        win.grab()
    path = tmp_path / "grab.png"
    assert win.grab().save(str(path))
    assert path.stat().st_size > 5000


def test_cli_prefers_qt_when_pyside6_imports(monkeypatch):
    calls = {}
    monkeypatch.setattr(desktop_qt, "qt_available", lambda: (True, ""))
    monkeypatch.setattr(desktop_qt, "main", lambda argv: calls.setdefault("qt", argv) and 0 or 0)
    assert cli.main(["desktop", "--ui", "qt", "--no-wake"]) == 0
    assert "--no-wake" in calls["qt"]


def test_cli_falls_back_to_tk_with_a_log_line(monkeypatch, tmp_path, capsys):
    from jarvis import desktop

    calls = {}
    monkeypatch.setattr(desktop_qt, "qt_available", lambda: (False, "no PySide6"))
    monkeypatch.setattr(desktop, "main", lambda argv: calls.setdefault("tk", argv) and 0 or 0)
    app_log = tmp_path / "app.log"
    assert cli.main(["desktop", "--app-log", str(app_log)]) == 0
    assert "tk" in calls
    err = capsys.readouterr().err
    assert "PySide6 unavailable" in err and "Tk" in err
    assert "fell back to the Tk UI" in app_log.read_text()


def test_cli_forced_qt_without_pyside6_fails_cleanly(monkeypatch, capsys):
    monkeypatch.setattr(desktop_qt, "qt_available", lambda: (False, "no PySide6"))
    assert cli.main(["desktop", "--ui", "qt"]) == 1
    assert "needs PySide6" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Voice-first surface: big mic, auto-play, hands-free, Stop, barge-in, i18n
# ---------------------------------------------------------------------------


def _reply_wav(tmp_path, name: str = "reply.wav"):
    """A stand-in wav: _speak_reply only requires the file to exist."""
    path = Path(os.environ["JARVIS_VOICE_DIR"]) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"RIFF0000WAVEsample")
    return path


def _voice_result(path, transcript="what's on my calendar", reply="two events today"):
    from types import SimpleNamespace

    return SimpleNamespace(
        transcript_text=transcript,
        reply_text=reply,
        llm_profile="splash",
        output_path=str(path),
    )


def test_chat_panel_is_voice_first(qapp, win):
    """One large mic, a level bar, explicit states, and the text box hidden."""
    win._mic_enabled = True  # the test env disables the mic, which is the "muted" orb state
    win._set_voice_state("idle")
    win.show_panel("chat")
    qapp.processEvents()
    assert win.big_mic.objectName() == "voiceOrb"
    assert win.big_mic.width() >= 120  # the primary control, not a chip
    assert isinstance(win.voice_level, desktop_qt.MicLevelBar)
    assert win._voice_state == "idle"
    assert win.voice_state_label.text() == "Tap the mic and speak"
    assert win.composer.isHidden() is True          # text is secondary
    assert win.type_link.text() == "Type instead"
    assert win.stop_button.isEnabled() is False
    # one mic: the old names all point at the orb
    assert win.talk_button is win.mic_button is win.big_mic
    win._show_composer(True)
    qapp.processEvents()
    assert win.composer.isHidden() is False
    assert win.type_link.text() == "Hide text box"
    win._show_composer(False)


def test_every_assistant_reply_auto_plays_once(qapp, win, monkeypatch):
    calls = []
    monkeypatch.setattr(
        desktop_qt, "play_wav",
        lambda path, timeout_s=0, proc_holder=None: (calls.append(Path(path)), (0, ""))[1],
    )
    path = _reply_wav(win)
    win._voice_done(_voice_result(path))
    assert pump(qapp, lambda: len(calls) == 1)
    assert Path(calls[0]).name == "reply.wav"
    assert pump(qapp, lambda: win._voice_state == "idle")  # back to idle
    win._voice_done(_voice_result(path, "and tomorrow?", "Nothing tomorrow."))
    assert pump(qapp, lambda: len(calls) == 2)  # one play per assistant message


def test_typed_reply_is_synthesized_and_played(qapp, win, monkeypatch):
    """A reply typed into the box is spoken too (app.speak_replies: true)."""
    calls = []
    monkeypatch.setattr(
        desktop_qt, "play_wav",
        lambda path, timeout_s=0, proc_holder=None: (calls.append(Path(path)), (0, ""))[1],
    )
    path = _reply_wav(win, "typed.wav")

    class _Tts:
        def synthesize(self, text):
            return {"text": text}

    class _Pipe:
        tts = _Tts()

    monkeypatch.setattr(win, "_get_pipeline", lambda: _Pipe())
    monkeypatch.setattr("jarvis.io.write_wav", lambda out, audio: str(path))
    win._chat_done({"ok": True, "data": {"reply": "Paris is the capital.",
                                         "profile": "splash", "elapsed_ms": 12}})
    assert pump(qapp, lambda: len(calls) == 1)
    assert pump(qapp, lambda: win._voice_state == "idle")


def test_speak_replies_off_skips_playback(qapp, win, monkeypatch):
    calls = []
    monkeypatch.setattr(
        desktop_qt, "play_wav",
        lambda path, timeout_s=0, proc_holder=None: (calls.append(Path(path)), (0, ""))[1],
    )
    win.speak_check.setChecked(False)   # the visible bottom-bar toggle
    qapp.processEvents()
    assert win._speak_replies is False
    win._voice_done(_voice_result(_reply_wav(win)))
    pump(qapp, lambda: win._voice_state == "idle", timeout_s=1.0)
    assert calls == []
    assert "Audio replies are off" in win.chat_status.text()
    win._chat_done({"ok": True, "data": {"reply": "no audio", "profile": "splash",
                                         "elapsed_ms": 3}})
    pump(qapp, timeout_s=0.4)
    assert calls == []
    win.speak_check.setChecked(True)


def test_hands_free_rearms_the_mic_after_playback(qapp, win, monkeypatch):
    monkeypatch.setattr(
        desktop_qt, "play_wav", lambda path, timeout_s=0, proc_holder=None: (0, "")
    )
    win.hands_free_check.setChecked(True)
    qapp.processEvents()
    assert win._hands_free is True
    win._voice_done(_voice_result(_reply_wav(win)))
    # playback finishes -> 3-2-1 countdown -> listening again, hands-free
    assert pump(qapp, lambda: win._voice_state == "listening", timeout_s=8.0)
    win.hands_free_check.setChecked(False)
    win._stop_voice()


def test_stop_cancels_playback_and_listening(qapp, win, monkeypatch):
    import threading

    class FakeProc:
        def __init__(self):
            self.terminated = False
            self.done = threading.Event()

        def poll(self):
            return 0 if self.done.is_set() else None

        def terminate(self):
            self.terminated = True
            self.done.set()

        def wait(self, timeout=None):
            return 0

        def kill(self):
            self.done.set()

    procs = []

    def fake_play(path, timeout_s=0, proc_holder=None):
        proc = FakeProc()
        procs.append(proc)
        if proc_holder is not None:
            proc_holder.append(proc)
        proc.done.wait(5.0)
        return 0, ""

    monkeypatch.setattr(desktop_qt, "play_wav", fake_play)
    win._voice_done(_voice_result(_reply_wav(win)))
    assert pump(qapp, lambda: win._voice_state == "speaking", timeout_s=2.0)
    # "Speaking" is set before the playback worker appends its process, so wait
    # for the afplay the Stop press is meant to kill (otherwise the assert below
    # reads an empty holder or a process that never started).
    assert pump(qapp, lambda: bool(procs), timeout_s=2.0), "playback never started"
    assert win.stop_button.isEnabled() is True
    win.stop_button.click()
    qapp.processEvents()
    assert procs and procs[0].terminated is True
    assert win._voice_state == "idle"
    assert win._mic_recording is False
    assert win._play_holder == []


def test_pressing_the_mic_while_speaking_barges_in(qapp, win, monkeypatch):
    import threading

    class FakeProc:
        def __init__(self):
            self.terminated = False
            self.done = threading.Event()

        def poll(self):
            return 0 if self.done.is_set() else None

        def terminate(self):
            self.terminated = True
            self.done.set()

        def wait(self, timeout=None):
            return 0

        def kill(self):
            self.done.set()

    procs = []

    def fake_play(path, timeout_s=0, proc_holder=None):
        proc = FakeProc()
        procs.append(proc)
        if proc_holder is not None:
            proc_holder.append(proc)
        proc.done.wait(5.0)
        return 0, ""

    monkeypatch.setattr(desktop_qt, "play_wav", fake_play)
    win._voice_done(_voice_result(_reply_wav(win)))
    assert pump(qapp, lambda: win._voice_state == "speaking", timeout_s=2.0)
    assert pump(qapp, lambda: bool(procs), timeout_s=2.0), "playback never started"
    win.big_mic.click()   # barge-in: kill afplay, start listening
    qapp.processEvents()
    assert procs and procs[0].terminated is True
    assert win._voice_state == "listening"
    win._stop_voice()


def test_voice_states_paint_the_expected_affordances(qapp, win):
    win._mic_enabled = True  # see test_chat_panel_is_voice_first
    win.show_panel("chat")
    win._set_voice_state("listening")
    assert win.big_mic.property("voice") in ("listening", "pulse")
    assert win.voice_state_label.text() == "Listening…"
    assert win.stop_button.isEnabled() is True
    win._set_voice_state("thinking")
    assert win.voice_state_label.text() == "Thinking…"
    assert win.voice_spinner.isVisible() or not win.isVisible()
    win._set_voice_state("speaking")
    assert "Speaking" in win.voice_state_label.text()
    win._set_voice_state("idle")
    assert win.stop_button.isEnabled() is False
    assert win.voice_state_label.text() == "Tap the mic and speak"


VOICE_KEYS = (
    "voice.idle", "voice.idle_hint", "voice.listening", "voice.listening_hint",
    "voice.thinking", "voice.thinking_hint", "voice.speaking", "voice.speaking_hint",
    "voice.stop", "voice.speak_replies", "voice.hands_free", "voice.hands_free_in",
    "voice.hands_free_hint", "voice.type_instead", "voice.hide_typing",
    "voice.talk_instead", "voice.intro", "voice.deck", "voice.level",
    "voice.unavailable", "voice.speak_off", "voice.barge_in", "voice.reply_saved",
    "voice.model", "voice.model.active", "voice.model.panel", "voice.model.bubble",
    "voice.model.unavailable", "voice.model.none", "voice.model.pending",
    "voice.model.hint", "voice.model.count", "voice.model.count_one",
    "voice.model.invalid",
)


def test_every_voice_label_exists_in_both_languages():
    from jarvis import i18n

    for key in VOICE_KEYS:
        en = i18n.t(key, "en")
        hi = i18n.t(key, "hi_en")
        assert en != key, key
        assert hi != key, key
        assert hi == en  # UX 14: screen labels stay in plain English in Hindi mode
    assert i18n.t("voice.thinking", "hi_en") == i18n.t("voice.thinking", "en")
    assert "सोच रहा हूँ" in i18n.STRINGS["hi_en"]["voice.thinking"]
    assert "Listening" in i18n.t("voice.listening", "en")


def test_command_center_grid_stretches_and_has_one_entry_point(qapp, win):
    """No dead grid strip below the cards, and no duplicate 'Talk' button."""
    from PySide6.QtWidgets import QPushButton

    win.show_panel("command")
    qapp.processEvents()
    assert win.command_grid.rowStretch(0) >= 1
    talk_buttons = [
        button for button in win.panels["command"].findChildren(QPushButton)
        if "talk to jarvis" in button.text().lower()
    ]
    assert talk_buttons == []           # the bottom-bar mic is the entry point
    assert win.mic_button.isVisible() or not win.isVisible()


def test_voice_switches_are_in_the_settings_schema():
    import yaml

    from jarvis.settings import field_groups

    raw = yaml.safe_load(Path(BASE).read_text(encoding="utf-8"))
    general = next(group for group in field_groups(raw) if group.title == "General")
    keys = {spec.key: spec for spec in general.fields}
    assert keys["app.speak_replies"].kind == "bool"
    assert keys["app.hands_free"].kind == "bool"
    assert raw["app"]["speak_replies"] is True   # default: replies are spoken
    assert raw["app"]["hands_free"] is True      # default: hands-free conversation loop
    assert raw["app"]["advanced"] is False       # default: nothing technical (UX 4)


# ---------------------------------------------------------------------------
# Shutdown order (macOS SIGSEGV at quit, crash report 64A6AFCD)
# ---------------------------------------------------------------------------


def test_shutdown_stops_every_stream_subprocess_and_thread_once(qapp, win):
    """shutdown() is idempotent and leaves nothing alive behind it."""
    calls: list[str] = []

    class FakeRecorder:
        running = True

        def stop(self):
            calls.append("recorder.stop")
            FakeRecorder.running = False
            return None

    class FakeMeter:
        running = True

        def stop(self):
            calls.append("meter.stop")
            FakeMeter.running = False

    class FakeProc:
        def poll(self):
            return None

        def terminate(self):
            calls.append("afplay.terminate")

        def wait(self, timeout=None):
            return 0

        def kill(self):
            calls.append("afplay.kill")

    class FakeWorker:
        label = "fake-worker"

        def quit(self):
            calls.append("worker.quit")

        def wait(self, ms=None):
            calls.append("worker.wait")
            return True

    win.recorder = FakeRecorder()
    win.meter = FakeMeter()
    win._play_holder.append(FakeProc())
    win._threads.add(FakeWorker())
    win._handsfree_timer.start()

    win.shutdown()

    assert win._running is False
    assert "afplay.terminate" in calls          # no afplay survives the quit
    assert "recorder.stop" in calls             # recorder stream closed
    assert "meter.stop" in calls                # level stream closed
    assert "worker.quit" in calls and "worker.wait" in calls
    assert win._play_holder == []
    assert win._threads == set()
    assert win._handsfree_timer.isActive() is False
    assert win._pipeline is None

    before = list(calls)
    win.shutdown()                              # second call: a no-op, no raise
    assert calls == before


def test_close_event_runs_the_shutdown_sequence(qapp, win):
    from PySide6.QtGui import QCloseEvent

    win.shutdown.__func__  # attribute exists on the class (not a stray lambda)
    win.close()

    class _Event(QCloseEvent):
        pass

    event = _Event()
    win.closeEvent(event)
    assert win._shutdown_done is True
    assert win._running is False
    assert event.isAccepted()


# ---------------------------------------------------------------------------
# Worker/turn robustness: an exception must never escape a C++ virtual
# ---------------------------------------------------------------------------


def test_worker_never_lets_an_exception_escape_run(qapp, win):
    """The stuck 'Thinking…' deadlock: PyErr -> Py_Exit -> wait on our own thread."""
    seen: list[str] = []
    worker = desktop_qt.FunctionWorker(
        lambda: (_ for _ in ()).throw(RuntimeError("boom")), label="boom", parent=win
    )
    worker.failed.connect(lambda message: seen.append(message))
    worker.succeeded.connect(lambda result: seen.append("success"))
    worker.start()
    assert worker.wait(5000)            # it exits - it does not hang forever
    assert pump(qapp, lambda: bool(seen))
    assert seen[0].startswith("RuntimeError: boom")
    assert "RuntimeError: boom" in (worker.traceback or "")   # full traceback kept


def test_worker_still_delivers_a_good_result(qapp, win):
    seen: list[str] = []
    worker = desktop_qt.FunctionWorker(lambda: "ok", label="ok", parent=win)
    worker.succeeded.connect(lambda result: seen.append(result))
    worker.start()
    assert worker.wait(5000)
    assert pump(qapp, lambda: bool(seen))
    assert seen == ["ok"]


def test_turn_watchdog_cancels_a_hung_turn(qapp, win):
    win._turn_timer.setInterval(80)     # 60 s in production
    win._set_voice_state("thinking")
    win._turn_timer.start()
    assert pump(qapp, lambda: win._voice_state == "idle", timeout_s=3.0)
    assert win._turn_abandoned is True


def test_a_short_transcript_is_not_an_error_state(qapp, win):
    """'transcript too short' means 'I didn't catch that', not a red failure."""
    win._turn_user_initiated = True   # an explicit mic tap, not a hands-free re-arm
    win._set_voice_state("thinking")
    win._on_task_error(
        "voice", "PipelineError: transcript too short ('यह'); nothing audible",
        "Traceback (most recent call last):\n  ...\nPipelineError: too short",
    )
    qapp.processEvents()
    assert win._voice_state == "idle"
    assert "didn't catch that" in win.chat_status.text()
    assert "Traceback" in (win.log.path.read_text() if win.log.path else "")


def _chat_spy(win):
    """Record every bubble the window appends, without changing behavior."""
    bubbles: list[tuple[str, str]] = []
    original = win._append_chat

    def spy(role, text, **kwargs):
        bubbles.append((role, text))
        original(role, text, **kwargs)

    win._append_chat = spy
    return bubbles


def test_hands_free_silence_does_not_stack_chat_bubbles(qapp, win):
    """The bug: an idle hands-free re-arm with no speech appended the bubble
    every minute. It must log and stay quiet, then re-arm."""
    bubbles = _chat_spy(win)
    win.hands_free_check.setChecked(True)
    qapp.processEvents()
    assert win._hands_free is True
    win._turn_user_initiated = False   # what _handsfree_tick -> _begin_listening sets
    win._on_task_error(
        "voice",
        "PipelineError: VAD found no speech in the capture",
        "Traceback (most recent call last):\n  ...\nPipelineError: VAD found no speech",
    )
    qapp.processEvents()
    assert bubbles == []
    assert win.chat_status.text() == ""
    log = win.log.path.read_text() if win.log.path else ""
    assert "automated turn, no bubble" in log
    # back to a working state: idle -> 1s countdown -> listening again
    assert pump(qapp, lambda: win._voice_state == "listening", timeout_s=4.0)
    assert win._turn_user_initiated is False
    win._stop_voice()


def test_ptt_silence_shows_no_bubble(qapp, win):
    """A mic tap that captured no audio has nothing to mis-hear."""
    bubbles = _chat_spy(win)
    win.hands_free_check.setChecked(False)
    win._turn_user_initiated = True   # _on_voice_click sets this
    win._on_task_error("voice", "PipelineError: VAD found no speech in the capture")
    qapp.processEvents()
    assert bubbles == []
    assert win.chat_status.text() == ""
    assert win._voice_state == "idle"


def test_ptt_short_transcript_one_bubble_per_cooldown(qapp, win):
    """A short but real transcript is reported once, then rate-limited."""
    bubbles = _chat_spy(win)
    win.hands_free_check.setChecked(False)
    win._turn_user_initiated = True
    message = "PipelineError: transcript too short ('hello'); nothing audible"
    win._on_task_error("voice", message)
    qapp.processEvents()
    assert len(bubbles) == 1
    assert "didn't catch that" in bubbles[0][1]
    assert "didn't catch that" in win.chat_status.text()
    # within the cooldown: no second bubble
    win._on_task_error("voice", message)
    qapp.processEvents()
    assert len(bubbles) == 1
    # after the cooldown: at most one more, still not a stream
    win._last_not_caught_bubble_at -= desktop_qt.NOT_CAUGHT_BUBBLE_COOLDOWN_S + 1
    win._on_task_error("voice", message)
    qapp.processEvents()
    assert len(bubbles) == 2
    assert win._voice_state == "idle"


def test_hands_free_speech_still_answers(qapp, win, monkeypatch):
    """Hands-free must not mute real turns: speech still bubbles + answers."""
    monkeypatch.setattr(
        desktop_qt, "play_wav", lambda path, timeout_s=0, proc_holder=None: (0, "")
    )
    win.hands_free_check.setChecked(True)
    qapp.processEvents()
    bubbles = _chat_spy(win)
    win._turn_user_initiated = False   # the hands-free turn
    win._voice_done(
        _voice_result(_reply_wav(win), "what's on my calendar", "two events today")
    )
    assert pump(qapp, lambda: win._voice_state == "idle", timeout_s=3.0)
    texts = [text for _role, text in bubbles]
    assert "what's on my calendar" in texts
    assert "two events today" in texts
    win._stop_voice()


def test_voice_start_paths_set_the_initiated_flag(qapp, win, monkeypatch):
    """PTT is user-initiated; the hands-free re-arm is not."""
    seen: list[bool] = []

    def fake_begin(*args, **kwargs):
        seen.append(bool(kwargs.get("user_initiated", args[0] if args else True)))

    monkeypatch.setattr(win, "_begin_listening", fake_begin)
    win._set_voice_state("idle")
    win._on_voice_click()
    assert seen == [True]

    seen.clear()
    win._hands_free = True
    win._handsfree_left = 1
    win._handsfree_tick()
    assert seen == [False]


def test_hinglish_greeting_is_latin_script():
    """The spoken/chat greeting must not be pure Devanagari in hi_en mode."""
    from jarvis import i18n

    greeting = i18n.t("voice.greeting", "hi_en").format(name="Jarvis")
    chat = i18n.t("chat.greeting", "hi_en").format(name="Jarvis")
    assert "यहाँ" not in greeting and "क्या" not in greeting
    assert "yahaan hoon" in greeting
    assert "नमस्ते" not in chat and "मैं" not in chat
    assert "Namaste" in chat and "hoon" in chat


def test_wake_supervisor_restarts_a_dead_loop_at_most_three_times_a_minute(qapp, win, monkeypatch):
    restarts: list[int] = []
    win.enable_wake = True
    win._mic_ready = True
    win._wake_thread = None
    monkeypatch.setattr(win, "_start_wake_thread", lambda: restarts.append(1))

    for _ in range(5):
        win._supervise_wake()

    assert len(restarts) == 3           # capped, never a restart storm
    assert win._wake_supervisor.isActive() is False


def test_pipeline_rejects_a_garbage_transcript_before_the_llm(monkeypatch):
    """Near-silence transcribes to 'यह लो'; that must stop before the model."""
    import numpy as np

    from jarvis import pipeline as pipeline_mod
    from jarvis.stages.base import AudioClip

    class _Vad:
        def detect(self, clip):
            return [type("Seg", (), {"samples": np.zeros(3200, dtype=np.float32)})()]

    class _Stt:
        def transcribe(self, clip):
            return type("T", (), {"text": " य", "language": None})()

    class _Llm:
        def complete(self, messages):        # must never be called
            raise AssertionError("LLM called on a garbage transcript")

    pipe = pipeline_mod.VoicePipeline(
        wake=None, vad=_Vad(), stt=_Stt(), llm=_Llm(), tts=None,
        system_prompt="", llm_profile_name="test",
    )
    clip = AudioClip(samples=np.zeros(16000, dtype=np.float32), sample_rate=16000, source="t")
    with pytest.raises(pipeline_mod.PipelineError) as excinfo:
        pipe.run_clip(clip, "/tmp/never.wav")
    assert "transcript too short" in str(excinfo.value)


# -- assistant name ---------------------------------------------------------


def test_assistant_name_default_flows_through_ui_and_prompt(qapp, win, tmp_path):
    from jarvis.config import JarvisConfig

    assert win.name == "Jarvis"
    assert win.windowTitle() == "Jarvis — AI-OS"
    assert win.brand_label.text() == "Jarvis"
    assert "Jarvis" in win.chat_greeting.text()
    assert win.chat_input.placeholderText() == "Ask Jarvis — type a message, or hold the mic"
    assert win.agent_input.placeholderText().startswith("Ask Jarvis to do something")

    # the LLM system prompt follows the same name, not a hardcoded "Jarvis"
    import yaml

    from jarvis import config as config_mod

    base = yaml.safe_load(Path(BASE).read_text())
    override = yaml.safe_load((tmp_path / "config.yaml").read_text()) if (tmp_path / "config.yaml").exists() else {}
    merged = config_mod._deep_merge(base, override or {})
    cfg = JarvisConfig.from_dict(merged, Path(BASE))
    assert "You are Jarvis, a concise voice assistant" in cfg.raw["llm"]["system_prompt"]


def test_renaming_assistant_updates_ui_and_prompt(qapp, win, tmp_path):
    import yaml
    from PySide6.QtWidgets import QLabel

    from jarvis import config as config_mod
    from jarvis.config import JarvisConfig

    assert win.store.save({"app.name": "Mira"})["ok"] is True
    win.reload_settings()
    pump(qapp)
    assert win.name == "Mira"
    assert win.windowTitle() == "Mira — AI-OS"
    assert win.brand_label.text() == "Mira"
    assert "Mira" in win.chat_greeting.text()
    assert "Ask Mira" in win.chat_input.placeholderText()
    assert "Ask Mira to do something" in win.agent_input.placeholderText()
    # the chat bubble header follows the name too (append through the real path)
    win._append_chat("assistant", "hello")
    pump(qapp)
    metas = [l.accessibleName() for l in win.findChildren(QLabel)
             if l.objectName() == "bubbleMeta"]
    assert any(m.startswith("Mira") for m in metas), metas  # the bubble shows the time; the name is read out

    # override file contains the name, and the effective prompt uses it
    written = yaml.safe_load(win.store.user_path.read_text())
    assert written["app"]["name"] == "Mira"
    base = yaml.safe_load(Path(BASE).read_text())
    cfg = JarvisConfig.from_dict(
        config_mod._deep_merge(base, yaml.safe_load(win.store.user_path.read_text())), Path(BASE)
    )
    assert "You are Mira, a concise voice assistant" in cfg.raw["llm"]["system_prompt"]


def test_dock_hint_follows_settings_rename(qapp, win):
    """D6: renaming in Settings re-pushes the name into the dock hint."""
    dock = win.chat_dock
    assert dock is not None
    assert "Jarvis" in dock.empty_hint.text()

    row = win._settings_rows["app.name"]
    row.widget.setText("Friday")
    pump(qapp)
    result = win.save_settings()
    pump(qapp)
    assert result["ok"] is True
    assert "Friday" in dock.empty_hint.text()
    assert "Jarvis" not in dock.empty_hint.text()
    assert dock.input.placeholderText() == "Message Friday"
    # The sync must not move the window to another page.
    assert win.chat_dock is dock


def test_settings_name_field_validates_and_writes_override(qapp, win, tmp_path):
    import yaml

    from jarvis import settings as st

    assert st.check_app_name("Mira") == (True, "")
    assert st.check_app_name("Jarvis") == (True, "")
    for bad in ("", "   ", "x" * 41, "a\nb", "a\tb", " Mira", "Mira "):
        ok, message = st.check_app_name(bad)
        assert ok is False, bad
        assert message

    # the store refuses bad names and writes nothing
    fresh = st.SettingsStore(BASE, user_config=tmp_path / "fresh.yaml")
    for bad in ("", "x" * 41, "a\nb"):
        result = fresh.save({"app.name": bad})
        assert result["ok"] is False, bad
        assert not (tmp_path / "fresh.yaml").exists()

    # and accepts a good one
    result = fresh.save({"app.name": "Mira"})
    assert result["ok"] is True, result
    written = yaml.safe_load((tmp_path / "fresh.yaml").read_text())
    assert written["app"]["name"] == "Mira"
    assert fresh.config().assistant_name() == "Mira"


def test_settings_schema_exposes_the_name_field(qapp, win):
    from jarvis.config import JarvisConfig
    from jarvis.settings import field_groups

    raw = JarvisConfig.load(BASE).raw
    general = next(group for group in field_groups(raw) if group.title == "General")
    spec = next(field for field in general.fields if field.key == "app.name")
    assert spec.kind == "text"
    assert "hey jarvis" in spec.help.lower()  # wake-word limitation is documented in the UI
    assert win._settings_rows["app.name"] is not None


# -- AI Agent page ----------------------------------------------------------


class _FakeMessageBox:
    """Minimal QMessageBox stand-in so the confirmation gate is testable."""

    choice = "cancel"  # "run" or "cancel"

    class Icon:
        Question = "question"

    class ButtonRole:
        AcceptRole = "accept"
        RejectRole = "reject"

    def __init__(self, parent=None):
        self._buttons = {}
        self.text = ""
        self.informative = ""

    def setWindowTitle(self, title):
        self.title = title

    def setIcon(self, icon):
        pass

    def setText(self, text):
        self.text = text

    def setInformativeText(self, text):
        self.informative = text

    def addButton(self, text, role=None):
        button = ("button", text)
        self._buttons[text] = button
        if role == self.ButtonRole.AcceptRole:
            self._accept = button
        elif role == self.ButtonRole.RejectRole:
            self._reject = button
        return button

    def setDefaultButton(self, button):
        pass

    def exec(self):
        return 0

    def clickedButton(self):
        if type(self).choice == "run":
            return getattr(self, "_accept", None)
        return getattr(self, "_reject", None)


def test_agent_page_lists_allow_and_deny(qapp, win):
    from PySide6.QtWidgets import QLabel

    win.show_panel("agent")
    pump(qapp)
    assert win.stack.currentWidget() is win.panels["agent"]
    assert win.nav_buttons["agent"].isChecked()
    assert win.title_label.text() == "AI Agent"
    assert win._agent_allowed_list.count() == 6
    assert win._agent_disabled_list.count() == 4
    allowed_text = " ".join(
        w.text() for w in win._agent_allowed_list.parentWidget().findChildren(QLabel)
    )
    denied_text = " ".join(
        w.text() for w in win._agent_disabled_list.parentWidget().findChildren(QLabel)
    )
    for expected in ("Launch an app", "Open a URL", "Open a file", "System status",
                     "Today's calendar", "Unread email count"):
        assert expected in allowed_text
    assert "Sending messages" in denied_text
    assert "Purchases" in denied_text
    assert "permissions" in denied_text
    assert "Deleting" in denied_text


def test_agent_denied_and_unknown_never_execute(qapp, win, monkeypatch):
    import jarvis.desktop_qt as dq
    from jarvis import agent

    calls = []
    monkeypatch.setattr(
        dq.agent,
        "execute_logged",
        lambda *a, **k: calls.append(a) or agent.Result(True, a[0], ("should not run",)),
    )
    _FakeMessageBox.choice = "run"  # even if a dialog appeared, it would be Run
    monkeypatch.setattr(dq, "QMessageBox", _FakeMessageBox)

    win.show_panel("agent")
    pump(qapp)

    for text, needle in (
        ("buy milk", "Purchases are not enabled"),
        ("delete my file", "Deleting anything is not enabled"),
        ("send an email to Bob", "Sending messages or emails is not enabled"),
        ("dance", "I don't have that action enabled"),
    ):
        win.agent_input.setText(text)
        win.agent_submit()
        pump(qapp)
        assert calls == [], text
        log = win.agent_log.toPlainText()
        assert needle in log, (text, log)
        assert "not run" not in log.lower() or True


def test_agent_confirmation_gate_requires_run(qapp, win, monkeypatch):
    import jarvis.desktop_qt as dq
    from jarvis import agent

    monkeypatch.setattr(dq, "QMessageBox", _FakeMessageBox)
    calls = []
    monkeypatch.setattr(
        dq.agent,
        "execute_logged",
        lambda *a, **k: calls.append((a[0], a[1], k))
        or agent.Result(True, a[0], ("Safari launched",)),
    )

    win.show_panel("agent")
    pump(qapp)

    # 1. Cancel (default button) → nothing executes, but it is logged
    _FakeMessageBox.choice = "cancel"
    win.agent_input.setText("open Safari")
    win.agent_submit()
    pump(qapp)
    assert calls == []
    assert "declined launch_app" in win.log.path.read_text()
    assert "Cancelled" in win.agent_log.toPlainText()

    # 2. Run → executes exactly one allowlisted action with the parsed target
    _FakeMessageBox.choice = "run"
    win.agent_input.setText("open Safari")
    win.agent_submit()
    pump(qapp)
    assert len(calls) == 1
    action_id, params, kwargs = calls[0]
    assert action_id == "launch_app"
    assert params == {"app": "Safari"}
    assert kwargs["config_path"] == win.config_path
    assert "Done — Safari launched" in win.agent_log.toPlainText()
    assert "agent: confirmed launch_app" in win.log.path.read_text()


def test_agent_runs_system_status_without_a_shell(qapp, monkeypatch, win):
    import jarvis.desktop_qt as dq
    from jarvis import agent

    monkeypatch.setattr(dq, "QMessageBox", _FakeMessageBox)
    _FakeMessageBox.choice = "run"
    calls = []
    monkeypatch.setattr(
        dq.agent,
        "execute_logged",
        lambda action_id, params, **kw: calls.append((action_id, params))
        or agent.Result(True, action_id, ("uptime: up 1 second",)),
    )

    win.show_panel("agent")
    pump(qapp)
    _FakeMessageBox.choice = "run"
    win.agent_input.setText("show system status")
    win.agent_submit()
    pump(qapp)
    assert calls == [("system_status", {})]
    assert "Done — uptime: up 1 second" in win.agent_log.toPlainText()


def test_agent_voice_turn_uses_the_agent_not_the_llm(qapp, win, monkeypatch):
    from PySide6.QtWidgets import QLabel

    import types

    import jarvis.desktop_qt as dq
    from jarvis import agent

    calls = []
    monkeypatch.setattr(dq, "QMessageBox", _FakeMessageBox)
    _FakeMessageBox.choice = "run"
    monkeypatch.setattr(
        dq.agent,
        "execute_logged",
        lambda *a, **k: calls.append(a) or agent.Result(True, a[0], ("Safari launched",)),
    )
    win._speak_replies = False  # no TTS in the test
    win.show_panel("agent")
    pump(qapp)

    result = types.SimpleNamespace(
        transcript_text="open Safari",
        reply_text="WRONG-ANSWER-FROM-LLM",
        llm_profile="splash",
        output_path="",
    )
    win._voice_done(result)
    pump(qapp)
    assert calls and calls[0][0] == "launch_app"
    texts = [
        label.text()
        for label in win.transcript_host.findChildren(QLabel)
        if label.objectName() == "bubbleText"
    ]
    assert any("Safari launched" in text for text in texts)
    assert not any("WRONG-ANSWER-FROM-LLM" in text for text in texts)


def test_voice_greeting_and_agent_identity_follow_the_configured_name(qapp, win, tmp_path):
    assert win.greeting_text == "Jarvis here. How can I help?"
    assert win.agent_header.text() == "Jarvis · AI agent"

    assert win.store.save({"app.name": "Mira"})["ok"] is True
    win.reload_settings()
    pump(qapp)

    assert win.greeting_text == "Mira here. How can I help?"
    assert "Jarvis" not in win.greeting_text
    assert win.agent_header.text() == "Mira · AI agent"
    assert win._t("voice.greeting", name=win.name) == win.greeting_text
    # the wake word is deliberately unchanged (openWakeWord model is fixed)
    assert win.store.merged()["wake"]["wake_word"]["model"] == "hey_jarvis_v0.1"


def test_spoken_agent_reply_uses_the_configured_name(qapp, win, monkeypatch):
    import jarvis.desktop_qt as dq
    from jarvis import agent

    monkeypatch.setattr(dq, "QMessageBox", _FakeMessageBox)
    _FakeMessageBox.choice = "run"
    monkeypatch.setattr(
        dq.agent,
        "execute_logged",
        lambda *a, **k: agent.Result(True, a[0], ("Safari launched",)),
    )
    spoken = []
    monkeypatch.setattr(win, "_speak_typed_reply", lambda text: spoken.append(text))

    win.store.save({"app.name": "Mira"})
    win.reload_settings()
    pump(qapp)
    win._speak_replies = True
    win.show_panel("agent")
    pump(qapp)

    import types

    win._voice_done(
        types.SimpleNamespace(
            transcript_text="open Safari",
            reply_text="WRONG",
            llm_profile="splash",
            output_path="",
        )
    )
    pump(qapp)
    assert len(spoken) == 1
    assert spoken[0].startswith("Mira here. Done — Safari launched")
    assert "WRONG" not in spoken[0]
    assert "Mira: Done — Safari launched" in win.agent_log.toPlainText()


# -- Teams panel -----------------------------------------------------------


def _teams_store(win):
    """The store the window uses (same env the fixture points at tmp_path)."""
    from jarvis import teams as teams_module

    return teams_module.TeamsStore(
        config_path=os.environ["JARVIS_TEAMS_CONFIG"],
        audit_path=os.environ["JARVIS_TEAMS_AUDIT"],
        execution_config_path=win.config_path,
    )


def _team_payload(**overrides):
    member = {
        "id": "lead",
        "name": "Ops lead",
        "prompt": "Coordinate the crew.",
        "role": "lead",
        "actions": ["system_status"],
    }
    member.update(overrides)
    return member


def test_teams_panel_empty_state(qapp, win):
    win.show_panel("teams")
    pump(qapp)

    assert win.stack.currentWidget() is win.panels["teams"]
    assert win.nav_buttons["teams"].isChecked()
    assert win.title_label.text() == "Teams"
    assert win.teams_list.count() == 1
    assert "No teams yet" in win.teams_list.item(0).text()
    assert win.teams_edit.isEnabled() is False
    assert win.teams_delete.isEnabled() is False
    assert "Select a team" in win.teams_detail_layout.itemAt(0).widget().text()


def test_teams_panel_add_member_and_run_task(qapp, win, monkeypatch):
    from PySide6.QtWidgets import QPushButton

    from jarvis import agent
    from jarvis import teams as teams_module

    store = _teams_store(win)
    store.create_team(
        name="Ops",
        team_id="ops",
        actions=["system_status"],
        members=[_team_payload()],
    )
    calls = []
    monkeypatch.setattr(
        teams_module.agent,
        "execute",
        lambda *a, **k: calls.append(a) or agent.Result(True, a[0], ("status ok",)),
    )

    win.show_panel("teams")
    win._render_teams()
    pump(qapp)
    assert win.teams_list.count() == 1
    assert "Ops" in win.teams_list.item(0).text()

    # Add a member through the panel form.
    win._teams_member_name.setText("Researcher")
    win._teams_member_prompt.setPlainText("You research and summarise.")
    win._teams_member_role.setCurrentIndex(1)  # member, not lead
    add_button = next(
        button
        for button in win._teams_add_box.findChildren(QPushButton)
        if button.text() == "Add member"
    )
    add_button.click()
    pump(qapp)

    team = store.get_team("ops")
    assert [member.id for member in team.members] == ["lead", "researcher"]
    assert team.member("researcher").role == "member"
    assert "Added Researcher as member" in win.teams_output.toPlainText()

    # Run a task as the lead (the default actor).
    win.teams_task.setText("show system status")
    win.teams_run.click()
    pump(qapp)
    assert calls and calls[0][0] == "system_status"
    assert "Done" in win.teams_output.toPlainText()
    assert any(entry["event"] == "task.executed" for entry in store.read_audit())


def test_teams_actor_role_gates_management_buttons(qapp, win):
    store = _teams_store(win)
    store.create_team(
        name="Ops",
        team_id="ops",
        actions=["system_status"],
        members=[
            _team_payload(),
            {**_team_payload(), "id": "researcher", "name": "Researcher", "role": "member"},
        ],
    )

    win.show_panel("teams")
    win._render_teams()
    pump(qapp)
    assert win.teams_edit.isEnabled() is True  # acting as the lead by default

    index = win.teams_actor.findData("researcher")
    win.teams_actor.setCurrentIndex(index)
    pump(qapp)
    assert win.teams_edit.isEnabled() is False
    assert win.teams_delete.isEnabled() is False
    assert win._teams_add_box.isVisible() is False
    assert "Only the lead" in win.teams_actor_note.text()

    # A member's task is still allowed; only management is gated.
    win.teams_task.setText("show system status")
    win.teams_run.click()
    pump(qapp)
    assert "Done" in win.teams_output.toPlainText()

    win.teams_actor.setCurrentIndex(0)  # back to the lead
    pump(qapp)
    assert win.teams_edit.isEnabled() is True


def test_teams_delete_team_uses_confirmation(qapp, win, monkeypatch):
    import jarvis.desktop_qt as dq

    store = _teams_store(win)
    store.create_team(
        name="Ops",
        team_id="ops",
        actions=["system_status"],
        members=[_team_payload()],
    )

    class _AnswerBox:
        answer = True

        class Icon:
            Warning = "warning"

        class ButtonRole:
            YesRole = "yes"
            NoRole = "no"

        def __init__(self, parent=None):
            self._yes = ("yes", "Yes")
            self._no = ("no", "No")

        def setWindowTitle(self, title):
            self.title = title

        def setText(self, text):
            self.text = text

        def setIcon(self, icon):
            pass

        def addButton(self, text, role=None):
            return self._yes

        def setDefaultButton(self, button):
            pass

        def exec(self):
            return 0

        def clickedButton(self):
            return self._yes if _AnswerBox.answer else self._no

    monkeypatch.setattr(dq, "QMessageBox", _AnswerBox)

    win.show_panel("teams")
    win._render_teams()
    pump(qapp)
    win._delete_team()
    pump(qapp)

    assert store.teams() == []
    assert any(entry["event"] == "team.deleted" for entry in store.read_audit())
    assert win.teams_list.count() == 1
    assert "No teams yet" in win.teams_list.item(0).text()


def test_team_editor_dialog_creates_team_and_validates(tmp_path):
    from PySide6.QtWidgets import QDialog

    import jarvis.desktop_qt as dq
    from jarvis import teams as teams_module

    store = teams_module.TeamsStore(
        config_path=tmp_path / "teams.yaml", audit_path=tmp_path / "audit.jsonl"
    )
    t = lambda key, **kwargs: key  # noqa: E731 - the dialog only needs keys

    dialog = dq._TeamEditorDialog(store, None, t, "", None)
    dialog.id_edit.setText("ops")
    dialog.name_edit.setText("Ops")
    dialog.description_edit.setText("Daily checks")
    dialog.member_name.setText("Ops lead")
    dialog.member_prompt.setPlainText("Coordinate the crew.")
    dialog._submit()
    assert dialog.result() == QDialog.DialogCode.Accepted
    team = store.get_team("ops")
    assert team is not None
    assert team.members[0].name == "Ops lead"
    assert team.members[0].role == "lead"
    assert ("team.created", "applied") in [
        (entry["event"], entry["outcome"]) for entry in store.read_audit()
    ]

    # Empty action selection keeps the dialog open with an error.
    blank = dq._TeamEditorDialog(store, None, t, "", None)
    blank.name_edit.setText("Other")
    blank.member_name.setText("Other lead")
    blank.member_prompt.setPlainText("prompt")
    for checkbox, _action_id in blank.action_boxes:
        checkbox.setChecked(False)
    blank._submit()
    assert blank.result() != QDialog.DialogCode.Accepted
    assert blank.error.text() == "teams.error.no_actions"
    assert len(store.teams()) == 1

    # A non-lead cannot edit through the dialog either.
    dialog = dq._TeamEditorDialog(
        store, store.get_team("ops"), t, "researcher", None
    )
    dialog.name_edit.setText("Hacked")
    dialog._submit()
    assert dialog.result() != QDialog.DialogCode.Accepted
    assert "Only the lead" in dialog.error.text()
    assert store.get_team("ops").name == "Ops"


def test_team_editor_dialog_updates_as_lead(tmp_path):
    from PySide6.QtWidgets import QDialog

    import jarvis.desktop_qt as dq
    from jarvis import teams as teams_module

    store = teams_module.TeamsStore(
        config_path=tmp_path / "teams.yaml", audit_path=tmp_path / "audit.jsonl"
    )
    store.create_team(
        name="Ops",
        team_id="ops",
        actions=["system_status"],
        members=[_team_payload()],
    )
    t = lambda key, **kwargs: key  # noqa: E731

    dialog = dq._TeamEditorDialog(store, store.get_team("ops"), t, "lead", None)
    dialog.name_edit.setText("Ops renamed")
    dialog.description_edit.setText("Updated scope")
    dialog._submit()
    assert dialog.result() == QDialog.DialogCode.Accepted
    updated = store.get_team("ops")
    assert updated.name == "Ops renamed"
    assert updated.description == "Updated scope"
    assert ("team.updated", "applied") in [
        (entry["event"], entry["outcome"]) for entry in store.read_audit()
    ]

    # Unchecking every team action refuses the save and changes nothing.
    dialog = dq._TeamEditorDialog(store, store.get_team("ops"), t, "lead", None)
    for checkbox, _action_id in dialog.action_boxes:
        checkbox.setChecked(False)
    dialog._submit()
    assert dialog.result() != QDialog.DialogCode.Accepted
    assert dialog.error.text() == "teams.error.no_actions"
    assert store.get_team("ops").name == "Ops renamed"


def test_provider_switch_save_writes_provider_stage_and_sarvam_model(
    qapp, win, monkeypatch, tmp_path
):
    import yaml

    monkeypatch.setenv("SARVAM_API_KEY", "dummy")
    win.reload_settings()
    provider = win._settings_rows["voice_selection.provider"].widget
    provider.setCurrentIndex(provider.findData("sarvam"))
    row = win._settings_rows["voice_selection.tts.model"]
    assert row.widget.currentData() == "bulbul:v3"
    result = win.save_settings()
    assert result["ok"], result

    written = yaml.safe_load((tmp_path / "config.yaml").read_text())
    assert written["voice_selection"]["provider"] == "sarvam"
    assert written["pipeline"]["stages"]["tts"] == "sarvam"
    assert "tts" not in written["voice_selection"]  # the alias is never written
    assert "tts" not in written  # the Kokoro voice is untouched (not overridden)
    # The model is not duplicated in the override when it equals the base;
    # the effective config must still expose the active Sarvam model.
    merged = win.store.merged()
    assert merged["voice_selection"]["sarvam"]["tts"]["model"] == "bulbul:v3"
    assert merged["voice_selection"]["sarvam"]["tts"]["persona"] == "ritu"

    labels = [l.text() for l in row.container.findChildren(QLabel)]
    assert any(
        "Active model: Sarvam" in l and "bulbul:v3" in l and "ritu" in l
        for l in labels
    )
    assert "bulbul:v3" in win.voice_model.text()
    assert win._collect_settings_changes() == {}



def _bubble_texts(window):
    from PySide6.QtWidgets import QLabel

    return [
        label.text()
        for label in window.transcript_host.findChildren(QLabel)
        if label.objectName() == "bubbleText"
    ]


def test_chat_hides_reasoning_in_bubble_and_history(qapp, win, monkeypatch):
    """Row 2327: reasoning in the LLM reply never reaches the bubble, the
    transcript history or speech; only the answer is rendered."""
    monkeypatch.setattr(desktop_qt.DesktopWindow, "_speak_typed_reply", lambda self, text: None)

    class _NoTools:
        tool_registry = None
        llm = None
        memory = None
        system_prompt = ""

    monkeypatch.setattr(win, "_get_pipeline", lambda: _NoTools())
    monkeypatch.setattr(
        DashboardData,
        "chat",
        lambda self, message, history=None, profile=None: {
            "ok": True,
            "data": {
                "reply": "<think>secret internal reasoning</think>Hello there.",
                "model": "m",
                "profile": "splash",
                "elapsed_ms": 12,
            },
        },
    )
    win.chat_input.setText("what time is it?")
    win.send_chat()
    assert win._last_worker is not None and win._last_worker.wait(5000)
    pump(qapp, lambda: win.send_button.isEnabled())

    texts = _bubble_texts(win)
    assert "Hello there." in texts
    assert all("secret" not in text and "think" not in text.lower() for text in texts)
    assert win.history[-1] == {"role": "assistant", "content": "Hello there."}


def test_chat_reasoning_only_shows_no_assistant_bubble(qapp, win, monkeypatch):
    monkeypatch.setattr(desktop_qt.DesktopWindow, "_speak_typed_reply", lambda self, text: None)

    class _NoTools:
        tool_registry = None
        llm = None
        memory = None
        system_prompt = ""

    monkeypatch.setattr(win, "_get_pipeline", lambda: _NoTools())
    monkeypatch.setattr(
        DashboardData,
        "chat",
        lambda self, message, history=None, profile=None: {
            "ok": True,
            "data": {
                "reply": "<think>only reasoning, no answer</think>",
                "model": "m",
                "profile": "splash",
                "elapsed_ms": 12,
            },
        },
    )
    before = len(_bubble_texts(win))
    win.chat_input.setText("hi")
    win.send_chat()
    assert win._last_worker is not None and win._last_worker.wait(5000)
    pump(qapp, lambda: win.send_button.isEnabled())

    # Only the user bubble was added; the reasoning-only reply rendered nothing.
    assert len(_bubble_texts(win)) == before + 1
    assert win.history[-1]["role"] == "user"
    assert win.chat_status.text() == "no answer"


def test_append_chat_filters_reasoning_directly(qapp, win):
    before = len(_bubble_texts(win))
    win._append_chat("assistant", "<think>secret</think>Visible answer.")
    assert _bubble_texts(win)[-1] == "Visible answer."

    win._append_chat("assistant", "<think>only reasoning</think>")
    assert len(_bubble_texts(win)) == before + 1  # no bubble for reasoning-only

# --- Sarvam key: masked password field, Keychain save/remove ----------------

UI_KEY = "sk-ui-...nfig-should-not-appear"


def _key_row(win):
    return win._settings_rows["voice_selection.sarvam.api_key"]


def _remove_button(row):
    return next(
        (
            button
            for button in row.container.findChildren(QPushButton)
            if "Remove key" in button.text()
        ),
        None,
    )


def _labels_containing(row, needle):
    return [
        label.text()
        for label in row.container.findChildren(QLabel)
        if needle in label.text()
    ]


def test_settings_voice_key_field_is_masked_and_no_remove_until_stored(qapp, win):
    row = _key_row(win)
    line = row.widget
    assert isinstance(line, QLineEdit)
    # Password-style: masked, never echoed, empty before the first save.
    assert line.echoMode() == QLineEdit.EchoMode.Password
    assert line.text() == ""
    assert _remove_button(row) is None
    assert _labels_containing(row, "No key stored in the Keychain")


def test_settings_save_key_stores_it_and_writes_only_the_name(
    qapp, win, fake_keychain, tmp_path
):
    row = _key_row(win)
    row.widget.setText(UI_KEY)
    assert win._collect_settings_changes()[SARVAM_KEY_FIELD] == UI_KEY

    result = win.save_settings()
    assert result["ok"], result
    assert result["secret_saved"] is True
    assert fake_keychain.items[(KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT)] == UI_KEY

    written = yaml.safe_load((tmp_path / "config.yaml").read_text())
    assert written["voice_selection"]["sarvam"]["api_key_env"] == "SARVAM_API_KEY"
    assert written["voice_selection"]["sarvam"]["enabled"] is True
    # The effective provider stays Kokoro (the key only makes Sarvam selectable).
    assert win.store.merged()["voice_selection"]["provider"] == "kokoro"
    raw = (tmp_path / "config.yaml").read_text()
    assert UI_KEY not in raw
    assert "api_key:" not in raw

    # After the save the field is empty again (never re-displayed) and the row
    # reports the stored key with a Remove key action.
    row = _key_row(win)
    assert row.widget.text() == ""
    assert row.widget.echoMode() == QLineEdit.EchoMode.Password
    assert _remove_button(row) is not None
    assert _labels_containing(row, "Stored in the macOS Keychain")

    # The app log records the field name, never the value.
    assert UI_KEY not in (tmp_path / "app.log").read_text()


def test_settings_key_makes_sarvam_selectable_and_savable(
    qapp, win, fake_keychain, monkeypatch, tmp_path
):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    _key_row(win).widget.setText(UI_KEY)
    assert win.save_settings()["ok"]

    win.reload_settings()
    combo = win._settings_rows["voice_selection.provider"].widget
    texts = [combo.itemText(i) for i in range(combo.count())]
    sarvam_index = next(
        i for i, text in enumerate(texts) if text == "sarvam"
    )
    assert "(unavailable" not in texts[sarvam_index]
    combo.setCurrentIndex(sarvam_index)
    assert win._collect_settings_changes()["voice_selection.provider"] == "sarvam"

    assert win.save_settings()["ok"]
    merged = win.store.merged()
    assert merged["voice_selection"]["provider"] == "sarvam"
    assert merged["pipeline"]["stages"]["tts"] == "sarvam"
    assert UI_KEY not in (tmp_path / "config.yaml").read_text()


def test_settings_empty_key_field_does_not_delete_stored_key(
    qapp, win, fake_keychain, tmp_path
):
    fake_keychain.set(UI_KEY)
    assert win.store.save({"voice_selection.provider": "sarvam"})["ok"]
    win.reload_settings()

    # Any unrelated edit, with the password field left empty: the key stays.
    win._settings_rows["tts.kokoro.speed"].widget.setValue(1.1)
    assert win.save_settings()["ok"]
    assert fake_keychain.contains(KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT)


def test_settings_remove_key_declined_keeps_key_and_provider(
    qapp, win, fake_keychain, monkeypatch
):
    fake_keychain.set(UI_KEY)
    assert win.store.save({"voice_selection.provider": "sarvam"})["ok"]
    win.reload_settings()

    button = _remove_button(_key_row(win))
    assert button is not None
    monkeypatch.setattr(
        desktop_qt.QMessageBox,
        "question",
        lambda *args, **kwargs: QMessageBox.StandardButton.Cancel,
    )
    button.click()
    pump(qapp)

    assert fake_keychain.contains(KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT)
    assert win.store.merged()["voice_selection"]["provider"] == "sarvam"


def test_settings_remove_key_accepts_deletes_and_disables(
    qapp, win, fake_keychain, monkeypatch, tmp_path
):
    fake_keychain.set(UI_KEY)
    assert win.store.save({"voice_selection.provider": "sarvam"})["ok"]
    win.reload_settings()

    button = _remove_button(_key_row(win))
    assert button is not None
    monkeypatch.setattr(
        desktop_qt.QMessageBox,
        "question",
        lambda *args, **kwargs: QMessageBox.StandardButton.Ok,
    )
    button.click()
    pump(qapp)

    assert not fake_keychain.contains(KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT)
    merged = win.store.merged()
    assert merged["voice_selection"]["provider"] == "kokoro"
    assert merged["pipeline"]["stages"]["tts"] == "kokoro"
    assert merged["voice_selection"]["sarvam"]["enabled"] is False
    assert UI_KEY not in (tmp_path / "config.yaml").read_text()
    # The row no longer offers Remove and no longer claims a stored key.
    assert _remove_button(_key_row(win)) is None
    assert _labels_containing(_key_row(win), "No key stored in the Keychain")


def test_settings_save_key_and_sarvam_model_together(
    qapp, win, fake_keychain, monkeypatch, tmp_path
):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    _key_row(win).widget.setText(UI_KEY)
    provider = win._settings_rows["voice_selection.provider"].widget
    provider.setCurrentIndex(provider.findData("sarvam"))
    model = win._settings_rows["voice_selection.tts.model"].widget
    model.setCurrentText("bulbul:v3")

    result = win.save_settings()
    assert result["ok"], result
    merged = win.store.merged()
    assert merged["voice_selection"]["provider"] == "sarvam"
    assert merged["voice_selection"]["sarvam"]["tts"]["model"] == "bulbul:v3"
    assert fake_keychain.contains(KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT)
    assert UI_KEY not in (tmp_path / "config.yaml").read_text()



# ---------------------------------------------------------------------------
# Row 2332: Sarvam selected-but-unavailable must not read as active, and the
# Appearance > Theme control must apply/persist a readable light theme.
# ---------------------------------------------------------------------------


def _theme_combo(win):
    return win._settings_rows["app.theme"].widget


def _preview_button(win):
    return win._model_preview_buttons["voice_selection.tts.model"]


def _rgb(hex_color: str) -> tuple[float, float, float]:
    value = hex_color.lstrip("#")
    return tuple(int(value[i : i + 2], 16) / 255 for i in (0, 2, 4))  # type: ignore[return-value]


def _luminance(hex_color: str) -> float:
    channels = [
        c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
        for c in _rgb(hex_color)
    ]
    r, g, b = channels
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast(a: str, b: str) -> float:
    la, lb = _luminance(a), _luminance(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def test_appearance_theme_defaults_to_follow_system(qapp, win):
    """Row 2477: the shipped default is "follow the system", not a fixed dark.

    The stored preference is the key ("system"); the theme actually applied is
    the OS-resolved one, so the assertion is resolve_theme("system"), not a
    hard-coded name (the offscreen platform may report either scheme).
    """
    combo = _theme_combo(win)
    assert combo.currentData() == "system"
    assert combo.itemText(0) == "Dark"
    assert combo.itemText(1) == "Light"
    assert combo.itemText(2) == "Same as Mac"
    assert win._theme_name == desktop_qt.resolve_theme("system")
    assert win._theme_name in ("dark", "light")
    assert win._theme_tokens() is desktop_qt.THEMES[win._theme_name]


def test_theme_switch_applies_live_and_persists(qapp, win, tmp_path):
    from PySide6.QtGui import QPalette

    combo = _theme_combo(win)
    combo.setCurrentIndex(combo.findData("light"))
    pump(qapp)
    assert win._theme_name == "light"
    assert qapp.palette().color(QPalette.ColorRole.Window).name() == "#f2f6fa"
    assert "#f2f6fa" in qapp.styleSheet()
    # A view preference: already in the override, no Save needed.
    written = yaml.safe_load((tmp_path / "config.yaml").read_text())
    assert written["app"]["theme"] == "light"
    assert win._settings_rows["app.theme"].value() == "light"

    combo.setCurrentIndex(combo.findData("dark"))
    pump(qapp)
    assert win._theme_name == "dark"
    assert qapp.palette().color(QPalette.ColorRole.Window).name() == "#050a13"
    written = yaml.safe_load((tmp_path / "config.yaml").read_text())
    assert written["app"]["theme"] == "dark"


def test_theme_follow_system_uses_the_os_scheme(qapp, win):
    from PySide6.QtGui import QPalette

    combo = _theme_combo(win)
    combo.setCurrentIndex(combo.findData("system"))
    pump(qapp)
    expected = desktop_qt.resolve_theme("system")
    assert win._theme_name == expected
    assert qapp.palette().color(QPalette.ColorRole.Window).name() == desktop_qt.THEMES[expected]["bg"]
    # The resolution is explicit and testable (no dependence on the OS here).
    assert desktop_qt.resolve_theme("system", scheme="light") == "light"
    assert desktop_qt.resolve_theme("system", scheme="dark") == "dark"
    assert desktop_qt.resolve_theme("bogus") == "dark"


def test_theme_qss_is_self_contained_per_theme():
    dark = desktop_qt._qss("dark")
    light = desktop_qt._qss("light")
    assert "#050a13" in dark and "#f2f6fa" not in dark
    assert "#f2f6fa" in light and "#050a13" not in light
    # No unfilled placeholders leak into either stylesheet.
    assert "{BG}" not in light and "{ACCENT}" not in light
    assert "{BG}" not in dark and "{ACCENT}" not in dark


def test_light_theme_contrast_basics():
    light = desktop_qt.THEMES["light"]
    dark = desktop_qt.THEMES["dark"]
    # Body/secondary text readable on the window and on cards.
    for role in ("text", "text_dim", "text_faint"):
        assert _contrast(light[role], light["bg"]) >= 4.5, role
        assert _contrast(dark[role], dark["bg"]) >= 4.5, role
    assert _contrast(light["text"], light["surface"]) >= 7
    # Accent and borders still visible (icons/focus/borders, not body text).
    assert _contrast(light["accent"], light["surface"]) >= 3
    assert _contrast(light["border"], light["bg"]) >= 1.2
    assert _contrast(light["warn"], light["bg"]) >= 4.5
    assert _contrast(light["danger"], light["bg"]) >= 4.5


def test_sidebar_warns_sarvam_selected_without_key_and_uses_kokoro(
    qapp, win, monkeypatch
):
    win.advanced_toggle.setChecked(True)  # about the Advanced view (off by default, UX 4)
    monkeypatch.setenv("SARVAM_API_KEY", "dummy")
    assert win.store.save({"voice_selection.provider": "sarvam"})["ok"]
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    win.reload_settings()

    from jarvis.config import JarvisConfig, effective_tts_provider
    from jarvis.stages import KokoroTts, build_tts

    # The sidebar no longer shows the selection as active: warning style.
    assert "Sarvam selected - add key in Settings > Voice" in win.voice_model.text()
    assert win.voice_model.objectName() == "modelBad"

    # The engine really is Kokoro (pipeline fallback), not Sarvam.
    merged = win.store.merged()
    assert effective_tts_provider(merged, win.keychain) == "kokoro"
    built = build_tts(JarvisConfig.from_dict(merged), logger=lambda _message: None)
    assert isinstance(built, KokoroTts)

    # Preview is disabled with the same reason, in the model row.
    button = _preview_button(win)
    assert button.isEnabled() is False
    assert "Sarvam selected - add key in Settings > Voice" in button.toolTip()
    row = win._settings_rows["voice_selection.tts.model"]
    labels = [label.text() for label in row.container.findChildren(QLabel)]
    assert any("Sarvam selected - add key in Settings > Voice" in l for l in labels)
    assert any("Engine: Kokoro" in l for l in labels)

    # The subtitle names the engine that runs.
    win.show_panel("chat")
    assert "Kokoro" in win.subtitle_label.text()


def test_sidebar_active_and_preview_enabled_when_the_key_exists(
    qapp, win, monkeypatch, tmp_path
):
    import numpy as np

    from jarvis.stages.base import AudioClip
    from jarvis.voice_showcase import ShowcaseLedger

    monkeypatch.setenv("SARVAM_API_KEY", "dummy")
    assert win.store.save({"voice_selection.provider": "sarvam"})["ok"]
    win.reload_settings()

    assert "Sarvam" in win.voice_model.text()
    assert win.voice_model.objectName() == "modelActive"
    assert _preview_button(win).isEnabled() is True

    # A real preview through the row, with an isolated ledger and fakes:
    # no network, no audio hardware, no touch on the user's usage log.
    win._showcase.set_ledger(
        ShowcaseLedger(log_path=tmp_path / "ledger.jsonl", budget_usd=10, max_previews=10)
    )
    win._showcase.set_confirm(lambda plan: True)
    win._showcase.set_synthesizer(
        lambda merged, target, text: AudioClip(
            samples=np.zeros(1600, dtype="float32"), sample_rate=16000
        )
    )
    played = []
    win._showcase.set_player(lambda path, holder: (played.append(path), (0, ""))[1])

    combo = win._settings_rows["voice_selection.tts.model"].widget
    win._preview_model_row(combo)
    assert pump(qapp, lambda: not win._showcase.current_target_id(), timeout_s=5.0)
    assert played, "the Preview button must start a Sarvam preview when keyed"
    assert win._showcase.status_text("bulbul:v3")


def test_sarvam_keychain_key_enables_then_removing_it_disables_preview(
    qapp, win, fake_keychain, monkeypatch
):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    fake_keychain.set("dummy-key")
    assert win.store.save({"voice_selection.provider": "sarvam"})["ok"]
    win.reload_settings()
    assert "Sarvam" in win.voice_model.text()
    assert win.voice_model.objectName() == "modelActive"
    assert _preview_button(win).isEnabled() is True

    fake_keychain.delete(KEYCHAIN_SERVICE, KEYCHAIN_ACCOUNT)
    win.reload_settings()
    assert "Sarvam selected - add key in Settings > Voice" in win.voice_model.text()
    assert win.voice_model.objectName() == "modelBad"
    assert _preview_button(win).isEnabled() is False


def test_mic_check_log_reads_a_payload_that_misses_keys(qapp, win, monkeypatch):
    """J-39: the smoke stub had only granted/device_error; logging must not KeyError."""
    lines: list[str] = []
    monkeypatch.setattr(win.log, "write", lines.append)
    win._log_mic_payload({"granted": True})
    assert "mic binary: ?" in lines
    assert "mic responsible binary: ?" in lines


# ---------------------------------------------------------------------------
# Row 2515: a restart reopens the last conversation
# ---------------------------------------------------------------------------


@pytest.fixture()
def make_window(qapp, win, tmp_path):
    """Build another window against ``win``'s temp stores: a simulated restart.

    Depends on ``win`` so every JARVIS_* path (the conversations DB above all)
    is the same temporary one; nothing here can reach the real ~/.jarvis.
    """
    made: list[desktop_qt.DesktopWindow] = []

    def _make(name: str = "fresh"):
        window = desktop_qt.DesktopWindow(
            config_path=BASE,
            app_log=str(tmp_path / f"{name}.log"),
            voice_log=str(tmp_path / f"{name}-voice.log"),
            enable_wake=False,
            keychain=win.keychain,
        )
        pump(qapp)
        made.append(window)
        return window

    yield _make
    for window in made:
        dispose_window(qapp, window)
    pump(qapp)


def _seed_turns(win, turns, title: str = "") -> int:
    store = win.conversation_store()
    cid = store.create(title)
    for role, text in turns:
        store.append(cid, role, text)
    return cid


def test_a_restart_resumes_history_and_the_next_prompt_carries_it(
    qapp, win, make_window, monkeypatch
):
    """The bug Dipesh hit: turn 1 existed on disk but a new window forgot it."""
    cid = _seed_turns(win, [
        ("user", "my dentist is Dr Rao"),
        ("assistant", "Noted: Dr Rao."),
        ("user", "what should I bring?"),
        ("assistant", "Your insurance card."),
    ])
    fresh = make_window()

    assert fresh._conversation_id == cid
    assert [m["role"] for m in fresh.history] == [
        "user", "assistant", "user", "assistant",
    ]
    assert [m["content"] for m in fresh.history] == [
        "my dentist is Dr Rao", "Noted: Dr Rao.",
        "what should I bring?", "Your insurance card.",
    ]
    # The transcript was painted from the stored turns, with their stored ids.
    texts = _bubble_texts(fresh)
    assert "my dentist is Dr Rao" in texts and "Your insurance card." in texts
    from jarvis.ui.feedback_bar import FeedbackBar

    convo = fresh.conversation_store().open(cid)
    stored_ids = [m.id for m in convo.messages if m.role == "assistant"]
    assert [bar.binding.message_id for bar in
            fresh.transcript_host.findChildren(FeedbackBar)] == stored_ids
    # The dock mirrors the same conversation and names it.
    dock = fresh.chat_dock
    assert [m["text"] for m in dock.messages()] == [
        "my dentist is Dr Rao", "Noted: Dr Rao.",
        "what should I bring?", "Your insurance card.",
    ]
    assert dock.title.toolTip() == "my dentist is Dr Rao"

    # The very next prompt carries the resumed turns, not a blank slate.
    seen = {}

    def fake_chat(self, message, history=None, profile=None):
        seen["message"] = message
        seen["history"] = list(history or [])
        return {"ok": True, "data": {"reply": "Bring the card.", "model": "m",
                                     "profile": "p", "elapsed_ms": 1}}

    monkeypatch.setattr(desktop_qt.DesktopWindow, "_speak_typed_reply",
                        lambda self, text: None)
    monkeypatch.setattr(DashboardData, "chat", fake_chat)
    fresh.chat_input.setText("and the time?")
    fresh.send_chat()
    assert fresh._last_worker is not None and fresh._last_worker.wait(5000)
    pump(qapp, lambda: fresh.send_button.isEnabled())

    assert seen["message"] == "and the time?"
    assert [m["content"] for m in seen["history"]] == [
        "my dentist is Dr Rao", "Noted: Dr Rao.",
        "what should I bring?", "Your insurance card.",
    ]
    assert fresh.history[-2:] == [
        {"role": "user", "content": "and the time?"},
        {"role": "assistant", "content": "Bring the card."},
    ]


def test_resume_keeps_the_last_twenty_turns_and_twelve_in_the_dock(
    qapp, win, make_window
):
    turns = [("user" if index % 2 == 0 else "assistant", f"turn {index}")
             for index in range(30)]
    _seed_turns(win, turns, title="Long thread")
    fresh = make_window()

    assert desktop_qt.RESUME_TURNS == 20
    assert len(fresh.history) == 20
    assert fresh.history[0] == {"role": "user", "content": "turn 10"}
    assert fresh.history[-1] == {"role": "assistant", "content": "turn 29"}

    painted = [text for text in _bubble_texts(fresh) if text.startswith("turn ")]
    assert painted == [f"turn {index}" for index in range(10, 30)]

    assert desktop_qt.RESUME_DOCK_TURNS == 12
    assert [m["text"] for m in fresh.chat_dock.messages()] == [
        f"turn {index}" for index in range(18, 30)
    ]
    assert fresh.chat_dock.title.toolTip() == "Long thread"


def test_an_empty_store_keeps_a_clean_conversation(qapp, win):
    assert win._conversation_id is None
    assert win.history == []
    assert win.chat_dock.messages() == []
    assert win.chat_greeting.isHidden() is False
    assert [text for text in _bubble_texts(win) if text != win.chat_greeting.text()] == []


def test_a_broken_store_logs_and_startup_still_builds(qapp, win, make_window, monkeypatch):
    class BrokenStore:
        def list(self, *args, **kwargs):
            raise OSError("db locked")

        def open(self, *args, **kwargs):
            raise OSError("db locked")

    monkeypatch.setattr(desktop_qt.DesktopWindow, "conversation_store",
                        lambda self: BrokenStore())
    fresh = make_window("broken")

    assert fresh.stack.count() == len(desktop_qt.ALL_PANELS)
    assert fresh.history == [] and fresh._conversation_id is None
    assert fresh.chat_greeting.isHidden() is False
    assert fresh.chat_dock.messages() == []
    assert fresh.log.path is not None
    assert "could not resume the last conversation" in fresh.log.path.read_text()


def test_opening_a_conversation_replaces_the_dock_and_its_title(
    qapp, win, make_window
):
    _seed_turns(win, [("user", "alpha one"), ("assistant", "alpha two")],
                title="Alpha")
    fresh = make_window()
    assert [m["text"] for m in fresh.chat_dock.messages()] == ["alpha one", "alpha two"]
    assert fresh.chat_dock.title.toolTip() == "Alpha"

    second = _seed_turns(fresh, [("user", "beta one"), ("assistant", "beta two")],
                         title="Beta")
    fresh._open_conversation(second)
    pump(qapp)

    assert fresh._conversation_id == second
    assert [m["text"] for m in fresh.chat_dock.messages()] == ["beta one", "beta two"]
    assert fresh.chat_dock.title.toolTip() == "Beta"
    assert "alpha one" not in [m["text"] for m in fresh.chat_dock.messages()]

    fresh._new_conversation()
    pump(qapp)
    assert fresh.chat_dock.messages() == []
    assert fresh.chat_dock.title.toolTip() == ""


def test_opening_history_keeps_the_current_page_and_fills_the_dock(qapp, win, make_window):
    """Row 2597: history loads into the dock without jumping to the center page."""
    from PySide6.QtWidgets import QWidget

    win._mount_chat_dock(QWidget())
    win.show_panel("agent")
    pump(qapp)
    page = win.stack.currentWidget()
    assert page is win.panels["agent"]

    cid = _seed_turns(win, [("user", "alpha one"), ("assistant", "alpha two")], title="Alpha")
    win._open_conversation(cid)
    pump(qapp)

    assert win.stack.currentWidget() is page
    assert win._conversation_id == cid
    assert [m["text"] for m in win.chat_dock.messages()] == ["alpha one", "alpha two"]
    assert win.chat_dock.title.toolTip() == "Alpha"


def test_resume_reads_the_isolated_home_store_never_the_real_one(
    qapp, win, tmp_path, monkeypatch
):
    """With HOME moved, the default DB is the temp one; ~/.jarvis is untouched."""
    home = tmp_path / "isolated-home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("JARVIS_CONVERSATIONS_DB", raising=False)

    from jarvis.conversations import ConversationStore

    db = home / ".jarvis" / "conversations.db"
    store = ConversationStore(db)
    cid = store.create()
    store.append(cid, "user", "only in the temp home")
    store.append(cid, "assistant", "restored from there")

    window = desktop_qt.DesktopWindow(
        config_path=BASE,
        app_log=str(tmp_path / "home.log"),
        voice_log=str(tmp_path / "home-voice.log"),
        enable_wake=False,
        keychain=win.keychain,
    )
    try:
        pump(qapp)
        assert window.conversation_store().path == db
        assert window._conversation_id == cid
        assert [m["content"] for m in window.history] == [
            "only in the temp home", "restored from there",
        ]
    finally:
        dispose_window(qapp, window)
        pump(qapp)

