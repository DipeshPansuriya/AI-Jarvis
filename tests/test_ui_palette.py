"""The Cmd+K command palette (row 2485): ranking, grouping, keys, safety."""

from __future__ import annotations

import os
import tempfile

# Offscreen before Qt is touched; the throwaway HOME is pinned per module by
# `_throwaway_home` below (a module-level override leaked into every later test
# module and broke their Path.home() assertions).
os.environ["QT_QPA_PLATFORM"] = "offscreen"
_HOME = tempfile.mkdtemp(prefix="jarvis-palette-home-")
os.environ["JARVIS_NO_QSETTINGS"] = "1"

import pytest  # noqa: E402

pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent, Qt  # noqa: E402
from PySide6.QtGui import QShortcut  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QWidget  # noqa: E402

from jarvis.ui.palette import (  # noqa: E402
    KIND_ROLE,
    KIND_SECTION,
    MAX_RESULTS,
    Action,
    CommandPalette,
    PaletteController,
    attach,
    fuzzy_score,
    rank_actions,
)


@pytest.fixture(scope="module", autouse=True)
def _throwaway_home():
    """Pin HOME (and the XDG dirs) for this module only, then restore them."""
    previous = {
        key: os.environ.get(key) for key in ("HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME")
    }
    os.environ["HOME"] = _HOME
    os.environ["XDG_CONFIG_HOME"] = os.path.join(_HOME, ".config")
    os.environ["XDG_CACHE_HOME"] = os.path.join(_HOME, ".cache")
    yield
    for key, value in previous.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
        app.setStyle("Fusion")
        # One QApplication per process: if this module creates it, give it the
        # app stylesheet so desktop tests that run later still see a themed app.
        from jarvis.ui import design

        app.setStyleSheet(design.build_qss("dark"))
    yield app


def pump(app, rounds: int = 3) -> None:
    for _ in range(rounds):
        app.processEvents()


def act(aid: str, label: str, run=None, **kwargs) -> Action:
    return Action(id=aid, label=label, run=run or (lambda: None), **kwargs)


@pytest.fixture()
def palette(qapp):
    p = CommandPalette()
    yield p
    p.close()
    p.deleteLater()
    pump(qapp)


def open_with(palette: CommandPalette, qapp, actions) -> CommandPalette:
    palette.open_with(lambda: list(actions))
    pump(qapp)
    return palette


def row_of(palette: CommandPalette, label: str) -> int:
    for row in palette.action_rows():
        if palette.results.item(row).text() == label:
            return row
    raise AssertionError(f"{label!r} not in {palette.visible_labels()}")


# ---------------------------------------------------------------------------
# ranking / filtering
# ---------------------------------------------------------------------------


def test_fuzzy_score_prefers_word_start_and_clean_hits():
    word_start = fuzzy_score("set", "Open settings")
    buried = fuzzy_score("set", "Reset theme")
    assert word_start is not None and buried is not None
    assert word_start > buried
    # A clean substring beats a scattered subsequence.
    scattered = fuzzy_score("set", "Save every tab")
    assert scattered is not None and word_start > scattered
    assert fuzzy_score("zzz", "Open settings") is None
    assert fuzzy_score("opset", "Open settings") is not None


def test_fuzzy_ranking_orders_best_matches_first(qapp, palette):
    actions = [
        act("reset", "Reset theme"),
        act("prefs", "Preferences", keywords=("settings",)),
        act("open", "Open settings"),
    ]
    open_with(palette, qapp, actions)
    palette.search.setText("set")
    pump(qapp)
    # Word-start label hit, then the exact keyword hit, then the buried "set".
    assert palette.visible_labels() == ["Open settings", "Preferences", "Reset theme"]

    ranked = rank_actions("set", actions)
    assert [a.id for a in ranked] == ["open", "prefs", "reset"]


def test_label_hit_beats_an_equal_keyword_hit():
    ranked = rank_actions(
        "settings",
        [act("kw", "Preferences", keywords=("settings",)), act("lb", "Settings")],
    )
    assert [a.id for a in ranked] == ["lb", "kw"]


def test_short_label_wins_a_prefix_tie():
    ranked = rank_actions("quit", [act("long", "Quit the application"), act("short", "Quit")])
    assert [a.id for a in ranked] == ["short", "long"]


def test_filtering_matches_labels_and_keywords(qapp, palette):
    actions = [
        act("settings", "Open settings", hint="⌘,"),
        act("chat", "New chat"),
        act("theme", "Preferences", keywords=("settings", "theme")),
    ]
    open_with(palette, qapp, actions)
    palette.search.setText("theme")
    pump(qapp)
    assert palette.visible_labels() == ["Preferences"]

    palette.search.setText("settings")
    pump(qapp)
    assert set(palette.visible_labels()) == {"Open settings", "Preferences"}


def test_keywords_accept_a_bare_string():
    action = act("x", "Nothing", keywords="alias")
    assert action.keywords == ("alias",)
    assert rank_actions("alias", [action]) == [action]


# ---------------------------------------------------------------------------
# sections / cap
# ---------------------------------------------------------------------------


def test_sections_group_actions_in_rank_order(qapp, palette):
    actions = [
        act("home", "Go home", section="Navigation"),
        act("back", "Go back", section="Navigation"),
        act("settings", "Open settings", section="Settings"),
    ]
    open_with(palette, qapp, actions)
    assert palette.section_titles() == ["Navigation", "Settings"]
    assert palette.visible_labels() == ["Go home", "Go back", "Open settings"]
    rows = palette.action_rows()
    assert rows == [1, 2, 4]
    headers = [r for r in range(palette.results.count()) if r not in rows]
    for row in headers:
        assert palette.results.item(row).data(KIND_ROLE) == KIND_SECTION
        assert palette.results.item(row).flags() == Qt.ItemFlag.NoItemFlags


def test_sections_follow_the_best_match(qapp, palette):
    actions = [
        act("home", "Go home", section="Navigation"),
        act("settings", "Open settings", section="Settings"),
    ]
    open_with(palette, qapp, actions)
    palette.search.setText("set")
    pump(qapp)
    assert palette.section_titles() == ["Settings"]
    assert palette.visible_labels() == ["Open settings"]


def test_at_most_twelve_results(qapp, palette):
    actions = [act(f"a{i}", f"Action {i:02d}") for i in range(20)]
    open_with(palette, qapp, actions)
    assert len(palette.visible_labels()) == MAX_RESULTS == 12
    assert len(palette.action_rows()) == 12


# ---------------------------------------------------------------------------
# activation
# ---------------------------------------------------------------------------


def test_enter_runs_action_exactly_once_and_closes(qapp, palette):
    calls = []
    open_with(palette, qapp, [act("go", "Run me", run=lambda: calls.append(1))])
    QTest.keyClick(palette.search, Qt.Key.Key_Return)
    pump(qapp)
    assert calls == [1]
    assert palette.isVisible() is False
    # A second Enter after close has nothing to run.
    palette.activate_current()
    assert calls == [1]


def test_click_runs_action_exactly_once(qapp, palette):
    calls = []
    open_with(palette, qapp, [act("go", "Run me", run=lambda: calls.append(1))])
    item = palette.results.item(row_of(palette, "Run me"))
    rect = palette.results.visualItemRect(item)
    assert rect.height() > 0
    QTest.mouseClick(palette.results.viewport(), Qt.MouseButton.LeftButton,
                     Qt.KeyboardModifier.NoModifier, rect.center())
    pump(qapp)
    assert calls == [1]
    assert palette.isVisible() is False


def test_clicking_a_section_header_runs_nothing(qapp, palette):
    calls = []
    open_with(palette, qapp, [act("go", "Run me", run=lambda: calls.append(1))])
    header = palette.results.item(0)
    palette.results.itemClicked.emit(header)
    pump(qapp)
    assert calls == []
    assert palette.isVisible() is True


def test_escape_closes_and_cancels_cleanly(qapp, palette):
    calls = []
    open_with(palette, qapp, [act("go", "Run me", run=lambda: calls.append(1))])
    assert palette.isVisible() is True
    QTest.keyClick(palette.search, Qt.Key.Key_Escape)
    pump(qapp)
    assert palette.isVisible() is False
    assert calls == []
    assert palette.actions() == ()
    assert palette.results.count() == 0
    assert palette.search.text() == ""


# ---------------------------------------------------------------------------
# empty state / keyboard
# ---------------------------------------------------------------------------


def test_empty_state_when_nothing_matches(qapp, palette):
    open_with(palette, qapp, [act("go", "Run me")])
    palette.search.setText("zzzzz")
    pump(qapp)
    assert palette.visible_labels() == []
    assert palette.section_titles() == []
    assert palette.empty.isVisible() is True
    assert palette.empty.text() == "No matching action"
    # Enter on an empty palette is a no-op, not a crash.
    assert palette.activate_current() is False


def test_arrow_keys_skip_section_headers(qapp, palette):
    actions = [
        act("home", "Go home", section="Navigation"),
        act("settings", "Open settings", section="Settings"),
    ]
    open_with(palette, qapp, actions)
    assert palette.results.currentRow() == 1  # first action, not the header
    QTest.keyClick(palette.search, Qt.Key.Key_Down)
    assert palette.results.currentRow() == 3  # skipped the Settings header
    QTest.keyClick(palette.search, Qt.Key.Key_Down)
    assert palette.results.currentRow() == 3  # clamped at the last action
    QTest.keyClick(palette.search, Qt.Key.Key_Up)
    assert palette.results.currentRow() == 1


# ---------------------------------------------------------------------------
# provider behaviour
# ---------------------------------------------------------------------------


def test_provider_called_on_every_open_and_no_stale_actions(qapp, palette):
    calls = []

    def provider():
        calls.append(1)
        return [act(f"a{len(calls)}", f"Action {len(calls)}")]

    for expected in ("Action 1", "Action 2"):
        palette.open_with(provider)
        pump(qapp)
        assert palette.visible_labels() == [expected]
        QTest.keyClick(palette.search, Qt.Key.Key_Escape)
        pump(qapp)
        assert palette.actions() == ()
    assert len(calls) == 2


def test_a_later_open_replaces_the_earlier_action_list(qapp, palette):
    open_with(palette, qapp, [act("old", "Old action")])
    palette.close()
    pump(qapp)
    open_with(palette, qapp, [act("new", "New action")])
    assert palette.visible_labels() == ["New action"]
    assert [a.id for a in palette.actions()] == ["new"]


def test_duplicate_ids_are_dropped_first_wins(qapp, palette):
    actions = [
        act("same", "First one"),
        act("same", "Second one"),
        act("other", "Other one"),
    ]
    open_with(palette, qapp, actions)
    assert palette.visible_labels() == ["First one", "Other one"]
    assert len(palette.action_rows()) == 2


def test_provider_failure_is_a_row_not_a_crash(qapp, palette):
    def broken():
        raise RuntimeError("provider down")

    palette.open_with(broken)
    pump(qapp)
    assert palette.isVisible() is True
    assert palette.error_row.isVisible() is True
    assert "provider down" in palette.error_row.text()
    assert palette.visible_labels() == []
    assert palette.empty.isVisible() is True


def test_provider_returning_garbage_is_ignored(qapp, palette):
    open_with(palette, qapp, [object(), act("real", "Real action")])
    assert palette.visible_labels() == ["Real action"]


# ---------------------------------------------------------------------------
# run() safety
# ---------------------------------------------------------------------------


def test_raising_action_shows_one_line_error_and_keeps_app_alive(qapp, palette):
    calls = []

    def boom():
        calls.append(1)
        raise ValueError("cannot do\nthat")

    open_with(palette, qapp, [act("boom", "Explode", run=boom)])
    QTest.keyClick(palette.search, Qt.Key.Key_Return)
    pump(qapp)
    assert calls == [1]
    assert palette.isVisible() is True
    assert palette.error_row.isVisible() is True
    assert "cannot do that" in palette.error_row.text()
    assert "\n" not in palette.error_row.text()
    # The palette still works: Escape closes it, and the next open is clean.
    QTest.keyClick(palette.search, Qt.Key.Key_Escape)
    pump(qapp)
    open_with(palette, qapp, [act("ok", "Fine", run=lambda: None)])
    assert palette.error_row.isVisible() is False


# ---------------------------------------------------------------------------
# shortcut wiring
# ---------------------------------------------------------------------------


def test_attach_installs_both_shortcuts_and_uninstall_removes_them(qapp):
    window = QWidget()
    window.resize(900, 600)
    window.show()
    pump(qapp)
    calls = []
    controller = attach(window, lambda: [act("go", "Run me", run=lambda: calls.append(1))])
    assert isinstance(controller, PaletteController)

    shortcuts = window.findChildren(QShortcut)
    assert len(shortcuts) == 2
    assert {s.key().toString() for s in shortcuts} == {"Ctrl+K", "Meta+K"}
    assert all(s.context() == Qt.ShortcutContext.WindowShortcut for s in shortcuts)

    # Triggering the shortcut asks the provider and opens the card.
    shortcuts[0].activated.emit()
    pump(qapp)
    assert controller.palette.isVisible() is True
    assert controller.palette.visible_labels() == ["Run me"]

    palette = controller.palette
    controller.uninstall()
    assert palette.isVisible() is False
    qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    pump(qapp)
    assert window.findChildren(QShortcut) == []
    window.close()
    window.deleteLater()
    pump(qapp)


def test_attach_twice_replaces_the_old_controller(qapp):
    window = QWidget()
    window.show()
    pump(qapp)
    first = attach(window, lambda: [act("a", "A")])
    second = attach(window, lambda: [act("b", "B")])
    assert first is not second
    assert len(window.findChildren(QShortcut)) == 2
    second.open()
    pump(qapp)
    assert second.palette.visible_labels() == ["B"]
    second.uninstall()
    qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    window.close()
    window.deleteLater()
    pump(qapp)


def test_controller_open_calls_provider_each_time(qapp):
    window = QWidget()
    window.show()
    pump(qapp)
    calls = []

    def provider():
        calls.append(1)
        return [act("a", f"Action {len(calls)}")]

    controller = attach(window, provider)
    controller.open()
    controller.palette.close()
    controller.open()
    pump(qapp)
    assert len(calls) == 2
    assert controller.palette.visible_labels() == ["Action 2"]
    controller.uninstall()
    qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    window.close()
    window.deleteLater()
    pump(qapp)


# ---------------------------------------------------------------------------
# window chrome
# ---------------------------------------------------------------------------


def test_palette_is_frameless_translucent_and_on_top(palette):
    flags = palette.windowFlags()
    assert flags & Qt.WindowType.FramelessWindowHint
    assert flags & Qt.WindowType.WindowStaysOnTopHint
    assert palette.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
    assert palette.isModal() is False


def test_opens_centered_over_the_window(qapp):
    window = QWidget()
    window.resize(1000, 700)
    window.show()
    pump(qapp)
    controller = attach(window, lambda: [act("go", "Run me")])
    controller.open()
    pump(qapp)
    palette = controller.palette
    geo = window.frameGeometry()
    assert abs(palette.geometry().center().x() - geo.center().x()) <= 4
    assert geo.y() < palette.geometry().y() < geo.y() + geo.height() // 2
    controller.uninstall()
    qapp.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    window.close()
    window.deleteLater()
    pump(qapp)
