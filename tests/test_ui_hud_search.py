"""The shared HUD search field and its matching contract (row 2502).

Headless (offscreen) checks for ``ui.hud_search``:

* ``normalize`` folds case, width and stray whitespace but keeps Hinglish and
  Devanagari intact;
* ``matches`` is a case-insensitive subsequence test over every field, and an
  empty query matches everything (that is what clears filtering);
* ``rank`` prefers word starts and literal hits while staying stable for ties,
  and returns the original order for an empty query;
* ``SearchBar`` debounces typing to one callback with the final text, submits
  on Enter, shows its clear button only while text exists, and never re-enters
  a callback (a page mirroring state cannot start a loop);
* the field is accessible (name on the edit and the clear button), at least
  180 px wide, themed from HUD roles only, and contains no colour literal.
"""

import os
import re
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("JARVIS_NO_QSETTINGS", "1")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtGui import QImage  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402

from jarvis.ui import a11y, design, hud_search  # noqa: E402
from jarvis.ui.hud_search import SearchBar, matches, normalize, rank  # noqa: E402
from test_desktop_qt import qapp, pump  # noqa: E402,F401

REPO = Path(__file__).resolve().parents[1]
SOURCE = REPO / "src" / "jarvis" / "ui" / "hud_search.py"
HEX = re.compile(r"#[0-9a-fA-F]{3,8}\b")


def spin(app, seconds: float) -> None:
    """Process events for a wall-clock span (timers need a running loop)."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)


def wait_until(app, predicate, timeout_s: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    app.processEvents()
    return bool(predicate())


def type_text(bar: SearchBar, text: str) -> None:
    """Append one character at a time, the way a keyboard would."""
    for character in text:
        bar.edit.setText(bar.edit.text() + character)


# -- normalize --------------------------------------------------------------


def test_normalize_folds_case_width_and_whitespace():
    assert normalize("  Dost   Kya  ") == "dost kya"
    assert normalize("STRASSE") == normalize("Stra\u00dfe") == "strasse"
    assert normalize("\uff33\uff45\uff41\uff52\uff43\uff48") == "search"  # full width
    assert normalize(None) == ""
    assert normalize("   ") == ""
    assert normalize(42) == "42"


def test_normalize_keeps_hinglish_and_devanagari():
    hindi = "\u091c\u093e\u0930\u094d\u0935\u093f\u0938 \u0915\u0939\u093e\u0901 \u0939\u0948"
    assert normalize(hindi) == hindi
    assert normalize("Yaar   DOST") == "yaar dost"
    # casefold is not ASCII-only: accents survive as their folded forms
    assert normalize("\u00c9COLE") == "\u00e9cole"


# -- matches ----------------------------------------------------------------


def test_matches_is_case_and_space_insensitive_subsequence():
    assert matches("JARVIS", "jarvis assistant")
    assert matches("jrvs", "Jarvis")  # letters in order, not adjacent
    assert matches("jv", "Jarvis")
    assert not matches("jvx", "Jarvis")
    assert matches("jarvis", "Jarvis")  # an exact hit is a subsequence too


def test_empty_query_matches_everything_and_clears_filtering():
    assert matches("", "anything")
    assert matches("   ", "anything")
    assert matches("", "")
    assert not matches("a")  # no fields to search
    assert not matches("a", "")


def test_matches_scans_every_field_and_tolerates_non_strings():
    assert matches("k8s", "Kubernetes", "k8s cluster")
    assert not matches("k8s", "Kubernetes", "Docker")
    assert matches("42", 41, 42)
    assert matches("dost", None, "yaar dost")
    # tokens are independent: their order in the query does not matter
    assert matches("kahan dost", "yaar dost kahan hai")


def test_matches_hinglish_and_devanagari():
    assert matches("dost", "yaar dost kahan hai")
    assert matches("kahan", "yaar dost kahan hai")
    assert matches("dOSt", "Yaar DOST kahan hai")
    assert matches("\u091c\u093e\u0930", "\u091c\u093e\u0930\u094d\u0935\u093f\u0938")
    assert matches("\u0915\u0939", "\u0915\u0939\u093e\u0901 \u0939\u0948")
    assert not matches("\u0915\u0939", "\u0926\u094b\u0938\u094d\u0924")


# -- rank -------------------------------------------------------------------


def test_rank_prefers_word_starts_over_mid_word_hits():
    # both fields contain j..r in order; only "the jaguar" starts a word at j
    assert rank(["adjourn", "the jaguar"], "jr") == ["the jaguar", "adjourn"]
    # a prefix match plus adjacency outranks a later word start
    assert rank(["the jaguar", "Jarvis"], "jar") == ["Jarvis", "the jaguar"]
    assert rank(["business town", "star light"], "st") == ["star light", "business town"]


def test_rank_keeps_ties_stable_and_empty_query_untouched():
    items = ["ab one", "ab two", "zzz"]
    assert rank(items, "ab") == ["ab one", "ab two"]
    assert rank(["b", "a", "c"], "") == ["b", "a", "c"]
    assert rank(["b", "a"], "   ") == ["b", "a"]
    out = rank(items, "")
    assert out == items and out is not items  # a copy, never the caller's list
    assert items == ["ab one", "ab two", "zzz"]  # input is never reordered


def test_rank_filters_non_matches_and_accepts_key_callables():
    rows = [
        {"name": "Kubernetes cluster"},
        {"name": "Docker compose"},
        {"name": "k8s cluster"},
    ]
    assert rank(rows, "k8s", key="name") == [rows[2]]
    assert rank(rows, "kub", key=lambda row: row["name"]) == [rows[0]]
    # a tuple of fields: any field may carry the match
    assert rank(rows, "compose", key=lambda row: (row["name"], "notes")) == [rows[1]]
    assert rank(rows, "kotlin", key="name") == []


def test_rank_hinglish_and_phrase_preference():
    rows = ["kal milte hain", "yaar dost kahan hai", "dost ka message"]
    assert rank(rows, "dost") == ["dost ka message", "yaar dost kahan hai"]
    assert rank(rows, "dost kahan") == ["yaar dost kahan hai"]
    assert rank(rows, "milte") == ["kal milte hain"]


def test_rank_unicode_query():
    rows = ["\u0915\u0939\u093e\u0901 \u0939\u0948", "\u091c\u093e\u0930\u094d\u0935\u093f\u0938"]
    assert rank(rows, "\u091c\u093e\u0930") == [rows[1]]
    assert rank(rows, "\u0915\u0939") == [rows[0]]


# -- the widget -------------------------------------------------------------


def test_defaults_and_minimum_width(qapp):
    bar = SearchBar()
    assert bar.minimumWidth() >= 180
    assert hud_search.MIN_WIDTH == 180
    assert bar.edit.placeholderText() == "Search\u2026"
    assert bar.objectName() == "hudSearch"
    assert bar.edit.objectName() == "hudSearchInput"
    assert bar.clear_button.objectName() == "hudSearchClear"
    assert bar._timer.interval() == 150 == hud_search.DEBOUNCE_MS
    assert bar._timer.isSingleShot()
    assert bar.clear_button.isHidden()
    assert bar.glyph.focusPolicy() == Qt.FocusPolicy.NoFocus
    assert bar.glyph.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)


def test_debounce_fires_once_with_the_final_text(qapp):
    calls: list[str] = []
    bar = SearchBar(on_change=calls.append)
    type_text(bar, "jar")
    type_text(bar, "vis")  # still inside the 150 ms window
    assert calls == []  # nothing has fired while typing
    assert wait_until(qapp, lambda: calls)
    spin(qapp, 0.25)  # twice the debounce: no second delivery
    assert calls == ["jarvis"]


def test_debounce_restarts_on_each_keystroke(qapp):
    calls: list[str] = []
    bar = SearchBar(on_change=calls.append)
    type_text(bar, "a")
    spin(qapp, 0.08)  # half the debounce, events pumped
    type_text(bar, "b")
    assert wait_until(qapp, lambda: calls)
    spin(qapp, 0.2)
    assert calls == ["ab"]  # not ["a", "ab"]


def test_enter_submits_trimmed_text_after_one_final_change(qapp):
    changes: list[str] = []
    submits: list[str] = []
    bar = SearchBar(on_change=changes.append, on_submit=submits.append)
    bar.set_text("  neha  ")
    QTest.keyClick(bar.edit, Qt.Key.Key_Return)
    assert changes == ["neha"]  # Enter flushes the pending change once
    assert submits == ["neha"]
    spin(qapp, 0.25)
    assert changes == ["neha"]  # the cancelled debounce never repeats


def test_enter_with_empty_text_still_submits(qapp):
    submits: list[str] = []
    bar = SearchBar(on_submit=submits.append)
    QTest.keyClick(bar.edit, Qt.Key.Key_Return)
    assert submits == [""]


def test_clear_button_appears_with_text_and_clears_immediately(qapp):
    calls: list[str] = []
    bar = SearchBar(on_change=calls.append)
    assert bar.clear_button.isHidden()
    type_text(bar, "abc")
    assert not bar.clear_button.isHidden()  # visible as soon as text exists
    bar.clear_button.click()
    assert bar.text() == ""
    assert bar.clear_button.isHidden()
    assert calls == [""]  # clear is immediate, not debounced
    spin(qapp, 0.25)
    assert calls == [""]  # and the typing debounce was cancelled


def test_clear_after_a_delivery_sends_one_empty_change(qapp):
    calls: list[str] = []
    bar = SearchBar(on_change=calls.append)
    type_text(bar, "abc")
    assert wait_until(qapp, lambda: calls)
    assert calls == ["abc"]
    bar.clear_button.click()
    assert calls == ["abc", ""]
    spin(qapp, 0.2)
    assert calls == ["abc", ""]


def test_empty_and_whitespace_queries_deliver_empty_text(qapp):
    calls: list[str] = []
    bar = SearchBar(on_change=calls.append)
    type_text(bar, "abc")
    assert wait_until(qapp, lambda: calls)
    bar.edit.clear()  # the user selected all and deleted
    assert wait_until(qapp, lambda: len(calls) == 2)
    assert calls == ["abc", ""]

    calls.clear()
    type_text(bar, "   ")
    assert wait_until(qapp, lambda: calls)
    assert calls == [""]


def test_programmatic_set_text_is_quiet_and_cannot_loop(qapp):
    calls: list[str] = []

    def on_change(text: str) -> None:
        calls.append(text)
        bar.set_text(text.upper())  # a page mirroring state: must stay quiet
        bar.clear()  # re-entrant write: must be ignored, not recurse

    bar = SearchBar(on_change=on_change)
    type_text(bar, "abc")
    assert wait_until(qapp, lambda: calls)
    spin(qapp, 0.25)
    assert calls == ["abc"]  # one delivery, no feedback loop
    assert bar.text() == ""

    # the guard releases: the field still reports the next real edit
    type_text(bar, "xyz")
    assert wait_until(qapp, lambda: len(calls) == 2)
    spin(qapp, 0.2)
    assert calls == ["abc", "xyz"]


def test_programmatic_notify_emits_once_and_stays_calm(qapp):
    calls: list[str] = []
    bar = SearchBar(on_change=calls.append)
    bar.set_text("  neha  ", notify=True)
    assert calls == ["neha"]
    bar.set_text("neha")  # a quiet mirror does not repeat the callback
    spin(qapp, 0.25)
    assert calls == ["neha"]


def test_unicode_typing_round_trips(qapp):
    calls: list[str] = []
    bar = SearchBar(on_change=calls.append)
    type_text(bar, "\u0915\u0939\u093e\u0901")
    assert wait_until(qapp, lambda: calls)
    assert calls == ["\u0915\u0939\u093e\u0901"]
    assert bar.query() == normalize("\u0915\u0939\u093e\u0901")


def test_accessible_names_and_focus(qapp):
    bar = SearchBar()
    assert bar.accessibleName() == "Search"
    assert bar.edit.accessibleName() == "Search"
    assert "Search" in bar.clear_button.accessibleName()
    assert bar.edit.focusPolicy() == Qt.FocusPolicy.StrongFocus
    assert bar.focusProxy() is bar.edit
    assert a11y.apply_names(bar) == []  # nothing unnamed shipped with the field

    custom = SearchBar(accessible_name="Filter projects")
    assert custom.edit.accessibleName() == "Filter projects"
    assert "Filter projects" in custom.clear_button.accessibleName()


def test_focus_paints_the_field_ring(qapp):
    bar = SearchBar()
    bar.show()
    qapp.processEvents()
    bar.edit.setFocus()
    qapp.processEvents()
    assert bar.property("focused") is True
    bar.edit.clearFocus()
    qapp.processEvents()
    assert bar.property("focused") is False
    bar.hide()


def test_field_renders_backdrop_glyph_and_text(qapp):
    bar = SearchBar()
    bar.resize(240, 40)
    bar.show()
    qapp.processEvents()
    image = QImage(bar.size(), QImage.Format.Format_ARGB32)
    image.fill(0)
    bar.render(image)
    opaque = sum(
        1
        for x in range(image.width())
        for y in range(image.height())
        if image.pixelColor(x, y).alpha() > 0
    )
    colours = {
        image.pixelColor(x, y).rgb()
        for x in range(0, image.width(), 4)
        for y in range(0, image.height(), 4)
    }
    assert opaque > image.width() * 4  # the field paints a surface, not blank
    assert len(colours) > 2  # surface + glyph/text antialiasing
    bar.hide()


# -- theming and no colour literals -----------------------------------------


def test_module_names_hud_roles_and_has_no_colour_literal():
    source = SOURCE.read_text()
    assert HEX.findall(source) == []
    assert "qss_colour(" in source and "hud_colour(" in source
    dark = hud_search.search_qss("dark")
    light = hud_search.search_qss("light")
    assert design.hud_role("cyan", "dark") in dark
    assert design.hud_role("cyan", "light") in light
    assert design.hud_role("cyan", "dark") not in light
    sizes = [int(px) for px in re.findall(r"font-size:\s*(\d+)px", dark)]
    assert sizes and min(sizes) >= 12  # the design type floor


def test_theme_switch_rebuilds_the_field_sheet(qapp):
    previous = design.active_theme()
    try:
        design.set_active("dark")
        bar = SearchBar()
        assert design.hud_role("cyan", "dark") in bar.styleSheet()
        design.set_active("light")
        bar.show()  # a live switch is picked up when the field becomes visible
        qapp.processEvents()
        assert design.hud_role("cyan", "light") in bar.styleSheet()
        assert design.hud_role("cyan", "dark") not in bar.styleSheet()
        bar.apply_theme("dark")
        assert design.hud_role("cyan", "dark") in bar.styleSheet()
        bar.hide()
    finally:
        design.set_active(previous)
