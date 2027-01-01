"""HUD foundation and the Command Center page (row 2483).

Headless (offscreen) checks for the three pieces of the lane:

* the palette lives in ``ui.design`` and no HUD module paints a literal;
* ``ui.hud`` widgets paint, animate only while visible, and stop for
  reduced motion;
* ``ui.hud_command`` renders an injected provider payload, shows one em dash
  when there is no data, and never calls the provider on the UI thread;
* the centre quote is the user's own words or nothing at all - never a canned
  assistant line (row 2499), and no HUD page invents persona copy;
* ``desktop_qt`` exposes the page as the first HUD section and keeps the old
  ``command`` page, with a registry that appends sibling HUD lanes when they
  are importable.
"""

import importlib.util
import os
import re
import sys
import time
import types

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("JARVIS_NO_QSETTINGS", "1")

import pytest

pytest.importorskip("PySide6")

from pathlib import Path  # noqa: E402

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QLineEdit, QWidget  # noqa: E402

from jarvis import desktop_qt, i18n  # noqa: E402
from jarvis.ui import a11y, design, hud, hud_command, hud_search  # noqa: E402
from jarvis.ui import palette as palette_mod  # noqa: E402
from qt_support import corner_lightness  # noqa: E402
from test_desktop_qt import qapp, pump, win  # noqa: E402,F401

UI = Path(__file__).resolve().parents[1] / "src" / "jarvis" / "ui"
HEX = re.compile(r"#[0-9a-fA-F]{3,8}\b")

PAYLOAD = {
    "health": 100,
    "health_state": "OPTIMAL",
    "memory": {"used_pct": 75, "vector_gb": 1.2, "facts": 1284},
    "cpu": {"now_pct": 30, "history": [20, 26, 22, 34, 30, 28, 31, 25, 30]},
    "core": {"online": True, "model": "Qwen4 · local", "latency_s": 0.6},
    "network": {"egress": "local only", "requests": None, "temperature_c": 42},
    "next_up": {"time": "09:41", "title": "Morning digest", "inbox": "clear"},
    "briefing": {
        "meetings": 0, "emails": 0, "tasks": 0, "reminders": 3,
        "meetings_note": "No upcoming", "emails_note": "Inbox clear",
        "tasks_note": "0 completed", "reminders_note": "Upcoming",
    },
    "telemetry": {
        "cpu": 30, "memory": 75, "network": None, "temperature": 42,
        "cpu_history": [20, 26, 22, 34, 30], "memory_history": [70, 72, 75],
        "network_history": [], "temperature_history": [40, 41, 42],
    },
    "user_text": "What is on my plate today?",
}


def make_page(provider=None):
    page = hud_command.build_dashboard_page(QWidget(), provider=provider)
    page.resize(1080, 680)
    return page


# -- row 2511: the name comes from config, the header never overlaps ----------


class _NameHost(QWidget):
    """A stand-in host: a config mapping and/or an injected name."""

    def __init__(self, name: str | None = None, cfg: dict | None = None):
        super().__init__()
        self.cfg = cfg or {}
        if name is not None:
            self.name = name


def _identity_page(name=None, cfg=None, provider=None):
    page = hud_command.build_dashboard_page(_NameHost(name=name, cfg=cfg), provider=provider)
    return page


def _rect(widget, root):
    """The widget's rect in ``root`` coordinates (Qt geometry is parent-relative)."""
    from PySide6.QtCore import QRect

    return QRect(widget.mapTo(root, widget.rect().topLeft()), widget.size())


def _settle(qapp, page, width, height=720):
    page.resize(width, height)
    page.show()
    pump(qapp, timeout_s=2.0)
    qapp.processEvents()


def _fits_or_elides(label) -> bool:
    """True when a one-line label paints all of its text; else it must end in '…'.

    Row 2514: the narrow layout may shorten a label, but never hide the cut:
    the painted string is either the whole ``text()`` or a prefix of it plus
    the ellipsis (the full string stays in ``text()``/tooltip).
    """
    full = label.text()
    shown = label.shown_text()
    if shown == full:
        return True
    assert shown.endswith("…"), (full, shown)
    assert full.startswith(shown[:-1]), (full, shown)
    return False


def test_the_brand_is_the_configured_app_name(qapp):
    """`app.name` in the window config is the brand; no product name is spelled."""
    page = _identity_page(cfg={"app": {"name": "Mira"}})
    assert page.agent_name == "Mira"
    assert page.brand.text() == "MIRA"
    page.deleteLater()


def test_an_injected_name_wins_over_the_config(qapp):
    page = _identity_page(name="Nova", cfg={"app": {"name": "Mira"}})
    assert page.brand.text() == "NOVA"
    page.deleteLater()


def test_a_page_without_a_host_uses_the_neutral_default(qapp):
    page = make_page()
    assert page.agent_name == hud.AGENT_NAME
    assert page.brand.text() == hud.AGENT_NAME.upper()
    # The wake subtitle is the shipped phrase, never a page-local literal.
    # Without a host the page uses the neutral default, never the shipped phrase.
    assert "AI ASSISTANT" in page.listening_sub.text()
    assert "HEY JARVIS" not in page.listening_sub.text()
    page.deleteLater()


def test_the_wake_subtitle_is_the_configured_name_in_name_mode(qapp):
    page = _identity_page(cfg={"app": {"name": "Mira"}, "wake": {"mode": "name"}})
    assert page.listening_sub.text() == 'WAKE WORD · "MIRA"'
    page.deleteLater()


def test_the_wake_subtitle_uses_the_configured_wake_word(qapp):
    """The acoustic phrase comes from the configured model, not a literal."""
    cfg = {
        "app": {"name": "Mira"},
        "wake": {"mode": "openwakeword", "wake_word": {"model": "hey_mira_v0.2"}},
    }
    page = _identity_page(cfg=cfg)
    assert page.listening_sub.text() == 'WAKE WORD · "HEY MIRA"'
    page.deleteLater()


def test_the_alternate_name_phrase_never_hides_the_primary_name(qapp):
    cfg = {
        "app": {"name": "Mira"},
        "wake": {"mode": "name", "name": {"alternate_wake_word": "hey jarvis"}},
    }
    page = _identity_page(cfg=cfg)
    assert page.listening_sub.text() == 'WAKE WORD · "MIRA"'
    page.deleteLater()


def test_push_to_talk_has_no_wake_word_and_says_so(qapp):
    page = _identity_page(cfg={"app": {"name": "Mira"}, "wake": {"mode": "push_to_talk"}})
    assert page.listening_sub.text() == "MIC · PUSH TO TALK"
    page.deleteLater()


def test_a_broken_config_never_breaks_the_page(qapp):
    class _Broken:
        def merged(self):
            raise RuntimeError("config on fire")

    page = hud_command.build_dashboard_page(_Broken(), provider=None)
    assert page.brand.text() == hud.AGENT_NAME.upper()
    page.deleteLater()


def test_set_agent_name_relabels_a_live_page(qapp):
    page = _identity_page(cfg={"app": {"name": "Mira"}, "wake": {"mode": "name"}})
    page.set_agent_name("Ada")
    assert page.brand.text() == "ADA"
    assert 'ADA' in page.listening_sub.text()
    page.deleteLater()


def test_no_hud_module_spells_the_product_name():
    """Row 2511: the name is data, so the lane modules must not carry it.

    ``JARVIS_<ENV>`` names (``JARVIS_MEMORY_DB``) are environment variables,
    not a brand, so they are not offenders. ``chat_dock.py`` and
    ``command_page.py`` belong to another lane and are listed, not asserted
    clean: this row may not edit them (their literals are reported instead).
    """
    banned = re.compile(r"JARVIS(?![_A-Z])")
    offenders = []
    for path in sorted(UI.glob("hud*.py")):
        for number, line in enumerate(path.read_text().splitlines(), 1):
            if banned.search(line):
                offenders.append(f"{path.name}:{number}: {line.strip()}")
    assert offenders == [], offenders

    other_lanes = {"chat_dock.py", "command_page.py"}
    for path in sorted(UI.glob("*.py")):
        if path.name in other_lanes or path.name.startswith("hud"):
            continue
        assert not banned.search(path.read_text()), path.name


def test_i18n_values_do_not_spell_the_product_name():
    from jarvis import i18n as i18n_mod

    banned = re.compile(r"JARVIS(?![_A-Z])")
    offenders = []
    for language, strings in i18n_mod.STRINGS.items():
        for key, value in strings.items():
            if banned.search(value):
                offenders.append(f"{language}:{key}={value}")
    for table in (i18n_mod._HUD_MEMORY_EN, i18n_mod._HUD_MEMORY_HI):
        for key, value in table.items():
            if banned.search(value):
                offenders.append(f"{key}={value}")
    assert offenders == [], offenders


@pytest.mark.parametrize("width", (835, 1016, 1176, 1440))
def test_header_columns_never_overlap(qapp, width):
    """Fixed columns: brand | search | status | spacer | clock, at any width.

    835 is the HUD page inside a 1440-wide window with the rail and the dock
    open - the width the screenshots are taken at, and the one that clipped.
    """
    page = make_page(provider=lambda: PAYLOAD)
    page.resize(width, 720)
    page.show()
    pump(qapp, timeout_s=1.0)
    assert pump(qapp, lambda: page.health_stat.value_text() == "100%", timeout_s=4.0)
    strip = page.header
    columns = {
        # The brand block is a column, not a label: in the narrow layout the
        # two lines fold into one and the labels swap, but the block's rect is
        # what must stay in its lane (row 2514).
        "brand": [page.header.brand_box],
        "search": [page.search_bar],
        "status": [page.pill],
        "clock": [page.header.clock_box],
    }
    rects = {}
    for name, widgets in columns.items():
        merged = _rect(widgets[0], page)
        for widget in widgets[1:]:
            merged = merged.united(_rect(widget, page))
        rects[name] = merged
        # Every column stays inside the strip it belongs to.
        assert strip.rect().contains(merged.translated(-strip.mapTo(page, strip.rect().topLeft()))), (
            name, merged, strip.geometry(),
        )
    order = ("brand", "search", "status", "clock")
    for left, right in zip(order, order[1:]):
        assert rects[left].right() < rects[right].left(), (left, right, rects[left], rects[right])
    # The action area is never narrower than the field's own floor.
    assert page.search_bar.width() >= hud_search.MIN_WIDTH
    page.hide()
    page.deleteLater()


def test_a_narrow_window_keeps_the_page_inside_its_minimum(qapp):
    """The strip must not push the page wider than a 1280-wide window allows."""
    page = make_page(provider=lambda: {})
    assert page.minimumSizeHint().width() <= 1016
    page.deleteLater()


def test_a_degenerate_width_still_never_overlaps(qapp):
    """Even dragged below the page minimum, the columns stay in their lanes."""
    page = make_page(provider=lambda: {})
    page.resize(420, 600)
    page.show()
    pump(qapp, timeout_s=1.0)
    header = page.header
    rects = [
        _rect(w, header)
        for w in (header.brand_box, page.search_bar, page.pill, header.clock_box)
    ]
    for index, rect in enumerate(rects):
        assert rect.left() >= 0 and rect.right() <= header.width(), (index, rect)
        for other in rects[index + 1:]:
            assert not rect.intersects(other), (rect, other)
    page.hide()
    page.deleteLater()


def test_a_long_status_elides_with_an_ellipsis_instead_of_clipping(qapp):
    page = make_page(provider=lambda: PAYLOAD)
    _settle(qapp, page, 700)
    assert pump(qapp, lambda: page.core_stat.value_text() == "ONLINE", timeout_s=4.0)
    full = page.pill.text()
    assert full == "● AI CORE ONLINE · ALL SYSTEMS NOMINAL"  # what a11y/hover gets
    shown = page.pill.shown_text()
    assert shown.endswith("…"), shown
    assert shown != full and full.startswith(shown[:-1])
    assert page.pill.toolTip() == full and page.pill.accessibleName() == full
    # The elided status never reaches the clock's column.
    assert _rect(page.pill, page).right() < _rect(page.clock, page).left()
    page.hide()
    page.deleteLater()


def test_the_status_is_not_elided_when_it_fits(qapp):
    page = make_page(provider=lambda: PAYLOAD)
    _settle(qapp, page, 1440)
    assert pump(qapp, lambda: page.core_stat.value_text() == "ONLINE", timeout_s=4.0)
    assert page.pill.shown_text() == page.pill.text()
    page.hide()
    page.deleteLater()


@pytest.mark.parametrize("width", (1016, 1176, 1440))
def test_briefing_tiles_keep_their_captions_and_a_minimum_width(qapp, width):
    page = make_page(provider=lambda: PAYLOAD)
    _settle(qapp, page, width)
    assert pump(qapp, lambda: page.briefing["reminders"].value_text() == "3", timeout_s=4.0)
    for key, caption in (
        ("meetings", "MEETINGS"), ("emails", "EMAILS"),
        ("tasks", "TASKS"), ("reminders", "REMINDERS"),
    ):
        stat = page.briefing[key]
        assert stat.caption_label.text() == caption
        assert stat.caption_label.shown_text() == caption  # nothing chopped
        assert page.briefing_cells[key].width() >= hud_command.BRIEFING_CELL_MIN
    # The two cards share the row without either one spilling out of the page.
    for key, cell in page.briefing_cells.items():
        assert _rect(cell, page).right() <= page.width(), key
    page.hide()
    page.deleteLater()


# -- row 2514: the narrow page keeps every label whole ------------------------

TELEMETRY_WORDS = {
    "cpu": ("CPU", "CPU"),
    "memory": ("MEMORY", "MEM"),
    "network": ("NETWORK", "NET"),
    "temperature": ("TEMP", "TEMP"),
}


@pytest.mark.parametrize("width", (835, 1016, 1176, 1440))
@pytest.mark.parametrize("theme", ("dark", "light"))
def test_the_brand_block_fits_at_every_width_in_both_themes(qapp, width, theme):
    """Two lines when both fit; one line otherwise - never a bare cut.

    835 px is the Command Center in the docked 1440 window; that is where the
    evidence screenshot showed ``OS / COMMAND CE…``. Both themes must fit the
    same way because the block is measured from its own fonts, not from a
    dark-only width guess.
    """
    page = _identity_page(cfg={"app": {"name": "Mira"}})
    page.apply_theme(theme)
    _settle(qapp, page, width)
    assert page.brand.text() == "MIRA"
    assert page.header.brand_box.width() >= 1
    if page.header.width() < hud_command.NARROW_WIDTH:
        assert page.brand_line.isVisible()
        assert not page.brand.isVisible() and not page.brand_sub.isVisible()
        assert page.brand_line.shown_text() == "MIRA · OS / COMMAND CENTER"
        # The one-liner gets the room it needs, so nothing is elided here.
        assert page.brand_line.width() >= page.brand_line.sizeHint().width()
        assert _fits_or_elides(page.brand_line)
    else:
        assert page.brand.isVisible() and page.brand_sub.isVisible()
        assert page.brand.shown_text() == "MIRA"
        assert page.brand_sub.shown_text() == "OS / COMMAND CENTER"
        # Both stacked lines fit the column the strip lends the brand.
        assert page.header.brand_box.width() >= page.brand_sub.sizeHint().width()
        assert _fits_or_elides(page.brand) and _fits_or_elides(page.brand_sub)
    page.hide()
    page.deleteLater()


@pytest.mark.parametrize("width", (835, 1016, 1176, 1440))
def test_narrow_labels_are_whole_or_end_with_an_ellipsis(qapp, width):
    """Every one-line label on the page is painted whole or elided with '…'."""
    page = make_page(provider=lambda: PAYLOAD)
    _settle(qapp, page, width)
    assert pump(qapp, lambda: page.health_stat.value_text() == "100%", timeout_s=4.0)
    labels = [page.pill, page.clock_date, page.briefing_kicker,
              page.telemetry_kicker, page.briefing_link]
    if page.brand_line.isVisible():
        labels.append(page.brand_line)
    else:
        labels.extend([page.brand, page.brand_sub])
    if page.updated.isVisible():
        labels.append(page.updated)
    for label in labels:
        if isinstance(label, hud.ElidedLabel):
            _fits_or_elides(label)
        else:  # a plain label must be wide enough for its words
            advance = label.fontMetrics().horizontalAdvance(label.text())
            assert label.width() >= advance, (label.objectName(), label.text(), label.width(), advance)
    # The section titles never give up their words at the tested widths.
    assert page.telemetry_kicker.shown_text() == "LIVE INTELLIGENCE"
    assert page.briefing_kicker.shown_text() == "TODAY’S BRIEFING"
    page.hide()
    page.deleteLater()


@pytest.mark.parametrize("width", (835, 1016, 1176, 1440))
def test_telemetry_labels_keep_their_word_or_the_short_form_on_hover(qapp, width):
    """MEMORY/NETWORK fit, or MEM/NET stand in with the full word on hover."""
    page = make_page(provider=lambda: PAYLOAD)
    _settle(qapp, page, width)
    assert pump(qapp, lambda: page.health_stat.value_text() == "100%", timeout_s=4.0)
    for key, (full, short) in TELEMETRY_WORDS.items():
        label = page.telemetry[key].caption_label
        assert label.toolTip() == full
        assert label.accessibleName() == full
        assert label.text() in (full, short), (key, label.text())
        assert label.shown_text() in (full, short), (key, label.shown_text())
        if label.shown_text() != full:
            assert label.shown_text() == short, (key, label.shown_text())
            assert _fits_or_elides(label)  # the short form itself is whole
    # The two secondary captions are the ones that may shorten; CPU/TEMP fit.
    assert page.telemetry["cpu"].caption_label.shown_text() == "CPU"
    assert page.telemetry["temperature"].caption_label.shown_text() == "TEMP"
    page.hide()
    page.deleteLater()


def test_telemetry_values_never_clip(qapp):
    """A value too wide for its tile elides with '…' instead of being cut."""
    page = make_page(
        provider=lambda: dict(
            PAYLOAD,
            telemetry={**PAYLOAD["telemetry"], "network": 42},
        )
    )
    _settle(qapp, page, 835)
    assert pump(qapp, lambda: page.health_stat.value_text() == "100%", timeout_s=4.0)
    assert page.telemetry["network"].value_text() == "42"
    for key in ("cpu", "memory", "temperature"):
        value = page.telemetry[key].value_label
        assert value.shown_text() == value.text(), (key, value.shown_text())
    network = page.telemetry["network"].value_label
    network.setText("12,345")
    qapp.processEvents()
    shown = network.shown_text()
    assert shown.endswith("…"), shown  # the tile is 48 px wide at 835
    assert network.width() >= network.fontMetrics().horizontalAdvance(shown) - 2
    assert network.toolTip() == "12,345"  # the whole value survives on hover
    page.hide()
    page.deleteLater()


@pytest.mark.parametrize("width,shown", ((835, False), (1016, True), (1176, True), (1440, True)))
def test_freshness_yields_before_the_live_intelligence_title(qapp, width, shown):
    """Below 900 px 'UPDATED JUST NOW' steps out; the title keeps its words."""
    page = make_page(provider=lambda: PAYLOAD)
    _settle(qapp, page, width)
    assert pump(qapp, lambda: page.health_stat.value_text() == "100%", timeout_s=4.0)
    assert page.updated.isVisible() is shown
    assert page.telemetry_kicker.shown_text() == "LIVE INTELLIGENCE"
    if shown:
        assert page.updated.shown_text() == "● UPDATED JUST NOW"
    page.hide()
    page.deleteLater()


@pytest.mark.parametrize("width", (835, 1016, 1176, 1440))
def test_briefing_header_keeps_the_title_and_view_all(qapp, width):
    """Both briefing header labels are whole, in their own lanes."""
    page = make_page(provider=lambda: PAYLOAD)
    _settle(qapp, page, width)
    assert page.briefing_kicker.shown_text() == "TODAY’S BRIEFING"
    assert page.briefing_link.text() == "VIEW ALL ›"
    advance = page.briefing_link.fontMetrics().horizontalAdvance(page.briefing_link.text())
    assert page.briefing_link.width() >= advance
    assert _rect(page.briefing_kicker, page).right() < _rect(page.briefing_link, page).left()
    page.hide()
    page.deleteLater()


def test_the_briefing_title_elides_instead_of_crowding_view_all(qapp):
    """A longer title shortens with '…'; 'VIEW ALL ›' keeps every glyph."""
    page = make_page(provider=lambda: PAYLOAD)
    _settle(qapp, page, 835)
    title = "TODAY’S BRIEFING ACROSS EVERY TEAM AND EVERY PROJECT"
    page.briefing_kicker.setText(title)
    qapp.processEvents()
    shown = page.briefing_kicker.shown_text()
    assert shown.endswith("…") and shown != title
    assert page.briefing_kicker.text() == title  # a11y and hover keep the whole line
    assert page.briefing_kicker.toolTip() == title
    assert page.briefing_link.text() == "VIEW ALL ›"
    advance = page.briefing_link.fontMetrics().horizontalAdvance("VIEW ALL ›")
    assert page.briefing_link.width() >= advance
    page.hide()
    page.deleteLater()


def test_the_search_placeholder_is_never_clipped(qapp):
    page = make_page(provider=lambda: {})
    _settle(qapp, page, 1016)
    edit = page.search_bar.edit
    assert edit.placeholderText() == "Search tiles or commands…"
    # The field gets its floor, so Qt has room for the whole placeholder: the
    # input is at least as wide as the sentence it invites (row 2511).
    assert page.search_bar.width() >= hud_search.MIN_WIDTH
    assert edit.width() >= edit.fontMetrics().horizontalAdvance(edit.placeholderText())
    page.hide()
    page.deleteLater()



# -- palette -----------------------------------------------------------------


def test_no_hud_module_contains_a_colour_literal():
    for name in ("hud.py", "hud_command.py"):
        offenders = [
            f"{name}:{number}: {line.strip()}"
            for number, line in enumerate((UI / name).read_text().splitlines(), 1)
            if HEX.search(line)
        ]
        assert offenders == []


def test_hud_qss_is_built_from_the_palette():
    sheet = hud.hud_qss()
    assert design.HUD["cyan"] in sheet
    assert hud.qss_colour("line") in sheet
    assert "{" in sheet and sheet.count("{") == sheet.count("}")
    assert not re.search(r"\{[A-Z_]+\}", sheet)
    # every size respects the app's 12 px floor
    assert min(int(px) for px in re.findall(r"font-size:\s*(\d+)px", sheet)) >= 12


class _Host(QWidget):
    """A window stub with the resolved theme name ``desktop_qt`` keeps."""

    def __init__(self, theme: str):
        super().__init__()
        self._theme_name = theme


def test_page_paints_and_styles_from_its_own_theme(qapp):
    """A page switched to light must not keep the navy backdrop (row 2507)."""
    previous = design.active_theme()
    try:
        design.set_active("dark")
        page = make_page(provider=lambda: {})
        page.show()
        pump(qapp)
        page.apply_theme("dark")
        dark = corner_lightness(page)
        assert design.HUD["cyan"] in page.styleSheet()
        assert design.HUD["cyan"] in page.search_bar.styleSheet()
        assert design.HUD_LIGHT["cyan"] not in page.styleSheet()
        page.apply_theme("light")
        light = corner_lightness(page)
        assert dark < 60.0, dark
        assert light > 180.0, light
        assert light - dark > 100.0, (dark, light)
        assert design.HUD_LIGHT["cyan"] in page.styleSheet()
        assert design.HUD_LIGHT["cyan"] in page.search_bar.styleSheet()
        assert design.HUD["cyan"] not in page.styleSheet()
        assert not getattr(page, "_paint_errors", set())
        page.hide()
        page.deleteLater()
    finally:
        design.set_active(previous)


def test_show_follows_the_window_theme_switch(qapp):
    previous = design.active_theme()
    host = _Host("dark")
    try:
        design.set_active("dark")
        page = hud_command.build_dashboard_page(host, provider=lambda: {})
        page.resize(1080, 680)
        page.show()
        pump(qapp)
        assert design.HUD["cyan"] in page.styleSheet()
        assert corner_lightness(page) < 60.0
        host._theme_name = "light"
        page.hide()
        page.show()
        pump(qapp)
        assert design.HUD_LIGHT["cyan"] in page.styleSheet()
        assert design.HUD["cyan"] not in page.styleSheet()
        assert corner_lightness(page) > 180.0
        page.hide()
        page.deleteLater()
    finally:
        design.set_active(previous)


# -- widgets -----------------------------------------------------------------


def test_hud_widgets_paint_offscreen(qapp):
    card = hud.HudCard()
    card.resize(240, 140)
    card.show()
    orb = hud.HudOrb(240)
    orb.resize(240, 240)
    orb.show()
    wave = hud.HudWave(12)
    wave.show()
    spark = hud.HudSparkline([1, 4, 2, 6, 3])
    spark.resize(200, 42)
    spark.show()
    meter = hud.HudMeter()
    meter.set_fraction(0.5)
    meter.show()
    pump(qapp)
    for widget in (card, orb, wave, spark, meter):
        image = widget.grab().toImage()
        assert not image.isNull() and image.width() > 0, type(widget).__name__
        assert not getattr(widget, "_paint_errors", set()), (type(widget).__name__, widget._paint_errors)
    assert spark.values() == (1.0, 4.0, 2.0, 6.0, 3.0)
    assert meter.fraction() == 0.5
    for widget in (card, orb, wave, spark, meter):
        widget.deleteLater()


def test_orb_animates_only_while_visible_and_with_motion(qapp):
    orb = hud.HudOrb(200)
    assert orb.timer().interval() == hud.FRAME_MS
    assert not orb.is_animating()  # never started while hidden
    orb.show()
    pump(qapp)
    assert orb.is_animating()
    before = orb._angle
    orb._advance()
    assert orb._angle != before
    orb.set_reduced_motion(True)
    assert not orb.is_animating()
    orb.set_reduced_motion(False)
    assert orb.is_animating()
    orb.hide()
    pump(qapp)
    assert not orb.is_animating()
    orb.deleteLater()


def test_wave_animates_only_while_visible_and_active(qapp):
    wave = hud.HudWave(8)
    wave.show()
    pump(qapp)
    assert wave.is_animating()
    wave.set_active(False)
    assert not wave.is_animating()
    wave.set_active(True)
    assert wave.is_animating()
    wave.set_reduced_motion(True)
    assert not wave.is_animating()
    wave.set_reduced_motion(False)
    wave.hide()
    pump(qapp)
    assert not wave.is_animating()
    wave.deleteLater()


def test_stat_holds_caption_value_and_detail():
    stat = hud.HudStat("CPU", "30%", "now")
    assert stat.caption_text() == "CPU"
    assert stat.value_text() == "30%"
    assert stat.detail_text() == "now"
    stat.set_value("—")
    stat.set_detail("")
    assert stat.value_text() == hud.DASH
    assert stat.detail_label.isVisible() is False or stat.detail_label.isHidden()


# -- payload mapping ---------------------------------------------------------


def test_overview_payload_maps_the_collectors():
    overview = {
        "status": {"llm": {"profile": "splash", "model": "qwen4"}},
        "memory": {"facts": 42, "chunks": 900, "error": None},
        "reminders": {"pending": 2, "error": None},
        "calendar": {
            "today_count": 1,
            "events": [{"start": "2026-12-19T10:30:00+05:30", "title": "Standup"}],
            "error": None,
        },
        "media": {"error": None},
        "browser": {"error": None},
    }
    payload = hud_command.payload_from_overview(overview, {"cpu": 0.3, "mem": 0.5})
    assert payload["health"] == 100 and payload["health_state"] == "OPTIMAL"
    assert payload["memory"]["used_pct"] == 50.0
    assert payload["memory"]["facts"] == 42
    assert payload["network"]["egress"] is None  # not read, so never shown as "local only"
    assert payload["cpu"]["now_pct"] == 30.0
    assert payload["cpu"]["history"] == [30.0]
    assert payload["core"]["online"] is True
    assert payload["next_up"] == {"time": "10:30", "title": "Standup", "inbox": hud.DASH}
    assert payload["briefing"]["reminders"] == 2
    assert payload["telemetry"]["cpu"] == 30.0


def test_overview_payload_counts_a_broken_collector_as_degraded():
    payload = hud_command.payload_from_overview({"memory": {"error": "missing"}}, {})
    assert payload["health"] == 80
    assert payload["health_state"] == "DEGRADED"
    assert payload["core"]["online"] is None
    assert payload["memory"]["facts"] is None


def test_overview_payload_reads_counts_and_telemetry_when_present():
    """Row 2496: emails/tasks/network/temperature are used when already collected."""
    overview = {
        "emails": {"unread": 4},
        "tasks": 6,  # a bare number is accepted too, not only a collector dict
        "reminders": {"pending": 0},
        "calendar": {"today_count": 0, "events": []},
    }
    system = {"cpu": 0.1, "mem": 0.2, "network": {"requests": 12}, "temperature_c": 51}
    payload = hud_command.payload_from_overview(overview, system)
    assert payload["briefing"]["emails"] == 4
    assert payload["briefing"]["emails_note"] == "Unread"
    assert payload["briefing"]["tasks"] == 6
    assert payload["briefing"]["tasks_note"] == "Open"
    assert payload["network"]["requests"] == 12
    assert payload["network"]["temperature_c"] == 51
    assert payload["telemetry"]["network"] == 12
    assert payload["telemetry"]["temperature"] == 51
    assert payload["next_up"]["inbox"] == 4


def test_overview_payload_keeps_dashes_when_counts_and_telemetry_are_absent():
    payload = hud_command.payload_from_overview({"reminders": {"pending": 1}}, {"cpu": 0.1})
    assert payload["briefing"]["emails"] is None and payload["briefing"]["tasks"] is None
    assert payload["briefing"]["emails_note"] == hud.DASH
    assert payload["briefing"]["tasks_note"] == hud.DASH
    assert payload["network"]["requests"] is None
    assert payload["network"]["temperature_c"] is None
    assert payload["telemetry"]["network"] is None
    assert payload["telemetry"]["temperature"] is None
    assert payload["next_up"]["inbox"] == hud.DASH


# -- the quote row is the user's words (row 2499) ----------------------------


def test_payload_carries_the_user_text_and_no_canned_quote():
    payload = hud_command.payload_from_overview({"user_text": "  check   the deploy  "})
    assert payload["user_text"] == "check the deploy"
    assert "quote" not in payload  # the old invented line is gone, key and all


def test_payload_user_text_is_capped_and_only_strings_count():
    long_text = "a" * 400
    capped = hud_command.payload_from_overview({}, user_text=long_text)["user_text"]
    assert capped == "a" * hud_command.USER_TEXT_LIMIT
    assert hud_command.USER_TEXT_LIMIT == 160
    # only something the user actually said renders; nothing gets str()-ed in
    assert hud_command._user_text(12345) == ""
    assert hud_command._user_text({"text": "hi"}) == ""
    assert hud_command.payload_from_overview({"user_text": None})["user_text"] == ""
    assert hud_command.payload_from_overview({})["user_text"] == ""
    # an explicit argument wins over the overview lane
    both = hud_command.payload_from_overview({"user_text": "old"}, user_text="new")
    assert both["user_text"] == "new"


def test_quote_row_is_hidden_when_the_user_said_nothing(qapp):
    page = make_page(provider=None)
    page.show()
    pump(qapp)
    assert page.quote.text() == ""
    assert page.quote.isHidden()  # an empty row, not an invented one
    page.hide()
    page.deleteLater()


def test_quote_row_shows_the_exact_words_trimmed(qapp):
    said = "  kal   subah 9 baje   standup hai  "
    page = make_page(provider=None)
    page.show()
    pump(qapp)
    page.apply_payload({**PAYLOAD, "user_text": said})
    pump(qapp)
    assert page.quote.text() == "“kal subah 9 baje standup hai”"
    assert not page.quote.isHidden()
    # a later turn with nothing said clears the row again
    page.apply_payload({**PAYLOAD, "user_text": ""})
    pump(qapp)
    assert page.quote.text() == "" and page.quote.isHidden()
    page.hide()
    page.deleteLater()


def test_quote_row_shows_hinglish_and_unicode_unchanged(qapp):
    said = "कल सुबह 9 बजे standup है — मीटिंग लिंक भेज दो 🙏"
    page = make_page(provider=None)
    page.show()
    pump(qapp)
    page.apply_payload({**PAYLOAD, "user_text": said})
    pump(qapp)
    assert page.quote.text() == f"“{said}”"
    assert not page.quote.isHidden()
    page.hide()
    page.deleteLater()


def test_quote_row_never_runs_past_160_characters(qapp):
    said = "यह एक लंबा वाक्य है " * 40
    page = make_page(provider=None)
    page.show()
    pump(qapp)
    page.apply_payload({**PAYLOAD, "user_text": said})
    pump(qapp)
    shown = page.quote.text()
    assert shown.startswith("“") and shown.endswith("”")
    assert len(shown[1:-1]) == hud_command.USER_TEXT_LIMIT
    page.hide()
    page.deleteLater()


def test_an_injected_last_user_message_fills_the_quote(qapp):
    said = "remind me to call Amma at 7"
    page = hud_command.build_dashboard_page(
        QWidget(),
        provider=lambda: {k: v for k, v in PAYLOAD.items() if k != "user_text"},
        last_user_message=lambda: said,
    )
    page.resize(1080, 680)
    page.show()
    assert pump(qapp, lambda: page.quote.text() == f"“{said}”", timeout_s=4.0)
    page.hide()
    page.deleteLater()


def test_the_windows_last_question_is_read_lazily(qapp):
    window = QWidget()
    window._last_user_text = "open the calendar"
    page = hud_command.build_dashboard_page(
        window, provider=lambda: {k: v for k, v in PAYLOAD.items() if k != "user_text"}
    )
    page.resize(1080, 680)
    page.show()
    assert pump(qapp, lambda: page.quote.text() == "“open the calendar”", timeout_s=4.0)
    window._last_user_text = "and add a standup at 9"
    page.refresh()
    assert pump(
        qapp, lambda: page.quote.text() == "“and add a standup at 9”", timeout_s=4.0
    )
    page.hide()
    page.deleteLater()


def test_a_raising_last_user_message_hides_the_row_instead_of_breaking(qapp):
    def boom():
        raise RuntimeError("no conversation store")

    page = hud_command.build_dashboard_page(
        QWidget(),
        provider=lambda: {k: v for k, v in PAYLOAD.items() if k != "user_text"},
        last_user_message=boom,
    )
    page.resize(1080, 680)
    page.show()
    assert pump(qapp, lambda: page.health_stat.value_text() == "100%", timeout_s=4.0)
    assert page.quote.text() == "" and page.quote.isHidden()
    page.hide()
    page.deleteLater()


def test_the_canned_assistant_quote_is_gone_from_every_hud_page():
    """Row 2499: no HUD page may put words in the assistant's mouth."""
    phrases = ("No tracked action items", "deep work or planning", "good time for")
    for path in sorted(UI.glob("*.py")):
        text = path.read_text()
        for phrase in phrases:
            assert phrase not in text, f"{path.name} still carries {phrase!r}"


def test_the_sibling_hud_pages_keep_plain_empty_states():
    """Row 2499 audit: the other lanes describe absence, they do not chat."""
    expected = {
        "hud_projects_team.py": "No agents reported.",
        "hud_workspace.py": "No tasks today.",
        "hud_memory.py": "hud.memory.empty_title",
        "hud_calendar.py": "hudcal.empty_today",
        "hud_jobs.py": "hudjobs.empty_jobs",
    }
    for name, marker in expected.items():
        text = (UI / name).read_text()
        assert marker in text, name
        lowered = text.lower()
        for voice in ("i can ", "i'll ", "let's ", "you could ", "feel free"):
            assert voice not in lowered, f"{name}: {voice!r}"


# -- the page ----------------------------------------------------------------


def test_page_renders_a_fake_provider_offscreen(qapp):
    page = make_page(provider=lambda: PAYLOAD)
    callbacks = []
    # Keep a reference: PySide6 does not own a lambda connected to a signal, so
    # an anonymous one can be collected and silently disconnected (flaky test).
    callback = lambda _payload: callbacks.append(True)  # noqa: E731
    page._signals.ready.connect(callback)
    page.show()
    # Wait for both slots: the page's and this test's ride separate queued
    # events, so a predicate on the value alone can return before this one runs.
    assert pump(
        qapp,
        lambda: callbacks and page.health_stat.value_text() == "100%",
        timeout_s=4.0,
    )
    assert callbacks, "the payload never crossed the thread hop"
    # left
    assert page.health_stat.value_text() == "100%"
    assert page.health_state.text() == "● OPTIMAL"
    assert page.health_meter.fraction() == 1.0
    assert page.memory_used.value_text() == "75%"
    assert page.memory_index.value_text() == "1.2 GB"
    assert page.memory_facts.value_text() == "1,284"
    assert page.cpu_now.value_text() == "30%"
    assert page.cpu_spark.values() == (20.0, 26.0, 22.0, 34.0, 30.0, 28.0, 31.0, 25.0, 30.0)
    # centre + top
    assert page.core_stat.value_text() == "ONLINE"
    assert page.pill.text() == "● AI CORE ONLINE · ALL SYSTEMS NOMINAL"
    assert page.listening_label.text() == "TAP THE MIC AND SPEAK"
    assert re.fullmatch(r"\d{2}:\d{2}", page.clock.text())
    assert page.quote.text() == "“What is on my plate today?”"
    assert not page.quote.isHidden()
    # right
    assert page.core_model.value_text() == "Qwen4 · local"
    assert page.core_latency.value_text() == "0.6 s"
    assert page.net_egress.value_text() == "local only"
    assert page.net_egress.value_label.property("tone") == "ok"
    # No request count in this payload: the tile is hidden, never a dash.
    assert page.net_requests.value_text() == ""
    assert not page.net_requests.isVisible()
    assert page.next_time.value_text() == "09:41"
    assert page.net_temp.value_text() == "42°"
    assert page.next_time.value_text() == "09:41"
    assert page.next_title.value_text() == "Morning digest"
    # bottom
    assert {key: stat.value_text() for key, stat in page.briefing.items()} == {
        "meetings": "0", "emails": "0", "tasks": "0", "reminders": "3",
    }
    assert page.briefing["meetings"].detail_text() == "No upcoming"
    assert {key: stat.value_text() for key, stat in page.telemetry.items()} == {
        "cpu": "30%", "memory": "75%", "network": "", "temperature": "42°",
    }
    assert page.telemetry_sparks["cpu"].values() == (20.0, 26.0, 22.0, 34.0, 30.0)
    assert page.telemetry_sparks["network"].values() == ()
    assert page.telemetry["network"].value_text() == ""
    assert not page.telemetry_cells["network"].isVisible()
    assert page.updated.text() == "● UPDATED JUST NOW"
    page.hide()
    page.deleteLater()


def test_no_provider_renders_no_dashes_and_an_empty_state(qapp):
    """Row 2600: missing sources hide the tile and say why, they never fake a value."""
    page = make_page(provider=None)
    assert page.provider() is None
    page.show()
    pump(qapp)
    assert page.health_stat.isVisible() is False
    assert page.health_state.text() == "● NO DATA"
    assert page.memory_used.value_text() == ""
    assert page.memory_facts.value_text() == ""
    assert page.cpu_now.value_text() == ""
    assert page.core_stat.isVisible() is False
    assert "NO DATA" in page.pill.text()
    # Missing rows are hidden; the hidden text is not rendered.
    assert not page.net_egress.isVisible()
    assert page.next_time.value_text() == "" or page.next_time.isHidden()
    assert not page.next_title.isVisible()
    assert all(stat.value_text() == "" or stat.isHidden() for stat in page.briefing.values())
    assert all(stat.value_text() == "" or stat.isHidden() for stat in page.telemetry.values())
    assert "NO SOURCES ON THIS MAC" in page.briefing_kicker.text()
    assert "NO SOURCES ON THIS MAC" in page.telemetry_kicker.text()
    page.hide()
    page.deleteLater()


def test_a_raising_provider_fails_softly(qapp):
    def boom():
        raise RuntimeError("collector exploded")

    page = make_page(provider=boom)
    page.show()
    assert pump(qapp, lambda: "UNAVAILABLE" in page.updated.text(), timeout_s=4.0)
    assert page.quick_error.isVisible()
    assert "collector exploded" in page.quick_error.text()
    assert page.retry_button.isVisible()
    assert page.health_stat.isVisible() is False
    assert page.core_stat.isVisible() is False
    page.hide()
    page.deleteLater()


def test_refresh_never_blocks_the_ui_thread(qapp):
    def slow():
        time.sleep(0.4)
        return dict(PAYLOAD)

    started = time.monotonic()
    page = make_page(provider=slow)
    page.show()
    elapsed = time.monotonic() - started
    assert elapsed < 0.25, f"the provider ran on the UI thread ({elapsed:.2f}s)"
    assert page.health_stat.isVisible() is False  # nothing yet, no freeze
    assert page.health_state.text() == "● NO DATA"
    assert pump(qapp, lambda: page.health_stat.value_text() == "100%", timeout_s=5.0)
    page.hide()
    page.deleteLater()


def test_timers_stop_when_the_page_is_hidden(qapp):
    page = make_page(provider=lambda: PAYLOAD)
    page.show()
    pump(qapp)
    assert page._refresh_timer.isActive() and page._clock_timer.isActive()
    assert page.orb.is_animating() and page.wave.is_animating()
    page.hide()
    pump(qapp)
    assert not page._refresh_timer.isActive() and not page._clock_timer.isActive()
    assert not page.orb.is_animating()
    page.deleteLater()


def test_reduced_motion_reaches_every_animated_piece(qapp):
    page = make_page(provider=lambda: PAYLOAD)
    page.show()
    pump(qapp)
    page.set_reduced_motion(True)
    assert not page.orb.is_animating()
    assert not page.wave.is_animating()
    assert not page.core_wave.is_animating()
    page.set_reduced_motion(False)
    assert page.orb.is_animating()
    page.hide()
    page.deleteLater()


# -- search (row 2505) -------------------------------------------------------


def _all_cells(page):
    return [*page.briefing_cells.values(), *page.telemetry_cells.values()]


def test_search_filters_tiles_by_label_and_clear_restores(qapp):
    page = make_page(provider=None)
    page.apply_payload(PAYLOAD)
    page.search_bar.set_text("cpu", notify=True)
    qapp.processEvents()

    assert not page.telemetry_cells["cpu"].isHidden()
    assert page.briefing_cells["meetings"].isHidden()
    assert page.telemetry_cells["memory"].isHidden()
    assert page.search_empty.isHidden()
    assert page.search_query() == "cpu"

    page.search_bar.set_text("zzzznotthere", notify=True)
    qapp.processEvents()
    assert all(frame.isHidden() for frame in _all_cells(page))
    assert not page.search_empty.isHidden()
    assert page.search_empty.text() == "No tiles match."

    page.search_bar.clear()
    qapp.processEvents()
    assert not any(frame.isHidden() for frame in _all_cells(page))
    assert page.search_empty.isHidden()
    page.deleteLater()


class _OpenerWindow(QWidget):
    """A host with an explicit palette opener (the documented seam)."""

    def __init__(self) -> None:
        super().__init__()
        self.queries: list[str] = []

    def open_command_palette(self, text: str) -> bool:
        self.queries.append(text)
        return True


class _PaletteStub:
    def __init__(self) -> None:
        self.search = QLineEdit()


class _ControllerStub:
    def __init__(self) -> None:
        self._palette = _PaletteStub()
        self.opened = 0

    @property
    def palette(self) -> _PaletteStub:
        return self._palette

    def open(self) -> None:
        self.opened += 1


class _ControllerWindow(QWidget):
    """The desktop window's shape: the Cmd+K handle behind ``palette_controller()``."""

    def __init__(self) -> None:
        super().__init__()
        self.controller = _ControllerStub()

    def palette_controller(self) -> _ControllerStub:
        return self.controller


def test_enter_forwards_the_typed_text_to_a_window_palette_opener(qapp):
    window = _OpenerWindow()
    provider_calls: list[bool] = []
    page = hud_command.build_dashboard_page(
        window, provider=lambda: provider_calls.append(True) or PAYLOAD
    )
    page.resize(1080, 680)
    page.apply_payload(PAYLOAD)

    page.search_bar.set_text("cpu", notify=True)
    qapp.processEvents()
    assert not any(frame.isHidden() for frame in _all_cells(page))  # the palette owns it

    QTest.keyClick(page.search_bar.edit, Qt.Key.Key_Return)
    qapp.processEvents()
    assert window.queries == ["cpu"]
    assert provider_calls == []  # forwarding never refreshes the page
    page.deleteLater()


def test_enter_uses_the_windows_existing_cmd_k_palette_controller(qapp):
    window = _ControllerWindow()
    page = hud_command.build_dashboard_page(window, provider=None)
    page.resize(1080, 680)
    page.apply_payload(PAYLOAD)

    page.search_bar.set_text("memory", notify=True)
    QTest.keyClick(page.search_bar.edit, Qt.Key.Key_Return)
    qapp.processEvents()
    assert window.controller.opened == 1
    assert window.controller.palette.search.text() == "memory"
    assert not any(frame.isHidden() for frame in _all_cells(page))
    page.deleteLater()


def test_without_a_palette_the_field_filters_and_enter_never_raises(qapp):
    page = make_page(provider=None)
    page.apply_payload(PAYLOAD)
    assert page._palette_opener() is None

    page.search_bar.set_text("network", notify=True)
    QTest.keyClick(page.search_bar.edit, Qt.Key.Key_Return)
    qapp.processEvents()
    assert not page.telemetry_cells["network"].isHidden()
    assert page.briefing_cells["tasks"].isHidden()
    assert page.search_empty.isHidden()
    page.deleteLater()


class _BrokenOpenerWindow(QWidget):
    def open_command_palette(self, text: str) -> bool:
        raise RuntimeError("the palette exploded")


def test_a_broken_palette_opener_falls_back_to_the_tile_filter(qapp):
    page = hud_command.build_dashboard_page(_BrokenOpenerWindow(), provider=None)
    page.apply_payload(PAYLOAD)
    page.search_bar.set_text("cpu", notify=True)
    QTest.keyClick(page.search_bar.edit, Qt.Key.Key_Return)
    qapp.processEvents()
    assert not page.telemetry_cells["cpu"].isHidden()
    assert page.briefing_cells["meetings"].isHidden()
    page.deleteLater()


def test_search_never_calls_the_provider(qapp):
    calls: list[bool] = []
    page = make_page(provider=lambda: calls.append(True) or PAYLOAD)
    page.apply_payload(PAYLOAD)
    page.search_bar.set_text("cpu", notify=True)
    page.search_bar.clear()
    assert calls == []
    page.deleteLater()


def test_command_search_bar_is_accessible(qapp):
    page = make_page(provider=None)
    assert a11y.apply_names(page) == []
    assert page.search_bar.edit.accessibleName() == "Search Command Center"
    assert "Clear" in page.search_bar.clear_button.accessibleName()
    page.deleteLater()


# -- desktop wiring ----------------------------------------------------------


def test_window_has_hud_first_and_keeps_the_old_command_page(qapp, win):
    assert desktop_qt.NAV_SECTIONS[0][0] == "HUD"
    assert desktop_qt.PANELS[0] == ("hud", "Home", "Talk or type")
    assert "hud" in desktop_qt.PRIMARY_NAV  # row 2498: Command Center is the way in
    if win.chat_dock is None:
        assert win.panels["hud"] is win.hud_page
        assert win.stack.widget(0) is win.panels["hud"]
    else:  # the dock lane is merged: the splitter owns index 0
        assert win.panels["hud"].widget(0) is win.hud_page
        assert win.stack.widget(0) is win.panels["hud"]
    assert "command" in win.panels  # the old page was not replaced
    win.hud_page.set_provider(lambda: PAYLOAD)  # no real collectors in this test
    win.show_panel("hud")
    pump(qapp)
    assert win.stack.currentWidget() is win.panels["hud"]
    assert win.title_label.text() == "Home"
    win.show_panel("command")
    pump(qapp)
    assert win.stack.currentWidget() is win.panels["command"]


def test_extension_registry_lists_the_five_lanes_in_nav_order():
    assert desktop_qt.HUD_EXTENSION_MODULES == (
        "hud_projects_team",
        "hud_workspace",
        "hud_memory",
        "hud_calendar",
        "hud_jobs",
    )
    assert desktop_qt.HUD_PAGE_KEYS == (
        "hud",
        "hud-projects",
        "hud-workspace",
        "hud-memory",
        "hud-calendar",
        "hud-jobs",
    )
    present = [extension.key for extension in desktop_qt.hud_extensions()]
    assert present == [key for key in desktop_qt.HUD_PAGE_KEYS[1:] if key in present]


def test_extension_registry_skips_absent_lanes_and_appends_present_ones(monkeypatch):
    # Absent lane modules are skipped silently.
    monkeypatch.setattr(desktop_qt, "HUD_EXTENSION_MODULES", ("definitely_not_a_hud_lane",))
    assert desktop_qt.hud_extensions() == ()

    # A lane the registry has no spec row for still works from its own attrs.
    module = types.ModuleType("jarvis.ui.hud_lab")
    module.PAGE_KEY = "hud-lab-test"
    module.NAV_LABEL = "Lab"
    module.NAV_SUBTITLE = "Test lane"
    module.build_page = lambda window: QWidget()
    monkeypatch.setitem(sys.modules, "jarvis.ui.hud_lab", module)
    monkeypatch.setattr(
        desktop_qt, "HUD_EXTENSION_MODULES", ("definitely_not_a_hud_lane", "hud_lab")
    )

    found = {extension.key: extension for extension in desktop_qt.hud_extensions()}
    assert set(found) == {"hud-lab-test"}
    extension = found["hud-lab-test"]
    assert extension.label == "Lab" and extension.subtitle == "Test lane"
    built = extension.builder(object())
    assert isinstance(built, QWidget)
    built.deleteLater()


def test_registry_keeps_the_canonical_key_and_label_over_the_lane_declaration(monkeypatch):
    """The jobs lane calls itself "Scheduler"; the nav must still say "Jobs"."""
    module = types.ModuleType("jarvis.ui.hud_jobs")
    module.PAGE_KEY = "hud-jobs-lane"
    module.NAV_LABEL = "Scheduler"
    module.NAV_SUBTITLE = "Lane subtitle"
    module.build_page = lambda window: QWidget()
    monkeypatch.setitem(sys.modules, "jarvis.ui.hud_jobs", module)
    monkeypatch.setattr(desktop_qt, "HUD_EXTENSION_MODULES", ("hud_jobs",))

    found = desktop_qt.hud_extensions()
    assert [(extension.key, extension.label) for extension in found] == [("hud-jobs", "Jobs")]


def test_registry_orders_pages_by_the_nav_contract_not_the_module_tuple(monkeypatch):
    for name in ("hud_jobs", "hud_projects_team", "hud_memory"):
        module = types.ModuleType(f"jarvis.ui.{name}")
        module.build_page = lambda window: QWidget()
        monkeypatch.setitem(sys.modules, f"jarvis.ui.{name}", module)
    monkeypatch.setattr(
        desktop_qt,
        "HUD_EXTENSION_MODULES",
        ("hud_jobs", "hud_projects_team", "hud_memory"),
    )
    assert [extension.key for extension in desktop_qt.hud_extensions()] == [
        "hud-projects",
        "hud-memory",
        "hud-jobs",
    ]


# page key -> module that owns it, for the "is this lane merged?" check.
HUD_SIBLINGS = {
    "hud-projects": "hud_projects_team",
    "hud-workspace": "hud_workspace",
    "hud-memory": "hud_memory",
    "hud-calendar": "hud_calendar",
    "hud-jobs": "hud_jobs",
}


@pytest.mark.parametrize("key", sorted(HUD_SIBLINGS))
def test_each_present_hud_page_lands_in_the_nav_and_the_stack(qapp, win, key):
    if importlib.util.find_spec(f"jarvis.ui.{HUD_SIBLINGS[key]}") is None:
        pytest.skip(f"{HUD_SIBLINGS[key]} is not merged in this branch")
    rows = {row[0]: row for row in desktop_qt.PANELS}
    assert key in rows, f"{key} is importable but missing from PANELS"
    spec = {row[1]: row for row in desktop_qt.HUD_NAV_PAGES}[key]
    assert rows[key] == (key, spec[2], spec[3])  # label and subtitle are the contract
    assert key in win.panels and key in win.nav_buttons
    win.show_panel(key)
    pump(qapp)
    assert win.stack.currentWidget() is win.panels[key]
    assert win.title_label.text() == i18n.t(f"nav.{key}", "en")


def test_window_panel_count_follows_the_merged_lanes(qapp, win):
    # The rail lost command/chat/memory (row 2498); their pages remain in the
    # stack through LEGACY_PANELS, so the total is the old 13 + the HUD lanes.
    assert len(desktop_qt.PANELS) == 12 + len(desktop_qt.hud_extensions())
    assert len(desktop_qt.ALL_PANELS) == 15 + len(desktop_qt.hud_extensions())
    assert win.stack.count() == len(desktop_qt.ALL_PANELS)


def test_every_hud_nav_label_is_translated_in_both_languages():
    for key in desktop_qt.HUD_PAGE_KEYS:
        en = i18n.t(f"nav.{key}", "en")
        hi = i18n.t(f"nav.{key}", "hi_en")
        assert en != key and hi != key, key
        assert hi == en != key, key  # UX 14: English labels in both modes
        assert i18n.t(f"panel.{key}", "hi_en") != f"panel.{key}"


# -- Cmd+K palette wiring (row 2496) -----------------------------------------


def test_window_installs_the_cmd_k_palette(qapp, win):
    controller = win.palette_controller
    assert isinstance(controller, palette_mod.PaletteController)
    keys = {shortcut.key().toString() for shortcut in controller._shortcuts}
    assert "Ctrl+K" in keys
    # The old "focus the search box" Ctrl+K is retired: two shortcuts on one
    # window make Qt treat the key as ambiguous and neither fires.
    assert not win._search_shortcut.isEnabled()

    win.show()
    win.activateWindow()
    pump(qapp)
    QTest.keyClick(win, Qt.Key.Key_K, Qt.KeyboardModifier.ControlModifier)
    pump(qapp)
    assert controller.palette.isVisible()
    controller.palette.close()


def labels(actions) -> list[str]:
    return [action.label for action in actions]


def test_palette_actions_are_the_six_pages_plus_the_commands(win):
    actions = win.palette_actions()
    ids = [action.id for action in actions]
    assert ids[:6] == [f"page:{key}" for key in desktop_qt.HUD_PAGE_KEYS]
    assert labels(actions)[:6] == [
        i18n.t(f"nav.{key}", "en") for key in desktop_qt.HUD_PAGE_KEYS
    ]
    assert ids[6:] == ["memory.ask", "team.status", "tasks.add", "settings.open"]
    assert labels(actions)[-1] == "Open settings"
    assert actions[0].hint == i18n.t("panel.hud", "en")  # a present page keeps its subtitle


def test_a_page_action_opens_that_page(qapp, win):
    action = next(a for a in win.palette_actions() if a.id == "page:hud")
    win.show_panel("settings")
    assert action.run() is True
    pump(qapp)
    assert win.stack.currentWidget() is win.panels["hud"]


def test_a_page_action_for_an_absent_lane_does_not_raise_or_jump(qapp, win):
    missing = [key for key in desktop_qt.HUD_PAGE_KEYS if key not in win.panels]
    if not missing:
        pytest.skip("every HUD lane is merged")
    before = win.stack.currentWidget()
    action = next(a for a in win.palette_actions() if a.id == f"page:{missing[0]}")
    assert action.hint == i18n.t("palette.not_installed", "en")
    assert action.run() is False
    assert win.stack.currentWidget() is before


def test_ask_memory_action_carries_the_query_and_prefills_the_box(qapp, win):
    win.advanced_toggle.setChecked(True)  # the ask box lives in the Advanced console
    win.memory_query.setText("launch checklist")
    action = next(a for a in win.palette_actions() if a.id == "memory.ask")
    assert action.label.endswith(": launch checklist")
    assert action.run() is True
    pump(qapp)
    page = win.panels.get("hud-memory")
    if page is not None:
        assert win.stack.currentWidget() is page
        assert page.ask_input.text() == "launch checklist"
    else:
        assert win.stack.currentWidget() is win.panels["memory"]
        assert win.memory_query.text() == "launch checklist"


class _Box:
    """A QLineEdit stand-in: only what the palette touches."""

    def __init__(self):
        self.value = ""
        self.focused = False

    def text(self):
        return self.value

    def setText(self, value):  # noqa: N802 - QLineEdit API
        self.value = value

    def setFocus(self):  # noqa: N802 - QLineEdit API
        self.focused = True


def test_ask_memory_prefills_the_hud_console_when_that_lane_is_present(qapp, win, monkeypatch):
    page = QWidget()
    page.ask_input = _Box()
    monkeypatch.setitem(win.panels, "hud-memory", page)
    win.memory_query.setText("what did we decide")
    assert win._palette_ask_memory() is True
    assert page.ask_input.value == "what did we decide"
    assert page.ask_input.focused is True


def test_add_task_focuses_the_workspace_box_when_that_lane_is_present(qapp, win, monkeypatch):
    page = QWidget()
    page.add_input = _Box()
    monkeypatch.setitem(win.panels, "hud-workspace", page)
    assert win._palette_add_task() is True
    assert page.add_input.focused is True


def test_team_status_and_add_task_open_a_page(qapp, win):
    actions = {action.id: action for action in win.palette_actions()}
    assert actions["team.status"].run() is True
    pump(qapp)
    target = "hud-projects" if "hud-projects" in win.panels else "teams"
    assert win.stack.currentWidget() is win.panels[target]
    assert actions["tasks.add"].run() is True
    pump(qapp)
    task_page = "hud-workspace" if "hud-workspace" in win.panels else "things"
    assert win.stack.currentWidget() is win.panels[task_page]


def test_palette_provider_failure_is_tolerated(qapp, win, monkeypatch):
    def boom():
        raise RuntimeError("the registry exploded")

    monkeypatch.setattr(win, "_build_palette_actions", boom)
    actions = win.palette_actions()
    assert [action.id for action in actions] == ["settings.open"]
    assert actions[0].label == "Open settings"
    # The palette still opens on that one row instead of dying with the provider.
    palette = win.palette_controller.palette
    palette.open_with(win.palette_actions)
    pump(qapp)
    assert palette.isVisible()
    assert "Open settings" in palette.visible_labels()
    palette.close()


def test_closing_the_window_uninstalls_the_palette(qapp, win):
    controller = win.palette_controller
    assert controller is not None and controller._shortcuts
    win.close()
    pump(qapp)
    assert win.palette_controller is None
    assert controller._shortcuts == []



def test_hud_page_survives_a_file_change_during_the_run():
    """The delegation check reads desktop_qt.py as text (J-43 rule)."""
    lines = (Path(__file__).resolve().parents[1] / "src" / "jarvis" / "desktop_qt.py").read_text().splitlines()
    starts = [i for i, line in enumerate(lines) if line.startswith("    def _build_hud(")]
    assert len(starts) == 1
    body = []
    for line in lines[starts[0] + 1:]:
        if line.strip() and not line.startswith("        "):
            break
        if line.strip():
            body.append(line)
    assert body == ["        return build_page(self)"]


@pytest.mark.parametrize("online,health,state,tone", [
    (True, 100, "OPTIMAL", ""),
    (False, 25, "ATTENTION", "warn"),
])
def test_a_bad_state_is_not_painted_green(qapp, online, health, state, tone):
    page = make_page()
    page._render({"core": {"online": online}, "health": health, "health_state": state})
    assert page.core_stat.value_label.property("tone") == tone
    assert page.health_state.property("tone") == tone
