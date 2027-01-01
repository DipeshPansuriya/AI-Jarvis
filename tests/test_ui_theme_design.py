"""Design tokens and the one stylesheet builder (row 2477).

Guards the look-and-feel pass:

* both themes carry the same roles (light/dark parity is a data property)
* the scales are a real 8 pt grid / type scale, not ad-hoc numbers
* one builder emits the whole stylesheet for either theme, with hierarchy and
  hover/focus/pressed states for every control family
* no page module hardcodes a colour or keeps a private stylesheet: pages name
  roles, the builder owns the values
* both modes apply to a running app, and the committed light/dark screenshots
  agree with the theme they claim (docs/ui/theme-*.png)
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import re
from pathlib import Path

import pytest

pytest.importorskip("PySide6")

from jarvis import desktop_qt  # noqa: E402
from jarvis.ui import design  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
UI = REPO / "src" / "jarvis" / "ui"
SHOTS = REPO / "docs" / "ui"

MODES = ("dark", "light")

# Roles every theme must define: surfaces, borders, text, states, semantics.
REQUIRED_ROLES = (
    "bg", "bg_rail", "bg_hover", "surface", "surface_alt", "surface_raised",
    "surface_sunken", "border", "border_strong", "border_soft", "border_hover",
    "text", "text_dim", "text_faint", "accent", "accent_hi", "accent_faint",
    "accent2", "accent_ink", "success", "warn", "danger", "focus_ring",
    "row_hover", "row_selected", "gauge_track", "header_bg", "shadow",
    "button_hover", "pressed_bg", "nav_hover", "disabled_bg",
    "rail_active_bg",
    "banner_bg", "banner_bad_bg", "bubble_user_bg",
)

HEX = re.compile(r"#[0-9a-fA-F]{6}\b|#[0-9a-fA-F]{8}\b|#[0-9a-fA-F]{3}\b")


# -- token tables -----------------------------------------------------------


@pytest.mark.parametrize("mode", MODES)
def test_every_theme_defines_every_role(mode):
    table = design.THEMES[mode]
    missing = [role for role in REQUIRED_ROLES if role not in table]
    assert missing == []
    bad = [f"{role}={value}" for role, value in table.items()
           if not re.fullmatch(r"#[0-9a-fA-F]{6}([0-9a-fA-F]{2})?", value)]
    assert bad == [], bad


def test_the_two_themes_carry_the_same_roles():
    dark = set(design.THEMES["dark"])
    light = set(design.THEMES["light"])
    assert dark == light, (sorted(dark - light), sorted(light - dark))


def test_desktop_qt_aliases_the_same_tables():
    assert desktop_qt.TOKENS is design.TOKENS
    assert desktop_qt.THEMES is design.THEMES
    assert desktop_qt.THEME_NAMES == design.THEME_NAMES


def test_spacing_sits_on_the_eight_point_grid():
    steps = sorted(set(design.SPACE.values()))
    assert steps[0] == 4  # the one hairline
    assert all(step % 8 == 0 for step in steps[1:]), steps
    assert design.space("sm") == 16 and design.space(24) == 24 and design.space(21) == 16


def test_type_scale_is_ordered_and_never_below_the_floor():
    values = [design.TYPE_SCALE[name] for name in
              ("caption", "body", "lead", "subtitle", "title", "hero", "display")]
    assert values == sorted(values) and len(set(values)) == len(values)
    assert min(values) >= 12
    assert design.type_px("body") == 13


def test_radii_are_one_scale():
    assert design.radius("control") < design.radius("input") < design.radius("card")
    assert design.radius("pill") > design.radius("card")


# -- the HUD palette (row 2483) ---------------------------------------------


def test_hud_palette_is_its_own_table_with_light_parity():
    """The mockup's colours live here; HUD modules may only name roles."""
    for role in ("bg", "panel", "line", "cyan", "teal", "dim", "text", "amber"):
        assert role in design.HUD, role
    assert design.HUD["bg"] == "#04101c"
    assert design.HUD["panel"] == "rgba(9, 30, 48, 0.72)"
    assert design.HUD["cyan"] == "#35e6ff"
    assert design.HUD["teal"] == "#14f1c4"
    assert design.HUD["dim"] == "#6f9ab0"
    assert design.HUD["amber"] == "#ffb347"
    assert set(design.HUD) == set(design.HUD_LIGHT)
    for table in (design.HUD, design.HUD_LIGHT):
        for role, value in table.items():
            assert re.fullmatch(r"#[0-9a-fA-F]{6}|rgba\([^)]*\)", value), (role, value)


def test_hud_roles_follow_the_active_theme():
    previous = design.active_theme()
    try:
        design.set_active("dark")
        assert design.hud_tokens() is design.HUD
        assert design.hud_role("cyan") == design.HUD["cyan"]
        design.set_active("light")
        assert design.hud_tokens() is design.HUD_LIGHT
        assert design.hud_role("cyan") == design.HUD_LIGHT["cyan"]
    finally:
        design.set_active(previous)


def test_hud_system_mode_follows_the_resolved_theme():
    """``system`` must resolve to the running theme, never a dark default."""
    previous = design.active_theme()
    try:
        design.set_active("light")
        assert design.hud_mode("system") == "light"
        assert design.hud_tokens("system") is design.HUD_LIGHT
        assert design.hud_mode(None) == "light"
        design.set_active("dark")
        assert design.hud_mode("system") == "dark"
        assert design.hud_tokens("system") is design.HUD
    finally:
        design.set_active(previous)


def test_hud_light_text_roles_keep_wcag_contrast():
    """Every HUD text/icon role reads on the light canvas and its cards."""
    from jarvis.ui.theme import contrast_ratio

    light = design.HUD_LIGHT
    for role in ("text", "text_hi", "dim", "cyan", "teal", "amber", "violet", "green"):
        assert contrast_ratio(light[role], light["bg"]) >= 4.5, role


def test_hud_qss_light_uses_only_the_light_table():
    from jarvis.ui import hud

    sheet = hud.hud_qss("light")
    assert design.HUD_LIGHT["cyan"] in sheet
    assert design.HUD_LIGHT["dim"] in sheet
    assert design.HUD["cyan"] not in sheet
    assert design.HUD["dim"] not in sheet
    assert sheet.count("{") == sheet.count("}")


# -- the builder ------------------------------------------------------------


@pytest.mark.parametrize("mode", MODES)
def test_builder_emits_a_complete_self_contained_stylesheet(mode):
    sheet = design.build_qss(mode)
    assert design.THEMES[mode]["bg"] in sheet
    other = "light" if mode == "dark" else "dark"
    assert design.THEMES[other]["bg"] not in sheet
    assert "{" in sheet and sheet.count("{") == sheet.count("}")
    assert not re.search(r"\{[A-Z_]+\}", sheet)  # no unfilled {TOKEN} placeholders
    sizes = [int(px) for px in re.findall(r"font-size:\s*(\d+)px", sheet)]
    assert sizes and min(sizes) >= 12


@pytest.mark.parametrize("mode", MODES)
def test_builder_styles_hierarchy_and_every_control_state(mode):
    sheet = design.build_qss(mode)
    for selector in (
        # hierarchy: page title -> page subtitle -> section -> body -> caption
        "QLabel#panelTitle", "QLabel#panelSub", "QLabel#sectionTitle",
        "QLabel#sectionSubtitle", "QLabel#cardCaption", "QLabel#bodyText",
        # surfaces
        "QFrame#card", "QFrame#section", "QFrame#listRow", "QFrame#chip",
        # hover / pressed / focus on the button families
        "QPushButton:hover", "QPushButton:pressed", "QPushButton#accent:hover",
        "QPushButton#ghost:hover", "QPushButton#nav:hover", "QPushButton#nav:checked",
        "QPushButton:focus", "QPushButton#nav:focus", "QLineEdit:focus",
        "QComboBox:focus", "QCheckBox::indicator:focus", "QPushButton#micLarge:focus",
        # lists, tables and tabs get the same row language
        "QListWidget::item:hover", "QListWidget::item:selected",
        "QTableWidget", "QHeaderView::section", "QTabBar::tab:selected",
        "QTabBar::tab:hover",
    ):
        assert selector in sheet, selector


def test_builder_is_deterministic_and_scales_type():
    assert design.build_qss("dark") == design.build_qss("dark")
    small = design.build_qss("light", scale=0.9)
    big = design.build_qss("light", scale=1.4)
    px = lambda sheet: int(re.search(r"font-size:\s*(\d+)px", sheet).group(1))
    assert px(small) <= px(design.build_qss("light")) <= px(big)


@pytest.mark.parametrize("mode", MODES)
def test_rail_uses_token_roles_in_both_modes(mode):
    """Row 2506: the rail names roles; the checked row keeps AA contrast."""
    from jarvis.ui import theme as theme_mod

    sheet = design.build_qss(mode)
    t = design.THEMES[mode]
    for selector in (
        "QLabel#railCaption",
        "QPushButton#nav",
        'QPushButton#nav[collapsed="true"]',
        'QFrame#navRow[active="true"]',
        "QPushButton#railToggle",
        "QPushButton#moreNav",
    ):
        assert selector in sheet, selector
    assert t["rail_active_bg"] in sheet
    assert t["nav_hover"] in sheet
    # The active row's accent text/icons on the tinted fill stay readable.
    assert theme_mod.contrast_ratio(t["accent"], t["rail_active_bg"]) >= 4.5


def test_unknown_theme_names_fall_back_to_dark():
    assert design.build_qss("bogus") == design.build_qss("dark")
    assert design.build_qss("system") == design.build_qss("dark")  # resolved before this point


def test_painted_widgets_read_the_active_theme():
    previous = design.active_theme()
    try:
        for mode in MODES:
            design.set_active(mode)
            assert design.active_theme() == mode
            assert design.active_tokens() is design.THEMES[mode]
            assert design.role("surface") == design.THEMES[mode]["surface"]
    finally:
        design.set_active(previous)


def test_toast_rule_comes_from_the_builder_and_has_no_font_size():
    qss = design.toast_qss()
    assert design.THEMES[design.active_theme()]["surface"] in qss
    assert "font-size" not in qss  # the toast follows the app text size


@pytest.mark.parametrize("mode", MODES)
def test_chevron_glyphs_ship_and_are_referenced_absolutely(mode):
    """Qt cannot draw a CSS triangle: the arrows are tiny SVGs next to design.py.

    The URL is absolute, so the stylesheet resolves when the app is launched
    from the runtime copy (Finder has no useful working directory).
    """
    for glyph in ("chevron-down", "chevron-up"):
        path = design._ASSETS / f"{glyph}-{mode}.svg"
        assert path.is_file() and path.stat().st_size > 0, path
    sheet = design.build_qss(mode)
    assert f'url("{design.asset(f"chevron-down-{mode}.svg")}")' in sheet
    assert f'url("{design.asset(f"chevron-up-{mode}.svg")}")' in sheet


# -- pages name roles, never colours ----------------------------------------

# The page builders (tests/test_ui_pages.py) and the panels they mount.
PAGE_MODULES = (
    "command_page", "core_page", "chat_page", "agent_page", "teams_page",
    "things_page", "memory_page", "media_page", "browser_page", "settings_page",
    "approvals_page", "calendar_page",
)


def test_no_ui_module_hardcodes_a_colour():
    """Only the design module owns colour values; everything else names roles."""
    offenders = []
    for path in sorted(UI.glob("*.py")):
        if path.name == "design.py":
            continue
        for number, line in enumerate(path.read_text().splitlines(), 1):
            for match in HEX.finditer(line):
                token = match.group(0)
                # A QSS type selector (#nav) is not a colour; a hex value is.
                if len(token.lstrip("#")) in (3, 6, 8) and all(
                    character in "0123456789abcdefABCDEF" for character in token.lstrip("#")
                ):
                    offenders.append(f"{path.name}:{number}: {token}")
    assert offenders == []


def test_no_page_keeps_a_private_stylesheet():
    """One builder: pages and panels do not paint their own rules."""
    offenders = []
    for name in (*PAGE_MODULES, "tasks_panel", "keys_panel", "privacy_panel",
                 "schedules_panel", "system_panel", "update_panel", "learned_panel",
                 "chat_history", "trace_card", "feedback_bar", "agent_page"):
        source = (UI / f"{name}.py").read_text()
        if "setStyleSheet(" in source:
            offenders.append(name)
    assert offenders == []
    # The toast is an overlay: it may own a widget-local sheet, but only the
    # builder's rule (no colour literal, no font size).
    toast = (UI / "toast.py").read_text()
    assert "setStyleSheet(design.toast_qss(tokens))" in toast


def test_colour_literals_live_only_in_design_module():
    desktop = (REPO / "src" / "jarvis" / "desktop_qt.py").read_text()
    offenders = [line.strip() for line in desktop.splitlines() if HEX.search(line)]
    assert offenders == []


# -- both modes on a live app ------------------------------------------------

from test_desktop_qt import qapp, pump  # noqa: E402,F401


@pytest.mark.parametrize("mode", MODES)
def test_each_mode_applies_to_a_running_app(qapp, mode):
    from PySide6.QtGui import QPalette

    previous = qapp.styleSheet()
    previous_theme = design.active_theme()
    try:
        resolved = desktop_qt.apply_theme(qapp, mode)
        assert resolved == mode
        assert design.active_theme() == mode
        assert qapp.palette().color(QPalette.ColorRole.Window).name() == \
            design.THEMES[mode]["bg"]
        sheet = qapp.styleSheet()
        assert design.THEMES[mode]["bg"] in sheet
        assert design.THEMES[mode]["text"] in sheet
        assert "QLabel#sectionTitle" in sheet
        # Switching back and forth never accumulates: same input, same sheet.
        assert desktop_qt._qss(mode) == sheet
    finally:
        qapp.setStyleSheet(previous)
        design.set_active(previous_theme)


def test_system_follows_the_os_and_is_the_default():
    assert desktop_qt.resolve_theme("system", scheme="light") == "light"
    assert desktop_qt.resolve_theme("system", scheme="dark") == "dark"
    assert desktop_qt.resolve_theme(None, scheme="light") == "light"  # absent == system
    assert desktop_qt.resolve_theme("bogus") == "dark"  # a typo is not "follow the OS"


# -- screenshots (docs/ui) ---------------------------------------------------


def _mean_lightness(path: Path) -> float:
    from PySide6.QtGui import QImage

    image = QImage(str(path))
    assert not image.isNull(), path
    step_x = max(1, image.width() // 40)
    step_y = max(1, image.height() // 30)
    total = count = 0
    for x in range(0, image.width(), step_x):
        for y in range(0, image.height(), step_y):
            colour = image.pixelColor(x, y)
            total += (colour.red() + colour.green() + colour.blue()) / 3.0
            count += 1
    return total / max(1, count)


@pytest.mark.parametrize("page", ["talk", "things", "settings", "command"])
def test_light_and_dark_screenshots_are_a_real_pair(qapp, page):
    dark = SHOTS / f"theme-dark-{page}.png"
    light = SHOTS / f"theme-light-{page}.png"
    assert dark.exists() and light.exists(), (dark, light)
    dark_mean = _mean_lightness(dark)
    light_mean = _mean_lightness(light)
    assert light_mean - dark_mean > 60, (page, round(dark_mean, 1), round(light_mean, 1))
    # Same window, same layout: the two captures are the same size.
    from PySide6.QtGui import QImage

    assert QImage(str(dark)).size() == QImage(str(light)).size()


# -- the HUD pairs (rows 2508, 2511) -----------------------------------------

HUD_SHOTS = SHOTS / "update"
HUD_PAGES = ("command-center", "workspace")


@pytest.mark.parametrize("page", HUD_PAGES)
def test_the_hud_window_pair_is_a_light_and_a_dark_capture(qapp, page):
    dark = HUD_SHOTS / f"{page}-dark-window.png"
    light = HUD_SHOTS / f"{page}-light-window.png"
    assert dark.is_file() and light.is_file(), (dark, light)
    assert _mean_lightness(light) > 150, round(_mean_lightness(light), 1)
    assert _mean_lightness(light) - _mean_lightness(dark) > 60
    from PySide6.QtGui import QImage

    assert QImage(str(dark)).size() == QImage(str(light)).size()


def _brand_region(image):
    """The top-left of the HUD page, where the brand and its subtitle sit."""
    from PySide6.QtCore import QRect

    box = QRect(238, 106, 240, 60)
    return image.copy(box.intersected(image.rect()))


@pytest.mark.parametrize("page", HUD_PAGES)
def test_the_renamed_light_capture_shows_a_different_brand(qapp, page):
    """Row 2511: the renamed capture must differ where the brand is painted.

    A hard-coded brand would render the same pixels in both captures; the name
    coming from ``app.name`` means the brand area does not match.
    """
    from PySide6.QtGui import QImage

    shipped = QImage(str(HUD_SHOTS / f"{page}-light-window.png"))
    renamed = QImage(str(HUD_SHOTS / f"{page}-light-window-mira.png"))
    assert not shipped.isNull() and not renamed.isNull()
    assert shipped.size() == renamed.size()
    left, right = _brand_region(shipped), _brand_region(renamed)
    assert left.size() == right.size() and not left.isNull()
    different = 0
    for x in range(left.width()):
        for y in range(left.height()):
            if left.pixel(x, y) != right.pixel(x, y):
                different += 1
    assert different > 40, different
