"""Design tokens and the one stylesheet builder (row 2477).

Every colour, size, radius and spacing step the app renders lives here. Pages
and panels name *roles* (``card``, ``sectionTitle``, ``listRow``), never hex
values: ``desktop_qt`` builds its stylesheet by calling :func:`build_qss`, so a
theme switch, a UI-scale change and light/dark parity all happen in one place.

Three layers, deliberately separate:

* ``TOKENS`` - the dark palette, the historical default. ``desktop_qt.TOKENS``
  is this same dict (kept as an alias so painted widgets and tests agree).
* ``THEMES`` - dark and light, with *identical key sets* (asserted by
  ``tests/test_ui_theme_design.py``): surfaces, borders, text, state fills,
  semantic colours and the accessibility extras from ``ui.theme``.
* ``HUD`` / ``HUD_LIGHT`` (row 2483) - the Command Center mockup's palette. A
  separate table because HUD widgets composite over a painted backdrop and use
  alpha; ``ui.hud`` and ``ui.hud_command`` name these roles only.
* the scales - an 8 pt spacing grid, a five-step type scale and four radii.

The builder is pure string work (no Qt import) so tokens can be tested
headless and the app keeps one stylesheet instead of a second copy per theme.
"""

from __future__ import annotations

from pathlib import Path

from .theme import finalize_qss, focus_qss

# Small vector glyphs that QSS cannot draw itself (Qt has no CSS triangles).
_ASSETS = Path(__file__).resolve().parent / "assets"


def asset(name: str) -> str:
    """Absolute path of a UI asset, as a QSS ``url()`` can use it."""
    return (_ASSETS / name).as_posix()

# The accessibility pass owns these four roles; they are merged into both
# themes below so the contrast rules in ``ui.theme`` have one table to check.
EXTRA_TOKENS: dict[str, dict[str, str]] = {
    "dark": {
        "border_strong": "#4a7898",
        "text_faint": "#7f94a8",  # 4.5:1+ on hover surfaces
        "focus_ring": "#67e8f9",
        "danger": "#fa7a7a",
    },
    "light": {
        "border_strong": "#6b8396",
        "text_faint": "#4f6170",
        "focus_ring": "#0a5f7a",
    },
}

# ---------------------------------------------------------------------------
# scales
# ---------------------------------------------------------------------------

# 8 pt grid: every step except the 4 px hairline is a multiple of 8.
SPACE: dict[str, int] = {
    "hairline": 4,
    "xs": 8,
    "sm": 16,
    "md": 24,
    "lg": 32,
    "xl": 40,
    "xxl": 48,
}

# One type scale for the whole app. ``caption`` is the floor (see
# ``ui.theme.MIN_FONT_PX``); ``display`` is the page hero.
TYPE_SCALE: dict[str, int] = {
    "caption": 12,
    "body": 13,
    "lead": 14,
    "subtitle": 15,
    "title": 22,
    "hero": 26,
    "display": 28,
}

RADII: dict[str, int] = {
    "control": 6,
    "input": 8,
    "chip": 10,
    "card": 12,
    "pill": 999,
}

# The names this module used before row 2477; kept so old imports keep working.
SPACE_SCALE = tuple(sorted(set(SPACE.values())))
RADIUS = RADII


def space(step: str | int) -> int:
    """A spacing value from the 8 pt grid (named step or multiples of 8)."""
    if isinstance(step, str):
        return SPACE[step]
    return max(0, int(step)) // 8 * 8


def type_px(step: str) -> int:
    return TYPE_SCALE[step]


def radius(step: str) -> int:
    return RADII[step]


# ---------------------------------------------------------------------------
# colour tokens
# ---------------------------------------------------------------------------

#: The logo tile: fixed in both themes, as in the app icon.
LOGO_INK = "#050a13"

# deep navy "command center" palette (Dipesh's reference: jarvis.institute)
TOKENS: dict[str, str] = {
    "bg": "#050a13",           # window
    "bg_rail": "#040910",      # the left rail / status bar
    "bg_hover": "#102033",     # a button at rest
    "surface": "#0a1522",      # cards
    "surface_alt": "#0d1a2b",  # inputs, hover, card gradient foot
    "surface_raised": "#102033",  # a card that sits on another card
    "surface_sunken": "#060e19",  # readouts, table wells
    "border": "#16324a",       # 1px everywhere
    "border_glow": "#22d3ee33",  # cyan-tinted halo for the hero card
    "border_soft": "#0f2434",
    "border_hover": "#1f4a6b",
    "text": "#e6f1ff",
    "text_dim": "#7d93ab",
    "text_faint": "#6b8095",
    "accent": "#22d3ee",       # cyan
    "accent_hi": "#67e8f9",
    "accent_faint": "#0e2a38",
    "accent2": "#38bdf8",      # sky
    "accent_ink": "#04121a",   # text on cyan
    "success": "#34d399",
    "warn": "#fbbf24",
    "danger": "#f87171",
    "pulse": "#ff9a9e",        # listening halo / "recording" fill
    "pulse_soft": "#ffc2c5",
    "danger_soft": "#2a1417",
    "row_hover": "#0f2133",
    "row_selected": "#10394a",
    "gauge_track": "#16324a",
    "header_bg": "#081422",
    "shadow": "#02060c",
}

THEMES: dict[str, dict[str, str]] = {
    "dark": {
        **TOKENS,
        "bg_rail": "#040910",
        "bg_hover": "#102033",
        "pressed_bg": "#081120",
        "button_hover": "#12253a",
        "disabled_bg": "#0d1a2b",
        "nav_hover": "#0b1c2c",
        "rail_active_bg": "#0b2737",  # the checked nav row's cyan-tinted fill
        "scroll_handle": "#16324a",
        "scroll_handle_hover": "#1f4a6b",
        "spin_bg": "#0f2233",
        "spin_bg_hover": "#16324a",
        "accent_pressed": "#1aa8c2",
        "accent_disabled": "#10394a",
        "thinking_bg": "#10394a",
        "banner_bg": "#2a2114",
        "banner_border": "#4a3a1c",
        "banner_bad_bg": "#2a1417",
        "banner_bad_border": "#4d2528",
        "bubble_user_bg": "#0b2b3c",
        "bubble_user_border": "#1b5a72",
    },
    "light": {
        # Window/canvas
        "bg": "#f2f6fa",
        "surface": "#ffffff",
        "surface_alt": "#e9eef4",
        "surface_raised": "#ffffff",
        "surface_sunken": "#eef3f8",
        "border": "#c3d0da",
        "border_glow": "#0b6e8f33",
        "border_soft": "#d7e0e8",
        "border_hover": "#8fb6c6",
        "text": "#10202e",
        "text_dim": "#46586a",
        "text_faint": "#5c6d7d",
        "accent": "#0a6a8a",
        "accent_hi": "#0f6886",
        "accent_faint": "#dcebf1",
        "accent2": "#0c6b86",
        "accent_ink": "#ffffff",
        "success": "#097245",
        "warn": "#8a5a00",
        "danger": "#b42318",
        "pulse": "#c2413f",
        "pulse_soft": "#f3c9c7",
        "danger_soft": "#fdecea",
        "row_hover": "#eef3f8",
        "row_selected": "#dcebf1",
        "gauge_track": "#d7e0e8",
        "header_bg": "#e6ecf2",
        "shadow": "#c9d4de",
        # chrome
        "bg_rail": "#e6ecf2",
        "bg_hover": "#dbe4ec",
        "pressed_bg": "#cfd9e2",
        "button_hover": "#dbe5ec",
        "disabled_bg": "#e9eef4",
        "nav_hover": "#dbe4ec",
        "rail_active_bg": "#d5eaf2",  # light parity of the checked row fill
        "scroll_handle": "#c3d0da",
        "scroll_handle_hover": "#a9bcc9",
        "spin_bg": "#e9eef4",
        "spin_bg_hover": "#dbe4ec",
        "accent_pressed": "#0a5f7a",
        "accent_disabled": "#bcd6de",
        "thinking_bg": "#dbe7ee",
        # messages
        "banner_bg": "#fff4e0",
        "banner_border": "#e3c98f",
        "banner_bad_bg": "#fdecea",
        "banner_bad_border": "#f0b8b4",
        "bubble_user_bg": "#e2eef5",
        "bubble_user_border": "#b9d3e0",
    },
}

for _name, _extra in EXTRA_TOKENS.items():
    if _name in THEMES:
        THEMES[_name].update(_extra)
TOKENS["text_faint"] = THEMES["dark"]["text_faint"]


# ---------------------------------------------------------------------------
# the HUD palette (row 2483)
# ---------------------------------------------------------------------------

# The Command Center mockup (docs/ui/hud-mockup.html) names its colours as CSS
# variables. This is that table, kept separate from ``THEMES`` on purpose: HUD
# widgets composite over a painted navy backdrop and need alpha values (rgba),
# which the surface roles above do not carry. Every HUD module names a role
# from here - no page paints a literal, and the light table keeps parity.
HUD: dict[str, str] = {
    "bg": "#04101c",                      # painted backdrop
    "bg_deep": "#020a12",                 # vignette corner
    "bg_mid": "#071a2b",                  # radial centre
    "panel": "rgba(9, 30, 48, 0.72)",     # a card at rest
    "panel_top": "rgba(10, 36, 56, 0.86)",    # card gradient head
    "panel_bottom": "rgba(5, 20, 33, 0.72)",  # card gradient foot
    "line": "rgba(53, 230, 255, 0.22)",   # 1px border / quote ring
    "line_soft": "rgba(53, 230, 255, 0.14)",
    "grid": "rgba(53, 230, 255, 0.055)",  # backdrop grid
    "cyan": "#35e6ff",                    # primary HUD accent
    "teal": "#14f1c4",                    # online / success
    "teal_soft": "rgba(20, 241, 196, 0.06)",  # the online pill fill
    "dim": "#6f9ab0",                     # kickers, captions
    "text": "#dff6ff",                    # body
    "text_hi": "#f2fdff",                 # big numbers
    "amber": "#ffb347",                   # reminders
    "violet": "#a78bfa",                  # email glyph
    "green": "#34d399",                   # task glyph
}

# Light parity (optional in the mockup, required by the theme test when the
# HUD follows the app theme): same keys, readable on a light canvas.
HUD_LIGHT: dict[str, str] = {
    "bg": "#eef4f8",
    "bg_deep": "#e2ebf2",
    "bg_mid": "#ffffff",
    "panel": "rgba(255, 255, 255, 0.82)",
    "panel_top": "rgba(255, 255, 255, 0.94)",
    "panel_bottom": "rgba(233, 241, 247, 0.86)",
    "line": "rgba(10, 106, 138, 0.30)",
    "line_soft": "rgba(10, 106, 138, 0.16)",
    "grid": "rgba(10, 106, 138, 0.07)",
    "cyan": "#0a6a8a",
    "teal": "#097245",
    "teal_soft": "rgba(9, 114, 69, 0.07)",
    "dim": "#4f6170",
    "text": "#10202e",
    "text_hi": "#07141f",
    "amber": "#8a5a00",
    "violet": "#6d4fc4",
    "green": "#0d7a52",
}

HUD_THEMES: dict[str, dict[str, str]] = {"dark": HUD, "light": HUD_LIGHT}


def hud_mode(name: str | None = None) -> str:
    """The HUD table name for a theme: ``system`` follows the running theme.

    A page may be handed the raw stored value ("system" or empty) or a name
    it has no table for; both mean "paint what the app resolved", never a
    silent dark fallback (row 2507).
    """
    key = str(name or "").strip().lower()
    return key if key in HUD_THEMES else _active["name"]


def hud_tokens(name: str | None = None) -> dict[str, str]:
    """The HUD palette for a theme (the running one when omitted)."""
    return HUD_THEMES[hud_mode(name)]


def hud_role(name: str, theme: str | None = None) -> str:
    """One HUD colour by role ("cyan", "panel"...) for painted widgets."""
    return hud_tokens(theme)[name]


THEME_NAMES: tuple[str, ...] = ("dark", "light", "system")
DEFAULT_THEME = "dark"

# The theme a painted widget should use. ``apply_theme`` sets it before it
# rebuilds the stylesheet, so custom paintEvents follow a live switch without
# every widget growing a token parameter.
_active = {"name": DEFAULT_THEME}


def tokens(name: str | None = None) -> dict[str, str]:
    """The token table for ``name`` (the running theme when omitted)."""
    return THEMES.get(str(name or _active["name"]), THEMES[DEFAULT_THEME])


def set_active(name: str) -> str:
    """Record the running theme (dark/light). Returns the stored name."""
    resolved = name if name in ("dark", "light") else DEFAULT_THEME
    _active["name"] = resolved
    return resolved


def active_theme() -> str:
    return _active["name"]


def active_tokens() -> dict[str, str]:
    return THEMES[active_theme()]


def role(name: str, theme: str | None = None) -> str:
    """One colour by role name ("accent", "surface"...) for painted widgets."""
    return tokens(theme)[name]


# The section frames the Settings deck and the chat use. One rule styles them
# all, so a panel never paints its own surface. (Each name below is a QFrame in
# the module that owns it; the two groups are QGroupBox.)
SECTION_OBJECTS: tuple[str, ...] = (
    "privacyPanel",
    "schedulesPanel",
    "keysPanel",
    "systemAccessPanel",
    "updatePanel",
    "learnedPanel",
    "traceCard",
)


# ---------------------------------------------------------------------------
# the stylesheet
# ---------------------------------------------------------------------------


def _sections_selector(theme: dict[str, str]) -> str:
    frames = ", ".join(f"QFrame#{name}" for name in SECTION_OBJECTS)
    groups = ", ".join(f"QGroupBox#{name}" for name in ("showcaseBox", "hotkeyGroup"))
    return f"""
    {frames} {{
        background: {theme['surface']};
        border: 1px solid {theme['border_soft']};
        border-radius: {RADII['card']}px;
    }}
    {groups} {{
        background: {theme['surface']};
        border: 1px solid {theme['border_soft']};
        border-radius: {RADII['card']}px;
    }}
    """


def _base(t: dict[str, str]) -> str:
    """Window, chrome and the default text size.

    Only real containers paint a surface: every other widget is transparent so
    it shows the surface it sits on. That is what keeps the rail, the page body
    and a card from disagreeing in light mode.
    """
    return f"""
    QWidget {{
        background: transparent;
        color: {t['text']};
        font-size: {TYPE_SCALE['body']}px;
    }}
    QMainWindow, QDialog {{ background: {t['bg']}; }}
    QMainWindow::separator {{ background: {t['border_soft']}; }}
    QWidget#rail {{
        background: {t['bg_rail']}; border-right: 1px solid {t['border']};
    }}
    QWidget#railBrand, QWidget#railNavHost {{ background: transparent; }}
    QScrollArea#railScroll, QScrollArea#railScroll > QWidget > QWidget {{
        background: transparent; border: none;
    }}
    QFrame#navRow {{ background: transparent; border-radius: {RADII['chip']}px; }}
    QFrame#navRow[active="true"] {{ background: {t['rail_active_bg']}; }}
    QWidget#body {{ background: {t['bg']}; }}
    QWidget#topBar {{
        background: {t['bg']}; border-bottom: 1px solid {t['border_soft']};
    }}
    QLabel {{ background: transparent; }}
    """


def _type(t: dict[str, str]) -> str:
    """Hierarchy: page title, page subtitle, section title, body, caption."""
    return f"""
    QLabel#brand {{
        font-size: {TYPE_SCALE['title']}px; font-weight: 800; letter-spacing: 2px;
        color: {t['text']};
    }}
    QLabel#brandSub {{
        color: {t['accent']}; font-size: {TYPE_SCALE['caption']}px;
        font-weight: 700; letter-spacing: 2px;
    }}
    QLabel#railSection {{
        color: {t['text_faint']}; font-size: {TYPE_SCALE['caption']}px;
        font-weight: 700; letter-spacing: 1.6px;
        padding: {SPACE['md'] + SPACE['hairline']}px {SPACE['sm']}px {SPACE['hairline']}px
                 {SPACE['sm']}px;
    }}
    /* row 2506: the rail's HUD / MAIN / INTELLIGENCE / SYSTEM micro-caps */
    QLabel#railCaption {{
        color: {t['text_faint']}; font-size: {TYPE_SCALE['caption']}px;
        font-weight: 800; letter-spacing: 1.8px;
        padding: {SPACE['sm'] - SPACE['hairline'] + 2}px {SPACE['xs'] + 2}px
                 {SPACE['hairline']}px {SPACE['xs'] + 2}px;
    }}
    QLabel#railCaption[collapsed="true"] {{ padding: 0px; }}
    /* page level: one h1 and one line of context, same on every page */
    QLabel#panelTitle, QLabel#pageTitle {{
        font-size: {TYPE_SCALE['title']}px; font-weight: 700; letter-spacing: 0.2px;
        color: {t['text']};
    }}
    QLabel#panelSub, QLabel#pageSubtitle {{
        color: {t['text_dim']}; font-size: {TYPE_SCALE['caption']}px;
    }}
    /* section level: every card header, table caption and panel title */
    QLabel#sectionTitle {{
        color: {t['text']}; font-size: {TYPE_SCALE['subtitle']}px;
        font-weight: 700; letter-spacing: 0.1px;
    }}
    QLabel#sectionSubtitle, QLabel#sectionNote {{
        color: {t['text_dim']}; font-size: {TYPE_SCALE['caption']}px;
    }}
    QLabel#privacyHeadline {{
        color: {t['text']}; font-size: {TYPE_SCALE['hero']}px; font-weight: 700;
    }}
    QLabel#bodyText {{ color: {t['text']}; font-size: {TYPE_SCALE['body']}px; }}
    QLabel#heroValue {{
        font-size: {TYPE_SCALE['hero']}px; font-weight: 800; letter-spacing: 2px;
        color: {t['accent']};
    }}
    QLabel#clock {{ color: {t['text']}; font-size: {TYPE_SCALE['lead']}px; font-weight: 600; }}
    QLabel#clockDate {{
        color: {t['text_faint']}; font-size: {TYPE_SCALE['caption']}px;
        letter-spacing: 0.6px;
    }}
    QLabel#muted {{ color: {t['text_dim']}; font-size: {TYPE_SCALE['caption']}px; }}
    QLabel#modelActive {{ color: {t['success']}; font-size: {TYPE_SCALE['caption']}px; font-weight: 600; }}
    QLabel#modelBad {{ color: {t['warn']}; font-size: {TYPE_SCALE['caption']}px; font-weight: 600; }}
    QLabel#mono {{
        color: {t['text_dim']}; font-size: {TYPE_SCALE['caption']}px;
    }}
    QLabel#cardCaption {{
        color: {t['text_faint']}; font-size: {TYPE_SCALE['caption']}px;
        font-weight: 700; letter-spacing: 1px;
    }}
    QLabel#cardValue {{ font-size: {TYPE_SCALE['title'] - 4}px; font-weight: 700; color: {t['text']}; }}
    QLabel#cardDetail {{ color: {t['text_dim']}; font-size: {TYPE_SCALE['caption']}px; }}
    QLabel#chipCaption {{
        color: {t['text_faint']}; font-size: {TYPE_SCALE['caption']}px;
        font-weight: 700; letter-spacing: 0.8px;
    }}
    QLabel#chipValue {{ font-size: {TYPE_SCALE['body']}px; font-weight: 600; }}
    QLabel#error, QLabel#fieldError {{ color: {t['danger']}; font-size: {TYPE_SCALE['caption']}px; }}
    QLabel#fieldLabel {{ font-size: {TYPE_SCALE['caption']}px; font-weight: 600; color: {t['text']}; }}
    QLabel#statusOk {{ color: {t['success']}; font-size: {TYPE_SCALE['caption']}px; }}
    QLabel#statusBad {{ color: {t['danger']}; font-size: {TYPE_SCALE['caption']}px; }}
    QLabel#statusMuted {{ color: {t['text_dim']}; font-size: {TYPE_SCALE['caption']}px; }}
    QLabel#dotMuted {{ color: {t['text_faint']}; }}
    QLabel#dotOk {{ color: {t['success']}; }}
    QLabel#dotBad {{ color: {t['danger']}; }}
    QLabel#footerPath {{ color: {t['text_dim']}; font-size: {TYPE_SCALE['caption']}px; }}
    QLabel#unsavedDot {{ color: {t['warn']}; font-size: {TYPE_SCALE['subtitle']}px; font-weight: 700; }}
    QLabel#banner {{
        background: {t['banner_bg']}; color: {t['warn']};
        border: 1px solid {t['banner_border']};
        border-radius: {RADII['input']}px; padding: {SPACE['xs']}px {SPACE['sm'] - SPACE['hairline']}px;
        font-size: {TYPE_SCALE['caption']}px;
    }}
    QLabel#banner[bad="true"] {{
        background: {t['banner_bad_bg']}; color: {t['danger']};
        border-color: {t['banner_bad_border']};
    }}
    """


def _surfaces(t: dict[str, str]) -> str:
    """Cards, chips, sections and list rows: one surface language."""
    return f"""
    QFrame#card, QFrame#chip, QFrame#hero, QFrame#micCard {{
        background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                    stop:0 {t['surface']}, stop:1 {t['surface_alt']});
        border: 1px solid {t['border']};
        border-radius: {RADII['card']}px;
    }}
    QFrame#hero {{ border: 1px solid {t['border_glow']}; }}
    QFrame#chip {{ border-radius: {RADII['chip']}px; }}
    QFrame#section, QFrame#listGroup {{
        background: {t['surface']}; border: 1px solid {t['border_soft']};
        border-radius: {RADII['card']}px;
    }}
    {_sections_selector(t)}
    QFrame#voiceBlock {{
        background: {t['surface_alt']}; border: 1px solid {t['border']};
        border-radius: {RADII['chip']}px;
    }}
    QFrame#agentRow, QFrame#taskRow, QFrame#listRow {{
        background: {t['surface_alt']}; border: 1px solid {t['border_soft']};
        border-radius: {RADII['input']}px;
    }}
    QFrame#agentRow:hover, QFrame#taskRow:hover, QFrame#listRow:hover {{
        background: {t['row_hover']}; border-color: {t['border_hover']};
    }}
    QFrame#listRow[selected="true"] {{
        background: {t['row_selected']}; border-color: {t['accent_faint']};
    }}
    QFrame#agentRowOff {{
        background: transparent; border: 1px dashed {t['border_soft']};
        border-radius: {RADII['input']}px;
    }}
    QLabel#agentRowTitle {{ color: {t['text']}; font-size: {TYPE_SCALE['body']}px; font-weight: 700; }}
    QLabel#agentRowDetail {{ color: {t['text_dim']}; font-size: {TYPE_SCALE['caption']}px; }}
    QLabel#agentRowOffTitle {{ color: {t['text_faint']}; font-size: {TYPE_SCALE['body']}px; font-weight: 700; }}
    QLabel#agentRowOffDetail {{ color: {t['text_faint']}; font-size: {TYPE_SCALE['caption']}px; }}
    QFrame#commandBar {{
        background: {t['surface']}; border: 1px solid {t['border']};
        border-radius: {RADII['pill']}px;
    }}
    QFrame#statusPanel {{
        background: {t['surface']}; border: 1px solid {t['border_soft']};
        border-radius: {RADII['card']}px;
    }}
    /* Things > Tasks: the list sits on the same card as a Settings section */
    QWidget#tasksPanel {{
        background: {t['surface']}; border: 1px solid {t['border_soft']};
        border-radius: {RADII['card']}px;
    }}
    /* Things > Tasks: the due chip reads normal, then warning, then overdue */
    QLabel#taskSection {{
        color: {t['text_faint']}; font-size: {TYPE_SCALE['caption']}px;
        font-weight: 700; letter-spacing: 1px; padding-top: {SPACE['xs']}px;
    }}
    QLabel#taskDue {{ color: {t['text_dim']}; font-size: {TYPE_SCALE['caption']}px; }}
    QLabel#taskDue[tone="soon"] {{ color: {t['warn']}; font-weight: 600; }}
    QLabel#taskDue[overdue="true"] {{ color: {t['danger']}; font-weight: 600; }}
    QLabel#taskStatus {{ padding: 2px 0; color: {t['text_dim']}; font-size: {TYPE_SCALE['caption']}px; }}
    """


def _controls(t: dict[str, str]) -> str:
    """Buttons, nav, pills and toggles with hover / pressed / disabled states."""
    return f"""
    QPushButton {{
        background: {t['bg_hover']}; color: {t['text']};
        border: 1px solid {t['border_strong']};
        border-radius: {RADII['input']}px;
        padding: {SPACE['xs']}px {SPACE['sm']}px;
        font-size: {TYPE_SCALE['body']}px;
        min-height: 16px;
    }}
    QPushButton:hover {{ background: {t['button_hover']}; border-color: {t['accent']}; }}
    QPushButton:pressed {{ background: {t['pressed_bg']}; border-color: {t['accent_pressed']}; }}
    QPushButton:disabled {{
        color: {t['text_faint']}; background: {t['disabled_bg']};
        border-color: {t['border_soft']};
    }}
    QPushButton#accent {{
        background: {t['accent']}; color: {t['accent_ink']}; border: none;
        font-weight: 700; letter-spacing: 0.4px;
    }}
    QPushButton#accent:hover {{ background: {t['accent_hi']}; }}
    QPushButton#accent:pressed {{ background: {t['accent_pressed']}; }}
    QPushButton#accent:disabled {{ background: {t['accent_disabled']}; color: {t['text_faint']}; }}
    QPushButton#ghost {{
        background: transparent; border: 1px solid {t['border_strong']}; color: {t['text_dim']};
    }}
    QPushButton#ghost:hover {{ border-color: {t['accent']}; color: {t['text']}; }}
    QPushButton#ghost:pressed {{ background: {t['pressed_bg']}; }}
    QPushButton#nav {{
        background: transparent; border: none; border-radius: {RADII['chip']}px;
        color: {t['text_dim']}; text-align: left;
        padding: 0px {SPACE['xs'] + 2}px;
        font-size: {TYPE_SCALE['body']}px; min-height: 40px;
    }}
    QPushButton#nav:hover {{ background: {t['nav_hover']}; color: {t['text']}; }}
    QPushButton#nav:pressed {{ background: {t['pressed_bg']}; }}
    QPushButton#nav:checked {{
        background: {t['rail_active_bg']}; color: {t['accent']}; font-weight: 600;
    }}
    QPushButton#nav[collapsed="true"] {{ padding: 0px; text-align: center; }}
    QFrame#navBar {{ background: {t['accent']}; border-radius: 1px; }}
    QPushButton#railToggle {{
        background: transparent; border: none; border-radius: {RADII['control']}px;
        padding: 0px;
    }}
    QPushButton#railToggle:hover {{ background: {t['nav_hover']}; }}
    QPushButton#railToggle:pressed {{ background: {t['pressed_bg']}; }}
    QPushButton#statusPill {{
        border-radius: {RADII['pill']}px; padding: {SPACE['xs'] - 2}px {SPACE['sm'] - SPACE['hairline']}px;
        font-weight: 600; background: {t['surface_alt']};
        border: 1px solid {t['border_strong']};
    }}
    QPushButton#statusPill:hover {{ background: {t['button_hover']}; }}
    QPushButton#statusPill[tone="ok"] {{ color: {t['success']}; }}
    QPushButton#statusPill[tone="warn"] {{ color: {t['warn']}; border-color: {t['warn']}; }}
    QPushButton#statusPill[tone="muted"] {{ color: {t['text_dim']}; }}
    QPushButton#voiceOrb {{ background: transparent; border: none; padding: 0px; }}
    QPushButton#voiceOrb:focus, QPushButton#voiceOrb:hover {{ border: none; background: transparent; }}
    QPushButton#sectionHeader {{ text-align: left; }}
    QPushButton#typeLink {{
        background: transparent; border: none; color: {t['accent']};
        font-size: {TYPE_SCALE['caption']}px; text-decoration: underline;
        padding: 2px {SPACE['xs'] - 2}px;
    }}
    QPushButton#typeLink:hover {{ color: {t['accent_hi']}; }}
    QPushButton#moreNav {{
        background: transparent; border: none; border-radius: {RADII['chip']}px;
        color: {t['text_dim']}; text-align: left;
        padding: 0px {SPACE['xs'] + 2}px;
        font-size: {TYPE_SCALE['body']}px; font-weight: 600; min-height: 40px;
    }}
    QPushButton#moreNav:hover {{ background: {t['nav_hover']}; color: {t['text']}; }}
    QPushButton#moreNav:checked {{ background: {t['rail_active_bg']}; color: {t['accent']}; }}
    QPushButton#moreNav[collapsed="true"] {{ padding-left: 18px; text-align: left; }}
    QCheckBox#toggle[collapsed="true"] {{ spacing: 0px; padding-left: 12px; }}
    QPushButton#stopVoice {{
        background: transparent; border: 1px solid {t['danger']}; color: {t['danger']};
        border-radius: {RADII['pill']}px; padding: {SPACE['xs'] - 2}px {SPACE['sm']}px;
        font-weight: 700;
    }}
    QPushButton#stopVoice:hover {{ background: {t['danger_soft']}; }}
    QPushButton#stopVoice:pressed {{ background: {t['banner_bad_bg']}; }}
    QPushButton#stopVoice:disabled {{ color: {t['text_faint']}; border-color: {t['border_soft']}; }}
    QPushButton#micRound {{
        background: {t['accent']}; border: none; border-radius: {RADII['pill']}px; padding: 0px;
    }}
    QPushButton#micRound:hover {{ background: {t['accent_hi']}; }}
    QPushButton#micRound:pressed {{ background: {t['accent_pressed']}; }}
    QPushButton#micRound[recording="true"] {{ background: {t['danger']}; }}
    QPushButton#micRound[pulse="true"] {{ background: {t['pulse']}; }}
    QPushButton#micLarge {{
        background: {t['accent']}; border: 2px solid {t['border_glow']};
        border-radius: {RADII['pill']}px; padding: 0px;
    }}
    QPushButton#micLarge:hover {{ background: {t['accent_hi']}; }}
    QPushButton#micLarge:pressed {{ background: {t['accent_pressed']}; }}
    QPushButton#micLarge[voice="listening"] {{ background: {t['danger']}; border-color: {t['pulse']}; }}
    QPushButton#micLarge[voice="pulse"] {{ background: {t['pulse']}; border-color: {t['pulse_soft']}; }}
    QPushButton#micLarge[voice="thinking"] {{ background: {t['thinking_bg']}; border-color: {t['accent_faint']}; }}
    QPushButton#micLarge[voice="speaking"] {{ background: {t['thinking_bg']}; border-color: {t['success']}; }}
    QCheckBox {{ color: {t['text']}; spacing: {SPACE['xs']}px; font-size: {TYPE_SCALE['body']}px; }}
    QCheckBox::indicator {{
        width: 16px; height: 16px; border-radius: {RADII['control'] - 2}px;
        border: 1px solid {t['border_strong']}; background: {t['surface_alt']};
    }}
    QCheckBox::indicator:hover {{ border-color: {t['accent']}; background: {t['row_hover']}; }}
    QCheckBox::indicator:pressed {{ background: {t['pressed_bg']}; }}
    QCheckBox::indicator:checked {{ background: {t['accent']}; border-color: {t['accent']}; }}
    QCheckBox#toggle {{ spacing: {SPACE['sm'] - SPACE['hairline']}px; font-size: {TYPE_SCALE['body']}px; }}
    QCheckBox#toggle::indicator {{
        width: 34px; height: 18px; border-radius: 9px;
        border: 1px solid {t['border_strong']}; background: {t['surface_alt']};
    }}
    QCheckBox#toggle::indicator:checked {{ background: {t['accent']}; border-color: {t['accent']}; }}
    QLabel#talkLabel {{ font-size: {TYPE_SCALE['caption']}px; font-weight: 600; color: {t['text_dim']}; }}
    QLabel#talkLabel[recording="true"] {{ color: {t['danger']}; }}
    QLabel#voiceState {{ font-size: {TYPE_SCALE['title'] - 1}px; font-weight: 700; color: {t['text']}; }}
    QLabel#voiceState[voice="listening"] {{ color: {t['danger']}; }}
    QLabel#voiceState[voice="thinking"] {{ color: {t['accent']}; }}
    QLabel#voiceState[voice="speaking"] {{ color: {t['success']}; }}
    QLabel#voiceHint {{ font-size: {TYPE_SCALE['caption']}px; color: {t['text_dim']}; }}
    QLabel#voiceSpinner {{
        font-family: "SF Mono", Menlo, monospace; font-size: {TYPE_SCALE['subtitle']}px;
        color: {t['accent']};
    }}
    QWidget#voiceDeck {{ background: transparent; }}
    """


def _inputs(t: dict[str, str], mode: str) -> str:
    """Text fields, combos and spins: same border, same focus, same radius."""
    return f"""
    QLineEdit, QTextEdit, QPlainTextEdit {{
        background: {t['surface_alt']}; color: {t['text']};
        border: 1px solid {t['border_strong']};
        border-radius: {RADII['input']}px;
        padding: {SPACE['xs']}px {SPACE['sm'] - SPACE['hairline']}px;
        selection-background-color: {t['accent']}; selection-color: {t['accent_ink']};
    }}
    QLineEdit:hover, QTextEdit:hover, QPlainTextEdit:hover {{ border-color: {t['border_hover']}; }}
    QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus {{ border-color: {t['accent']}; }}
    QLineEdit:disabled, QTextEdit:disabled, QPlainTextEdit:disabled {{
        color: {t['text_faint']}; background: {t['disabled_bg']};
        border-color: {t['border_soft']};
    }}
    QLineEdit#commandInput {{
        background: transparent; border: none;
        font-size: {TYPE_SCALE['lead']}px; padding: {SPACE['hairline']}px 6px;
    }}
    QLineEdit#search {{
        background: {t['surface_alt']}; border: 1px solid {t['border_strong']};
        border-radius: {RADII['pill']}px;
        padding: {SPACE['hairline'] + 2}px {SPACE['sm'] - SPACE['hairline']}px;
        font-size: {TYPE_SCALE['caption']}px; color: {t['text']};
    }}
    QLineEdit#search:focus {{ border-color: {t['accent']}; }}
    QTextEdit#readout {{ padding: {SPACE['sm'] - SPACE['hairline']}px; background: {t['surface_sunken']}; }}
    QTextEdit#transcript {{ padding: {SPACE['xs']}px; }}
    QComboBox {{
        background: {t['surface_alt']}; color: {t['text']};
        border: 1px solid {t['border_strong']};
        border-radius: {RADII['input']}px;
        padding: {SPACE['xs'] - 2}px {SPACE['sm'] - SPACE['hairline']}px;
        min-width: 160px;
    }}
    QComboBox:hover {{ border-color: {t['border_hover']}; }}
    QComboBox:focus {{ border-color: {t['accent']}; }}
    QComboBox::drop-down {{ border: none; width: 20px; }}
    QComboBox::down-arrow {{
        image: url("{asset(f'chevron-down-{mode}.svg')}");
        width: 10px; height: 6px; margin-right: {SPACE['xs']}px;
    }}
    QComboBox QAbstractItemView {{
        background: {t['surface']}; color: {t['text']};
        border: 1px solid {t['border']};
        selection-background-color: {t['accent_faint']};
        selection-color: {t['text']};
        outline: none;
    }}
    QComboBox QAbstractItemView::item {{ padding: {SPACE['xs'] - 2}px {SPACE['xs']}px; }}
    QComboBox QAbstractItemView::item:hover {{ background: {t['row_hover']}; }}
    QSpinBox, QDoubleSpinBox {{
        background: {t['surface_alt']}; color: {t['text']};
        border: 1px solid {t['border_strong']};
        border-radius: {RADII['input']}px;
        padding: {SPACE['xs'] - 2}px {SPACE['xs']}px; min-width: 110px;
    }}
    QSpinBox:hover, QDoubleSpinBox:hover {{ border-color: {t['border_hover']}; }}
    QSpinBox:focus, QDoubleSpinBox:focus {{ border-color: {t['accent']}; }}
    QSpinBox::up-button, QDoubleSpinBox::up-button,
    QSpinBox::down-button, QDoubleSpinBox::down-button {{
        background: {t['spin_bg']}; width: 16px; border: none;
        border-radius: {RADII['control'] - 2}px; margin: 2px;
    }}
    QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
        image: url("{asset(f'chevron-up-{mode}.svg')}"); width: 10px; height: 6px;
    }}
    QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
        image: url("{asset(f'chevron-down-{mode}.svg')}"); width: 10px; height: 6px;
    }}
    QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
    QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{
        background: {t['spin_bg_hover']};
    }}
    QGroupBox {{
        background: {t['surface']}; border: 1px solid {t['border_soft']};
        border-radius: {RADII['card']}px;
        margin-top: {SPACE['sm']}px; padding: {SPACE['sm']}px {SPACE['sm'] - SPACE['hairline']}px
                 {SPACE['xs']}px {SPACE['sm'] - SPACE['hairline']}px;
    }}
    QGroupBox::title {{
        subcontrol-origin: margin; subcontrol-position: top left;
        left: {SPACE['sm'] - SPACE['hairline']}px; padding: 0 6px; color: {t['accent']};
        font-size: {TYPE_SCALE['caption']}px; font-weight: 700; letter-spacing: 1.4px;
    }}
    """


def _lists(t: dict[str, str]) -> str:
    """Tables, lists and tabs: one row language, with hover and selection."""
    return f"""
    QTableWidget, QTableView {{
        background: {t['surface_sunken']}; alternate-background-color: {t['surface']};
        color: {t['text']}; border: 1px solid {t['border_soft']};
        border-radius: {RADII['input']}px; gridline-color: {t['border_soft']};
        selection-background-color: {t['row_selected']}; selection-color: {t['text']};
    }}
    QTableWidget::item, QTableView::item {{ padding: {SPACE['xs'] - 2}px {SPACE['xs']}px; }}
    QTableWidget::item:hover, QTableView::item:hover {{ background: {t['row_hover']}; }}
    QHeaderView::section {{
        background: {t['header_bg']}; color: {t['text_dim']};
        border: none; border-bottom: 1px solid {t['border']};
        padding: {SPACE['xs'] - 2}px {SPACE['xs']}px;
        font-size: {TYPE_SCALE['caption']}px; font-weight: 700;
    }}
    QListWidget, QListView {{
        background: transparent; color: {t['text']};
        border: none; outline: none;
    }}
    QListWidget::item, QListView::item {{
        border-radius: {RADII['input']}px;
        padding: {SPACE['xs']}px {SPACE['sm'] - SPACE['hairline']}px;
        margin: 2px 0;
    }}
    QListWidget::item:hover, QListView::item:hover {{ background: {t['row_hover']}; }}
    QListWidget::item:selected, QListView::item:selected {{
        background: {t['row_selected']}; color: {t['text']};
    }}
    QTabWidget::pane {{
        background: {t['surface']}; border: 1px solid {t['border_soft']};
        border-radius: {RADII['card']}px; top: -1px;
    }}
    QTabBar::tab {{
        background: transparent; color: {t['text_dim']};
        border: none; border-bottom: 2px solid transparent;
        padding: {SPACE['xs']}px {SPACE['md'] - SPACE['sm']}px;
        margin-right: 2px; font-size: {TYPE_SCALE['body']}px;
    }}
    QTabBar::tab:hover {{ color: {t['text']}; background: {t['row_hover']}; }}
    QTabBar::tab:selected {{
        color: {t['accent']}; border-bottom: 2px solid {t['accent']}; font-weight: 700;
    }}
    QTabBar::tab:disabled {{ color: {t['text_faint']}; }}
    """


def _chrome(t: dict[str, str]) -> str:
    """Scrollbars, menus, splitters, status bar and the settings footer."""
    return f"""
    QScrollArea {{ border: none; background: transparent; }}
    QScrollArea > QWidget > QWidget {{ background: transparent; }}
    QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
    QScrollBar::handle:vertical {{
        background: {t['scroll_handle']}; border-radius: 4px; min-height: 30px;
    }}
    QScrollBar::handle:vertical:hover {{ background: {t['scroll_handle_hover']}; }}
    QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
    QScrollBar::handle:horizontal {{
        background: {t['scroll_handle']}; border-radius: 4px; min-width: 30px;
    }}
    QScrollBar::handle:horizontal:hover {{ background: {t['scroll_handle_hover']}; }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0px; }}
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0px; }}
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: none; }}
    QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{ background: none; }}
    QSplitter::handle {{ background: {t['border_soft']}; }}
    QSplitter::handle:hover {{ background: {t['border_hover']}; }}
    QMenuBar {{ background: {t['bg_rail']}; color: {t['text']}; }}
    QMenuBar::item {{ background: transparent; padding: 5px 10px; }}
    QMenuBar::item:selected {{ background: {t['bg_hover']}; border-radius: 5px; }}
    QMenu {{
        background: {t['surface']}; color: {t['text']};
        border: 1px solid {t['border']}; padding: 6px;
    }}
    QMenu::item {{ padding: 6px 22px; border-radius: {RADII['control']}px; }}
    QMenu::item:selected {{ background: {t['accent_faint']}; }}
    QMenu::item:disabled {{ color: {t['text_faint']}; }}
    QMenu::separator {{ height: 1px; background: {t['border']}; margin: 4px 8px; }}
    QToolTip {{
        background: {t['surface']}; color: {t['text']};
        border: 1px solid {t['border']}; padding: 5px;
    }}
    QWidget#settingsFooter {{ background: {t['bg']}; border-top: 1px solid {t['border_soft']}; }}
    QWidget#transcriptHost {{ background: {t['bg']}; }}
    QStatusBar {{
        background: {t['bg_rail']}; color: {t['text_dim']};
        border-top: 1px solid {t['border_soft']};
    }}
    QStatusBar QLabel {{ color: {t['text_dim']}; font-size: {TYPE_SCALE['caption']}px; padding: 0 8px; }}
    QStatusBar::item {{ border: none; }}
    """


def _messages(t: dict[str, str]) -> str:
    """Chat bubbles and the trace card."""
    return f"""
    QFrame#bubbleUser, QFrame#bubbleAssistant, QFrame#bubbleSystem,
    QFrame#bubbleThinking {{
        border-radius: {RADII['card']}px; border: 1px solid {t['border']};
    }}
    QFrame#bubbleUser {{ background: {t['bubble_user_bg']}; border-color: {t['bubble_user_border']}; }}
    QFrame#bubbleAssistant {{
        background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                    stop:0 {t['surface']}, stop:1 {t['surface_alt']});
    }}
    QFrame#bubbleSystem {{ background: transparent; border-color: {t['border_soft']}; }}
    QFrame#bubbleThinking {{ background: {t['surface']}; border-style: dashed; }}
    QLabel#bubbleText {{ background: transparent; font-size: {TYPE_SCALE['body']}px; }}
    QLabel#bubbleMeta {{ background: transparent; color: {t['text_faint']}; font-size: {TYPE_SCALE['caption']}px; }}
    """


def _states(t: dict[str, str]) -> str:
    """Keyboard focus drawn the same way everywhere, on top of ``focus_qss``."""
    ring = t.get("focus_ring", t["accent"])
    return f"""
    QFrame#card:hover, QFrame#section:hover {{ border-color: {t['border_hover']}; }}
    QTableWidget:focus, QListView:focus, QListWidget:focus {{ border: 2px solid {ring}; }}
    QTabBar::tab:focus {{ color: {t['text']}; }}
    QGroupBox:focus {{ border: 2px solid {ring}; }}
    QPushButton#accent:focus, QPushButton#accent:pressed:focus {{
        border: 2px solid {ring};
    }}
    """


def build_qss(theme: str = DEFAULT_THEME, *, scale: float = 1.0) -> str:
    """The one stylesheet: tokens in, QSS out (font floor + UI scale applied)."""
    name = theme if theme in ("dark", "light") else DEFAULT_THEME
    t = THEMES[name]
    sheet = "\n".join(
        (_base(t), _type(t), _surfaces(t), _controls(t), _inputs(t, name),
         _lists(t), _chrome(t), _messages(t))
    )
    sheet += focus_qss(t) + _states(t)
    return finalize_qss(sheet, scale=scale)


def toast_qss(theme: dict[str, str] | None = None) -> str:
    """The floating toast: a small card, no fixed font size (it follows the app)."""
    t = theme or active_tokens()
    surface = t.get("surface", THEMES[DEFAULT_THEME]["surface"])
    text = t.get("text", THEMES[DEFAULT_THEME]["text"])
    border = t.get("border_strong", t.get("accent", THEMES[DEFAULT_THEME]["border"]))
    return (
        f"QLabel#toast {{ background: {surface}; color: {text};"
        f" border: 1px solid {border}; border-radius: {RADII['chip']}px;"
        f" padding: {SPACE['xs'] + 2}px {SPACE['sm'] + 2}px; }}"
    )
