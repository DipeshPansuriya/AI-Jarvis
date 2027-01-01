"""Theme maths: contrast, the type floor and the focus ring.

The colour tables and the stylesheet live in ``ui.design`` (row 2477); this
module is the part that keeps them honest:

* text on any surface: at least 4.5:1 (WCAG AA)
* the outline of a control (button, input, combo, checkbox): at least 3:1
  against the window, the card and the input background (WCAG 1.4.11)
* no text smaller than 12 px
* a visible 2 px focus ring on every focusable control
"""

from __future__ import annotations

import re

MIN_FONT_PX = 12
RING_PX = 2


def merge_extra_tokens(themes: dict[str, dict[str, str]]) -> None:
    """Add/override the accessibility tokens in a THEMES table, in place.

    Kept as a thin delegate: the table itself is ``ui.design.EXTRA_TOKENS``.
    """
    from . import design

    for name, extra in design.EXTRA_TOKENS.items():
        if name in themes:
            themes[name].update(extra)


# -- WCAG contrast ----------------------------------------------------------


def _channel(value: int) -> float:
    c = value / 255.0
    return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4


def luminance(color: str) -> float:
    h = color.lstrip("#")[:6]
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return 0.2126 * _channel(r) + 0.7152 * _channel(g) + 0.0722 * _channel(b)


def contrast_ratio(a: str, b: str) -> float:
    hi, lo = sorted((luminance(a), luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


# -- QSS post-processing ----------------------------------------------------

_FONT_RE = re.compile(r"font-size:\s*(\d+(?:\.\d+)?)px")


def finalize_qss(qss: str, *, scale: float = 1.0, floor: int = MIN_FONT_PX) -> str:
    """Raise every font-size below `floor` to it, then apply the UI scale.

    The floor is applied after scaling so a scale below 1.0 can never push a
    caption under 12 px either.
    """
    scale = max(0.9, min(1.4, float(scale or 1.0)))

    def fix(match: re.Match) -> str:
        px = round(float(match.group(1)) * scale)
        return f"font-size: {max(floor, px)}px"

    return _FONT_RE.sub(fix, qss)


def focus_qss(t: dict[str, str]) -> str:
    """Visible keyboard focus for every button, nav item and the orb.

    Buttons draw the ring as a 2 px border; inputs already change their
    border colour, so they get the ring colour too.
    """
    ring = t.get("focus_ring", t["accent"])
    return f"""
    QPushButton:focus {{ border: {RING_PX}px solid {ring}; }}
    QPushButton#nav:focus {{ border: {RING_PX}px solid {ring}; background: {t['nav_hover']}; }}
    QPushButton#accent:focus {{ border: {RING_PX}px solid {ring}; }}
    QPushButton#typeLink:focus {{ border: {RING_PX}px solid {ring}; }}
    QPushButton#ghost:focus, QPushButton#stopVoice:focus,
    QPushButton#statusPill:focus {{ border: {RING_PX}px solid {ring}; }}
    QLineEdit#commandInput:focus {{ border: {RING_PX}px solid {ring}; border-radius: 6px; }}
    QLineEdit#search:focus {{ border: {RING_PX}px solid {ring}; }}
    QCheckBox#toggle::indicator:focus {{ border: {RING_PX}px solid {ring}; }}
    QPushButton#micLarge:focus, QPushButton#micRound:focus {{ border: 3px solid {ring}; }}
    QCheckBox:focus {{ color: {t['text']}; }}
    QCheckBox::indicator:focus {{ border: {RING_PX}px solid {ring}; }}
    QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus, QComboBox:focus,
    QSpinBox:focus, QDoubleSpinBox:focus {{ border: {RING_PX}px solid {ring}; }}
    """


# Scales and colour tables were the other half of this module until row 2477;
# they now live in ``ui.design``. These aliases keep old imports working.
_DELEGATED = frozenset(
    {"EXTRA_TOKENS", "TYPE_SCALE", "SPACE_SCALE", "SPACE", "RADII", "RADIUS", "TOKENS", "THEMES"}
)


def __getattr__(name: str):
    if name in _DELEGATED:
        from . import design

        return getattr(design, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
