"""The monospace font of the window. A leaf module: it imports nothing from jarvis."""

from __future__ import annotations

from PySide6.QtGui import QFont, QFontDatabase

def mono_font(size: int = 12) -> QFont:
    size = max(12, int(size))  # nothing below 12 (ui/theme.MIN_FONT_PX)
    font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
    font.setPointSize(size)
    return font
