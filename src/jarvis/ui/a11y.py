"""Accessibility helpers: names, descriptions, focus policy, tab order (R24).

A screen reader needs a name on every control. Most controls already carry
visible text, a tooltip or a placeholder, so `apply_names` reuses those; icon
only controls and custom-painted widgets get an explicit name from the window.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Iterable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractItemView,
    QAbstractSpinBox,
    QComboBox,
    QLineEdit,
    QMenuBar,
    QPlainTextEdit,
    QSlider,
    QTabBar,
    QTextEdit,
    QWidget,
)

from .. import i18n

ACTIONABLE = (
    QAbstractButton, QComboBox, QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox,
    QAbstractItemView, QSlider, QTabBar,
)


def describe(widget: QWidget, name: str, description: str = "", *, focus: bool = True) -> None:
    """Set the accessible name/description; make the widget reachable by Tab."""
    widget.setAccessibleName(name)
    if description:
        widget.setAccessibleDescription(description)
    if focus and widget.focusPolicy() == Qt.FocusPolicy.NoFocus:
        widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)


def _guess_name(widget: QWidget) -> str:
    if isinstance(widget, QAbstractButton):
        text = widget.text().replace("&", "").strip()
        if text:
            return text
    if isinstance(widget, (QLineEdit, QTextEdit, QPlainTextEdit)):
        placeholder = widget.placeholderText().strip()
        if placeholder:
            return placeholder
    tip = widget.toolTip().strip()
    if tip:
        return tip.split(".")[0][:80]
    return ""


def _inside_combo(widget: QWidget) -> bool:
    node = widget.parent()
    while node is not None:
        if isinstance(node, QComboBox):
            return True
        node = node.parent()
    return False


def _name_of(widget: QWidget) -> str:
    return widget.accessibleName().strip() or _guess_name(widget)


def apply_names(root: QWidget, language: str | None = None) -> list[QWidget]:
    """Name every actionable child that has no accessible name yet.

    Returns the widgets that still have no name (the test asserts it is empty,
    so a new unnamed control shows up as a failing test, not a silent gap).
    Inner pieces take their owner's name: the text box of an editable combo or
    a spin box is named like the combo or spin box, and the clear button of a
    line edit reads "Clear <name>".
    """
    missing: list[QWidget] = []
    for child in root.findChildren(QWidget):
        if not isinstance(child, ACTIONABLE):
            continue
        parent = child.parent()
        if isinstance(child, QLineEdit) and isinstance(parent, (QComboBox, QAbstractSpinBox)):
            # the inner text box: same name as its owner
            if not child.accessibleName().strip():
                owner = _name_of(parent)
                if owner:
                    child.setAccessibleName(owner)
                elif not child.objectName().startswith("qt_"):
                    missing.append(child)
            continue
        if isinstance(child, QAbstractButton) and isinstance(parent, QLineEdit):
            # the line edit's built-in clear button (no text, no tooltip)
            if not child.accessibleName().strip():
                owner = _name_of(parent)
                child.setAccessibleName(
                    i18n.t("a11y.clear", language).format(name=owner) if owner
                    else i18n.t("a11y.clear_plain", language)
                )
            continue
        if _inside_combo(child):
            continue  # the combo's own popup list
        if (child.objectName().startswith("qt_") and not isinstance(child, QTabBar)) or isinstance(
            parent, QMenuBar
        ):
            continue  # Qt-internal pieces (menu bar overflow button etc.)
        if child.accessibleName().strip():
            continue
        guess = _guess_name(child)
        if guess:
            child.setAccessibleName(guess)
        else:
            missing.append(child)
    return missing


def tab_chain(widgets: Iterable[QWidget]) -> None:
    """Make Tab visit `widgets` in this order (skips hidden/None entries)."""
    chain = [w for w in widgets if w is not None]
    for first, second in zip(chain, chain[1:]):
        QWidget.setTabOrder(first, second)


ACTIVATION_KEYS = (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter)


def is_activation(event) -> bool:
    """True for a first Space / Return / Enter press, no modifiers.

    A held key sends auto-repeat presses; those are not activations (a held
    Space must not click the orb over and over).
    """
    if event.isAutoRepeat():
        return False
    return event.key() in ACTIVATION_KEYS and not (
        event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier)
    )


def paint_focus_ring(painter, rect, colour, radius: float = 8.0, width: float = 2.0) -> None:
    """A visible 2 px ring around a custom-painted widget that has keyboard focus."""
    from PySide6.QtGui import QColor, QPen

    painter.save()
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(QColor(colour), width))
    painter.drawRoundedRect(rect.adjusted(1, 1, -1, -1), radius, radius)
    painter.restore()


# -- the macOS "Reduce motion" preference ------------------------------------------

_OS_MOTION_KEYS = (
    ("com.apple.universalaccess", "reduceMotion"),
    ("com.apple.Accessibility", "ReduceMotionEnabled"),
)


def os_reduce_motion(runner=None, platform: str | None = None) -> bool:
    """True when macOS Accessibility > Display > Reduce motion is on.

    Read with `defaults read` (no PyObjC needed). Anything unreadable means
    False, so a view preference never blocks start. A headless run
    (JARVIS_QT_NO_MIC) has no user session to ask, so it answers False
    unless a runner is injected (tests).
    """
    if runner is None:
        if os.environ.get("JARVIS_QT_NO_MIC"):
            return False
        runner = subprocess.run
    if (platform or sys.platform) != "darwin":
        return False
    for domain, key in _OS_MOTION_KEYS:
        try:
            done = runner(["defaults", "read", domain, key], capture_output=True, text=True,
                          timeout=2)
        except Exception:  # noqa: BLE001 - never block the window on a preference
            return False
        if getattr(done, "returncode", 1) == 0:
            return str(done.stdout).strip().lower() in ("1", "true", "yes")
    return False
