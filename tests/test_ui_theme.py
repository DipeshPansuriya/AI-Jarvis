"""Theme tokens, contrast, type floor and focus ring (row 2351, R25)."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import re

import pytest

pytest.importorskip("PySide6")

from jarvis import desktop_qt  # noqa: E402
from jarvis.ui import theme  # noqa: E402

SURFACES = ("bg", "surface", "surface_alt")


@pytest.mark.parametrize("name", ["dark", "light"])
def test_control_borders_reach_3_to_1_on_every_surface(name):
    t = desktop_qt.THEMES[name]
    for surface in SURFACES:
        assert theme.contrast_ratio(t["border_strong"], t[surface]) >= 3.0, (name, surface)


@pytest.mark.parametrize("name", ["dark", "light"])
def test_text_reaches_4_5_to_1_on_every_surface_and_hover(name):
    t = desktop_qt.THEMES[name]
    for role in ("text", "text_dim", "text_faint"):
        for surface in (*SURFACES, "bg_hover"):
            assert theme.contrast_ratio(t[role], t[surface]) >= 4.5, (name, role, surface)


@pytest.mark.parametrize("name", ["dark", "light"])
def test_focus_ring_is_visible_against_the_window(name):
    t = desktop_qt.THEMES[name]
    assert theme.contrast_ratio(t["focus_ring"], t["bg"]) >= 3.0


@pytest.mark.parametrize("name", ["dark", "light"])
def test_no_text_below_12px_in_the_built_stylesheet(name):
    sizes = [float(m) for m in re.findall(r"font-size:\s*(\d+(?:\.\d+)?)px", desktop_qt._qss(name))]
    assert sizes and min(sizes) >= 12


def test_ui_scale_raises_sizes_but_never_below_the_floor():
    assert "font-size: 12px" in theme.finalize_qss("a{font-size: 9px}")
    assert "font-size: 12px" in theme.finalize_qss("a{font-size: 11px}", scale=0.9)
    assert "font-size: 18px" in theme.finalize_qss("a{font-size: 13px}", scale=1.4)


def test_every_button_nav_and_input_has_a_focus_rule():
    sheet = desktop_qt._qss("dark")
    for selector in ("QPushButton:focus", "QPushButton#nav:focus", "QLineEdit:focus",
                     "QComboBox:focus", "QCheckBox::indicator:focus", "QPushButton#micLarge:focus"):
        assert selector in sheet, selector


# -- reduce motion (window level) ---------------------------------------------
# Uses the shared `win` fixture from test_desktop_qt, imported by name below.
from test_desktop_qt import win, qapp, pump, _fake_keychain, _fresh_mic_session  # noqa: E402,F401


def test_reduce_motion_stops_the_30fps_timer_and_persists(qapp, win, tmp_path):
    import yaml

    win.show()
    pump(qapp)
    assert win._anim.isActive()  # motion on by default while visible
    win.reduce_motion_box.setChecked(True)
    pump(qapp)
    assert win._reduce_motion is True
    assert not win._anim.isActive()
    written = yaml.safe_load((tmp_path / "config.yaml").read_text())
    assert written["app"]["reduce_motion"] is True
    phase = win.orb.phase
    win.orb.tick(0.5, 0.9)
    assert win.orb.phase == phase  # the still orb never advances
    win.reduce_motion_box.setChecked(False)
    assert win._anim.isActive()


def test_animation_timer_stops_while_the_window_is_hidden(qapp, win):
    win.show()
    pump(qapp)
    assert win._anim.isActive()
    win.hide()
    pump(qapp)
    assert not win._anim.isActive()


# -- C1-02: id-styled controls must still show the focus ring ------------------


def _ring_pixels(widget, ring, edge_only=True):
    from PySide6.QtGui import QColor

    img = widget.grab().toImage()
    want = QColor(ring).rgb()
    w, h = img.width(), img.height()
    for x in range(w):
        for y in range(h):
            if x > 22 and 2 < y < h - 3 and 2 < x < w - 3:
                continue  # only the outline band (and the left indicator column)
            if img.pixelColor(x, y).rgb() == want:
                return True
    return False


@pytest.mark.parametrize("theme_name", ["dark", "light"])
def test_focus_ring_is_drawn_on_every_id_styled_control(qapp, theme_name):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QCheckBox, QLineEdit, QPushButton, QVBoxLayout, QWidget

    previous_sheet = qapp.styleSheet()  # restored below: other tests read the app stylesheet
    qapp.setStyleSheet(desktop_qt._qss(theme_name))
    host = QWidget()
    lay = QVBoxLayout(host)
    cases = []
    for name in ("ghost", "stopVoice", "statusPill", "accent", "typeLink", "nav"):
        cases.append((name, QPushButton("Hello")))
    cases.append(("commandInput", QLineEdit()))
    cases.append(("search", QLineEdit()))
    cases.append(("toggle", QCheckBox("Option")))
    for name, widget in cases:
        widget.setObjectName(name)
        lay.addWidget(widget)
    host.show()
    host.activateWindow()
    qapp.processEvents()
    ring = desktop_qt.THEMES[theme_name]["focus_ring"]
    missing = []
    try:
        for name, widget in cases:
            widget.setFocus(Qt.TabFocusReason)
            qapp.processEvents()
            if not widget.hasFocus() or not _ring_pixels(widget, ring):
                missing.append(name)
    finally:
        host.close()
        host.deleteLater()
        qapp.processEvents()
        qapp.setStyleSheet(previous_sheet)
    assert missing == []


# -- C1-08: coloured text on hover surfaces, and ink on coloured buttons -------

HOVER_SURFACES = ("bg", "surface", "surface_alt", "bg_hover", "nav_hover", "button_hover",
                  "thinking_bg", "spin_bg_hover")


@pytest.mark.parametrize("name", ["dark", "light"])
def test_coloured_text_reaches_4_5_to_1_on_every_surface_and_hover(name):
    t = desktop_qt.THEMES[name]
    for role in ("accent", "accent2", "success", "warn", "danger", "accent_hi"):
        for surface in HOVER_SURFACES:
            ratio = theme.contrast_ratio(t[role], t[surface])
            assert ratio >= 4.5, (name, role, surface, round(ratio, 2))


@pytest.mark.parametrize("name", ["dark", "light"])
def test_button_ink_reaches_4_5_to_1_on_the_accent_and_its_hover(name):
    t = desktop_qt.THEMES[name]
    for fill in ("accent", "accent_hi", "accent_pressed"):
        assert theme.contrast_ratio(t["accent_ink"], t[fill]) >= 4.5, (name, fill)
