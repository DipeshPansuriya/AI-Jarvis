"""Row 2396 lane X3 (review row 25): the toast follows text scaling and moves with its window."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QWidget  # noqa: E402

from jarvis.ui.toast import BOTTOM_GAP, Toast  # noqa: E402
from test_desktop_qt import pump, qapp  # noqa: E402,F401

TOKENS = {"surface": "#101820", "text": "#f0f4f8", "border_strong": "#7a8fa3"}


def make(w=800, h=600):
    host = QWidget()
    host.resize(w, h)
    host.show()
    toast = Toast(host)
    toast.style_from(TOKENS)
    return host, toast


def test_no_fixed_pixel_font_in_the_toast_style(qapp):
    _, toast = make()
    assert "font-size" not in toast.styleSheet()


@pytest.mark.parametrize("base", [13, 18, 24])
def test_text_size_follows_the_app_text_size(qapp, base):
    previous_sheet = qapp.styleSheet()  # restored below: other tests read the app stylesheet
    qapp.setStyleSheet("QWidget { font-size: %dpx; }" % base)
    try:
        host, toast = make()
        toast.show_message("Stopped")
        toast.ensurePolished()
        assert toast.fontInfo().pixelSize() == base
    finally:
        qapp.setStyleSheet(previous_sheet)


def test_toast_stays_centred_at_the_bottom_when_the_window_is_resized(qapp):
    host, toast = make(800, 600)
    toast.show_message("Stopped", detail="I stopped everything.")
    pump(qapp)
    assert toast.x() == (800 - toast.width()) // 2 and toast.y() == 600 - toast.height() - BOTTOM_GAP
    host.resize(500, 400)
    pump(qapp)
    assert toast.x() == (500 - toast.width()) // 2 and toast.y() == 400 - toast.height() - BOTTOM_GAP
    assert toast.isVisible()


def test_toast_never_wider_than_a_narrow_window(qapp):
    host, toast = make(300, 300)
    toast.show_message("A longer calm message that must wrap inside a small window instead of overflowing it")
    pump(qapp)
    assert toast.width() <= 300 and toast.x() >= 0
    host.resize(900, 300)
    pump(qapp)
    assert toast.width() <= 520


def test_a_hidden_toast_is_not_shown_by_a_resize(qapp):
    host, toast = make()
    toast.show_message("Stopped")
    toast.hide_message()
    host.resize(500, 400)
    pump(qapp)
    assert not toast.isVisible()
