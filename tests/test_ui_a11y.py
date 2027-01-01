"""Accessibility pass (row 2351, R24): names, focus, tab order, keyboard."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent, Qt  # noqa: E402
from PySide6.QtGui import QKeyEvent  # noqa: E402
from PySide6.QtWidgets import QAbstractButton, QPushButton, QWidget  # noqa: E402

from jarvis import desktop_qt  # noqa: E402
from jarvis.ui import a11y  # noqa: E402
from test_desktop_qt import win, qapp, pump, _fake_keychain, _fresh_mic_session  # noqa: E402,F401


def _press(widget, key):
    widget.keyPressEvent(QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier))


def test_every_actionable_widget_has_an_accessible_name_on_every_panel(qapp, win):
    unnamed = []
    for key, _label, _sub in desktop_qt.PANELS:
        win.show_panel(key)
        pump(qapp)
        unnamed += [
            f"{key}:{type(w).__name__}:{w.objectName()}" for w in a11y.apply_names(win)
        ]
    assert unnamed == []


def test_the_mic_stop_and_nav_have_names_and_descriptions(qapp, win):
    assert win.big_mic.accessibleName() == "Talk to Jarvis"
    assert win.big_mic.accessibleDescription()
    assert win.stop_button.accessibleName() == "Stop"
    for key, button in win.nav_buttons.items():
        assert button.accessibleName(), key
        assert button.focusPolicy() != Qt.FocusPolicy.NoFocus, key
    assert win.orb.accessibleName() == "Voice orb"
    assert win.voice_level.accessibleName() == "Microphone level"


def test_orb_and_level_bar_activate_from_the_keyboard(qapp, win):
    hits = []
    win.orb.activated.connect(lambda: hits.append("orb"))
    win.voice_level.activated.connect(lambda: hits.append("bar"))
    for widget in (win.orb, win.voice_level):
        assert widget.focusPolicy() == Qt.FocusPolicy.StrongFocus
        for key in (Qt.Key.Key_Space, Qt.Key.Key_Return):
            _press(widget, key)
    assert hits == ["orb", "orb", "bar", "bar"]


def test_space_on_the_orb_drives_the_same_voice_machine_as_a_click(qapp, win, monkeypatch):
    calls = []
    monkeypatch.setattr(win, "_begin_listening", lambda user_initiated=True: calls.append(user_initiated))
    win.orb.activated.emit()
    assert calls == [True]


def test_escape_stops_voice_only_when_something_is_going_on(qapp, win, monkeypatch):
    stops = []
    monkeypatch.setattr(win, "_stop_voice", lambda: stops.append(1))
    win._voice_state = "idle"
    win._escape_stops_voice()
    assert stops == []
    win._voice_state = "speaking"
    win._escape_stops_voice()
    assert stops == [1]
    win._voice_state = "idle"


def test_tab_order_goes_pages_then_advanced_then_search(qapp, win):
    chain = []
    w = win.nav_buttons["hud"]
    seen = set()
    while w is not None and id(w) not in seen and len(chain) < 400:
        seen.add(id(w))
        chain.append(w)
        w = w.nextInFocusChain()
    pages = [chain.index(win.nav_buttons[key]) for key in desktop_qt.PRIMARY_NAV]
    assert pages == sorted(pages)
    assert pages[-1] < chain.index(win.advanced_toggle) < chain.index(win.search)


# -- row 2361 lane F: C1-03 (lists/sliders/tab bars), C1-07 (key auto-repeat) ----


def test_apply_names_reports_unnamed_lists_sliders_and_tab_bars(qapp):
    from PySide6.QtWidgets import QListWidget, QSlider, QTabBar

    host = QWidget()
    for cls in (QListWidget, QSlider, QTabBar):
        cls(host)
    missing = {type(w).__name__ for w in a11y.apply_names(host)}
    assert missing == {"QListWidget", "QSlider", "QTabBar"}


def test_the_teams_list_has_an_accessible_name(qapp, win):
    win.show_panel("teams")
    pump(qapp)
    assert win.teams_list.accessibleName().strip()


def _press_repeat(widget, key, repeat):
    widget.keyPressEvent(
        QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier, "", repeat, 1)
    )


def test_a_held_space_activates_the_orb_once_not_on_every_repeat(qapp, win):
    clicks = []
    win.big_mic.clicked.connect(lambda *_: clicks.append(1))
    _press_repeat(win.big_mic, Qt.Key.Key_Space, False)
    for _ in range(5):
        _press_repeat(win.big_mic, Qt.Key.Key_Space, True)
    assert clicks == [1]


def test_a_held_space_activates_the_level_bar_once(qapp, win):
    seen = []
    win.voice_level.activated.connect(lambda: seen.append(1))
    _press_repeat(win.voice_level, Qt.Key.Key_Space, False)
    for _ in range(5):
        _press_repeat(win.voice_level, Qt.Key.Key_Space, True)
    assert seen == [1]


# -- C1-09: reduced motion defaults from the macOS preference ---------------------


class _Run:
    def __init__(self, outputs):
        self.outputs, self.calls = outputs, []

    def __call__(self, cmd, **kw):
        from types import SimpleNamespace

        self.calls.append(cmd)
        out = self.outputs.get(cmd[3] if len(cmd) > 3 else "", None)
        if out is None:
            return SimpleNamespace(returncode=1, stdout="", stderr="no key")
        return SimpleNamespace(returncode=0, stdout=out, stderr="")


def test_os_reduce_motion_reads_the_macos_preference():
    assert a11y.os_reduce_motion(_Run({"reduceMotion": "1\n"}), platform="darwin") is True
    assert a11y.os_reduce_motion(_Run({"reduceMotion": "0\n"}), platform="darwin") is False
    assert a11y.os_reduce_motion(_Run({"ReduceMotionEnabled": "1\n"}), platform="darwin") is True
    assert a11y.os_reduce_motion(_Run({}), platform="darwin") is False      # key missing
    assert a11y.os_reduce_motion(_Run({"reduceMotion": "1"}), platform="linux") is False
    def boom(*a, **k):
        raise OSError("no defaults binary")
    assert a11y.os_reduce_motion(boom, platform="darwin") is False


def test_the_window_defaults_to_the_os_preference_until_the_user_sets_it(qapp, win, monkeypatch):
    monkeypatch.setattr(a11y, "os_reduce_motion", lambda *a, **k: True)
    monkeypatch.setattr(win.store, "merged", lambda: {"app": {}})
    assert win._read_reduce_motion() is True            # unset: follow macOS
    monkeypatch.setattr(win.store, "merged", lambda: {"app": {"reduce_motion": False}})
    assert win._read_reduce_motion() is False           # the user's own choice wins
    monkeypatch.setattr(win.store, "merged", lambda: {"app": {"reduce_motion": True}})
    assert win._read_reduce_motion() is True


def test_every_actionable_widget_on_settings_has_a_name_including_inner_ones(qapp, win):
    """N-6: walk Settings (every sub-widget, Qt-internal ones excluded) and fail on any unnamed one."""
    from PySide6.QtWidgets import QMenuBar

    win.show()
    win.show_panel("settings")
    pump(qapp)
    page = win.panels["settings"]
    a11y.apply_names(win)     # the same pass the window runs after a rebuild
    unnamed = []
    for w in page.findChildren(QWidget):
        if not isinstance(w, a11y.ACTIONABLE) or w.objectName().startswith("qt_"):
            continue
        if a11y._inside_combo(w):
            continue  # a combo's own popup list is Qt-internal
        if isinstance(w.parent(), (QMenuBar,)):
            continue
        if not w.accessibleName().strip():
            unnamed.append(f"{type(w).__name__}:{w.objectName()}:{w.text() if hasattr(w, 'text') else ''}")
    assert unnamed == []
