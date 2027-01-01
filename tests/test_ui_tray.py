"""P3-02: tray icon (mute/state/Stop/quit) and the single-instance lock.

Offscreen, no audio, no real menu bar: the tray is a FakeTray object injected
into TrayController, and the single-instance test uses a real QLockFile and
QLocalServer pair in a tmp dir (that is OS plumbing, not a UI surface).

No test installs a login item and none may: this feature only owns the icon
(D-16).
"""

import inspect
import os
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["JARVIS_NO_QSETTINGS"] = "1"
os.environ["JARVIS_QT_NO_MIC"] = "1"
os.environ["JARVIS_NO_ONBOARDING"] = "1"

pytest.importorskip("PySide6")

import yaml  # noqa: E402
from PySide6.QtCore import QObject, Signal  # noqa: E402
from PySide6.QtWidgets import QSystemTrayIcon  # noqa: E402

from jarvis import cli, desktop_qt, doctor, mic  # noqa: E402
from jarvis.ui import tray as tray_mod  # noqa: E402
from qt_support import dispose_window  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
BASE = str(REPO / "config" / "jarvis.yaml")

MIC_OK = {
    "venv_python": "/opt/jarvis/.venv/bin/python3.12",
    "venv_python_312": "/opt/jarvis/.venv/bin/python3.12",
    "responsible_binary": "/opt/jarvis/python3.12",
    "status": "authorized",
    "status_detail": "test",
    "requested": False,
    "prompted": False,
    "device": "My iPhone Microphone",
    "device_ok": True,
    "device_rms": 0.1,
    "device_peak": 0.28,
    "device_error": None,
    "peak": 0.28,
    "granted": True,
}

AUTODETECT = {
    "device": None,
    "label": "Fake Microphone",
    "peak": 0.1,
    "fallback_only": True,
    "probes": [],
    "error": None,
}


def pump(app, predicate=None, timeout_s: float = 4.0):
    """Drain Qt events; with a predicate, until it is true or time runs out."""
    if predicate is None:
        for _ in range(50):
            if app.processEvents() == 0:
                break
        return True
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    app.processEvents()
    return predicate()


@pytest.fixture(scope="session")
def qapp():
    return desktop_qt.ensure_app()


@pytest.fixture(autouse=True)
def _temp_home(tmp_path, monkeypatch):
    """Temp HOME and temp runtime dir: no lock, socket or config escapes."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("JARVIS_RUNTIME_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("JARVIS_QT_SINGLE_INSTANCE", "1")
    monkeypatch.delenv("JARVIS_QT_TRAY", raising=False)
    yield home


class FakeTray(QObject):
    """Stands in for QSystemTrayIcon: offscreen Qt has no menu bar."""

    activated = Signal(object)

    def __init__(self):
        super().__init__()
        self.shown = False
        self.tooltip = ""
        self.menu = None
        self.icon = None
        self.hidden = 0

    def show(self):
        self.shown = True

    def hide(self):
        self.shown = False
        self.hidden += 1

    def setToolTip(self, text):
        self.tooltip = text

    def setContextMenu(self, menu):
        self.menu = menu

    def setIcon(self, icon):
        self.icon = icon


class RecordingWindow:
    """The five calls TrayController is allowed to make on the window."""

    def __init__(self):
        self.muted = False
        self.stopped = 0
        self.shown = 0
        self.quit = 0

    def is_muted(self):
        return self.muted

    def set_replies_muted(self, muted):
        self.muted = bool(muted)

    def stop_from_tray(self):
        self.stopped += 1

    def show_from_tray(self):
        self.shown += 1

    def quit_from_tray(self):
        self.quit += 1


def _actions(controller) -> dict:
    return {
        action.objectName(): action
        for action in controller.menu.actions()
        if not action.isSeparator()
    }


# ---------------------------------------------------------------------------
# TrayController against a fake tray
# ---------------------------------------------------------------------------


def test_tray_icon_renders_offscreen(qapp):
    icon = tray_mod.tray_icon()
    assert not icon.isNull()
    pixmap = icon.pixmap(22, 22)
    assert not pixmap.isNull() and pixmap.width() == 22


def test_tray_menu_has_mute_state_stop_quit(qapp):
    fake, window = FakeTray(), RecordingWindow()
    controller = tray_mod.TrayController(window, tray=fake)
    try:
        actions = _actions(controller)
        assert set(actions) == {"tray.show", "tray.mute", "tray.state", "tray.stop", "tray.quit"}
        assert actions["tray.mute"].isCheckable()
        assert actions["tray.mute"].text() == "Mute replies"
        assert actions["tray.state"].text() == "Status: Idle"
        assert not actions["tray.state"].isEnabled()  # a readout, not a button
        assert not actions["tray.stop"].isEnabled()   # nothing to stop while idle
        assert "Quit" in actions["tray.quit"].text()
        assert fake.menu is controller.menu
        assert fake.shown and fake.icon is not None
        assert fake.tooltip == "AI-OS: Idle"
    finally:
        controller.shutdown()


def test_tray_mute_toggles_window_and_text(qapp):
    fake, window = FakeTray(), RecordingWindow()
    controller = tray_mod.TrayController(window, tray=fake)
    try:
        mute = _actions(controller)["tray.mute"]
        assert not mute.isChecked()
        mute.trigger()
        assert window.muted is True and mute.isChecked()
        assert mute.text() == "Unmute replies"
        mute.trigger()
        assert window.muted is False and not mute.isChecked()
        assert mute.text() == "Mute replies"
    finally:
        controller.shutdown()


def test_tray_state_controls_stop(qapp):
    fake, window = FakeTray(), RecordingWindow()
    controller = tray_mod.TrayController(window, tray=fake)
    try:
        actions = _actions(controller)
        controller.set_state("listening", "Listening")
        assert actions["tray.state"].text() == "Status: Listening"
        assert actions["tray.stop"].isEnabled()
        assert fake.tooltip.startswith("AI-OS: Listening")
        actions["tray.stop"].trigger()
        assert window.stopped == 1
        controller.set_state("idle")
        assert actions["tray.state"].text() == "Status: Idle"
        assert not actions["tray.stop"].isEnabled()
        controller.set_state("not-a-state")  # unknown falls back to idle
        assert actions["tray.state"].text() == "Status: Idle"
    finally:
        controller.shutdown()


def test_tray_show_quit_activation(qapp):
    fake, window = FakeTray(), RecordingWindow()
    controller = tray_mod.TrayController(window, tray=fake)
    try:
        actions = _actions(controller)
        actions["tray.show"].trigger()
        assert window.shown == 1
        fake.activated.emit(QSystemTrayIcon.ActivationReason.Trigger)
        assert window.shown == 2
        fake.activated.emit(QSystemTrayIcon.ActivationReason.DoubleClick)
        assert window.shown == 3
        fake.activated.emit(QSystemTrayIcon.ActivationReason.Context)
        assert window.shown == 3  # the menu, not the window
        actions["tray.quit"].trigger()
        assert window.quit == 1
    finally:
        controller.shutdown()


def test_tray_shutdown_hides_icon_once(qapp):
    fake = FakeTray()
    controller = tray_mod.TrayController(RecordingWindow(), tray=fake)
    assert fake.shown
    controller.shutdown()
    controller.shutdown()  # idempotent
    assert fake.shown is False


def test_tray_menu_has_no_login_item_and_no_shell_out(qapp):
    controller = tray_mod.TrayController(RecordingWindow(), tray=FakeTray())
    try:
        texts = " ".join(
            action.text().lower()
            for action in controller.menu.actions()
            if not action.isSeparator()
        )
        assert "login" not in texts and "start at" not in texts
        source = inspect.getsource(tray_mod)
        # Nothing here shells out, so there is nothing that could write a
        # launch agent (D-16 needs Dipesh's yes; the ask file carries it).
        assert "subprocess" not in source
        assert "LaunchAgents" not in source
    finally:
        controller.shutdown()


# ---------------------------------------------------------------------------
# create_tray: flag gating and the offscreen guard
# ---------------------------------------------------------------------------


def test_create_tray_is_off_by_default_and_never_builds_a_tray(qapp, monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("QSystemTrayIcon must not be constructed offscreen")

    monkeypatch.setattr(tray_mod, "QSystemTrayIcon", boom)
    assert tray_mod.create_tray(RecordingWindow(), enabled=False) is None
    assert tray_mod.create_tray(RecordingWindow(), enabled=True) is None


def test_create_tray_uses_an_injected_fake_even_when_disabled(qapp):
    fake = FakeTray()
    controller = tray_mod.create_tray(
        RecordingWindow(), tray=fake, enabled=False, parent=qapp
    )
    try:
        assert controller is not None and controller._tray is fake
    finally:
        controller.shutdown()


# ---------------------------------------------------------------------------
# SingleInstance: the lock, the socket, the focus ping
# ---------------------------------------------------------------------------


def test_instance_key_is_stable_and_unique(tmp_path):
    a = tray_mod.instance_key(tmp_path / "one.yaml")
    assert a == tray_mod.instance_key(tmp_path / "one.yaml")
    assert a != tray_mod.instance_key(tmp_path / "two.yaml")
    assert len(a) == 12 and all(c in "0123456789abcdef" for c in a)


def test_runtime_dir_honours_the_env(tmp_path, monkeypatch):
    assert tray_mod.runtime_dir() == tmp_path / "run"
    monkeypatch.setenv("JARVIS_RUNTIME_DIR", str(tmp_path / "elsewhere"))
    assert tray_mod.runtime_dir() == tmp_path / "elsewhere"


def test_second_launch_focuses_the_first(qapp, tmp_path):
    key = tray_mod.instance_key(tmp_path / "config.yaml")
    first = tray_mod.SingleInstance(key, lock_dir=tmp_path / "run")
    assert first.acquire() and first.listening
    try:
        hits = []
        first.focus_requested.connect(lambda: hits.append(1))
        second = tray_mod.SingleInstance(key, lock_dir=tmp_path / "run")
        assert second.acquire() is False          # the lock is taken
        assert second.wake_existing() is True     # and the first answers
        assert pump(qapp, lambda: bool(hits))
        assert len(hits) == 1
        # a second ping is a second focus, not a duplicate window
        assert second.wake_existing() is True
        assert pump(qapp, lambda: len(hits) == 2)
        assert len(hits) == 2
    finally:
        first.release()


def test_release_allows_a_new_owner(tmp_path):
    key = tray_mod.instance_key(tmp_path / "config.yaml")
    first = tray_mod.SingleInstance(key, lock_dir=tmp_path / "run")
    assert first.acquire()
    first.release()
    second = tray_mod.SingleInstance(key, lock_dir=tmp_path / "run")
    try:
        assert second.acquire()
    finally:
        second.release()


def test_wake_existing_is_false_when_nobody_listens(tmp_path):
    orphan = tray_mod.SingleInstance("no-such-instance", lock_dir=tmp_path / "run")
    assert orphan.wake_existing(200) is False


def test_single_instance_flag_defaults_on(monkeypatch):
    assert desktop_qt._single_instance_wanted(None) is True
    monkeypatch.setenv("JARVIS_QT_SINGLE_INSTANCE", "0")
    assert desktop_qt._single_instance_wanted(None) is False
    assert desktop_qt._single_instance_wanted(True) is True   # CLI wins
    assert desktop_qt._single_instance_wanted(False) is False


# ---------------------------------------------------------------------------
# CLI plumbing: --tray reaches the Qt app, never the Tk fallback
# ---------------------------------------------------------------------------


def test_cli_forwards_tray_flag_to_the_qt_app(monkeypatch):
    seen = {}

    def fake_main(argv):
        seen["qt"] = list(argv)
        return 0

    monkeypatch.setattr(desktop_qt, "qt_available", lambda: (True, ""))
    monkeypatch.setattr(desktop_qt, "main", fake_main)
    assert cli.main(["desktop", "--ui", "qt", "--tray", "--no-wake"]) == 0
    assert "--tray" in seen["qt"] and "--no-wake" in seen["qt"]


def test_cli_keeps_the_tray_flag_out_of_the_tk_fallback(monkeypatch, tmp_path):
    from jarvis import desktop

    seen = {}

    def fake_tk(argv):
        seen["tk"] = list(argv)
        return 0

    monkeypatch.setattr(desktop_qt, "qt_available", lambda: (False, "no PySide6"))
    monkeypatch.setattr(desktop, "main", fake_tk)
    assert cli.main(
        ["desktop", "--tray", "--app-log", str(tmp_path / "app.log")]
    ) == 0
    assert "--tray" not in seen["tk"]


# ---------------------------------------------------------------------------
# DesktopWindow wiring: fake tray injected, real mute/state/stop paths
# ---------------------------------------------------------------------------


def _make_window(qapp, tmp_path, monkeypatch, keychain, *, tray=None, enable_tray=None):
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(tmp_path / "config.yaml"))
    monkeypatch.setenv("JARVIS_VOICE_DIR", str(tmp_path / "voice"))
    monkeypatch.setenv("JARVIS_TEAMS_CONFIG", str(tmp_path / "teams.yaml"))
    monkeypatch.setenv("JARVIS_TEAMS_AUDIT", str(tmp_path / "teams-audit.jsonl"))
    monkeypatch.setenv("JARVIS_CONVERSATIONS_DB", str(tmp_path / "conversations.db"))
    monkeypatch.setenv("JARVIS_TASKS_DB", str(tmp_path / "tasks.db"))
    monkeypatch.setattr(doctor, "run_mic_check", lambda **kwargs: dict(MIC_OK))
    monkeypatch.setattr(mic, "autodetect_input", lambda **kwargs: dict(AUTODETECT))
    monkeypatch.setattr("jarvis.settings.test_llm", lambda *a, **k: (True, "reachable (1 model)"))
    monkeypatch.setattr("jarvis.settings.test_ollama", lambda *a, **k: (True, "reachable (1 model)"))
    window = desktop_qt.DesktopWindow(
        config_path=BASE,
        app_log=str(tmp_path / "app.log"),
        voice_log=str(tmp_path / "voice.log"),
        enable_wake=False,
        keychain=keychain,
        tray=tray,
        enable_tray=enable_tray,
    )
    pump(qapp)
    return window


@pytest.fixture()
def win(qapp, tmp_path, monkeypatch, fake_keychain):
    fake = FakeTray()
    window = _make_window(qapp, tmp_path, monkeypatch, fake_keychain, tray=fake)
    window._test_fake_tray = fake
    yield window
    dispose_window(qapp, window)
    pump(qapp)


def test_window_tray_is_off_by_default_and_unavailable_offscreen(
    qapp, tmp_path, monkeypatch, fake_keychain
):
    window = _make_window(qapp, tmp_path, monkeypatch, fake_keychain)
    try:
        assert window._tray is None           # no icon, no menu, no login item
        assert window._tray_flag() is False
    finally:
        dispose_window(qapp, window)
        pump(qapp)
    # asked for, but offscreen Qt reports no system tray: no QSystemTrayIcon
    # and no crash, just a log line. The class is poisoned first so a GUI
    # environment can never put a real icon in the menu bar from a test.
    def no_real_tray(*args, **kwargs):
        raise AssertionError("a test must never construct a real tray")

    monkeypatch.setattr(tray_mod, "QSystemTrayIcon", no_real_tray)
    window = _make_window(qapp, tmp_path, monkeypatch, fake_keychain, enable_tray=True)
    try:
        assert window._tray is None
    finally:
        dispose_window(qapp, window)
        pump(qapp)
    log = (tmp_path / "app.log").read_text()
    assert "tray: off" in log
    assert "tray: unavailable" in log


def test_window_tray_flag_reads_env_and_config(win, monkeypatch):
    assert win._tray_flag() is False
    monkeypatch.setenv("JARVIS_QT_TRAY", "1")
    assert win._tray_flag() is True
    monkeypatch.setenv("JARVIS_QT_TRAY", "off")
    assert win._tray_flag() is False
    monkeypatch.delenv("JARVIS_QT_TRAY")
    win.store.save({"app.tray": True})
    assert win._tray_flag() is True


def test_window_tray_mute_round_trips_through_settings(win):
    controller = win._tray
    mute = controller.action["mute"]
    assert win.is_muted() is False and not mute.isChecked()
    mute.trigger()
    assert win.is_muted() is True
    assert win.speak_check.isChecked() is False
    stored = yaml.safe_load(win.store.user_path.read_text())
    assert stored["app"]["speak_replies"] is False
    assert mute.text() == "Unmute replies"
    # the Settings checkbox is the same switch: flipping it fixes the tray too
    win.speak_check.setChecked(True)
    assert win.is_muted() is False
    assert mute.isChecked() is False and mute.text() == "Mute replies"
    stored = yaml.safe_load(win.store.user_path.read_text())
    assert stored["app"]["speak_replies"] is True


def test_window_tray_state_and_stop(win):
    controller = win._tray
    win._set_voice_state("listening")
    assert controller.action["state"].text() == "Status: Listening"
    assert controller.action["stop"].isEnabled()
    controller.action["stop"].trigger()
    assert win._voice_state == "idle"
    assert controller.action["state"].text() == "Status: Idle"
    assert controller.action["stop"].isEnabled() is False


def test_window_second_launch_focuses_and_quit_hides_tray(win):
    fake = win._test_fake_tray
    win.focus_from_second_launch()          # what guard.focus_requested calls
    assert win.isVisible() and not win.isMinimized()
    win.quit_from_tray()                    # one close (teardown) then app.quit()
    assert win._tray_quit is True
    assert win._shutdown_done is True       # the close really ran the teardown
    assert fake.shown is False and win._tray is None
