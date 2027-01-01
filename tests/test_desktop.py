"""Desktop app: Tk smoke test + the pieces that must work without a display.

The window test is skipped when Tk cannot open a display (CI / SSH). It never
waits for a human: the microphone check is stubbed and the window is driven
with `update()` instead of `mainloop()`.
"""

import shutil
import time
from pathlib import Path
from unittest import mock

import pytest

from jarvis import desktop, desktop_control

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _free_tk_on_the_main_thread():
    """Collect Tk objects here, never on a worker thread.

    A Tk interpreter freed by the garbage collector on a non-main thread makes
    Tcl panic (SIGTRAP, QA BUG-08), and that took the later Qt tests down with
    it. Collecting after every test keeps the free on the main thread.
    """
    import gc

    yield
    gc.collect()


BASE = REPO / "config" / "jarvis.yaml"

MIC_OK = {
    "venv_python": "/opt/jarvis/.venv/bin/python3.12",
    "responsible_binary": "/opt/jarvis/python3.12",
    "status": "authorized",
    "status_detail": "test",
    "requested": False,
    "prompted": False,
    "device": "Test Mic",
    "device_ok": True,
    "device_rms": 0.01,
    "device_peak": 0.012,
    "device_error": None,
    "peak": 0.012,
    "granted": True,
}


def _tk_root():
    tk = pytest.importorskip("tkinter")
    try:
        root = tk.Tk()
    except Exception as exc:  # noqa: BLE001 - no display / no window server
        raise pytest.skip.Exception(f"Tk cannot open a display here: {exc}") from None
    root.withdraw()
    return tk, root


def test_voice_dir_and_reply_path_are_outside_the_repo(tmp_path, monkeypatch):
    monkeypatch.setenv(desktop.VOICE_DIR_ENV, str(tmp_path / "voice"))
    path = desktop.reply_path()
    assert path == tmp_path / "voice" / "reply.wav"
    assert path.parent.is_dir()
    assert str(REPO) not in str(path)


def test_play_wav_reports_a_clean_failure_for_a_missing_file(tmp_path):
    code, detail = desktop.play_wav(tmp_path / "nope.wav")
    assert code != 0
    assert "afplay" in detail.lower() or detail


def test_has_override_distinguishes_missing_from_null():
    assert desktop.has_override({"a": {"b": 1}}, "a.b") is True
    assert desktop.has_override({"a": {"b": None}}, "a.b") is True
    assert desktop.has_override({"a": {}}, "a.b") is False


def test_window_builds_switches_panels_and_edits_settings(tmp_path, monkeypatch):
    tk, root = _tk_root()
    override = tmp_path / "config.yaml"
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(override))
    monkeypatch.setenv(desktop.VOICE_DIR_ENV, str(tmp_path / "voice"))
    app_log = tmp_path / "app.log"
    voice_log = tmp_path / "voice.log"

    with mock.patch.object(desktop.doctor, "run_mic_check", return_value=MIC_OK):
        app = desktop.DesktopApp(root, config_path=str(BASE), voice_log=str(voice_log),
                                 app_log=str(app_log), enable_wake=False)
        for _ in range(4):
            root.update()

        # every panel exists and can be shown
        for panel in ("chat", "memory", "reminders", "calendar", "media",
                      "browser", "config", "overview"):
            app._show_panel(panel)
            root.update()
        assert "control" in app._panels
        assert app._current_panel == "overview"

        # the settings editor rendered the full schema
        assert len(app._config_widgets) >= 30
        assert "wake.wake_word.threshold" in app._config_widgets

        # edit + save through the real store, into the temp override
        spec, var, _widget = app._config_widgets["wake.wake_word.threshold"]
        var.set(0.66)
        app._save_config()
        root.update()
        assert override.exists()
        assert "saved to" in app.config_status.get()
        import yaml
        written = yaml.safe_load(override.read_text())
        assert written["wake"]["wake_word"]["threshold"] == 0.66

        # an invalid value is refused inline and does not reach the file
        spec, var, _widget = app._config_widgets["llm.active_profile"]
        var.set("not-a-profile")
        app._save_config()
        root.update()
        assert "not saved" in app.config_status.get()
        assert yaml.safe_load(override.read_text())["wake"]["wake_word"]["threshold"] == 0.66

        app._reload_config()
        root.update()
        assert "reloaded" in app.config_status.get() or "config" in app.config_status.get()

        app.quit()
    assert "desktop app started" in app_log.read_text()
    assert "mic check: peak=0.0120 granted=True" in app_log.read_text()
    shutil.rmtree(tmp_path / "voice", ignore_errors=True)


def test_control_panel_uses_fake_controller_and_validates_inputs(tmp_path, monkeypatch):
    tk, root = _tk_root()
    override = tmp_path / "config.yaml"
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(override))
    monkeypatch.setenv(desktop.VOICE_DIR_ENV, str(tmp_path / "voice"))

    class FakeController:
        def list_windows(self):
            return desktop_control.ControlResult("list_windows", True, True, "2 windows")

        def volume_get(self):
            return desktop_control.ControlResult("volume_get", True, True, "volume 42%")

        def brightness_get(self):
            return desktop_control.ControlResult("brightness_get", True, True, "brightness 60%")

        def wifi_status(self):
            return desktop_control.ControlResult("wifi_status", True, True, "Wi-Fi On")

        def power_status(self):
            return desktop_control.ControlResult("power_status", True, True, "Battery 80%")

        def wifi_power(self, on, confirmed=False):
            self.wifi_calls = getattr(self, "wifi_calls", []) + [(on, confirmed)]
            return desktop_control.ControlResult(
                "wifi_power", True, True, f"wifi {'on' if on else 'off'}",
                data={"on": on, "confirmed": confirmed},
            )

        def sleep(self, confirmed=False):
            self.sleep_calls = getattr(self, "sleep_calls", []) + [confirmed]
            return desktop_control.ControlResult(
                "sleep", True, True, "sleep requested", data={"confirmed": confirmed}
            )

    with mock.patch.object(desktop.doctor, "run_mic_check", return_value=MIC_OK):
        app = desktop.DesktopApp(root, config_path=str(BASE),
                                 app_log=str(tmp_path / "a.log"), enable_wake=False)
        app.controller = FakeController()  # type: ignore[assignment]
        app._show_panel("control")
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            root.update()
            if "list_windows" in app._control_text.get("1.0", "end"):
                break
            time.sleep(0.01)
        assert app._current_panel == "control"
        assert app._control_text is not None
        assert "OK" in app._control_text.get("1.0", "end")
        assert "list_windows" in app._control_text.get("1.0", "end")

        # missing close target fails before any OS call
        app._control_entries["app"].delete(0, "end")
        app._control_entries["window"].delete(0, "end")
        app._control_close()
        root.update()
        assert "required" in app._control_text.get("1.0", "end")

        # invalid volume is refused before any OS call
        app._control_entries["volume"].delete(0, "end")
        app._control_entries["volume"].insert(0, "not-a-number")
        app._control_volume_set()
        root.update()
        assert "must be an integer" in app._control_text.get("1.0", "end")

        def button(text: str):
            for widget in app._panels["control"].winfo_children():
                if widget.winfo_class() == "TButton" and widget.cget("text") == text:
                    return widget
                found = _find_button(widget, text)
                if found is not None:
                    return found
            return None

        def _find_button(widget, text: str):
            for child in widget.winfo_children():
                if child.winfo_class() == "TButton" and child.cget("text") == text:
                    return child
                found = _find_button(child, text)
                if found is not None:
                    return found
            return None

        # confirmation is required and the controller receives it
        monkeypatch.setattr(desktop.messagebox, "askyesno", lambda *a, **k: True)
        button("Wi-Fi on").invoke()
        root.update()
        assert getattr(app.controller, "wifi_calls", []) == [(True, True)]
        assert "OK" in app._control_text.get("1.0", "end")

        # cancelling a mutation runs nothing
        app.controller.wifi_calls.clear()
        monkeypatch.setattr(desktop.messagebox, "askyesno", lambda *a, **k: False)
        button("Sleep…").invoke()
        root.update()
        assert not getattr(app.controller, "sleep_calls", [])
        assert "cancelled by user" in app._control_text.get("1.0", "end")

        app.quit()


def test_wake_disabled_leaves_no_thread(tmp_path, monkeypatch):
    tk, root = _tk_root()
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(tmp_path / "config.yaml"))
    monkeypatch.setenv(desktop.VOICE_DIR_ENV, str(tmp_path / "voice"))
    with mock.patch.object(desktop.doctor, "run_mic_check", return_value=MIC_OK):
        app = desktop.DesktopApp(root, config_path=str(BASE), app_log=str(tmp_path / "a.log"),
                                 enable_wake=False)
        root.update()
        assert app._wake_thread is None
        app.quit()


def test_window_config_model_field_prefills_and_saves(tmp_path, monkeypatch):
    import yaml

    tk, root = _tk_root()
    override = tmp_path / "config.yaml"
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(override))
    monkeypatch.setenv(desktop.VOICE_DIR_ENV, str(tmp_path / "voice"))
    app_log = tmp_path / "app.log"
    voice_log = tmp_path / "voice.log"

    with mock.patch.object(desktop.doctor, "run_mic_check", return_value=MIC_OK):
        app = desktop.DesktopApp(root, config_path=str(BASE), voice_log=str(voice_log),
                                 app_log=str(app_log), enable_wake=False)
        for _ in range(4):
            root.update()
        app._show_panel("config")
        root.update()

        # The alias key is a UI view: the field shows the active provider's
        # model (Kokoro's tts.kokoro.voice), not the raw alias (which is empty).
        _spec, var, _widget = app._config_widgets["voice_selection.tts.model"]
        assert var.get() == "af_heart"

        var.set("am_adam")
        app._save_config()
        root.update()
        assert "saved to" in app.config_status.get()
        written = yaml.safe_load(override.read_text())
        assert written["tts"]["kokoro"]["voice"] == "am_adam"
        assert "voice_selection" not in written

        app._reload_config()
        root.update()
        _spec, var, _widget = app._config_widgets["voice_selection.tts.model"]
        assert var.get() == "am_adam"

        app.quit()
