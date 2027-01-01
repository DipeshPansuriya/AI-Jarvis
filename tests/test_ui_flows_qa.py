"""UI flow smoke: the real Settings page end to end with an INJECTED fake Keychain.

Every test drives the real DesktopWindow widgets and the real SettingsStore;
the only fake is the Keychain (tests/fakes.py), so the developer's real Sarvam
entry is never read or written. Covered here:

  * provider switch Kokoro <-> Sarvam, model row retargeting, save valid/invalid
  * key add via the form (stored in the Keychain, the override keeps the ENV NAME only)
  * key remove via the form (deletes, provider back to Kokoro, Sarvam disabled)
  * a disabled provider is refused by the store and nothing is written
  * Reset restores the shipped defaults and clears the override
  * the theme is one dark stylesheet and re-applying it is stable
  * the window's showcase panel uses the same Keychain as the store, so a
    Keychain-only key both enables and previews Sarvam

Run with:  .venv/bin/python -m pytest tests/test_ui_flows_qa.py -q
"""

import os
import time
import yaml
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("JARVIS_NO_QSETTINGS", "1")
os.environ.setdefault("JARVIS_QT_NO_MIC", "1")

pytest.importorskip("PySide6")

import numpy as np  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox, QPushButton  # noqa: E402

from jarvis import desktop_qt, doctor, keychain, mic  # noqa: E402
from jarvis.settings import KOKORO_VOICES, SARVAM_KEY_FIELD  # noqa: E402
from jarvis.stages.base import AudioClip  # noqa: E402
from jarvis.voice_showcase_ui import VoiceShowcasePanel  # noqa: E402
from fakes import FakeKeychain  # noqa: E402
from qt_support import dispose_window  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
BASE = REPO / "config" / "jarvis.yaml"
KEY = "sk-test-fake-key-not-real"
SERVICE, ACCOUNT = "AI-OS", "SARVAM_API_KEY"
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


@pytest.fixture(scope="session")
def qapp():
    return desktop_qt.ensure_app()


@pytest.fixture(autouse=True)
def _fake_keychain(fake_keychain):
    """Process-wide in-memory Keychain: no real entry is ever touched."""
    return fake_keychain


def pump(app, timeout_s: float = 3.0) -> bool:
    """Process events until the queue is idle (no fixed sleeps)."""
    import time

    deadline = time.monotonic() + timeout_s
    idle = 0
    while time.monotonic() < deadline:
        if app.processEvents() == 0:
            idle += 1
            if idle >= 2:
                return True
        else:
            idle = 0
        time.sleep(0.005)
    return True


def _base_config_with_tmp_ledger(tmp_path: Path) -> Path:
    """Shipped config with the showcase usage log pointed at tmp.

    The real log (~/.jarvis/voice/showcase_usage.jsonl) has a 10-preview cap;
    QA must not consume it or trip the cap for the user.
    """
    cfg = yaml.safe_load(BASE.read_text())
    cfg.setdefault("voice", {}).setdefault("showcase", {})["usage_log"] = str(
        tmp_path / "showcase_usage.jsonl"
    )
    path = tmp_path / "config_base.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


@pytest.fixture()
def make_window(qapp, tmp_path, monkeypatch, fake_keychain):
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(tmp_path / "config.yaml"))
    monkeypatch.setenv("JARVIS_VOICE_DIR", str(tmp_path / "voice"))
    monkeypatch.setenv("JARVIS_TEAMS_CONFIG", str(tmp_path / "teams.yaml"))
    monkeypatch.setenv("JARVIS_TEAMS_AUDIT", str(tmp_path / "teams-audit.jsonl"))
    monkeypatch.setenv("JARVIS_CONVERSATIONS_DB", str(tmp_path / "conversations.db"))
    monkeypatch.setattr(doctor, "run_mic_check", lambda **kwargs: dict(MIC_OK))
    monkeypatch.setattr(mic, "autodetect_input", lambda **kwargs: {"device": None})
    monkeypatch.setattr("jarvis.settings.test_llm", lambda *a, **k: (True, "reachable"))
    monkeypatch.setattr("jarvis.settings.test_ollama", lambda *a, **k: (True, "reachable"))

    windows = []
    base = _base_config_with_tmp_ledger(tmp_path)

    def _make(config_path: Path | None = None):
        window = desktop_qt.DesktopWindow(
            config_path=str(config_path or base),
            app_log=str(tmp_path / "app.log"),
            voice_log=str(tmp_path / "voice.log"),
            enable_wake=False,
            keychain=fake_keychain,
        )
        pump(qapp)
        windows.append(window)
        return window

    yield _make
    for window in windows:
        # Never leave a preview worker running: closing with a live thread
        # makes Qt abort at interpreter exit.
        showcase = getattr(window, "_showcase", None)
        if showcase is not None and getattr(showcase, "_busy", False):
            showcase.stop()
        # Deterministic GUI-thread teardown: close() alone leaves the window
        # alive on a cycle, and a later GC from a provider thread segfaults Qt
        # inside the next setStyleSheet.
        dispose_window(qapp, window)


def _row(window, key):
    return window._settings_rows[key]


def _provider_combo(window):
    return _row(window, "voice_selection.provider").widget


def _model_combo(window):
    return _row(window, "voice_selection.tts.model").widget


def _labels(row) -> list[str]:
    from PySide6.QtWidgets import QLabel

    return [l.text() for l in row.container.findChildren(QLabel)]


def _override(window) -> dict:
    path = Path(os.environ["JARVIS_USER_CONFIG"])
    return yaml.safe_load(path.read_text()) if path.exists() else {}


def _fake_audio(merged, target, text):
    return AudioClip(
        samples=np.zeros(int(24000 * 0.2), dtype=np.float32),
        sample_rate=24000,
        source="fake",
    )


def _allow_confirm(monkeypatch):
    monkeypatch.setattr(
        QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.StandardButton.Ok)
    )


@pytest.fixture()
def merged():
    """Shipped config (no user override) for panel-level checks."""
    return yaml.safe_load(BASE.read_text())


# --- provider / model / save ----------------------------------------------


def test_flow_provider_switch_kokoro_sarvam_and_back(make_window, fake_keychain, tmp_path):
    window = make_window()
    fake_keychain.set(KEY)
    window.reload_settings()

    provider = _provider_combo(window)
    assert provider.currentData() == "kokoro"

    # Kokoro -> Sarvam retargets the model row and the active-model label.
    provider.setCurrentIndex(provider.findData("sarvam"))
    model = _model_combo(window)
    assert model.currentData() == "bulbul:v3"
    assert model.count() == 1
    assert any(
        "Active model: Sarvam" in l and "bulbul:v3" in l and "ritu" in l
        for l in _labels(_row(window, "voice_selection.tts.model"))
    )

    assert window.save_settings()["ok"]
    written = yaml.safe_load((tmp_path / "config.yaml").read_text())
    assert written["voice_selection"]["provider"] == "sarvam"
    assert written["pipeline"]["stages"]["tts"] == "sarvam"
    assert "tts" not in written["voice_selection"]  # the alias is never written
    merged = window.store.merged()
    assert merged["voice_selection"]["provider"] == "sarvam"
    assert merged["pipeline"]["stages"]["tts"] == "sarvam"
    assert merged["voice_selection"]["sarvam"]["tts"]["model"] == "bulbul:v3"
    assert merged["voice_selection"]["sarvam"]["tts"]["persona"] == "ritu"

    # Sarvam -> Kokoro retargets back to a Kokoro voice and the Kokoro stage.
    # Look the widgets up again: a save re-renders the settings page.
    provider = _provider_combo(window)
    provider.setCurrentIndex(provider.findData("kokoro"))
    assert _model_combo(window).currentData() != "bulbul:v3"
    assert _model_combo(window).currentData() in KOKORO_VOICES
    assert window.save_settings()["ok"]
    merged = window.store.merged()
    assert merged["voice_selection"]["provider"] == "kokoro"
    assert merged["pipeline"]["stages"]["tts"] == "kokoro"


def test_flow_invalid_model_refused_and_reverted(make_window, fake_keychain, tmp_path):
    window = make_window()
    fake_keychain.set(KEY)
    window.reload_settings()

    provider = _provider_combo(window)
    provider.setCurrentIndex(provider.findData("sarvam"))
    model = _model_combo(window)
    assert model.currentData() == "bulbul:v3"

    model.setCurrentText("not-a-sarvam-model")
    result = window.save_settings()
    assert result["ok"] is False
    assert "sarvam" in result["error"]
    # The control reverts to the last working model and nothing invalid is written.
    assert _model_combo(window).currentData() == "bulbul:v3"
    config_path = tmp_path / "config.yaml"
    if config_path.exists():
        on_disk = config_path.read_text()
        assert "not-a-sarvam-model" not in on_disk
        assert yaml.safe_load(on_disk)["voice_selection"]["provider"] == "kokoro"
    else:
        # A refused save writes nothing at all - also correct.
        assert not config_path.exists()


def test_flow_disabled_provider_refused_and_nothing_written(
    make_window, tmp_path, qapp
):
    base = yaml.safe_load(BASE.read_text())
    base["voice_selection"]["sarvam"]["enabled"] = False
    base.setdefault("voice", {}).setdefault("showcase", {})["usage_log"] = str(
        tmp_path / "showcase_usage.jsonl"
    )
    disabled_cfg = tmp_path / "disabled.yaml"
    disabled_cfg.write_text(yaml.safe_dump(base))

    window = make_window(disabled_cfg)
    try:
        provider = _provider_combo(window)
        index = provider.findData("sarvam")
        assert index >= 0
        # A disabled/keyless provider cannot be selected in the form...
        provider.setCurrentIndex(index)
        assert provider.currentData() == "kokoro"
        # ...and the store refuses it even when forced directly.
        result = window.store.save({"voice_selection.provider": "sarvam"})
        assert result["ok"] is False
        assert "enabled is false" in result["error"]
        assert "provider" not in _override(window).get("voice_selection", {})
    finally:
        window.close()


# --- key add / remove (fake Keychain only) --------------------------------


def test_flow_key_add_then_remove_keeps_config_name_only(
    make_window, fake_keychain, tmp_path, monkeypatch, qapp
):
    window = make_window()
    line = _row(window, SARVAM_KEY_FIELD).widget
    line.setText(KEY)
    assert window.save_settings()["ok"]

    assert fake_keychain.contains(SERVICE, ACCOUNT)
    on_disk = (tmp_path / "config.yaml").read_text()
    assert KEY not in on_disk
    assert "api_key:" not in on_disk
    sarvam = _override(window)["voice_selection"]["sarvam"]
    assert sarvam["api_key_env"] == "SARVAM_API_KEY"  # the NAME, not the secret
    assert sarvam["enabled"] is True
    # The key alone does not change the active provider.
    assert window.store.merged()["voice_selection"]["provider"] == "kokoro"

    # Remove key: deletes from the Keychain, disables Sarvam, stays NAME-only.
    remove = next(
        b
        for b in _row(window, SARVAM_KEY_FIELD).container.findChildren(QPushButton)
        if "Remove key" in b.text()
    )
    _allow_confirm(monkeypatch)
    remove.click()
    pump(qapp)

    assert not fake_keychain.contains(SERVICE, ACCOUNT)
    merged = window.store.merged()
    assert merged["voice_selection"]["provider"] == "kokoro"
    assert merged["voice_selection"]["sarvam"]["enabled"] is False
    assert KEY not in (tmp_path / "config.yaml").read_text()
    sarvam_override = _override(window).get("voice_selection", {}).get("sarvam", {})
    # Only the env-var NAME may remain (never a secret), and Sarvam is off.
    assert sarvam_override.get("api_key_env", "SARVAM_API_KEY") == "SARVAM_API_KEY"
    assert sarvam_override.get("enabled") is False


# --- reset ----------------------------------------------------------------


def test_flow_reset_restores_shipped_defaults(
    make_window, fake_keychain, tmp_path, monkeypatch, qapp
):
    window = make_window()
    fake_keychain.set(KEY)
    window.reload_settings()
    _provider_combo(window).setCurrentIndex(_provider_combo(window).findData("sarvam"))
    assert window.save_settings()["ok"]
    assert window.store.merged()["voice_selection"]["provider"] == "sarvam"

    _allow_confirm(monkeypatch)
    window.reset_all_settings()
    pump(qapp)

    merged = window.store.merged()
    assert merged["voice_selection"]["provider"] == "kokoro"
    assert merged["pipeline"]["stages"]["tts"] == "kokoro"
    # Reset returns the shipped defaults: Sarvam enabled-but-unselected, Kokoro active.
    assert merged["voice_selection"]["sarvam"]["enabled"] is True
    assert "voice_selection" not in _override(window)
    # Reset clears the override, not the Keychain: the stored key is intact but
    # no longer referenced by the config. A full reset removes the override
    # file entirely, so the "not on disk" assertion covers the secret check.
    assert fake_keychain.contains(SERVICE, ACCOUNT)
    config_path = tmp_path / "config.yaml"
    if config_path.exists():
        assert KEY not in config_path.read_text()


# --- theme ----------------------------------------------------------------


def test_flow_theme_is_one_dark_stylesheet_and_idempotent(qapp, make_window):
    window = make_window()
    once = qapp.styleSheet()
    assert desktop_qt.TOKENS["bg"] in once
    assert desktop_qt.TOKENS["accent"] in once
    desktop_qt.apply_theme(qapp)
    assert qapp.styleSheet() == once  # stable / idempotent


# --- showcase panel shares the window Keychain -----------------------------


def test_flow_window_showcase_uses_the_injected_keychain(
    make_window, fake_keychain, qapp
):
    window = make_window()
    assert window._showcase._keychain is fake_keychain
    # The window must wire the real synth/player: both used to default to None,
    # which crashed every preview in the worker ("'NoneType' object is not callable").
    from jarvis.native_common import play_wav
    from jarvis.voice_showcase_ui import synthesize_preview

    assert window._showcase._player is play_wav
    assert window._showcase._synthesizer is synthesize_preview

    # Keyless: the Sarvam row is disabled and Preview refuses before any synth.
    fake_keychain.clear()
    window.reload_settings()
    assert window._showcase._keychain is fake_keychain  # rebuilt panel still injected
    synth_targets = []
    window._showcase._synthesizer = lambda m, t, x: (synth_targets.append(t), _fake_audio(m, t, x))[1]
    sarvam_id = next(
        e.target.id for e in window._showcase.entries() if e.target.provider == "sarvam"
    )
    assert sarvam_id.startswith("disabled:")
    assert window._showcase.preview(sarvam_id) is False
    assert synth_targets == []

    # Keychain-only key: enabled and previewable through the real panel.
    fake_keychain.set(KEY)
    window.reload_settings()
    sarvam_id = next(
        e.target.id for e in window._showcase.entries() if e.target.provider == "sarvam"
    )
    assert sarvam_id == "bulbul:v3"
    # A reload rebuilds the panel, so install the fakes afterwards.
    synth_targets.clear()
    window._showcase._synthesizer = lambda m, t, x: (synth_targets.append(t), _fake_audio(m, t, x))[1]
    # Shipped pricing is 0.0 (unpriced), which requires confirmation; accept it
    # so the test exercises the key gate, not a modal dialog.
    window._showcase._confirm = lambda plan: True
    assert window._showcase.preview_model("bulbul:v3", "sarvam") is True
    # Wait for the worker thread (preview_model returns before it runs).
    deadline = time.monotonic() + 5.0
    while window._showcase._busy and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    assert window._showcase._busy is False
    assert [t.id for t in synth_targets] == ["bulbul:v3"]
    assert synth_targets[0].provider == "sarvam"


def test_flow_showcase_panel_defaults_to_real_synth_and_player(qapp, merged):
    """A panel built with no callbacks (as the window used to build it) must
    still be able to synthesize and play, not crash on None."""
    from jarvis.native_common import play_wav
    from jarvis.voice_showcase_ui import synthesize_preview

    panel = VoiceShowcasePanel(merged, language="en")
    try:
        assert panel._synthesizer is synthesize_preview
        # the audio guard swaps play_wav for a silent stub in every test; the
        # panel was built with the real function bound before the swap
        from audio_guard import REAL_PLAY_WAV

        assert panel._player in (play_wav, REAL_PLAY_WAV)
    finally:
        panel.close()


def test_flow_shutdown_stops_a_running_preview(make_window, fake_keychain, qapp):
    """shutdown() must not leave a preview QThread behind (its contract:
    "no thread, stream or subprocess outlives it")."""
    import threading

    window = make_window()
    fake_keychain.set(KEY)
    window.reload_settings()
    panel = window._showcase
    assert panel._keychain is fake_keychain

    started = threading.Event()

    def slow_synth(merged_, target, text):
        started.set()
        # Block until shutdown() stops the preview, then return.
        panel._stop_event.wait(5.0)
        return _fake_audio(merged_, target, text)

    panel._synthesizer = slow_synth
    panel._confirm = lambda plan: True
    assert panel.preview_model("bulbul:v3", "sarvam") is True
    assert started.wait(5.0), "preview never started"
    assert panel._busy is True

    window.shutdown()  # what closeEvent runs
    deadline = time.monotonic() + 5.0
    while panel._busy and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    assert panel._busy is False, "shutdown left the preview worker running"
    window.close()