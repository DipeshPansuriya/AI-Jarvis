"""Voice Showcase UI: rows, Play/Preview, states, stop, errors, cost gates.

Qt runs offscreen; audio and models are fakes, so no hardware and no live
paid calls. The panel is driven directly (fast) plus one wiring test through
the real DesktopWindow settings page.
"""

import copy
import os
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("JARVIS_NO_QSETTINGS", "1")
os.environ.setdefault("JARVIS_QT_NO_MIC", "1")

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QPushButton  # noqa: E402

from jarvis import desktop_qt, i18n  # noqa: E402
from jarvis.stages.base import AudioClip  # noqa: E402
from jarvis.voice_showcase import SHOWCASE_SAMPLE, ShowcaseLedger  # noqa: E402
from jarvis.voice_showcase_ui import VoiceShowcasePanel  # noqa: E402
from qt_support import dispose_window  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
BASE = yaml.safe_load((REPO / "config" / "jarvis.yaml").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture()
def merged():
    import copy

    return copy.deepcopy(BASE)


def _pump(app, panel, timeout_s=5.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if not panel._busy:
            return True
        time.sleep(0.005)
    app.processEvents()
    return not panel._busy


class Recorder:
    def __init__(self, seconds=0.25, fail_for=()):
        self.calls = []
        self.seconds = seconds
        self.fail_for = set(fail_for)

    def __call__(self, merged, target, text):
        self.calls.append((target, text))
        if target.id in self.fail_for:
            raise RuntimeError(f"synthesis failed for {target.id}")
        return AudioClip(
            samples=np.zeros(int(24000 * self.seconds), dtype=np.float32),
            sample_rate=24000,
            source="fake",
        )


class FakeProc:
    def __init__(self):
        self.terminated = False
        self.release = threading.Event()

    def poll(self):
        return 0 if self.terminated else None

    def terminate(self):
        self.terminated = True
        self.release.set()

    def wait(self, timeout=None):
        self.release.wait(timeout if timeout is not None else None)
        return 0


def blocking_player(path, holder):
    """A player that blocks until the panel stops/kills the process."""
    proc = FakeProc()
    holder.append(proc)
    proc.release.wait(5)
    return 0, ""


def immediate_player(path, holder):
    holder.append("played")
    return 0, ""


def make_panel(merged, tmp_path, *, confirm=True, synthesizer=None, player=None,
               ledger=None, language="en"):
    calls = {"synth": [], "played": []}

    def synth(merged_, target, text):
        calls["synth"].append((target, text))
        return (synthesizer or Recorder())(merged_, target, text)

    def play(path, holder):
        calls["played"].append(path)
        calls["wav_ok"] = Path(path).is_file()
        return (player or immediate_player)(path, holder)

    ledger = ledger or ShowcaseLedger(log_path=tmp_path / "usage.jsonl")
    if isinstance(confirm, bool):
        confirm_fn = (lambda plan: confirm)
    else:
        confirm_fn = confirm
    panel = VoiceShowcasePanel(
        merged,
        language=language,
        synthesizer=synth,
        player=play,
        ledger=ledger,
        confirm=confirm_fn,
    )
    return panel, calls, ledger


def _status(panel, target_id):
    return panel.status_text(target_id)


def _sarvam_target_id(panel):
    return next(
        e.target.id for e in panel.entries() if e.target.provider == "sarvam"
    )


@pytest.fixture(autouse=True)
def _isolated_keychain(fake_keychain):
    """Drive an in-memory Keychain, never the developer's real one.

    Several cases are keyless by intent. Against a real Keychain that holds a
    Sarvam key they would silently see Sarvam enabled and the "disabled row"
    assertions would fail for the wrong reason.
    """
    return fake_keychain


# --- catalog / rows --------------------------------------------------------


def test_panel_lists_36_kokoro_and_disabled_sarvam_without_key(qapp, merged, tmp_path, monkeypatch):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    panel, calls, ledger = make_panel(merged, tmp_path)
    assert len(panel.entries()) == 37
    assert sum(e.target.provider == "kokoro" for e in panel.entries()) == 36
    sarvam_id = _sarvam_target_id(panel)
    assert sarvam_id.startswith("disabled:")
    assert panel._rows[sarvam_id].button.isEnabled() is False
    assert panel.preview(sarvam_id) is False
    assert "SARVAM_API_KEY" in _status(panel, sarvam_id)
    assert calls["synth"] == []


def test_panel_lists_sarvam_with_the_key(qapp, merged, tmp_path, monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "dummy")
    raw = dict(merged)
    raw.setdefault("voice_selection", {}).setdefault("sarvam", {})[
        "pricing"
    ]["usd_per_million_chars"] = 0.5
    panel, calls, ledger = make_panel(raw, tmp_path)
    sarvam_id = _sarvam_target_id(panel)
    assert sarvam_id == "bulbul:v3"
    assert panel._rows[sarvam_id].button.isEnabled() is True
    assert "price" not in panel._rows[sarvam_id].cost.text()
    assert "~$" in panel._rows[sarvam_id].cost.text()
    assert calls["synth"] == []


def test_keychain_only_key_enables_sarvam_and_preview(qapp, merged, tmp_path, monkeypatch,
                                                     fake_keychain):
    """A key stored in the Keychain (no env var) must enable and preview Sarvam.

    Regression: plan_preview gated on os.environ only, so the Settings form
    offered the model while Preview refused it with "$SARVAM_API_KEY is not set".
    """
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    fake_keychain.set("keychain-only-key")
    raw = dict(merged)
    raw.setdefault("voice_selection", {}).setdefault("sarvam", {})[
        "pricing"
    ]["usd_per_million_chars"] = 0.5
    panel, calls, ledger = make_panel(raw, tmp_path)
    sarvam_id = _sarvam_target_id(panel)
    assert sarvam_id == "bulbul:v3"
    assert panel._rows[sarvam_id].button.isEnabled() is True
    assert "~$" in panel._rows[sarvam_id].cost.text()

    assert panel.preview(sarvam_id) is True
    assert _pump(qapp, panel)
    assert len(calls["synth"]) == 1
    target, _text = calls["synth"][0]
    assert (target.provider, target.id, target.voice) == (
        "sarvam", "bulbul:v3", "ritu",
    )
    assert "Unavailable" not in _status(panel, sarvam_id)


# --- Kokoro playback -------------------------------------------------------


def test_kokoro_play_synthesizes_fixed_sample_and_plays_it(qapp, merged, tmp_path, monkeypatch):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    panel, calls, ledger = make_panel(merged, tmp_path)
    assert panel.preview("af_heart") is True
    assert _pump(qapp, panel)
    assert len(calls["synth"]) == 1
    target, text = calls["synth"][0]
    assert (target.provider, target.id, target.voice) == ("kokoro", "af_heart", "af_heart")
    assert text == SHOWCASE_SAMPLE
    assert len(calls["played"]) == 1
    assert calls["wav_ok"] is True
    assert "Done" in _status(panel, "af_heart")
    assert ledger.summary()["previews"] == 0
    assert ledger.summary()["used_usd"] == 0.0


def test_no_entry_is_previewed_automatically(qapp, merged, tmp_path, monkeypatch):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    panel, calls, ledger = make_panel(merged, tmp_path)
    assert calls["synth"] == []
    assert calls["played"] == []
    assert panel.preview("af_heart") is True
    assert _pump(qapp, panel)
    assert len(calls["synth"]) == 1  # one click, one preview, no fan-out


def test_second_preview_while_busy_is_refused(qapp, merged, tmp_path, monkeypatch):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)

    def slow_synth(merged_, target, text):
        time.sleep(0.6)
        return Recorder()(merged_, target, text)

    panel, calls, ledger = make_panel(merged, tmp_path, synthesizer=slow_synth)
    assert panel.preview("af_heart") is True
    assert panel.preview("af_bella") is False
    assert _pump(qapp, panel, timeout_s=5)
    assert len(calls["synth"]) == 1


# --- Sarvam gating ---------------------------------------------------------


def test_sarvam_cancel_sends_nothing(qapp, merged, tmp_path, monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "dummy")
    panel, calls, ledger = make_panel(merged, tmp_path, confirm=False)
    sarvam_id = _sarvam_target_id(panel)
    assert panel.preview(sarvam_id) is False
    assert calls["synth"] == []
    assert "Cancelled" in _status(panel, sarvam_id)
    assert ledger.summary()["previews"] == 0
    assert ledger.log_path.exists() is False


def test_sarvam_confirm_counts_usage_and_shows_cost(qapp, merged, tmp_path, monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "dummy")
    raw = dict(merged)
    raw["voice_selection"]["sarvam"]["pricing"]["usd_per_million_chars"] = 0.5
    panel, calls, ledger = make_panel(raw, tmp_path, confirm=True)
    sarvam_id = _sarvam_target_id(panel)
    assert panel.preview(sarvam_id) is True
    assert _pump(qapp, panel)
    assert len(calls["synth"]) == 1
    summary = ledger.summary()
    assert summary["previews"] == 1
    assert summary["used_usd"] > 0
    assert "Done" in _status(panel, sarvam_id)
    assert "$" in _status(panel, sarvam_id)


def test_sarvam_budget_exceeded_shows_error_and_sends_nothing(qapp, merged, tmp_path, monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "dummy")
    raw = dict(merged)
    raw["voice_selection"]["sarvam"]["pricing"]["usd_per_million_chars"] = 0.5
    ledger = ShowcaseLedger(log_path=tmp_path / "usage.jsonl", budget_usd=0.00001)
    panel, calls, ledger = make_panel(raw, tmp_path, ledger=ledger, confirm=True)
    sarvam_id = _sarvam_target_id(panel)
    assert panel.preview(sarvam_id) is False
    assert calls["synth"] == []
    assert "Error" in _status(panel, sarvam_id)
    assert ledger.summary()["previews"] == 0


def test_panel_follows_a_lower_budget_after_a_reload(qapp, merged, tmp_path, monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "dummy")
    raw = dict(merged)
    raw["voice_selection"]["sarvam"]["pricing"]["usd_per_million_chars"] = 0.5
    panel, calls, ledger = make_panel(raw, tmp_path, confirm=True)
    sarvam_id = _sarvam_target_id(panel)
    assert panel.preview(sarvam_id) is True
    assert _pump(qapp, panel)
    assert ledger.summary()["previews"] == 1

    # Settings > Voice > Paid preview budget lowered and saved, then reopened.
    lowered = copy.deepcopy(raw)
    lowered.setdefault("voice", {}).setdefault("showcase", {})["budget_usd"] = 0.00001
    panel.set_merged(lowered)
    assert panel.preview(sarvam_id) is False
    assert "Error" in _status(panel, sarvam_id)
    assert ledger.summary()["previews"] == 1  # usage kept, cap enforced


def test_sarvam_without_key_cannot_be_previewed(qapp, merged, tmp_path, monkeypatch):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    panel, calls, ledger = make_panel(merged, tmp_path, confirm=True)
    sarvam_id = _sarvam_target_id(panel)
    assert panel.preview(sarvam_id) is False
    assert calls["synth"] == []
    assert "Unavailable" in _status(panel, sarvam_id)


# --- stop / errors / disabled ---------------------------------------------


def test_stop_kills_playback_and_marks_stopped(qapp, merged, tmp_path, monkeypatch):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    panel, calls, ledger = make_panel(merged, tmp_path)
    # Swap in the blocking player.
    panel.set_player(blocking_player)
    assert panel.preview("af_heart") is True
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline and not panel._proc_holder:
        qapp.processEvents()
        time.sleep(0.01)
    assert panel._proc_holder, "player should have started playback"
    panel.stop()
    assert _pump(qapp, panel, timeout_s=3)
    assert "Stopped" in _status(panel, "af_heart")
    assert panel._proc_holder[0].terminated if panel._proc_holder else True


def test_status_shows_playing_before_audio_finishes(qapp, merged, tmp_path, monkeypatch):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    release = threading.Event()

    def hold_play(path, holder):
        release.wait(3)
        return 0, ""

    panel, calls, ledger = make_panel(merged, tmp_path)
    panel.set_player(hold_play)
    assert panel.preview("af_heart") is True
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and "Playing" not in _status(panel, "af_heart"):
        qapp.processEvents()
        time.sleep(0.01)
    assert "Playing" in _status(panel, "af_heart")
    release.set()
    assert _pump(qapp, panel)
    assert "Done" in _status(panel, "af_heart")


def test_button_label_restores_after_finish(qapp, merged, tmp_path, monkeypatch):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    panel, calls, ledger = make_panel(merged, tmp_path)
    row = panel._rows["af_heart"]
    assert row.button.text() == "Play"
    assert panel.preview("af_heart") is True
    assert row.button.text() == "…"
    assert _pump(qapp, panel)
    assert row.button.text() == "Play"
    assert row.button.isEnabled() is True


def test_sarvam_row_button_says_preview(qapp, merged, tmp_path, monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "dummy")
    panel, calls, ledger = make_panel(merged, tmp_path, confirm=True)
    row = panel._rows["bulbul:v3"]
    assert row.button.text() == "Preview"
    assert panel.preview("bulbul:v3") is True
    assert row.button.text() == "…"
    assert _pump(qapp, panel)
    assert row.button.text() == "Preview"


def test_synthesis_error_is_per_entry_and_others_still_work(qapp, merged, tmp_path, monkeypatch):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    panel, calls, ledger = make_panel(
        merged, tmp_path, synthesizer=Recorder(fail_for={"af_bella"})
    )
    assert panel.preview("af_bella") is True
    assert _pump(qapp, panel)
    assert "Error" in _status(panel, "af_bella")
    assert panel._rows["af_bella"].button.isEnabled() is True
    # The next entry still works.
    assert panel.preview("af_heart") is True
    assert _pump(qapp, panel)
    assert "Done" in _status(panel, "af_heart")


def test_disabled_showcase_hides_rows(qapp, merged, tmp_path):
    raw = dict(merged)
    raw.setdefault("voice", {}).setdefault("showcase", {})["enabled"] = False
    panel, calls, ledger = make_panel(raw, tmp_path)
    assert panel.entries() == []
    assert panel._rows == {}
    assert panel.empty_label.isVisibleTo(panel)
    assert "disabled" in panel.empty_label.text().lower()


def test_preview_unpriced_sarvam_requires_confirmation(qapp, merged, tmp_path, monkeypatch):
    monkeypatch.setenv("SARVAM_API_KEY", "dummy")
    # Config pricing is 0.0 by default: unpriced, still gated.
    panel, calls, ledger = make_panel(merged, tmp_path, confirm=False)
    sarvam_id = _sarvam_target_id(panel)
    assert panel.preview(sarvam_id) is False
    assert calls["synth"] == []
    assert "Cancelled" in _status(panel, sarvam_id)


# --- i18n ------------------------------------------------------------------


@pytest.mark.parametrize("language", ["en", "hi_en"])
def test_showcase_strings_exist_in_both_languages(language):
    assert i18n.t("voice.showcase.intro", language)
    assert i18n.t("voice.showcase.sample", language).format(sample="Namaste!")
    assert i18n.t("voice.showcase.done", language).format(seconds="1.0")
    assert i18n.t("voice.showcase.confirm.body", language).format(
        cost="$0.000001", n=1, max=10, used_usd="$0.0000", budget="$1.00"
    )
    assert i18n.t("voice.showcase.disabled", language)


# --- settings-window wiring ------------------------------------------------


@pytest.fixture()
def window(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("JARVIS_USER_CONFIG", str(tmp_path / "config.yaml"))
    monkeypatch.setenv("JARVIS_VOICE_DIR", str(tmp_path / "voice"))
    monkeypatch.setenv("JARVIS_TEAMS_CONFIG", str(tmp_path / "teams.yaml"))
    monkeypatch.setenv("JARVIS_TEAMS_AUDIT", str(tmp_path / "teams-audit.jsonl"))
    monkeypatch.setenv("JARVIS_CONVERSATIONS_DB", str(tmp_path / "conversations.db"))
    monkeypatch.setattr(desktop_qt.doctor, "run_mic_check", lambda **kwargs: {"status": "authorized"})
    monkeypatch.setattr(desktop_qt.mic, "autodetect_input", lambda **kwargs: {"device": None})
    monkeypatch.setattr("jarvis.settings.test_llm", lambda *a, **k: (True, "reachable"))
    monkeypatch.setattr("jarvis.settings.test_ollama", lambda *a, **k: (True, "reachable"))
    win = desktop_qt.DesktopWindow(
        config_path=str(REPO / "config" / "jarvis.yaml"),
        app_log=str(tmp_path / "app.log"),
        voice_log=str(tmp_path / "voice.log"),
        enable_wake=False,
    )
    qapp.processEvents()
    yield win
    # A closed-only window stays alive on a cycle and may be finalized by GC
    # from a provider thread; free it on the GUI thread instead.
    dispose_window(qapp, win)


def test_settings_page_has_the_showcase_and_model_preview_button(qapp, window, tmp_path, monkeypatch):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    assert window._showcase is not None
    assert "Voice Showcase" in window._showcase_box.title()
    assert len(window._showcase._rows) == 37
    row = window._settings_rows["voice_selection.tts.model"]
    button = row.container.findChild(QPushButton, "modelPreviewButton")
    assert button is not None
    assert button.text() == "Hear it"


def test_model_row_button_previews_the_selected_voice(qapp, window, tmp_path, monkeypatch):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    calls = {"synth": [], "played": []}

    def synth(merged_, target, text):
        calls["synth"].append((target, text))
        return AudioClip(np.zeros(24000 // 2, dtype=np.float32), 24000, "fake")

    def play(path, holder):
        calls["played"].append(path)
        return 0, ""

    window._showcase.set_synthesizer(synth)
    window._showcase.set_player(play)
    window._showcase.set_confirm(lambda plan: True)
    window._showcase.set_ledger(ShowcaseLedger(log_path=tmp_path / "usage.jsonl"))

    row = window._settings_rows["voice_selection.tts.model"]
    combo = row.widget
    combo.setCurrentText("af_bella")
    button = row.container.findChild(QPushButton, "modelPreviewButton")
    button.click()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and window._showcase._busy:
        qapp.processEvents()
        time.sleep(0.01)
    qapp.processEvents()
    assert len(calls["synth"]) == 1
    target, text = calls["synth"][0]
    assert (target.provider, target.voice) == ("kokoro", "af_bella")
    assert text == SHOWCASE_SAMPLE
    assert len(calls["played"]) == 1
    note = window._model_preview_notes["voice_selection.tts.model"]
    assert "Done" in note.text()