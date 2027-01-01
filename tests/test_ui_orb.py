"""Voice orb: eight states, one mic, no second mic button (row 2351)."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QPushButton  # noqa: E402

from jarvis import desktop_qt  # noqa: E402
from jarvis.ui import orb as orb_mod  # noqa: E402
from test_desktop_qt import win, qapp, pump, _fake_keychain, _fresh_mic_session  # noqa: E402,F401


def test_there_are_eleven_states_each_with_a_label_and_a_glyph():
    assert len(orb_mod.STATES) == 11
    assert set(orb_mod.STATES) == {
        "idle", "listening", "thinking", "speaking",
        "error", "muted", "offline", "needs_permission", "stopped",
        "mic_silent", "no_mic",
    }
    assert set(orb_mod.LABELS) == set(orb_mod.STATES) == set(orb_mod.GLYPH)
    # no two states share the same glyph AND colour: never colour alone
    pairs = {(orb_mod.GLYPH[s], orb_mod._COLOUR[s]) for s in orb_mod.STATES}
    assert len(pairs) == 11


def test_every_state_paints_without_error(qapp):
    orb = orb_mod.VoiceOrb()
    orb.show()
    for state in orb_mod.STATES:
        orb.set_state(state)
        assert orb.state == state and orb.label == orb_mod.LABELS[state]
        assert not orb.grab().isNull()
        assert orb.property("voice") == state
        assert orb_mod.LABELS[state] in orb.accessibleDescription()
    orb.set_state("bogus")
    assert orb.state == "idle"


def test_reduced_motion_makes_the_orb_static(qapp):
    orb = orb_mod.VoiceOrb()
    orb.set_state("thinking")
    orb.tick(0.5)
    assert orb.phase > 0
    orb.set_reduced_motion(True)
    orb.tick(0.5)
    orb.set_level(0.9)
    assert orb.phase == 0.0


def test_the_orb_is_the_only_microphone_button(qapp, win):
    win.show_panel("chat")
    pump(qapp)
    mic_like = [
        b for b in win.findChildren(QPushButton)
        if b.objectName() in ("micLarge", "micRound", "voiceOrb")
        or "tap to talk" in b.text().lower()
    ]
    assert mic_like == [win.big_mic]
    assert win.big_mic.width() >= 120
    assert not hasattr(win, "voice_button")
    assert win.findChild(type(win.centralWidget()), "commandBar") is None


def test_orb_follows_the_voice_machine_and_the_reasons_it_cannot_listen(qapp, win):
    # the test run sets JARVIS_QT_NO_MIC, which is itself the "muted" state
    assert win.big_mic.state == "muted"
    win._mic_enabled = True
    win._sync_orb()
    assert win.big_mic.state == "idle"
    win._set_voice_state("listening")
    assert win.big_mic.state == "listening"
    win._set_voice_state("thinking")
    assert win.big_mic.state == "thinking"
    win._set_voice_state("speaking")
    assert win.big_mic.state == "speaking"
    win._set_voice_state("idle")
    win._llm_ok = False
    win._sync_orb()
    assert win.big_mic.state == "offline"
    win._last_turn_failed = True
    win._llm_ok = True
    win._sync_orb()
    assert win.big_mic.state == "error"
    win._mic_enabled = False
    win._sync_orb()
    assert win.big_mic.state == "muted"
    win._mic_permission = "denied"
    win._sync_orb()
    assert win.big_mic.state == "needs_permission"
    assert win.voice_state_label.text() == "Microphone needs permission"


def test_switches_say_on_or_off_in_words(qapp, win):
    assert win.speak_check.text().endswith(": On")
    win.speak_check.setChecked(False)
    assert win.speak_check.text().endswith(": Off")
    assert win.hands_free_check.text().endswith(": On")  # hands-free defaults on
    win.hands_free_check.setChecked(False)
    assert win.hands_free_check.text().endswith(": Off")
    win.hands_free_check.setChecked(True)
    assert win.hands_free_check.text().endswith(": On")


def test_level_bar_shows_only_while_listening(qapp, win):
    win.show()
    win.show_panel("chat")
    pump(qapp)
    assert not win.voice_level.isVisible()
    win._set_voice_state("listening")
    pump(qapp)
    assert win.voice_level.isVisible()
    win._set_voice_state("idle")
    pump(qapp)
    assert not win.voice_level.isVisible()


# -- simple view: More drawer and Advanced toggle -------------------------------


def test_rail_shows_the_primary_pages_and_hides_the_rest_under_more(qapp, win):
    win.advanced_toggle.setChecked(True)  # about the Advanced view (off by default, UX 4)
    from jarvis.desktop_qt import MORE_NAV, PRIMARY_NAV

    win.show()
    pump(qapp)
    assert win.stack.currentWidget() is win.panels["hud"]  # Command Center is home
    assert not win.more_box.isVisible()
    for key in PRIMARY_NAV:
        assert win.nav_buttons[key].isVisible(), key
    for key in MORE_NAV:
        assert not win.nav_buttons[key].isVisible(), key
    win.show_panel("agent")  # opening a power page opens the drawer
    pump(qapp)
    assert win.more_box.isVisible() and win.nav_buttons["agent"].isChecked()


def test_advanced_toggle_hides_paths_and_raw_numbers_by_default(qapp, win, tmp_path):
    win.advanced_toggle.setChecked(True)  # about the Advanced view (off by default, UX 4)
    import yaml

    win.show()
    pump(qapp)
    hidden = [win.meter_label, win.input_label, win.voice_model, win.voice_device,
              win.core_readout, win.override_path_label, win.command_memory_detail]
    # Advanced defaults on (config advanced: true): the rows are not explicitly
    # hidden. Turning Advanced off hides them; turning it back on shows them.
    assert not win.meter_label.isHidden()
    win.advanced_toggle.setChecked(False)
    pump(qapp)
    assert win.meter_label.isHidden()
    assert yaml.safe_load((tmp_path / "config.yaml").read_text())["app"]["advanced"] is False
    win.advanced_toggle.setChecked(True)
    pump(qapp)
    win.show_panel("command")
    pump(qapp)
    assert win.meter_label.isVisible() and win.voice_model.isVisible()
    assert yaml.safe_load((tmp_path / "config.yaml").read_text())["app"]["advanced"] is True


def test_agent_page_shows_only_enabled_actions_unless_advanced(qapp, win):
    win.advanced_toggle.setChecked(True)  # about the Advanced view (off by default, UX 4)
    win.show()
    win.show_panel("agent")
    pump(qapp)
    assert win._agent_allowed_list.parent().isVisible()
    assert win._agent_disabled_list.parent().isVisible()  # advanced defaults on
    win.advanced_toggle.setChecked(False)
    pump(qapp)
    assert not win._agent_disabled_list.parent().isVisible()
    win.advanced_toggle.setChecked(True)
    win.show_panel("agent")  # turning Advanced off had returned to Home
    pump(qapp)
    assert win._agent_disabled_list.parent().isVisible()


def test_one_status_pill_replaces_the_three_chips(qapp, win):
    win.show()
    pump(qapp)
    assert win.status_pill.isVisible()
    assert not win.check_chips["llm"].isVisible()  # inside the closed panel
    win._set_check("llm", True, "ready", "")
    win._set_check("mic", True, "MacBook", "")
    assert "Ready" in win.status_pill.text() and win.status_pill.property("tone") == "ok"
    win._set_check("mic", False, "no device", "peak 0.00")
    assert "Needs attention" in win.status_pill.text()
    assert win.status_pill.property("tone") == "warn"
    win._set_check("mic", True, "MacBook", "")
    win._set_check("wake", False, "off", "")  # wake word off is a choice, not a fault
    assert "Ready" in win.status_pill.text()
    win.status_pill.click()
    pump(qapp)
    assert win.status_panel.isVisible() and win.check_chips["llm"].isVisible()
    # plain words, no jargon
    texts = " ".join(c.findChild(type(win.clock_label), "chipCaption").text()
                     for c in win.check_chips.values())
    assert "Brain" in texts and "Microphone" in texts and "Wake word" in texts


def test_a_paint_error_still_ends_the_painter_and_is_logged_once(qapp, monkeypatch, caplog):
    """C1-10: painter.end() in finally; one log line per distinct error, not per frame."""
    import logging

    ended = []

    class CountingPainter(orb_mod.QPainter):
        def end(self):
            ended.append(1)
            return super().end()

    monkeypatch.setattr(orb_mod, "QPainter", CountingPainter)
    orb = orb_mod.VoiceOrb()
    monkeypatch.setattr(orb, "_draw_glyph", lambda *a, **k: (_ for _ in ()).throw(ValueError("boom")))
    orb.show()
    with caplog.at_level(logging.WARNING, logger=orb_mod.log.name):
        for _ in range(4):
            orb.grab()
    assert len(ended) >= 4                      # every frame released its painter
    assert sum("orb paint failed" in r.getMessage() for r in caplog.records) == 1


PATH_RE = r"(~/|/Users/|\.jsonl|\.wav|\.yaml)"


def _visible_path_labels(win):
    import re

    from PySide6.QtWidgets import QLabel

    page = win.panels["settings"]
    return [lbl.text() for lbl in page.findChildren(QLabel)
            if lbl.isVisibleTo(page) and re.search(PATH_RE, lbl.text())]


def test_settings_shows_no_file_paths_unless_advanced(qapp, win):
    """N-4: the Voice notes with paths (reply.wav, showcase_usage.jsonl) are advanced-only."""
    win.advanced_toggle.setChecked(True)  # about the Advanced view (off by default, UX 4)
    for section in (*win._group_sections, *win.settings_sections):
        section.set_open(True)  # sections start closed (UX 8)
    win.show()
    win.show_panel("settings")
    pump(qapp)
    win.advanced_toggle.setChecked(False)
    pump(qapp)
    basic = " ".join(_visible_path_labels(win))
    assert "reply.wav" not in basic and ".jsonl" not in basic
    win.advanced_toggle.setChecked(True)
    pump(qapp)
    shown = " ".join(_visible_path_labels(win))
    assert "reply.wav" in shown and ".jsonl" in shown       # still there for power users
    win.advanced_toggle.setChecked(False)
    pump(qapp)
    final = " ".join(_visible_path_labels(win))
    assert "reply.wav" not in final and ".jsonl" not in final
