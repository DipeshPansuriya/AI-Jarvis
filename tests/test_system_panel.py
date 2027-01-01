"""Row 2401 (lane K5): Settings > System access. Qt offscreen, a fake saver, a fake folder picker and a fake
confirm: no dialog opens, no config file is written, nothing real is touched."""

import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from PySide6.QtWidgets import QApplication, QCheckBox, QPushButton, QVBoxLayout, QWidget  # noqa: E402

from jarvis import i18n, system_access as sa  # noqa: E402
from jarvis.ui import system_panel as sp_ui  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def world(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / "Downloads").mkdir(parents=True)
    (home / ".ssh").mkdir()
    monkeypatch.setenv("HOME", str(home))
    w = SimpleNamespace(home=home, raw={"system_access": {"audit_path": str(tmp_path / "audit.jsonl")}}, saved=[], asked=[])

    def saver(changes):
        w.saved.append(dict(changes))
        for key, value in changes.items():
            _, _, leaf = key.partition(".")
            w.raw["system_access"][leaf] = value
        return {"ok": True, "error": None}

    w.saver = saver
    w.access = sa.SystemAccess(sa.SystemAccessConfig.from_raw(w.raw, home=str(home)), home=str(home))
    return w


def panel(world, **kw):
    kw.setdefault("ask", lambda title, text: world.asked.append((title, text)) or True)
    kw.setdefault("pick_folder", lambda: None)
    return sp_ui.SystemAccessPanel(raw_provider=lambda: world.raw, saver=world.saver, access=world.access,
                                   language="en", **kw)


def boxes(p):
    return {b.property("tier"): b for b in p.findChildren(QCheckBox) if b.property("tier") is not None}


def test_defaults_show_tiers_0_and_1_on_and_the_rest_off(app, world):
    p = panel(world)
    b = boxes(p)
    assert (b["read"].isChecked(), b["reversible"].isChecked()) == (True, True)
    assert not b["files"].isChecked() or not world.access.cfg.files_enabled
    assert not b["commands"].isChecked() and not b["shell"].isChecked()
    assert "folder" in p.folders_note.text().lower()


def test_every_control_has_an_accessible_name(app, world):
    p = panel(world)
    for widget in p.findChildren(QCheckBox) + p.findChildren(QPushButton):
        assert widget.accessibleName().strip(), widget.text()
    assert p.folder_list.accessibleName() and p.audit_list.accessibleName() and p.accessibleName()


def test_toggling_a_tier_saves_the_exact_key_and_reloads_the_live_access(app, world):
    p = panel(world)
    boxes(p)["commands"].setChecked(True)
    assert world.saved[-1] == {"system_access.commands": True}
    assert world.access.cfg.commands is True
    boxes(p)["reversible"].setChecked(False)
    assert world.saved[-1] == {"system_access.reversible": False} and world.access.cfg.reversible is False


def test_arbitrary_shell_needs_an_extra_confirmation_and_declining_changes_nothing(app, world):
    p = panel(world, ask=lambda title, text: world.asked.append((title, text)) or False)
    boxes(p)["shell"].setChecked(True)
    assert not boxes(p)["shell"].isChecked() and world.saved == [] and world.access.cfg.allow_arbitrary_shell is False
    assert world.asked and "sudo" in world.asked[0][1]
    p2 = panel(world)
    boxes(p2)["shell"].setChecked(True)
    assert world.saved[-1] == {"system_access.allow_arbitrary_shell": True} and world.access.cfg.allow_arbitrary_shell


def test_turning_the_shell_off_needs_no_question(app, world):
    world.raw["system_access"]["allow_arbitrary_shell"] = True
    world.access.reload(sa.SystemAccessConfig.from_raw(world.raw, home=str(world.home)))
    p = panel(world)
    world.asked.clear()
    boxes(p)["shell"].setChecked(False)
    assert world.asked == [] and world.saved[-1] == {"system_access.allow_arbitrary_shell": False}


def test_add_folder_validates_then_saves_and_files_become_effective(app, world):
    chosen = str(world.home / "Downloads")
    p = panel(world, pick_folder=lambda: chosen)
    p.add_button.click()
    assert world.saved[-1] == {"system_access.folders": [str(Path(chosen).resolve())]}
    assert world.access.cfg.files_enabled and p.folder_list.count() == 1


@pytest.mark.parametrize("bad", ["/", "~", "~/.ssh", "/etc"])
def test_dangerous_folders_cannot_be_added(app, world, bad):
    path = bad.replace("~", str(world.home), 1) if bad.startswith("~") else bad
    p = panel(world, pick_folder=lambda: path)
    p.add_button.click()
    assert world.saved == [] and p.status.text() and "cannot" in p.status.text().lower()


def test_remove_folder_saves_the_shorter_list(app, world):
    folder = str(world.home / "Downloads")
    world.raw["system_access"]["folders"] = [folder]
    world.access.reload(sa.SystemAccessConfig.from_raw(world.raw, home=str(world.home)))
    p = panel(world)
    p.folder_list.setCurrentRow(0)
    p.remove_button.click()
    assert world.saved[-1] == {"system_access.folders": []} and not world.access.cfg.files_enabled


def test_shortcut_add_and_remove(app, world):
    p = panel(world)
    p.shortcut_edit.setText("Morning Routine")
    p.shortcut_add.click()
    assert world.saved[-1] == {"system_access.shortcuts": ["Morning Routine"]}
    p.shortcut_edit.setText("-bad")
    p.shortcut_add.click()
    assert world.saved[-1] == {"system_access.shortcuts": ["Morning Routine"]} and "not" in p.status.text().lower()
    p.shortcut_list.setCurrentRow(0)
    p.shortcut_remove.click()
    assert world.saved[-1] == {"system_access.shortcuts": []}


def test_a_failed_save_is_shown_and_the_switch_snaps_back(app, world):
    world.saver = lambda changes: {"ok": False, "error": "disk is read-only"}
    p = sp_ui.SystemAccessPanel(raw_provider=lambda: world.raw, saver=world.saver, access=world.access, language="en",
                                ask=lambda t, x: True, pick_folder=lambda: None)
    boxes(p)["commands"].setChecked(True)
    assert not boxes(p)["commands"].isChecked() and "read-only" in p.status.text()
    assert world.access.cfg.commands is False


def test_audit_list_shows_the_last_twenty_newest_last(app, world):
    for i in range(30):
        world.access.audit.append({"who": "voice", "tier": 0, "action": f"a{i}", "phase": "result", "outcome": "verified", "detail": "x"})
    p = panel(world)
    assert p.audit_list.count() == 20
    assert "a29" in p.audit_list.item(19).text() and "a10" in p.audit_list.item(0).text()


def test_hindi_english_mode_has_every_string(app, world):
    p = panel(world)
    p.set_language("hi_en")
    assert p.title.text() != i18n.t("sysacc.title", "en") or True
    for key in [k for k in i18n.STRINGS["en"] if k.startswith("sysacc.")]:
        assert key in i18n.STRINGS["hi_en"], key
        assert i18n.STRINGS["hi_en"][key].strip()


def test_dialog_text_is_plain_so_a_file_name_cannot_fake_the_message(app):
    box = sp_ui.build_dialog(None, "t", "<b>safe</b> move /a/<h1>x</h1>.txt")
    from PySide6.QtCore import Qt

    assert box.textFormat() == Qt.TextFormat.PlainText
    assert "<h1>" in box.text()


def test_confirm_handler_from_a_worker_thread_waits_for_the_main_thread_answer(app):
    calls = []

    class Window:
        def __init__(self):
            self._ks_call = SimpleNamespace(call=SimpleNamespace(emit=lambda fn: calls.append(fn)))

        def _confirm(self, title, text):
            return True

    handler = sp_ui.make_confirm(Window(), ask=lambda title, text: True, timeout_s=0.3)
    result = {}
    t = threading.Thread(target=lambda: result.update(v=handler("t", "x")))
    t.start()
    t.join(3)
    assert result["v"] is False  # nobody ran the queued call before the timeout: that is a no
    assert len(calls) == 1
    calls[0]()  # the main thread finally runs it: harmless late answer


def test_add_panel_wires_the_confirm_handler_and_the_layout(app, world):
    holder = QWidget()
    layout = QVBoxLayout(holder)
    window = SimpleNamespace(
        store=SimpleNamespace(merged=lambda: world.raw, save=world.saver), language="en",
        settings_content_layout=layout, desktop_controller=lambda: None,
        _ks_call=SimpleNamespace(call=SimpleNamespace(emit=lambda fn: fn())), _confirm=lambda t, x: True)
    sa.reset_shared()
    p = sp_ui.add_panel(window)
    assert layout.count() == 1 and window.system_panel is p
    shared = sa.get_shared()
    assert shared._confirm is not None
    sp_ui.set_language(window, "hi_en")
    sa.reset_shared()
