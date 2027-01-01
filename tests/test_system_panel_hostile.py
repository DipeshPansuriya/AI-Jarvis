"""Hostile input for Settings > System access: a confirm that blows up, a picker that returns nonsense,
a saver that answers with the wrong shape, and audit rows that are too long or malformed.

Qt runs offscreen, the save goes to a fake, the folder picker is a lambda and HOME is a temp dir, so no
dialog opens, no config file is written and no real folder is approved.
"""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from PySide6.QtWidgets import QApplication, QCheckBox  # noqa: E402

from jarvis import system_access as sa  # noqa: E402
from jarvis.ui import system_panel as sp_ui  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture()
def world(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / "Downloads").mkdir(parents=True)
    (home / ".ssh").mkdir()
    monkeypatch.setenv("HOME", str(home))
    w = SimpleNamespace(home=home, raw={"system_access": {"audit_path": str(tmp_path / "audit.jsonl")}}, saved=[])
    w.audit_path = tmp_path / "audit.jsonl"

    def saver(changes):
        w.saved.append(dict(changes))
        for key, value in changes.items():
            _, _, leaf = key.partition(".")
            if leaf in w.raw["system_access"] or leaf in ("commands", "shell", "files", "folders", "shortcuts"):
                w.raw["system_access"][leaf] = value
        return {"ok": True, "error": None}

    w.saver = saver
    w.access = sa.SystemAccess(sa.SystemAccessConfig.from_raw(w.raw, home=str(home)), home=str(home))
    return w


def panel(world, **kw):
    kw.setdefault("ask", lambda title, text: True)
    kw.setdefault("pick_folder", lambda: None)
    return sp_ui.SystemAccessPanel(raw_provider=lambda: world.raw, saver=world.saver, access=world.access,
                                   language="en", **kw)


def boxes(p):
    return {b.property("tier"): b for b in p.findChildren(QCheckBox) if b.property("tier") is not None}


# ---------------------------------------------------------------- the confirm dialog


def test_a_raising_confirm_is_a_no_and_the_shell_switch_snaps_back(world, caplog):
    def explode(title, text):
        raise RuntimeError("platform plugin vanished")

    p = panel(world, ask=explode)
    boxes(p)["shell"].setChecked(True)
    assert boxes(p)["shell"].isChecked() is False
    assert world.saved == [] and world.access.cfg.allow_arbitrary_shell is False
    assert "shell" in caplog.text.lower() or "system access" in caplog.text.lower()


def test_a_confirm_that_returns_a_truthy_non_bool_never_saves_without_a_real_yes(world):
    p = panel(world, ask=lambda title, text: "yes please")
    boxes(p)["shell"].setChecked(True)
    assert world.saved == [] and world.access.cfg.allow_arbitrary_shell is False


# ---------------------------------------------------------------- folders


@pytest.mark.parametrize("chosen", [
    "/",
    "~",
    "~/.ssh",
    "",
    "relative/folder",
    "/tmp/ok\nEvil",
    "/tmp/ok\x1b[2J",
    "/" + "a" * 5000,
])
def test_a_hostile_folder_pick_is_refused_with_a_reason(world, chosen):
    p = panel(world, pick_folder=lambda: chosen)
    p.add_button.click()
    assert world.saved == []
    assert p.status.text().strip()
    assert world.access.cfg.folders == ()


# ---------------------------------------------------------------- saving


@pytest.mark.parametrize("answer", [None, [], "ok", {"ok": False, "error": ["not", "a", "string"]}])
def test_a_saver_with_a_broken_answer_is_a_failure_not_a_crash(world, answer):
    world.saver = lambda changes: answer
    p = sp_ui.SystemAccessPanel(raw_provider=lambda: world.raw, saver=world.saver, access=world.access, language="en",
                                ask=lambda t, x: True, pick_folder=lambda: None)
    boxes(p)["commands"].setChecked(True)
    assert boxes(p)["commands"].isChecked() is False
    assert p.status.text().strip() and world.access.cfg.commands is False


def test_a_saver_that_raises_is_reported_and_reverted(world):
    def explode(changes):
        raise RuntimeError("disk is read-only")

    p = sp_ui.SystemAccessPanel(raw_provider=lambda: world.raw, saver=explode, access=world.access, language="en",
                                ask=lambda t, x: True, pick_folder=lambda: None)
    boxes(p)["reversible"].setChecked(False)
    assert boxes(p)["reversible"].isChecked() is True and world.access.cfg.reversible is True


def test_a_reload_failure_after_a_good_save_does_not_crash(world):
    world.saver = lambda changes: {"ok": True, "error": None}
    p = sp_ui.SystemAccessPanel(raw_provider=lambda: ["not", "a", "mapping"], saver=world.saver,
                                access=world.access, language="en", ask=lambda t, x: True, pick_folder=lambda: None)
    boxes(p)["commands"].setChecked(True)
    assert "saved" in p.status.text().lower()


# ---------------------------------------------------------------- shortcuts


@pytest.mark.parametrize("name", ["-bad", " lead", "trail ", "a" * 5000, "two\nlines", "nul\x00byte", "\x1b[31mred"])
def test_a_hostile_shortcut_name_is_refused(world, name):
    p = panel(world)
    p.shortcut_edit.setText(name)
    p.shortcut_add.click()
    assert world.saved == [] and p.status.text().strip()
    assert world.access.cfg.shortcuts == ()


def test_a_valid_shortcut_still_saves_after_a_hostile_one(world):
    p = panel(world)
    p.shortcut_edit.setText("-bad")
    p.shortcut_add.click()
    p.shortcut_edit.setText("Morning Routine")
    p.shortcut_add.click()
    assert world.saved[-1] == {"system_access.shortcuts": ["Morning Routine"]}


# ---------------------------------------------------------------- audit rows


def test_hostile_audit_rows_are_shown_truncated_and_never_crash(world):
    for i in range(25):
        world.access.audit.append({"who": "voice", "tier": 0, "action": f"a{i}", "phase": "result",
                                   "outcome": "verified", "detail": "x" * 10_000})
    world.access.audit.append({"who": {"not": "a string"}, "tier": [1], "action": None,
                               "detail": {"nested": "x"}})
    p = panel(world)
    assert p.audit_list.count() == 20
    for row in range(p.audit_list.count()):
        assert len(p.audit_list.item(row).text()) < 300


def test_a_corrupt_audit_file_is_ignored_not_shown(world):
    world.audit_path.write_text("{not json\n[1,2,3]\n" + "\x00\xff" * 100 + "\n")
    p = panel(world)  # refresh() reads the file through AuditLog.tail
    assert p.audit_list.count() == 1  # only the "no entries" line
    assert p.status.text() == ""


def test_format_audit_survives_missing_and_odd_keys():
    for row in ({}, {"ts": None}, {"detail": None}, {"tier": True, "action": ["a"]}, {"detail": "y" * 10_000},
                {"detail": "two\nlines\twith\rcontrol"}):
        text = sp_ui.format_audit(row)
        assert isinstance(text, str) and "\n" not in text and "\r" not in text and "\t" not in text
        assert len(text) < 300
