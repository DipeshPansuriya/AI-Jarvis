"""Row 2400 lane K4: Settings > What I learned about you (offscreen Qt, temp HOME, no network)."""

import json
import os
from datetime import datetime, timedelta, timezone

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")

from jarvis import i18n, learning  # noqa: E402
from jarvis.fact_extractor import FactStore  # noqa: E402
from jarvis.memory import Fts5MemoryBackend, MemoryFiles, MemoryService  # noqa: E402
from jarvis.ui.learned_panel import LearnedPanel  # noqa: E402
from test_desktop_qt import qapp  # noqa: E402,F401

NOW = datetime(2026, 12, 16, 10, 0, tzinfo=timezone.utc)


class FakeDialogs:
    def __init__(self, text=None, yes=True, path=None):
        self.text, self.yes, self.path, self.asked = text, yes, path, []

    def ask_text(self, parent, title, label, initial):
        self.asked.append(("text", initial))
        return self.text

    def confirm(self, parent, title, body):
        self.asked.append(("confirm", body))
        return self.yes

    def save_path(self, parent, title):
        return self.path


@pytest.fixture()
def svc(tmp_path):
    memory = MemoryService(MemoryFiles(tmp_path / "mem"), Fts5MemoryBackend(tmp_path / "m.db"))
    return learning.LearningService(FactStore(tmp_path / "f.db"), memory)


def make(svc, lang="en", dialogs=None, mode="review"):
    return LearnedPanel(lambda: svc, lambda: mode, language=lang, dialogs=dialogs or FakeDialogs())


def pick(panel, text):
    for i in range(panel.list.count()):
        if text in panel.list.item(i).text():
            panel.list.setCurrentRow(i)
            return
    raise AssertionError(f"{text!r} not listed: {[panel.list.item(i).text() for i in range(panel.list.count())]}")


def test_says_the_model_is_not_retrained_in_two_plain_lines(qapp, svc):
    p = make(svc)
    assert "NOT retrained" in p.explain.text() and "Everything stays on this Mac" in p.explain.text()
    assert len(p.explain.text().splitlines()) == 2


def test_empty_state(qapp, svc):
    p = make(svc)
    assert p.list.count() == 0 and p.detail.text() == "Nothing learned yet."


def test_lists_proposed_first_and_shows_detail(qapp, svc):
    svc.ingest("User plays chess", user_text="I play chess", mode="auto", now=NOW)
    svc.ingest("User lives in Pune", user_text="I live in Pune", mode="review", now=NOW)
    p = make(svc)
    assert p.list.item(0).text().startswith("[Waiting for your OK] User lives in Pune")
    assert p.list.item(1).text().startswith("[Remembered] User plays chess")
    pick(p, "Pune")
    assert 'You said: "I live in Pune"' in p.detail.text() and "sure" in p.detail.text()


def test_approve_moves_it_into_memory(qapp, svc):
    svc.ingest("User lives in Pune", user_text="I live in Pune", mode="review", now=NOW)
    p = make(svc)
    pick(p, "Pune")
    assert p.approve_button.isEnabled()
    p.approve_button.click()
    assert p.list.item(0).text().startswith("[Remembered]")
    assert "Pune" in svc.memory.files.read("MEMORY.md")


def test_reject_removes_it_from_the_list(qapp, svc):
    svc.ingest("User lives in Pune", user_text="a", mode="review", now=NOW)
    p = make(svc)
    pick(p, "Pune")
    p.reject_button.click()
    assert p.list.count() == 0


def test_edit_uses_the_dialog_and_secret_is_refused(qapp, svc):
    svc.ingest("User lives in Pune", user_text="a", mode="auto", now=NOW)
    d = FakeDialogs(text="User lives in Pune city")
    p = make(svc, dialogs=d)
    pick(p, "Pune")
    p.edit_button.click()
    assert d.asked[0] == ("text", "User lives in Pune") and "Pune city" in p.list.item(0).text()
    d.text = "User's password is hunter2"
    pick(p, "Pune")
    p.edit_button.click()
    assert "password" in p.status.text() and "hunter2" not in p.list.item(0).text()


def test_pin_toggles_and_is_shown(qapp, svc):
    svc.ingest("User plays chess", user_text="a", mode="auto", now=NOW)
    p = make(svc)
    pick(p, "chess")
    assert p.pin_button.text() == "Pin"
    p.pin_button.click()
    assert "(Pinned)" in p.list.item(0).text() and p.pin_button.text() == "Unpin"


def test_private_topics_are_tagged(qapp, svc):
    svc.ingest("User takes medication for diabetes", user_text="a", mode="auto", now=NOW)
    assert "(Private topic)" in make(svc).list.item(0).text()


def test_delete(qapp, svc):
    svc.ingest("User plays chess", user_text="a", mode="auto", now=NOW)
    p = make(svc)
    pick(p, "chess")
    p.delete_button.click()
    assert p.list.count() == 0 and "chess" not in svc.memory.files.read("MEMORY.md")


def test_export_writes_json_and_says_where(qapp, svc, tmp_path):
    svc.ingest("User plays chess", user_text="a", mode="auto", now=NOW)
    out = tmp_path / "x" / "facts.json"
    p = make(svc, dialogs=FakeDialogs(path=str(out)))
    p.export_button.click()
    assert json.loads(out.read_text())["facts"][0]["text"] == "User plays chess"
    assert "Saved 1 facts" in p.status.text()


def test_forget_everything_needs_the_confirmation(qapp, svc):
    svc.ingest("User plays chess", user_text="a", mode="auto", now=NOW)
    d = FakeDialogs(yes=False)
    p = make(svc, dialogs=d)
    p.forget_button.click()
    assert p.list.count() == 1 and d.asked and "cannot be undone" in d.asked[0][1]
    d.yes = True
    p.forget_button.click()
    assert p.list.count() == 0 and "chess" not in svc.memory.files.read("MEMORY.md")


def test_memory_off_is_calm(qapp):
    p = LearnedPanel(lambda: None, lambda: "off", dialogs=FakeDialogs())
    assert p.status.text() == "Memory is turned off, so there is nothing to show."
    assert not p.forget_button.isEnabled() and "Learning is off" in p.mode_label.text()


def test_provider_crash_does_not_crash_the_page(qapp):
    def boom():
        raise RuntimeError("db locked")

    p = LearnedPanel(boom, dialogs=FakeDialogs())
    assert p.list.count() == 0


def test_hindi_and_names(qapp, svc):
    p = make(svc, lang="hi_en")
    assert p.title.text() == "What I learned about you" and p.forget_button.text().startswith("Forget everything")  # UX 14
    assert p.accessibleName() and p.list.accessibleName() and p.approve_button.accessibleName()
    p.set_language("en")
    assert p.forget_button.text() == "Forget everything"


def test_lazy_panel_touches_nothing_until_it_is_shown(qapp):
    calls = []

    def provider():
        calls.append(1)
        return None

    p = LearnedPanel(provider, lazy=True, dialogs=FakeDialogs())
    p.set_language("hi_en")
    assert calls == []
    p.show()
    qapp.processEvents()
    assert calls == [1]
    p.hide()
