"""The plain Memory page: "What I remember about you" (UX review item 10).

Real memory files in a temporary folder; the buttons the user presses do the work.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtWidgets import QLabel, QMessageBox, QPushButton, QWidget

from jarvis.memory import build_memory_service
from jarvis.ui import a11y, hud_memory, memory_store, remember_page
from test_desktop_qt import qapp, pump  # noqa: F401


class Store:
    def __init__(self, cfg):
        self.cfg = cfg

    def merged(self):
        return {"memory": self.cfg}


class Host(QWidget):
    def __init__(self, folder: Path):
        super().__init__()
        self.cfg_memory = {
            "enabled": True,
            "dir": str(folder / "memory"),
            "db_path": str(folder / "memory.db"),
            "facts_db": str(folder / "facts.db"),
            "conversations_db": str(folder / "conversations.db"),
        }
        self.store = Store(self.cfg_memory)
        self._advanced = False


@pytest.fixture
def host(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    return Host(tmp_path)


def service(host):
    return build_memory_service(host.cfg_memory)


def seed(host):
    memory = service(host)
    memory.remember_fact("I like green tea")
    memory.remember_fact("My sister is Asha")
    memory.remember_turn("tell me about green tea, I like it", "Noted.")
    memory.remember_turn("what is the weather", "Sunny.")


def stored(host) -> str:
    """Everything still on disk in words: MEMORY.md and the search index."""
    memory = service(host)
    rows = memory.backend.conn.execute("SELECT content FROM memory_fts").fetchall()
    return memory.files.read("MEMORY.md") + "\n" + "\n".join(row[0] for row in rows)


def rows(page) -> list[str]:
    return [label.text() for label in page.findChildren(QLabel, "rememberText") if label.isVisibleTo(page)]


def button(page, name: str) -> QPushButton:
    [found] = [b for b in page.findChildren(QPushButton) if b.accessibleName() == name]
    return found


def answer(monkeypatch, reply) -> list[str]:
    asked: list[str] = []

    def question(_parent, title, body, *args, **kwargs):
        asked.append(body)
        return reply

    monkeypatch.setattr(QMessageBox, "question", question)
    return asked


def test_the_app_window_gets_the_plain_page(qapp, host):
    seed(host)
    page = hud_memory.build_page(host)
    assert isinstance(page, remember_page.RememberPage)
    assert page.title_label.text() == "What I remember about you"
    assert page.search.placeholderText() == "Search what I remember"
    assert sorted(rows(page)) == ["I like green tea", "My sister is Asha"]
    assert page.graph_button.isHidden()
    assert a11y.apply_names(page) == []


def test_search_narrows_the_list(qapp, host):
    seed(host)
    page = hud_memory.build_page(host)
    page.search.setText("sister")
    assert rows(page) == ["My sister is Asha"]
    page.search.setText("zebra")
    assert rows(page) == [] and page.empty_label.text() == "Nothing matches that."


def test_an_empty_store_says_how_to_start(qapp, host):
    page = hud_memory.build_page(host)
    assert page.empty_label.text().startswith("I don't remember anything about you yet.")
    assert not page.forget_button.isEnabled()


def test_delete_removes_the_fact_and_the_chat_copy(qapp, host, monkeypatch):
    seed(host)
    page = hud_memory.build_page(host)
    answer(monkeypatch, QMessageBox.StandardButton.Yes)
    button(page, "Delete: I like green tea").click()

    assert rows(page) == ["My sister is Asha"]
    left = stored(host)
    assert "green tea" not in left
    assert "Asha" in left and "weather" in left
    assert memory_store.fact_count(host) == 1


def test_delete_answered_no_keeps_everything(qapp, host, monkeypatch):
    seed(host)
    page = hud_memory.build_page(host)
    answer(monkeypatch, QMessageBox.StandardButton.No)
    button(page, "Delete: I like green tea").click()
    assert len(rows(page)) == 2 and "green tea" in stored(host)


def test_forget_everything_asks_first(qapp, host, monkeypatch):
    seed(host)
    page = hud_memory.build_page(host)
    asked = answer(monkeypatch, QMessageBox.StandardButton.No)
    page.forget_button.click()
    assert asked and len(rows(page)) == 2

    answer(monkeypatch, QMessageBox.StandardButton.Yes)
    page.forget_button.click()
    assert rows(page) == []
    left = stored(host)
    for word in ("green tea", "Asha", "weather"):
        assert word not in left
    assert memory_store.fact_count(host) == 0


def test_a_fact_only_written_in_memory_md_is_listed_and_can_be_deleted(qapp, host, monkeypatch):
    service(host).remember("I park on level 3")
    service(host).remember("[scheduled:briefing] job output, not about you")
    page = hud_memory.build_page(host)
    assert rows(page) == ["I park on level 3"]
    answer(monkeypatch, QMessageBox.StandardButton.Yes)
    button(page, "Delete: I park on level 3").click()
    assert rows(page) == [] and "level 3" not in stored(host)


def test_memory_switched_off_is_said_plainly(qapp, host):
    host.cfg_memory["enabled"] = False
    page = hud_memory.build_page(host)
    assert page.empty_label.text() == "Memory is turned off."


def test_graph_and_timings_stay_for_advanced_users(qapp, host):
    seed(host)
    host._advanced = True
    page = hud_memory.build_page(host)
    page.show()
    assert page.graph_button.isVisible()
    page.graph_button.click()
    console = page.console()
    assert isinstance(console, hud_memory.HudMemoryPage) and console.isVisible()
    assert "{k}" not in console.ask_hint.text()
    assert not console.facts_card.isVisible(), "deleting lives on the plain page"
    assert page.ask_input is console.ask_input
    page.back_button.click()
    assert not console.isVisible() and rows(page)


def test_the_dashboard_and_memory_show_the_same_count(qapp, host):
    from jarvis.ui import hud_command

    seed(host)
    board = hud_command.build_dashboard_page(host, provider=lambda: {"memory": {"facts": 57}})
    board.refresh()
    assert pump(qapp, lambda: board.memory_facts.value_text() == "2")
    assert len(rows(hud_memory.build_page(host))) == 2
    board.deleteLater()
