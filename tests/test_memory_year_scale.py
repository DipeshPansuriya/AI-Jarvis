"""Row 2599: year-scale memory - auto facts, turn recall, forget, backfill, console.

Every fixture is temp-only: a temp HOME/memory dir, a temp conversations db and
a fake LLM. No test touches the developer's ~/.jarvis, the network or a mic.
"""

import hashlib
import json
import os
import sqlite3
import threading
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("JARVIS_NO_QSETTINGS", "1")

import pytest  # noqa: E402

pytest.importorskip("PySide6")

from jarvis.config import JarvisConfig  # noqa: E402
from jarvis.fact_extractor import Fact, FactExtractor, FactStore  # noqa: E402
from jarvis.memory import Fts5MemoryBackend, MemoryFiles, MemoryService  # noqa: E402
from jarvis.conversations import ConversationStore  # noqa: E402
from test_desktop_qt import qapp  # noqa: E402,F401


# -- helpers ---------------------------------------------------------------


class _Reply:
    def __init__(self, text: str):
        self.text = text


class FakeLLM:
    """Stands in for the local chat model: returns fixed JSON, no network."""

    def __init__(self, text: str):
        self.text = text

    def complete(self, messages, **kwargs):  # noqa: ANN001 - duck-typed LLM
        return _Reply(self.text)


#: A loopback profile is what build_fact_extractor wants before it will extract.
LOCAL_PROFILE = {"base_url": "http://127.0.0.1:11434/v1", "model": "fake-local"}


class FakeExtractor:
    """A synchronous extractor: records calls and saves fixed facts."""

    def __init__(self, facts: list[str]):
        self.facts = list(facts)
        self.calls: list[tuple[str, str]] = []
        self.service: MemoryService | None = None

    def extract_after_turn(self, user_text: str, reply_text: str = "") -> list[Fact]:
        self.calls.append((user_text, reply_text))
        return [Fact(0, text, "") for text in self.facts]

    def extract_async(self, user_text: str, reply_text: str = "") -> threading.Thread | None:
        self.calls.append((user_text, reply_text))
        assert self.service is not None
        for fact in self.facts:
            self.service.remember_fact(fact)
        return None


def make_service(tmp_path: Path, extractor=None) -> MemoryService:
    files = MemoryFiles(tmp_path / "memory")
    backend = Fts5MemoryBackend(tmp_path / "memory.db")
    service = MemoryService(
        files,
        backend,
        facts_db=tmp_path / "facts.db",
        conversations_db=tmp_path / "conversations.db",
        fact_extractor=extractor,
    )
    if extractor is not None and hasattr(extractor, "service"):
        extractor.service = service
    return service


def add_turns(db: Path, turns: list[tuple[str, str]]) -> None:
    store = ConversationStore(db)
    cid = store.create("year-scale test")
    for index, (user_text, reply_text) in enumerate(turns):
        store.append(cid, "user", user_text)
        store.append(cid, "assistant", reply_text)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# -- 1. auto facts on by default -------------------------------------------


def test_shipped_config_turns_facts_on(tmp_path):
    """config/jarvis.yaml ships memory.auto_facts: auto, and a partial config
    that omits the key stays off (the builder never turns itself on)."""
    import yaml

    root = Path(__file__).resolve().parents[1]
    raw = yaml.safe_load((root / "config" / "jarvis.yaml").read_text())
    assert raw["memory"]["auto_facts"] == "auto"

    memory_cfg = JarvisConfig.load(root / "config" / "jarvis.yaml", user_config=False).memory_cfg()
    assert memory_cfg["auto_facts"] == "auto"

    files = MemoryFiles(tmp_path / "memory")
    store = FactStore(tmp_path / "facts.db")
    llm = FakeLLM('["User\'s sister lives in Lisbon"]')
    extractor = FactExtractor(llm, files, store, enabled=True, mode="auto")
    assert extractor.mode == "auto"
    # a partial dict without the key is fail-closed
    from jarvis.fact_extractor import build_fact_extractor

    off = build_fact_extractor({"memory": {"dir": str(tmp_path / "memory")}}, files, llm, LOCAL_PROFILE)
    assert off.mode == "off"
    review = build_fact_extractor({"memory": {"auto_facts": "review"}}, files, llm, LOCAL_PROFILE)
    assert review.mode == "review"
    auto = build_fact_extractor({"memory": {"auto_facts": "auto"}}, files, llm, LOCAL_PROFILE)
    assert auto.mode == "auto"


# -- 2. remember_turn / recall_for_turn ------------------------------------


def test_remember_turn_indexes_and_recall_returns_dated_snippet(tmp_path):
    extractor = FakeExtractor(["My sister lives in Lisbon"])
    service = make_service(tmp_path, extractor)
    result = service.remember_turn("My sister lives in Lisbon", "That is lovely", source="chat")
    assert result.get("indexed") is True
    assert extractor.calls, "extraction must run for the turn"

    items = service.recall_for_turn("sister Lisbon")
    assert items, "recall_for_turn must return something"
    fact_items = [item for item in items if item.get("kind") == "fact"]
    assert fact_items, "facts come first"
    top = fact_items[0]
    assert "Lisbon" in top["text"]
    assert len(top["date"]) == 10, "each snippet carries a date"
    assert top["source"], "each snippet carries a source"
    # the turn itself is searchable too
    assert any("sister lives in Lisbon" in item["text"] for item in items)
    # compact shape: no raw rows / no metadata blob (score is the only extra)
    assert {"text", "kind", "date", "source"} <= set(top)


def test_remember_turn_is_idempotent(tmp_path):
    service = make_service(tmp_path)
    first = service.remember_turn("The router lives in the study cupboard", "Noted")
    second = service.remember_turn("The router lives in the study cupboard", "Noted")
    assert first.get("indexed") is True
    assert second.get("indexed") is False
    hits = service.recall_for_turn("router study cupboard")
    assert sum(1 for item in hits if "router lives in the study cupboard" in item["text"]) == 1


# -- 3. remember_fact / forget with confirm --------------------------------


def test_remember_fact_and_forget_requires_confirm(tmp_path):
    service = make_service(tmp_path)
    stored = service.remember_fact("The user's car is parked in bay 4")
    assert stored["stored"] is True

    listed = service.forget("bay 4")
    assert listed["needs_confirmation"] is True
    assert listed["deleted"] == 0
    assert any("bay 4" in match["text"] for match in listed["matches"])

    done = service.forget("bay 4", confirm=True)
    assert done["deleted"] >= 1
    assert "bay 4" not in service.files.read("MEMORY.md")
    assert not any("bay 4" in hit.text for hit in service.recall("bay 4"))


# -- 4. year-scale index: idempotent backfill ------------------------------


def test_backfill_is_idempotent_on_a_temp_conversations_db(tmp_path):
    db = tmp_path / "conversations.db"
    add_turns(
        db,
        [
            ("I moved to a flat in Porto", "Congrats"),
            ("My budget for the kitchen is 3000", "Good"),
            ("The compost bin needs turning", "Will do"),
        ],
    )
    service = make_service(tmp_path)
    first = service.backfill(db)
    assert first["indexed"] == 3, first
    assert service.existing_turn_keys(), "turns must be indexed with timestamps"

    second = service.backfill(db)
    assert second["indexed"] == 0, second
    assert second["skipped"] == 3, second
    assert len(service.existing_turn_keys()) == 3

    # the turns are searchable with dates and sources, a year-scale friendly shape
    hits = service.recall_for_turn("Porto flat")
    assert any("Porto" in item["text"] for item in hits)
    assert any(item.get("source", "").startswith("conversations:") for item in hits)


def test_index_turn_skips_empty_and_missing(tmp_path):
    service = make_service(tmp_path)
    from jarvis.conversations import Turn

    turn = Turn(conversation_id=1, started_at="2026-01-02T03:04:05", ended_at="2026-01-02T03:05:00",
                user_text="hello there", reply_text="hi", message_ids=[1, 2])
    assert service.index_turn(turn) is True
    assert service.index_turn(turn) is False
    assert service.index_turn(None) is False


# -- 5. secrets are redacted ----------------------------------------------


def test_extraction_never_stores_secrets(tmp_path):
    files = MemoryFiles(tmp_path / "memory")
    store = FactStore(tmp_path / "facts.db")
    llm = FakeLLM(
        '["User\'s sister lives in Lisbon", '
        '"User\'s API key is sk-abc123def456ghi789"]'
    )
    extractor = FactExtractor(llm, files, store, enabled=True, mode="auto")
    saved = extractor.extract_after_turn("My API key is sk-abc123def456ghi789 and my sister lives in Lisbon", "")
    assert not any("sk-" in fact.text for fact in saved), saved
    assert not any("sk-" in line for line in files.read("MEMORY.md").splitlines())
    assert not any("sk-" in row["text"] for row in store.list())


def test_remember_fact_strips_a_secret_leak_from_the_tool(tmp_path):
    """The tool path also goes through the same secret filter, so a model that
    echoes a key cannot persist it."""
    service = make_service(tmp_path)
    service.remember_fact("API key is sk-abc123def456ghi789")
    assert "sk-" not in service.files.read("MEMORY.md")
    assert not any("sk-" in fact.text for fact in service.facts_store.list())


# -- 6. console: facts list, search, delete with confirm --------------------


def _make_ui_store(tmp_path: Path) -> tuple[Path, Path]:
    """memory.db with chunks + facts.db with one fact and one MEMORY.md line."""
    memory_db = tmp_path / "memory.db"
    conn = sqlite3.connect(str(memory_db))
    try:
        conn.execute(
            "CREATE VIRTUAL TABLE memory_fts USING fts5(content, source UNINDEXED, meta UNINDEXED)"
        )
        conn.execute(
            "INSERT INTO memory_fts(content, source, meta) VALUES (?, ?, ?)",
            ("The router lives in the study cupboard", "MEMORY.md", json.dumps({"source": "MEMORY.md"})),
        )
        conn.commit()
    finally:
        conn.close()
    (tmp_path / "MEMORY.md").write_text(
        "- The router lives in the study cupboard\n", encoding="utf-8"
    )
    facts = FactStore(tmp_path / "facts.db")
    facts.add("Dipesh keeps his notes in Obsidian", memory_line="- Dipesh keeps his notes in Obsidian",
              memory_rowid=0, source="remember_fact")
    facts.add("The budget for the kitchen is 3000", memory_line="", memory_rowid=0, source="turn")
    return memory_db, tmp_path / "facts.db"


def test_console_facts_list_search_and_delete_confirm(tmp_path, qapp):
    from PySide6.QtWidgets import QMessageBox

    from jarvis.ui import hud_memory

    memory_db, facts_db = _make_ui_store(tmp_path)
    page = hud_memory.build_console(qapp, db_path=memory_db, language="en")
    card = page.facts_card
    assert len(card._rows) == 2, "the list shows real facts, not a graph cap"
    assert card.list.count() == 2
    assert "2 facts" in card.count_label.text()
    assert any("Obsidian" in card.list.item(row).text() for row in range(card.list.count()))

    # search narrows the list and the count says how many are shown
    card.search.setText("obsidian")
    card.refresh()
    assert card.list.count() == 1
    assert "1 of 2" in card.count_label.text()

    card.search.setText("nothing matches this")
    card.refresh()
    assert card.list.count() == 0
    assert not card.list.isVisible()
    assert "No facts match" in card.empty_label.text()

    # delete asks first, and No leaves everything alone
    card.search.setText("")
    card.refresh()
    card.list.setCurrentRow(0)
    answers: list[str] = []

    def deny(*args, **kwargs):
        answers.append("no")
        return QMessageBox.StandardButton.No

    QMessageBox.question = staticmethod(deny)  # type: ignore[method-assign]
    before = sha256(facts_db)
    card.delete_selected()
    assert answers == ["no"]
    assert sha256(facts_db) == before, "a declined delete writes nothing"
    assert len(card._rows) == 2

    # accept removes the fact from the table and its MEMORY.md line
    def accept(*args, **kwargs):
        answers.append("yes")
        return QMessageBox.StandardButton.Yes

    QMessageBox.question = staticmethod(accept)  # type: ignore[method-assign]
    card.delete_selected()
    assert len(card._rows) == 1
    remaining = "\n".join(str(fact["text"]) for fact in card._rows)
    assert "Obsidian" not in remaining
    assert "Dipesh keeps his notes in Obsidian" not in (tmp_path / "MEMORY.md").read_text()
    assert len(card._rows) == 1


def test_console_does_not_write_on_refresh(tmp_path, qapp):
    from jarvis.ui import hud_memory

    memory_db, facts_db = _make_ui_store(tmp_path)
    page = hud_memory.build_console(qapp, db_path=memory_db, language="en")
    before = (sha256(memory_db), sha256(facts_db))
    page.refresh()
    page.graph_view.set_message("x")
    assert (sha256(memory_db), sha256(facts_db)) == before, "reads must not write the store"


def test_console_facts_as_graph_nodes(tmp_path, qapp):
    from jarvis.ui import hud_memory

    memory_db, facts_db = _make_ui_store(tmp_path)
    page = hud_memory.build_console(qapp, db_path=memory_db, language="en")
    kinds = {node.kind for node in page._full_graph.nodes}
    assert "fact" in kinds, "facts paint as graph nodes"
    assert page._stats.facts == 2

# -- 7. QA sweep D4/D9: configured name and an explicit empty state ----------


def _rendered_texts(page) -> list[str]:
    """Every visible string the console renders (labels, buttons, placeholders)."""
    from PySide6.QtWidgets import QLabel, QLineEdit, QPushButton, QWidget

    texts: list[str] = []
    for widget in page.findChildren(QWidget):
        if isinstance(widget, QLabel):
            texts.append(widget.text())
            if widget.toolTip():
                texts.append(widget.toolTip())
            if widget.accessibleName():
                texts.append(widget.accessibleName())
        elif isinstance(widget, QPushButton):
            texts.append(widget.text())
        elif isinstance(widget, QLineEdit):
            texts.append(widget.placeholderText())
    return texts


def test_console_agent_name_comes_from_config_not_hardcoded(tmp_path, qapp):
    """D4: with app.name 'Atlas' no rendered label may say 'Jarvis'."""
    from jarvis.ui import hud_memory

    memory_db, _facts_db = _make_ui_store(tmp_path)

    class Window:
        cfg = {"app": {"name": "Atlas"}}

    page = hud_memory.build_console(Window(), db_path=memory_db, language="en")
    texts = _rendered_texts(page)
    assert texts, "the console must render content, not an empty shell"
    assert not any("Jarvis" in text for text in texts), texts
    assert any("Atlas" in text for text in texts), texts

    # and the same when a name is passed in without a host window
    plain = hud_memory.build_console(qapp, db_path=memory_db, language="en", name="Atlas")
    plain_texts = _rendered_texts(plain)
    assert not any("Jarvis" in text for text in plain_texts), plain_texts
    assert any("Atlas" in text for text in plain_texts), plain_texts


def test_console_empty_state_replaces_dashes_and_zeros(tmp_path, qapp):
    """D9: an empty store says 'No facts yet' instead of dashes or zeros."""
    from jarvis.ui import hud_memory

    empty_db = tmp_path / "empty.db"
    conn = sqlite3.connect(str(empty_db))
    try:
        conn.execute(
            "CREATE VIRTUAL TABLE memory_fts USING fts5(content, source UNINDEXED, meta UNINDEXED)"
        )
        conn.commit()
    finally:
        conn.close()

    page = hud_memory.build_console(qapp, db_path=empty_db, language="en", name="Atlas")
    texts = _rendered_texts(page)
    assert any("No facts yet" in text for text in texts), texts
    assert not any(text.strip() in {"—", "-", "0"} for text in texts), texts
    assert not any(text.startswith("0 nodes") for text in texts), texts
    assert page.stats_empty.isVisibleTo(page)
    assert page.stats_grid_host.isVisibleTo(page) is False
    assert page.graph_count.text() == page._t("hud.memory.empty_state")
