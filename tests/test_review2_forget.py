"""Review 2 (2026-12-24), H2 and L1: a delete takes every copy. Temp paths only."""

from __future__ import annotations

from pathlib import Path

import pytest

from jarvis import learning
from jarvis.memory import Fts5MemoryBackend, MemoryFiles, MemoryService
from jarvis.tools import ToolRegistry, build_memory_tools
from jarvis.ui import memory_store

ROOT = Path(__file__).resolve().parents[1]
SAID = "I live in Pune near Baner road"
FACT = "User's home city is Pune"


def cfg(tmp_path):
    return {"enabled": True, "dir": str(tmp_path / "memory"), "db_path": str(tmp_path / "memory.db"),
            "facts_db": str(tmp_path / "facts.db")}


def make(tmp_path):
    return MemoryService(MemoryFiles(tmp_path / "memory"), Fts5MemoryBackend(tmp_path / "memory.db"), [],
                         facts_db=tmp_path / "facts.db")


def learn(service, said=SAID, fact=FACT, mode="auto"):
    service.remember_turn(said, "Noted.")
    return learning.LearningService(service.facts_store, service).ingest(fact, user_text=said, mode=mode).fact


def chats(service):
    return " ".join(content for _rowid, content, _meta in service._turn_rows())


def notes(tmp_path):
    return "".join(p.read_text() for p in (tmp_path / "memory" / "notes").glob("facts-*.md"))


def old_note(service, tmp_path):
    service.export_facts_daily("2026-01-02")
    service.export_facts_daily()
    assert "Pune" in (tmp_path / "memory" / "notes" / "facts-2026-01-02.md").read_text()


def test_delete_on_the_memory_page_takes_the_reworded_sentence_and_every_note(tmp_path):
    service = make(tmp_path)
    fact = learn(service)
    service.remember_turn("I like green tea", "Nice.")
    old_note(service, tmp_path)
    note = memory_store.forget_one(cfg(tmp_path), memory_store.Memory(fact.text, fact_id=fact.id))
    assert note == ""
    assert "Pune" not in chats(service) and "green tea" in chats(service)
    assert not any("Pune" in h.text for h in service.recall("Pune Baner"))
    assert "Pune" not in notes(tmp_path)


def test_a_backfill_does_not_bring_the_sentence_back(tmp_path):
    from jarvis.conversations import Turn

    service = make(tmp_path)
    fact = learn(service)
    learning.LearningService(service.facts_store, service).delete(fact.id)
    service.index_turn(Turn(1, "2026-01-01T10:00:00+00:00", "", SAID, "Noted.", (1, 2)))
    assert "Pune" not in chats(service)


def test_a_fact_said_twice_loses_both_sentences(tmp_path):
    service = make(tmp_path)
    fact = learn(service)
    learn(service, said="My house is in Pune")
    learning.LearningService(service.facts_store, service).delete(fact.id)
    assert "Pune" not in chats(service)


def test_a_proposed_fact_takes_its_sentence_too(tmp_path):
    service = make(tmp_path)
    fact = learn(service, mode="review")
    learning.LearningService(service.facts_store, service).delete(fact.id)
    assert "Pune" not in chats(service)


def test_remember_fact_is_linked_to_the_turn_that_follows(tmp_path):
    service = make(tmp_path)
    fact_id = service.remember_fact(FACT)["id"]
    service.remember_turn(SAID, "Saved.")
    learning.LearningService(service.facts_store, service).delete(fact_id)
    assert "Pune" not in chats(service)


def test_remember_fact_is_not_linked_to_an_unrelated_turn(tmp_path):
    service = make(tmp_path)
    fact_id = service.remember_fact(FACT)["id"]
    service.remember_turn("I like green tea", "Nice.")
    learning.LearningService(service.facts_store, service).delete(fact_id)
    assert "green tea" in chats(service)


def test_an_old_fact_with_no_source_reports_what_it_could_not_link(tmp_path):
    service = make(tmp_path)
    service.remember_turn(SAID, "Noted.")
    fact_id = service.remember_fact(FACT)["id"]
    note = memory_store.forget_one(cfg(tmp_path), memory_store.Memory(FACT, fact_id=fact_id))
    assert "couldn't find" in note
    assert "Pune" in chats(service)  # nothing unrelated or unsure was removed


def test_an_old_facts_store_is_upgraded_in_place(tmp_path):
    import sqlite3

    conn = sqlite3.connect(tmp_path / "facts.db")
    conn.execute("CREATE TABLE facts (id INTEGER PRIMARY KEY AUTOINCREMENT, text TEXT NOT NULL,"
                 " norm TEXT NOT NULL, memory_line TEXT NOT NULL DEFAULT '',"
                 " memory_rowid INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL,"
                 " source TEXT NOT NULL DEFAULT '')")
    conn.execute("INSERT INTO facts (text, norm, created_at) VALUES ('User likes tea','user likes tea','2026-01-01')")
    conn.commit()
    conn.close()
    service = make(tmp_path)
    assert [f.text for f in service.facts_store.list()] == ["User likes tea"]
    got = learning.LearningService(service.facts_store, service).delete(1)
    assert got is True


def test_forget_everything_clears_every_note_and_chat_copy(tmp_path):
    service = make(tmp_path)
    learn(service)
    old_note(service, tmp_path)
    learning.LearningService(service.facts_store, service).forget_everything()
    assert list((tmp_path / "memory" / "notes").glob("facts-*.md")) == []
    assert "Pune" not in chats(service)


def test_the_forget_tool_takes_the_sentence_and_the_notes(tmp_path):
    service = make(tmp_path)
    learn(service)
    old_note(service, tmp_path)
    asked = []
    out = run_forget(service, "home city", asked)
    assert out.startswith("forgot 1"), out
    assert SAID in asked[0]
    assert "Pune" not in chats(service) and "Pune" not in notes(tmp_path)


def run_forget(service, query, asked):
    reg = ToolRegistry()
    for spec in build_memory_tools(service, confirm=lambda _a, detail: asked.append(detail) or True):
        reg.register(spec)
    return reg.execute("forget_fact", {"query": query})


def test_l1_the_dialog_lists_every_fact_and_chat_line_it_deletes(tmp_path):
    service = make(tmp_path)
    for n in range(14):
        service.remember_fact(f"The car number {n:02d} is blue")
        service.remember_turn(f"car chat {n:02d}", "ok")
    asked = []
    run_forget(service, "car", asked)
    for n in range(14):
        assert f"The car number {n:02d} is blue" in asked[0]
        assert f"car chat {n:02d}" in asked[0]


def test_l1_facts_match_by_whole_word(tmp_path):
    service = make(tmp_path)
    service.remember_fact("User wants a career in law")
    service.remember_fact("User's car is red")
    assert [m["text"] for m in service.forget("car")["matches"]] == ["User's car is red"]


def old_day(tmp_path):
    return tmp_path / "memory" / "notes" / "facts-2026-01-02.md"


def supersede(service):
    out = learning.LearningService(service.facts_store, service).ingest(
        "User lives in Mumbai", user_text="I moved to Mumbai", mode="auto")
    assert out.action == "replaced"


def test_remember_after_a_superseded_fact_leaves_old_notes_alone(tmp_path):
    service = make(tmp_path)
    learn(service, fact="User lives in Pune")
    old_note(service, tmp_path)
    before = old_day(tmp_path).read_bytes()
    supersede(service)
    service.remember_fact("User likes green tea")
    assert old_day(tmp_path).read_bytes() == before


def test_a_cli_export_leaves_other_days_alone(tmp_path):
    import yaml

    from jarvis.cli import main

    service = make(tmp_path)
    learn(service, fact="User lives in Pune")
    old_note(service, tmp_path)
    before = old_day(tmp_path).read_bytes()
    supersede(service)  # gone without a delete the person asked for
    raw = yaml.safe_load((ROOT / "config" / "jarvis.yaml").read_text(encoding="utf-8"))
    raw["memory"].update(cfg(tmp_path), conversations_db=str(tmp_path / "conversations.db"))
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert main(["memory", "export", "--config", str(config)]) == 0
    assert old_day(tmp_path).read_bytes() == before


def test_one_delete_takes_only_that_facts_lines_from_every_note(tmp_path):
    service = make(tmp_path)
    fact = learn(service)
    service.remember_fact("User likes green tea")
    old_note(service, tmp_path)
    typed = ("My own heading\r\n- [2026-01-02] typed by hand\r\n"
             "- [2025-12-30] User once had a cat \u2014 remember_fact\r\nPune was lovely.\r\n")
    with old_day(tmp_path).open("a", encoding="utf-8", newline="") as handle:
        handle.write(typed)
    third = old_day(tmp_path).with_name("facts-2026-01-03.md")
    third.write_bytes(old_day(tmp_path).read_bytes())
    lines = old_day(tmp_path).read_bytes().splitlines(keepends=True)
    want = b"".join(line for line in lines if b"home city" not in line)
    learning.LearningService(service.facts_store, service).delete(fact.id)
    assert old_day(tmp_path).read_bytes() == want
    assert third.read_bytes() == want


def test_a_delete_takes_an_older_wording_kept_in_history(tmp_path):
    service = make(tmp_path)
    fact = learn(service)
    old_note(service, tmp_path)
    with service.facts_store._connect() as conn:
        conn.execute("INSERT INTO fact_history (fact_id, text, moved_at) VALUES (?, ?, '2026-01-01')",
                     (fact.id, FACT))
    service.facts_store.update(fact.id, text="User's home city is Poona", memory_line="")
    service.forget("home city", confirm=True)
    assert not old_day(tmp_path).exists()


@pytest.mark.parametrize("how", ["forget", "service", "page"])
def test_deleting_the_last_fact_clears_it_from_todays_note(tmp_path, how):
    service = make(tmp_path)
    fact_id = service.remember_fact(FACT)["id"]
    assert "Pune" in notes(tmp_path)
    if how == "forget":
        service.forget("home city", confirm=True)
    elif how == "service":
        learning.LearningService(service.facts_store, service).delete(fact_id)
    else:
        memory_store.forget_one(cfg(tmp_path), memory_store.Memory(FACT, fact_id=fact_id))
    assert list((tmp_path / "memory" / "notes").glob("facts-*.md")) == []


def test_deleting_a_line_only_memory_takes_its_note_line(tmp_path):
    service = make(tmp_path)
    line, _rowid = service.remember_entry(FACT)
    old_day(tmp_path).parent.mkdir(parents=True, exist_ok=True)
    old_day(tmp_path).write_text(f"- [2026-01-02] {FACT}\n- [2026-01-02] typed by hand\n", encoding="utf-8")
    memory_store.forget_one(cfg(tmp_path), memory_store.Memory(FACT, line=line))
    assert old_day(tmp_path).read_text(encoding="utf-8") == "- [2026-01-02] typed by hand\n"


OLD, NEW = "User lives at Baner road", "User lives in Kothrud"


def history(service):
    return [h["text"] for h in service.facts_store.history()]


def edited(service, tmp_path):
    """A fact learned from a chat, noted on an old day, then edited."""
    fact = learn(service, fact=OLD)
    service.export_facts_daily("2026-01-02")
    service_ = learning.LearningService(service.facts_store, service)
    service_.edit(fact.id, NEW)
    return fact, service_


def test_an_edit_keeps_the_old_wording_in_history(tmp_path):
    service = make(tmp_path)
    fact, svc = edited(service, tmp_path)
    assert [(h["fact_id"], h["text"], h["reason"]) for h in svc.history()] == [(fact.id, OLD, "edited")]
    svc.edit(fact.id, NEW)  # nothing changed: nothing more to keep
    assert history(service) == [OLD]


@pytest.mark.parametrize("how", ["service", "forget"])
def test_deleting_an_edited_fact_takes_its_old_wording_everywhere(tmp_path, how):
    service = make(tmp_path)
    fact, svc = edited(service, tmp_path)
    if how == "service":
        svc.delete(fact.id)
    else:
        service.forget("Kothrud", confirm=True)
    assert history(service) == []
    assert not old_day(tmp_path).exists()


def test_forget_finds_an_old_wording_of_a_fact_that_stays(tmp_path):
    service = make(tmp_path)
    fact, svc = edited(service, tmp_path)
    service.forget("Baner", confirm=True)
    assert history(service) == []
    assert not old_day(tmp_path).exists()
    assert "Baner" not in chats(service)
    assert [f.text for f in svc.list()] == [NEW]
    assert "Baner" not in " ".join(str(dict(row)) for row in service.facts_store.rows())


@pytest.mark.parametrize("gone", ["replaced", "expired"])
def test_forget_takes_a_fact_that_is_only_in_history(tmp_path, gone):
    service = make(tmp_path)
    fact = learn(service, fact="User lives in Pune")
    learn(service, said="My Pune flat has a balcony", fact="User lives in Pune")  # a second sentence
    service.remember_turn("I like green tea", "Nice.")
    old_note(service, tmp_path)
    if gone == "replaced":
        supersede(service)
    else:
        service.forget_entry(service.facts_store.get_row(fact.id)["memory_line"], 0)
        service.facts_store.to_history(fact.id, "expired (time-bound fact)")
    before = (history(service), chats(service), old_day(tmp_path).read_bytes())

    asked = service.forget("Pune")
    assert "User lives in Pune" in [m["text"] for m in asked["matches"]]
    assert asked["turns"] >= 2
    assert (history(service), chats(service), old_day(tmp_path).read_bytes()) == before

    said = []
    assert run_forget(service, "Pune", said).startswith("forgot 1")
    assert "User lives in Pune" in said[0]
    assert "User lives in Pune" not in history(service)
    assert "Pune" not in chats(service) and "green tea" in chats(service)
    assert "Pune" not in notes(tmp_path)


def test_forget_matches_history_by_whole_word(tmp_path):
    service = make(tmp_path)
    fact = service.remember_fact("User wants a career in law")["id"]
    service.facts_store.to_history(fact, "faded")
    assert service.forget("car", confirm=True)["matches"] == []
    assert history(service) == ["User wants a career in law"]
