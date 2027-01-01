"""Row 2400 lane K4: learning done properly (review, dedupe, contradictions, expiry, sensitivity, caps)."""

import json
import stat
from datetime import datetime, timedelta, timezone

import pytest

from jarvis import learning
from jarvis.fact_extractor import FactExtractor, FactStore, build_fact_extractor
from jarvis.memory import Fts5MemoryBackend, MemoryFiles, MemoryService
from jarvis.stages.base import LlmReply

NOW = datetime(2026, 12, 16, 10, 0, tzinfo=timezone.utc)


class FakeLlm:
    def __init__(self, text="[]"):
        self.text = text

    def complete(self, messages, tools=None):
        return LlmReply(text=self.text, model="fake")


@pytest.fixture()
def memory(tmp_path):
    return MemoryService(MemoryFiles(tmp_path / "mem"), Fts5MemoryBackend(tmp_path / "mem.db"))


@pytest.fixture()
def svc(tmp_path, memory):
    return learning.LearningService(FactStore(tmp_path / "facts.db"), memory)


def mem_text(memory):
    return memory.files.read("MEMORY.md")


# -- modes -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("value,mode", [
    (False, "off"), (None, "off"), ("off", "off"), ("false", "off"), ("maybe", "off"), ([], "off"), (0, "off"),
    (True, "review"), ("true", "review"), ("yes", "review"), ("review", "review"), ("REVIEW", "review"),
    ("auto", "auto"), (" Auto ", "auto"),
])
def test_parse_mode_fails_closed(value, mode):
    assert learning.parse_mode(value) == mode


# -- review flow ---------------------------------------------------------------------------------------

def test_review_mode_proposes_and_writes_nothing_until_approved(svc, memory):
    res = svc.ingest("User lives in Pune", user_text="I live in Pune", mode="review", now=NOW)
    assert res.action == "proposed" and res.fact.status == "proposed"
    assert "Pune" not in mem_text(memory) and memory.recall("Pune") == []
    approved = svc.approve(res.fact.id, now=NOW)
    assert approved.status == "approved" and approved.confidence == 1.0
    assert "Pune" in mem_text(memory) and memory.recall("Pune")


def test_auto_mode_saves_directly(svc, memory):
    res = svc.ingest("User plays chess", user_text="I play chess", mode="auto", now=NOW)
    assert res.action == "added" and res.fact.status == "approved" and "chess" in mem_text(memory)


def test_reject_keeps_a_row_so_it_is_never_proposed_again(svc, memory):
    res = svc.ingest("User likes cricket", user_text="I like cricket", mode="review", now=NOW)
    svc.reject(res.fact.id)
    assert [f.status for f in svc.list()] == []  # hidden by default
    again = svc.ingest("User likes cricket", user_text="I like cricket", mode="review", now=NOW)
    assert again.action == "rejected_before" and "cricket" not in mem_text(memory)


def test_rejecting_an_approved_fact_removes_it_from_memory(svc, memory):
    res = svc.ingest("User likes cricket", user_text="I like cricket", mode="auto", now=NOW)
    svc.reject(res.fact.id)
    assert "cricket" not in mem_text(memory) and memory.recall("cricket") == []


# -- dedupe ---------------------------------------------------------------------------------------------

def test_exact_and_near_duplicates_confirm_instead_of_adding(svc):
    a = svc.ingest("User's dog is called Bruno", user_text="my dog is called Bruno", mode="auto", now=NOW)
    b = svc.ingest("User's dog is called bruno.", user_text="my dog is called Bruno", mode="auto", now=NOW + timedelta(days=3))
    c = svc.ingest("User dog is called Bruno", user_text="x", mode="auto", now=NOW + timedelta(days=4))
    assert (b.action, c.action) == ("duplicate", "duplicate")
    facts = svc.list()
    assert len(facts) == 1 and facts[0].last_confirmed.startswith("2026-12-20") and facts[0].confidence > a.fact.confidence - 0.001


def test_different_facts_are_not_duplicates(svc):
    svc.ingest("User likes green tea", user_text="a", mode="auto", now=NOW)
    r = svc.ingest("User likes black coffee", user_text="b", mode="auto", now=NOW)
    assert r.action == "added" and len(svc.list()) == 2


# -- contradictions ---------------------------------------------------------------------------------------

def test_newer_conflicting_fact_replaces_and_history_is_kept(svc, memory):
    svc.ingest("User lives in Pune", user_text="I live in Pune", mode="auto", now=NOW)
    r = svc.ingest("User lives in Mumbai", user_text="I moved to Mumbai", mode="auto", now=NOW + timedelta(days=30))
    assert r.action == "replaced"
    texts = [f.text for f in svc.list()]
    assert texts == ["User lives in Mumbai"]
    assert "Pune" not in mem_text(memory) and "Mumbai" in mem_text(memory)
    hist = svc.history()
    assert hist[0]["text"] == "User lives in Pune" and "replaced" in hist[0]["reason"]


def test_conflict_slots_name_job_age_favourite(svc):
    svc.ingest("User's name is Dipesh", user_text="a", mode="auto", now=NOW)
    svc.ingest("User works at Acme", user_text="a", mode="auto", now=NOW)
    svc.ingest("User is 34 years old", user_text="a", mode="auto", now=NOW)
    svc.ingest("User's favourite colour is blue", user_text="a", mode="auto", now=NOW)
    svc.ingest("User's dog is called Bruno", user_text="a", mode="auto", now=NOW)
    for new in ("User's name is Dipesh P", "User works at Globex", "User is 35 years old",
                "User's favourite colour is green", "User's dog is called Rex"):
        assert svc.ingest(new, user_text="a", mode="auto", now=NOW + timedelta(days=1)).action == "replaced", new
    assert len(svc.list()) == 5


def test_same_slot_different_slots_do_not_clash(svc):
    svc.ingest("User's dog is called Bruno", user_text="a", mode="auto", now=NOW)
    r = svc.ingest("User's cat is called Misty", user_text="a", mode="auto", now=NOW)
    assert r.action == "added" and len(svc.list()) == 2


def test_negation_flip_is_a_contradiction(svc):
    svc.ingest("User likes spicy food", user_text="a", mode="auto", now=NOW)
    r = svc.ingest("User does not like spicy food", user_text="a", mode="auto", now=NOW + timedelta(days=2))
    assert r.action == "replaced" and [f.text for f in svc.list()] == ["User does not like spicy food"]


def test_pinned_fact_is_never_replaced_it_is_proposed_instead(svc):
    first = svc.ingest("User lives in Pune", user_text="a", mode="auto", now=NOW)
    svc.pin(first.fact.id, True)
    r = svc.ingest("User lives in Delhi", user_text="a", mode="auto", now=NOW + timedelta(days=1))
    assert r.action == "proposed" and {f.text for f in svc.list("approved")} == {"User lives in Pune"}


# -- time bound -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("text,days", [
    ("User has a meeting tomorrow at 5 pm", 2), ("User flies to Delhi this weekend", 8),
    ("User has a dentist appointment", 14), ("User is travelling on Friday", 8),
])
def test_time_bound_facts_get_an_expiry(svc, text, days):
    fact = svc.ingest(text, user_text="a", mode="auto", now=NOW).fact
    assert datetime.fromisoformat(fact.expires_at) == NOW + timedelta(days=days)


def test_stable_facts_have_no_expiry(svc):
    assert svc.ingest("User likes green tea", user_text="a", mode="auto", now=NOW).fact.expires_at == ""


# -- sensitivity ------------------------------------------------------------------------------------------

def test_secrets_are_dropped(svc):
    for bad in ("User's password is hunter2", "User api key is sk-live-abcdef1234567890", "User card number is 4111111111111111"):
        assert svc.ingest(bad, user_text="a", mode="auto", now=NOW).action == "dropped"
    assert svc.list() == []


def test_sensitive_topics_wait_for_approval_even_in_auto_mode(svc, memory):
    r = svc.ingest("User takes medication for diabetes", user_text="a", mode="auto", now=NOW)
    assert r.action == "proposed" and r.fact.sensitive is True
    assert "diabetes" not in mem_text(memory)
    ok = svc.approve(r.fact.id, now=NOW)
    assert ok.status == "approved" and "diabetes" in mem_text(memory)


def test_sensitivity_helper():
    assert learning.is_sensitive("User earns a salary of 90000")
    assert learning.is_sensitive("User is a practising Hindu")
    assert not learning.is_sensitive("User likes green tea")


# -- caps -----------------------------------------------------------------------------------------------

def test_proposed_cap_drops_the_oldest(tmp_path, memory):
    svc = learning.LearningService(FactStore(tmp_path / "f.db"), memory, max_proposed=3)
    for i, text in enumerate(["User plays chess", "User likes cricket", "User keeps bees", "User grows tomatoes",
                              "User reads poetry"]):
        svc.ingest(text, user_text="a", mode="review", now=NOW + timedelta(minutes=i))
    texts = [f.text for f in svc.list("proposed")]
    assert texts == ["User reads poetry", "User grows tomatoes", "User keeps bees"]


def test_approved_cap_proposes_instead_of_growing(tmp_path, memory):
    svc = learning.LearningService(FactStore(tmp_path / "f.db"), memory, max_approved=2)
    for text in ["User plays chess", "User likes cricket", "User keeps bees"]:
        r = svc.ingest(text, user_text="a", mode="auto", now=NOW)
    assert r.action == "proposed" and len(svc.list("approved")) == 2


# -- edit / pin / delete / export / forget -----------------------------------------------------------------

def test_edit_updates_memory_and_confidence(svc, memory):
    f = svc.ingest("User lives in Pune", user_text="a", mode="auto", now=NOW).fact
    edited = svc.edit(f.id, "User lives in Pune city")
    assert edited.text == "User lives in Pune city" and edited.confidence == 1.0
    assert "Pune city" in mem_text(memory) and mem_text(memory).count("lives in Pune") == 1


def test_edit_rejects_secrets_and_blank(svc):
    f = svc.ingest("User lives in Pune", user_text="a", mode="auto", now=NOW).fact
    with pytest.raises(learning.LearningError):
        svc.edit(f.id, "User's password is hunter2")
    with pytest.raises(learning.LearningError):
        svc.edit(f.id, "  ")
    with pytest.raises(learning.LearningError):
        svc.edit(999, "User x y z a b")


def test_delete(svc, memory):
    f = svc.ingest("User plays chess", user_text="a", mode="auto", now=NOW).fact
    got1 = svc.delete(f.id)
    got2 = svc.delete(f.id)
    assert got1 is True and got2 is False
    assert "chess" not in mem_text(memory)


def test_export_is_private_and_scrubbed(svc, tmp_path):
    svc.ingest("User plays chess", user_text="my key is sk-live-abcdef1234567890 and I play chess", mode="auto", now=NOW)
    out = tmp_path / "out" / "facts.json"
    assert svc.export(out) == 1
    assert stat.S_IMODE(out.stat().st_mode) == 0o600
    data = json.loads(out.read_text())
    assert data["facts"][0]["text"] == "User plays chess" and "sk-live" not in out.read_text()


def test_forget_everything(svc, memory):
    svc.ingest("User plays chess", user_text="a", mode="auto", now=NOW)
    svc.ingest("User lives in Pune", user_text="a", mode="auto", now=NOW)
    svc.ingest("User lives in Delhi", user_text="a", mode="auto", now=NOW)  # leaves history
    rej = svc.ingest("User likes cricket", user_text="a", mode="review", now=NOW).fact
    svc.reject(rej.id)
    n = svc.forget_everything()
    assert n >= 2 and svc.list() == [] and svc.history() == []
    assert "chess" not in mem_text(memory) and "Delhi" not in mem_text(memory)
    assert svc.ingest("User likes cricket", user_text="a", mode="review", now=NOW).action == "proposed"


def test_source_turn_is_stored_scrubbed_and_short(svc):
    f = svc.ingest("User plays chess", user_text="password: hunter2xyz. I play chess " + "x" * 400, mode="auto", now=NOW).fact
    assert "hunter2xyz" not in f.source_turn and len(f.source_turn) <= 200


# -- consolidate ---------------------------------------------------------------------------------------

def test_consolidate_expires_time_bound_and_keeps_history(svc, memory):
    svc.ingest("User has a meeting tomorrow at 5 pm", user_text="a", mode="auto", now=NOW)
    svc.ingest("User likes green tea", user_text="a", mode="auto", now=NOW)
    out = svc.consolidate(now=NOW + timedelta(days=3))
    assert out["expired"] == 1
    assert [f.text for f in svc.list()] == ["User likes green tea"]
    assert "meeting" not in mem_text(memory)
    assert any("expired" in h["reason"] for h in svc.history())


def test_consolidate_decays_unconfirmed_and_pin_protects(svc):
    a = svc.ingest("User likes green tea", user_text="a", mode="auto", now=NOW).fact
    b = svc.ingest("User plays chess", user_text="a", mode="auto", now=NOW).fact
    svc.pin(b.id, True)
    out = svc.consolidate(now=NOW + timedelta(days=900))
    assert out["decayed"] == 1
    assert [f.text for f in svc.list()] == ["User plays chess"]


def test_confirmation_resets_decay(svc):
    svc.ingest("User likes green tea", user_text="a", mode="auto", now=NOW)
    svc.ingest("User likes green tea", user_text="a", mode="auto", now=NOW + timedelta(days=850))
    assert svc.consolidate(now=NOW + timedelta(days=900))["decayed"] == 0


def test_consolidate_merges_near_duplicates_and_drops_stale_proposals(tmp_path, memory):
    store = FactStore(tmp_path / "f.db")
    svc = learning.LearningService(store, memory)
    svc.ingest("User likes green tea", user_text="a", mode="auto", now=NOW)
    # force a near duplicate past ingest (older data from before dedupe existed)
    line, rid = memory.remember_entry("User really likes green tea")
    store.add("User really likes green tea", line, rid, source="auto")
    svc.ingest("User keeps bees", user_text="a", mode="review", now=NOW)
    out = svc.consolidate(now=NOW + timedelta(days=40))
    assert out["merged"] == 1 and out["dropped_proposed"] == 1
    assert len(svc.list("approved")) == 1


def test_consolidate_is_idempotent(svc):
    svc.ingest("User has a meeting tomorrow", user_text="a", mode="auto", now=NOW)
    svc.consolidate(now=NOW + timedelta(days=5))
    assert svc.consolidate(now=NOW + timedelta(days=5)) == {"expired": 0, "decayed": 0, "merged": 0,
                                                              "dropped_proposed": 0, "approved": 0, "proposed": 0}


def test_job_spec_is_declared_for_the_scheduler():
    job = learning.CONSOLIDATE_JOB
    assert job["id"] == "learning-consolidate" and job["schedule"] == "30 3 * * 0"
    assert job["target"] == "jarvis.learning:consolidate_job"


def test_consolidate_job_runs_from_config_and_summarises(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    raw = {"memory": {"enabled": True, "dir": str(tmp_path / "m"), "db_path": str(tmp_path / "m.db"),
                      "facts_db": str(tmp_path / "f.db")}}
    text = learning.consolidate_job(raw)
    assert "Tidied" in text


# -- through the extractor --------------------------------------------------------------------------------

def make_ex(tmp_path, memory, reply, mode="review"):
    return FactExtractor(FakeLlm(reply), memory, FactStore(tmp_path / "f.db"), enabled=True, mode=mode)


def test_extractor_review_mode_proposes_only(tmp_path, memory):
    ex = make_ex(tmp_path, memory, '["User lives in Pune"]')
    facts = ex.extract_after_turn("I live in Pune these days", "ok")
    assert [(f.text, f.status) for f in facts] == [("User lives in Pune", "proposed")]
    assert "Pune" not in mem_text(memory)
    assert facts[0].source_turn.startswith("I live in Pune")
    assert 0.5 <= facts[0].confidence <= 0.95


def test_extractor_auto_mode_and_default_constructor_save_directly(tmp_path, memory):
    ex = make_ex(tmp_path, memory, '["User lives in Pune"]', mode="auto")
    assert ex.extract_after_turn("I live in Pune these days", "ok")[0].status == "approved"
    legacy = FactExtractor(FakeLlm('["User plays chess"]'), memory, FactStore(tmp_path / "g.db"), enabled=True)
    assert legacy.extract_after_turn("I play chess on weekends", "ok")[0].status == "approved"


def test_build_maps_modes(tmp_path, memory):
    profile = {"base_url": "http://127.0.0.1:8000/v1"}

    def build(value):
        return build_fact_extractor({"memory": {"auto_facts": value, "facts_db": str(tmp_path / "f.db")}}, memory,
                                    FakeLlm("[]"), profile)

    assert build("off").enabled is False and build("off").mode == "off"
    assert build(True).mode == "review" and build("review").mode == "review"
    assert build("auto").mode == "auto" and build("auto").enabled is True


def test_old_database_is_migrated_and_old_rows_stay_approved(tmp_path, memory):
    import sqlite3

    db = tmp_path / "old.db"
    conn = sqlite3.connect(db)
    conn.executescript("""CREATE TABLE facts (id INTEGER PRIMARY KEY AUTOINCREMENT, text TEXT NOT NULL,
        norm TEXT NOT NULL UNIQUE, memory_line TEXT NOT NULL, memory_rowid INTEGER NOT NULL,
        created_at TEXT NOT NULL, source TEXT NOT NULL DEFAULT '');
        INSERT INTO facts (text, norm, memory_line, memory_rowid, created_at, source)
        VALUES ('User plays chess','user plays chess','- x',1,'2026-01-01T00:00:00+00:00','auto');""")
    conn.commit(); conn.close()
    store = FactStore(db)
    (fact,) = store.list()
    assert fact.status == "approved" and fact.confidence > 0 and fact.last_confirmed


def test_learns_is_not_a_money_word():
    assert not learning.is_sensitive("User learns Spanish on weekends")
    assert learning.is_sensitive("User earns 90000 a month")
