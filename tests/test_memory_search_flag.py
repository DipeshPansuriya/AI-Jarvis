"""P3-11 (B-19): the OR/BM25 + stopwords memory search mode is flag-gated.

Plan item B-19 asked for "OR/BM25 + stopwords behind a flag".
The stopword-stripped OR construction shipped unconditionally on 2026-12-15
(commit 791afd9), so this change adds the *plain* B-19 construction as an
opt-in mode and leaves the shipped default untouched:

- ``hybrid`` (default, ``memory.search.bm25_or: false``): shipped behaviour
  — OR with inline prefix for long terms plus the rarest-term fallback.
- ``bm25_or`` (``memory.search.bm25_or: true``): quoted stopword-stripped
  terms ORed, BM25 ranked, no prefix widening and no fallback.

The eval table pins both modes on the fixture corpus, so the flag's effect
is a measured number and not a claim.
"""

import importlib.util
from pathlib import Path

import pytest

from jarvis.memory import (
    SEARCH_BM25_OR,
    SEARCH_HYBRID,
    Fts5MemoryBackend,
    build_memory_service,
    flag_enabled,
)

REPO = Path(__file__).resolve().parents[1]
CORPUS = REPO / "benchmarks" / "embedding_eval" / "corpus.yaml"
QUERIES = REPO / "benchmarks" / "embedding_eval" / "queries.yaml"


@pytest.fixture(scope="module")
def eval_script():
    script = REPO / "scripts" / "eval_embeddings.py"
    spec = importlib.util.spec_from_file_location("eval_embeddings_script", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------- the flag ----------


def test_flag_reads_yaml_spellings_and_rejects_non_flags():
    assert flag_enabled(True) and flag_enabled(1) and flag_enabled("1")
    assert flag_enabled("true") and flag_enabled(" TRUE ") and flag_enabled("yes")
    assert flag_enabled("on")
    assert not flag_enabled(False) and not flag_enabled(0) and not flag_enabled("false")
    assert not flag_enabled("off") and not flag_enabled("")
    # a hand-edited typo must read as off, never as a truthy object
    assert not flag_enabled(None) and not flag_enabled({}) and not flag_enabled({"bm25_or": True})
    assert not flag_enabled([]) and not flag_enabled([True]) and not flag_enabled(2)


def test_flag_off_by_default_keeps_the_shipped_hybrid_query(make_cfg):
    svc = build_memory_service(make_cfg().memory_cfg())
    try:
        assert svc is not None
        assert svc.backend.search_mode == SEARCH_HYBRID
    finally:
        svc.backend.close()
    svc = build_memory_service(make_cfg(memory={"search": {"bm25_or": False}}).memory_cfg())
    try:
        assert svc.backend.search_mode == SEARCH_HYBRID
    finally:
        svc.backend.close()


def test_flag_on_selects_bm25_or(make_cfg):
    for value in (True, "true", "yes", 1):
        svc = build_memory_service(
            make_cfg(memory={"search": {"bm25_or": value}}).memory_cfg()
        )
        try:
            assert svc is not None
            assert svc.backend.search_mode == SEARCH_BM25_OR, value
        finally:
            svc.backend.close()


@pytest.mark.parametrize(
    "search_value", ["bm25_or", ["true"], None, {"bm25_or": {}}, {"bm25_or": "nope"}]
)
def test_malformed_search_section_is_off_not_a_crash(make_cfg, search_value):
    svc = build_memory_service(make_cfg(memory={"search": search_value}).memory_cfg())
    try:
        assert svc is not None
        assert svc.backend.search_mode == SEARCH_HYBRID
    finally:
        svc.backend.close()


def test_unknown_backend_mode_falls_back_to_hybrid(tmp_path):
    backend = Fts5MemoryBackend(tmp_path / "m.db", search_mode="banana")
    try:
        assert backend.search_mode == SEARCH_HYBRID
        backend.store("The router is in the living room cabinet.")
        assert backend.retrieve("Where is the router?")
    finally:
        backend.close()


# ---------- bm25_or behaviour ----------


def test_bm25_or_answer_a_question_form_query(tmp_path):
    backend = Fts5MemoryBackend(tmp_path / "m.db", search_mode=SEARCH_BM25_OR)
    try:
        backend.store("The main Wi-Fi is 'Shanti-5G' and the router is in the living room cabinet.")
        hits = backend.retrieve("Where is the router?", k=5)
        assert hits and "router" in hits[0].text
    finally:
        backend.close()


def test_bm25_or_has_no_prefix_widening_and_no_fallback(tmp_path):
    """The measured difference from hybrid: exact tokens only."""
    backend = Fts5MemoryBackend(tmp_path / "m.db", search_mode=SEARCH_BM25_OR)
    try:
        backend.store("Backups run Fridays at 23:00 to the T9 drive.")
        backend.store("The cats sleep in the sun.")
        assert backend.retrieve("backup", k=3) == []  # hybrid: inline prefix finds "Backups"
        assert backend.retrieve("cat", k=3) == []  # hybrid: prefix fallback finds "cats"
        assert backend.retrieve("backups", k=3)
        assert backend.retrieve("cats", k=3)
    finally:
        backend.close()


def test_bm25_or_drops_stopwords_and_returns_nothing_for_stopword_queries(tmp_path):
    backend = Fts5MemoryBackend(tmp_path / "m.db", search_mode=SEARCH_BM25_OR)
    try:
        backend.store("The router is in the living room cabinet.")
        for query in ("where is it", "what is the", "the of and a", "   "):
            assert backend.retrieve(query, k=5) == [], query
    finally:
        backend.close()


def test_bm25_or_survives_hostile_text(tmp_path):
    backend = Fts5MemoryBackend(tmp_path / "m.db", search_mode=SEARCH_BM25_OR)
    try:
        backend.store("The router is in the living room cabinet.")
        hostile = [
            '"',
            "*",
            "NEAR(router car)",
            "router AND OR NOT",
            "^router",
            "router:car",
            "router)",
            '"router" OR "car',
            "'; DROP TABLE memory_fts; --",
            "()[]{}!@#$%^&",
            "router " * 500,
        ]
        for query in hostile:
            assert isinstance(backend.retrieve(query, k=5), list), query
        assert backend.retrieve('router" OR "car', k=5)
        backend.store("still writable", {})
        assert backend.retrieve("writable", k=5)
    finally:
        backend.close()


def test_bm25_or_ranks_the_better_match_first(tmp_path):
    backend = Fts5MemoryBackend(tmp_path / "m.db", search_mode=SEARCH_BM25_OR)
    try:
        backend.store("The router is in the living room cabinet.")
        backend.store("Router firmware notes live in the shared drive.")
        hits = backend.retrieve("living room router", k=5)
        assert len(hits) == 2
        assert "living room" in hits[0].text
    finally:
        backend.close()


def test_flag_on_service_recalls_an_end_to_end_fact(make_cfg):
    svc = build_memory_service(make_cfg(memory={"search": {"bm25_or": True}}).memory_cfg())
    try:
        svc.remember("The passport is in the study drawer")
        hits = svc.recall("Where is my passport?")
        assert hits and "passport" in hits[0].text
    finally:
        svc.backend.close()


# ---------- offline eval table ----------


def test_eval_mode_table_measures_both_modes(eval_script, tmp_path):
    rows = eval_script.search_mode_rows(str(CORPUS), str(QUERIES), str(tmp_path))
    assert [row["mode"] for row in rows] == [SEARCH_HYBRID, SEARCH_BM25_OR]
    by_mode = {row["mode"]: row for row in rows}
    # Pinned fixture baseline (P3-11): the flag-on plain OR loses the two
    # prefix-dependent queries, which is why the flag stays off by default.
    assert by_mode[SEARCH_HYBRID]["queries"] == 45
    assert by_mode[SEARCH_HYBRID]["recall_hits"] == 40
    assert by_mode[SEARCH_BM25_OR]["recall_hits"] == 38
    assert by_mode[SEARCH_HYBRID]["recall_at_5"] > by_mode[SEARCH_BM25_OR]["recall_at_5"]
    for row in rows:
        assert 0.0 <= row["answer_at_1"] <= 1.0
        assert 0.0 <= row["answer_at_5"] <= 1.0
        assert row["latency_median_ms"] >= 0.0
        assert row["misses"] == row["queries"] - row["recall_hits"]


def test_eval_mode_table_markdown_names_the_config_flag(eval_script, tmp_path):
    rows = eval_script.search_mode_rows(str(CORPUS), str(QUERIES), str(tmp_path))
    table = eval_script.search_mode_table(rows, "2026-12-17 20:38 IST")
    assert "## Search mode comparison (P3-11, B-19)" in table
    assert "| mode | config | recall@5 |" in table
    assert "memory.search.bm25_or: false" in table
    assert "memory.search.bm25_or: true" in table
    assert table.count("| hybrid |") == 1 and table.count("| bm25_or |") == 1


def test_eval_cli_appends_the_mode_table_to_the_report(eval_script, tmp_path, capsys):
    report = tmp_path / "eval.md"
    raw_json = tmp_path / "eval.json"
    assert (
        eval_script.main(
            [
                "--corpus",
                str(CORPUS),
                "--queries",
                str(QUERIES),
                "--report",
                str(report),
                "--json",
                str(raw_json),
            ]
        )
        == 0
    )
    capsys.readouterr()
    text = report.read_text()
    assert "Search mode comparison (P3-11, B-19)" in text
    assert "memory.search.bm25_or: true" in text
    payload = __import__("json").loads(raw_json.read_text())
    assert [row["mode"] for row in payload["search_modes"]] == [SEARCH_HYBRID, SEARCH_BM25_OR]
