"""Embedding-trigger eval harness tests (ADR phase 3, WP2a).

The harness is measurement code: these tests pin its mechanics (loading,
recall/judge computation, miss classification, diagnostic variants,
trigger decision, markdown rendering, read-only live access), not a
particular verdict on the fixture corpus.
"""

import json
from pathlib import Path

import pytest
import yaml

from jarvis.embedding_eval import (
    EvalError,
    EvalFact,
    EvalQuery,
    LegacyAndBackend,
    OrBagBackend,
    OrPhraseRrfBackend,
    ReadOnlyFts5Backend,
    StopwordStrippedBackend,
    decide,
    evaluate,
    evaluate_query,
    load_corpus,
    load_queries,
    percentile,
    render_markdown,
    run_fixture_eval,
    run_live_eval,
    seed_backend,
    summarize,
)
from jarvis.memory import MemoryBackend, MemoryHit

REPO = Path(__file__).resolve().parents[1]
CORPUS = REPO / "benchmarks" / "embedding_eval" / "corpus.yaml"
QUERIES = REPO / "benchmarks" / "embedding_eval" / "queries.yaml"


# ---------- fixture data ----------


def test_fixture_corpus_and_queries_are_realistic_sized():
    facts = load_corpus(CORPUS)
    queries = load_queries(QUERIES, facts)
    assert 30 <= len(queries) <= 50
    assert len(facts) >= len(queries)
    assert all(q.expected for q in queries)
    assert all(q.answer_terms for q in queries)
    assert sum(1 for q in queries if q.paraphrase) >= 15


def test_load_queries_rejects_unknown_fact(tmp_path):
    corpus = tmp_path / "c.yaml"
    corpus.write_text(yaml.safe_dump({"facts": [{"id": "F1", "text": "alpha"}]}))
    queries = tmp_path / "q.yaml"
    queries.write_text(
        yaml.safe_dump(
            {"queries": [{"id": "Q1", "query": "alpha?", "expected": ["NOPE"],
                          "answer_terms": ["alpha"]}]}
        )
    )
    facts = load_corpus(corpus)
    with pytest.raises(EvalError, match="unknown facts"):
        load_queries(queries, facts)


def test_load_corpus_rejects_duplicate_ids(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump({"facts": [{"id": "F1", "text": "a"},
                                              {"id": "F1", "text": "b"}]}))
    with pytest.raises(EvalError, match="duplicate"):
        load_corpus(path)


# ---------- metrics ----------


@pytest.fixture()
def tiny(tmp_path):
    facts = [
        EvalFact("F1", "The router is in the living room cabinet."),
        EvalFact("F2", "Dentist appointment with Dr. Shah at 18:30."),
        EvalFact("F3", "I am allergic to peanuts and shellfish."),
    ]
    backend = seed_backend(facts, tmp_path / "m.db")
    yield facts, backend
    backend.close()


def test_recall_and_answer_judge_on_exact_terms(tiny):
    facts, backend = tiny
    query = EvalQuery("Q1", "router", ("F1",), ("living room",))
    result = evaluate_query(backend, query, {f.id: f for f in facts}, k=5)
    assert result.recall is True
    assert result.answered_at_1 is True and result.answered_at_5 is True
    assert result.latency_ms >= 0


def test_missing_answer_term_is_not_judged_answered(tiny):
    facts, backend = tiny
    query = EvalQuery("Q1", "router", ("F1",), ("kitchen",))
    result = evaluate_query(backend, query, {f.id: f for f in facts}, k=5)
    assert result.recall is True
    assert result.answered_at_1 is False  # rubric requires the answer term


def test_miss_classification_no_content_overlap(tiny):
    facts, backend = tiny
    query = EvalQuery("Q1", "What should I avoid eating?", ("F3",), ("peanuts",), paraphrase=True)
    result = evaluate_query(backend, query, {f.id: f for f in facts}, k=5)
    assert result.recall is False
    assert result.reason == "no_content_overlap"
    assert result.shared_content_terms == 0


def test_question_form_query_is_recovered_by_shipped_retrieve(tiny):
    facts, backend = tiny
    query = EvalQuery("Q1", "When is the dentist appointment?", ("F2",), ("18:30",))
    result = evaluate_query(backend, query, {f.id: f for f in facts}, k=5)
    assert result.recall is True  # stopword-free OR finds the fact
    assert result.answered_at_1 is True


def test_legacy_and_query_still_misses_question_form(tiny):
    """The pre-fix construction stays in the harness as the measured 'before'."""
    facts, backend = tiny
    query = EvalQuery("Q1", "When is the dentist appointment?", ("F2",), ("18:30",))
    result = evaluate_query(LegacyAndBackend(backend), query, {f.id: f for f in facts}, k=5)
    assert result.recall is False  # implicit AND over "when/is/the" misses
    assert result.reason == "partial_overlap"


def test_summarize_and_percentile(tiny):
    facts, backend = tiny
    queries = [
        EvalQuery("Q1", "router", ("F1",), ("living room",)),
        EvalQuery("Q2", "What should I avoid eating?", ("F3",), ("peanuts",), paraphrase=True),
    ]
    summary = summarize(evaluate(backend, queries, facts), k=5, corpus_chunks=3, corpus_bytes=100)
    assert summary["queries"] == 2
    assert summary["recall_at_k"] == pytest.approx(0.5)
    assert summary["paraphrase_queries"] == 1
    assert 1 <= len(summary["misses"]) == 1
    assert percentile([1, 2, 3, 4], 0.5) == 2
    assert percentile([], 0.5) == 0


# ---------- diagnostic variants ----------


class _SpyBackend(MemoryBackend):
    def __init__(self, hits_by_term=None):
        self.queries = []
        self.hits_by_term = hits_by_term or {}

    def store(self, text, metadata=None):
        return 1

    def delete(self, id):
        pass

    def clear(self):
        pass

    def retrieve(self, query, k=5):
        self.queries.append(query)
        return self.hits_by_term.get(query, [])


def test_stopword_variant_builds_and_query(tiny):
    _, backend = tiny
    variant = StopwordStrippedBackend(backend)
    # all remaining content terms present in the fact -> hit
    assert [h.metadata["fact_id"] for h in variant.retrieve("What is the router?", 5)] == ["F1"]
    # all-stopword query: nothing to strip, falls back to the shipped retrieve
    assert variant.retrieve("where is it", 5) == []


def test_or_phrase_rrf_ranks_the_exact_phrase_first(tiny):
    _, backend = tiny
    hits = OrPhraseRrfBackend(backend).retrieve("router living room", k=5)
    assert hits and hits[0].metadata["fact_id"] == "F1"


def test_or_bag_dedupes_and_orders_by_rrf():
    spy = _SpyBackend(
        {
            "alpha": [MemoryHit(1, "alpha one"), MemoryHit(2, "alpha two")],
            "beta": [MemoryHit(2, "alpha two"), MemoryHit(3, "beta three")],
        }
    )
    hits = OrBagBackend(spy).retrieve("alpha beta", k=3)
    assert [h.id for h in hits] == [2, 1, 3]
    assert len({h.id for h in hits}) == 3
    assert hits[0].score > hits[1].score


# ---------- read-only live backend ----------


def test_read_only_backend_refuses_writes(tiny):
    facts, backend = tiny
    db = backend.db_path
    backend.close()
    ro = ReadOnlyFts5Backend(db)
    try:
        assert ro.retrieve("router", 5)
        with pytest.raises(EvalError, match="read-only"):
            ro.store("x")
        with pytest.raises(EvalError, match="read-only"):
            ro.delete(1)
        with pytest.raises(EvalError, match="read-only"):
            ro.clear()
    finally:
        ro.close()


def test_live_eval_scores_only_answerable_queries(tmp_path):
    facts = [
        EvalFact("F1", "alpha router fact"),
        EvalFact("F2", "beta dentist fact"),
        EvalFact("F3", "gamma missing fact"),
    ]
    db = tmp_path / "live.db"
    seeded = seed_backend(facts[:2], db)
    seeded.close()
    corpus = tmp_path / "c.yaml"
    corpus.write_text(yaml.safe_dump({"facts": [{"id": f.id, "text": f.text} for f in facts]}))
    queries = tmp_path / "q.yaml"
    queries.write_text(
        yaml.safe_dump(
            {
                "queries": [
                    {"id": "Q1", "query": "alpha", "expected": ["F1"], "answer_terms": ["alpha"]},
                    {"id": "Q2", "query": "beta", "expected": ["F2"], "answer_terms": ["beta"]},
                    {"id": "Q3", "query": "gamma", "expected": ["F3"], "answer_terms": ["gamma"]},
                ]
            }
        )
    )
    summary, decision, answerable = run_live_eval(db, corpus, queries, k=5)
    assert answerable == 2
    assert summary["queries"] == 2
    assert summary["total_queries"] == 3
    assert summary["recall_at_k"] == pytest.approx(1.0)


# ---------- decision + report ----------


def _summary(**kw):
    base = {
        "queries": 45,
        "recall_at_k": 0.0,
        "semantic_proxy_misses": 8,
        "k": 5,
        "corpus_chunks": 66,
        "variant_stopwords_recall": 0.267,
        "variant_or_bag_recall": 0.822,
        "answer_at_1": 0.0,
        "answer_at_k": 0.0,
        "latency_median_ms": 0.02,
        "latency_p95_ms": 0.03,
        "latency_max_ms": 0.06,
        "paraphrase_queries": 24,
        "misses": [],
        "corpus_bytes": 4700,
    }
    base.update(kw)
    return base


def test_decision_no_go_when_cheap_fix_recovers_misses():
    decision = decide(_summary())
    assert decision["verdict"].startswith("NO-GO")
    assert "FTS" in decision["headline"]
    assert decision["criterion_1_semantic_misses"] is False


def test_decision_go_when_semantic_miss_threshold_met():
    decision = decide(
        _summary(recall_at_k=0.5, semantic_proxy_misses=10, variant_or_bag_recall=0.55)
    )
    assert decision["verdict"] == "GO"
    assert decision["criterion_1_semantic_misses"] is True


def test_decision_corpus_scale_triggers_go():
    decision = decide(_summary(recall_at_k=0.9, semantic_proxy_misses=0, corpus_chunks=6000))
    assert decision["verdict"] == "GO"
    assert decision["criterion_2_corpus_scale"] is True


def test_render_markdown_contains_metrics_and_verdict():
    summary = _summary()
    text = render_markdown(
        summary, decide(summary), title="T", corpus_label="fixture", generated="now"
    )
    assert "# T" in text
    assert "recall@5" in text and "0.0%" in text
    assert "Verdict: **NO-GO" in text
    assert "## Re-run" in text


def test_fixture_eval_end_to_end_is_deterministic():
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as tmp:
        summary, decision = run_fixture_eval(CORPUS, QUERIES, Path(tmp) / "m.db")
    assert summary["queries"] == 45
    assert summary["corpus_chunks"] == 66
    assert 0.0 <= summary["recall_at_k"] <= 1.0
    assert 0.0 <= summary["variant_or_bag_recall"] <= 1.0
    assert decision["verdict"] in {"GO", "NO-GO"} or decision["verdict"].startswith("NO-GO")


def test_fixture_eval_measures_the_before_after_query_fix():
    """Shipped OR recall must stay well above the pre-fix implicit-AND recall."""
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as tmp:
        summary, _ = run_fixture_eval(CORPUS, QUERIES, Path(tmp) / "m.db")
    assert summary["variant_legacy_and_recall"] == 0.0  # pre-fix, 2026-12-14
    assert summary["recall_at_k"] >= 0.80  # shipped OR, 2026-12-15


def test_json_serializable_summary_shape():
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as tmp:
        summary, decision = run_fixture_eval(CORPUS, QUERIES, Path(tmp) / "m.db")
    payload = {"summary": {k: v for k, v in summary.items() if k != "misses"}, "decision": decision}
    json.dumps(payload)  # must not raise
