"""Embedding-trigger evaluation harness (ADR phase 3, WP2a).

The ADR says: stay on FTS5 until a measured trigger fires. This module
measures the current `Fts5MemoryBackend` against a fixture corpus and a
set of realistic user queries, and reports:

- **recall@5**: the expected fact is in the top-5 hits.
- **judged answer rate@1 / @5**: a deterministic rubric says the answer
  bearing terms (e.g. "18:30", "B-14") appear in the top hit / top-5.
  This is a rubric judge, not an LLM judge: auditable and reproducible,
  but it rewards exact answer strings and does not understand synonyms.
- **latency**: median / p95 / max milliseconds per retrieve call.
- **missing-fact analysis**: every miss is classified (no content-word
  overlap = the semantic proxy; stopword-AND; content-token-AND) and the
  harness re-runs *diagnostic-only* query variants (the pre-fix legacy
  AND, stopword-stripped AND, per-token OR + RRF, OR + phrase RRF) so a
  query-construction change is always justified by the same measurement.

The harness never writes to `~/.jarvis`: it seeds a temporary SQLite DB
from fixtures. `--live-db` opens the real DB **read-only** (`mode=ro`).
"""

import math
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

import yaml

from .memory import (
    Fts5MemoryBackend,
    MemoryBackend,
    MemoryHit,
    query_terms,
    quote_term,
    run_match_expression,
    search_memory_fts,
)

RRF_K = 60


class EvalError(RuntimeError):
    pass


@dataclass(frozen=True)
class EvalFact:
    id: str
    text: str
    source: str = "fixture"


@dataclass(frozen=True)
class EvalQuery:
    id: str
    query: str
    expected: tuple[str, ...]
    answer_terms: tuple[str, ...]
    paraphrase: bool = False
    note: str = ""


@dataclass
class QueryResult:
    query: EvalQuery
    hits: list[MemoryHit]
    latency_ms: float
    recall: bool
    answered_at_1: bool
    answered_at_5: bool
    shared_content_terms: int
    reason: str = ""
    recovered_by: str = ""


def load_corpus(path: str | Path) -> list[EvalFact]:
    raw = yaml.safe_load(Path(path).read_text())
    rows = (raw or {}).get("facts") if isinstance(raw, dict) else raw
    if not isinstance(rows, list) or not rows:
        raise EvalError(f"corpus {path} needs a non-empty 'facts' list")
    facts, seen = [], set()
    for i, row in enumerate(rows):
        try:
            fact = EvalFact(
                id=str(row["id"]), text=str(row["text"]).strip(), source=str(row.get("source", "fixture"))
            )
        except (KeyError, TypeError) as e:
            raise EvalError(f"corpus row #{i} needs id and text: {e}") from e
        if fact.id in seen:
            raise EvalError(f"duplicate fact id: {fact.id}")
        if not fact.text:
            raise EvalError(f"fact {fact.id} has empty text")
        seen.add(fact.id)
        facts.append(fact)
    return facts


def load_queries(path: str | Path, facts: list[EvalFact] | None = None) -> list[EvalQuery]:
    raw = yaml.safe_load(Path(path).read_text())
    rows = (raw or {}).get("queries") if isinstance(raw, dict) else raw
    if not isinstance(rows, list) or not rows:
        raise EvalError(f"queries {path} needs a non-empty 'queries' list")
    known = {f.id for f in facts or []}
    queries, seen = [], set()
    for i, row in enumerate(rows):
        try:
            query = EvalQuery(
                id=str(row["id"]),
                query=str(row["query"]).strip(),
                expected=tuple(str(x) for x in row.get("expected") or ()),
                answer_terms=tuple(str(x) for x in row.get("answer_terms") or ()),
                paraphrase=bool(row.get("paraphrase", False)),
                note=str(row.get("note", "")),
            )
        except (KeyError, TypeError) as e:
            raise EvalError(f"query row #{i} is malformed: {e}") from e
        if query.id in seen:
            raise EvalError(f"duplicate query id: {query.id}")
        if not query.query or not query.answer_terms:
            raise EvalError(f"query {query.id} needs query text and answer_terms")
        if known:
            missing = [x for x in query.expected if x not in known]
            if missing:
                raise EvalError(f"query {query.id} references unknown facts: {missing}")
        seen.add(query.id)
        queries.append(query)
    return queries


# ---------- backends used by the harness ----------


def seed_backend(facts: list[EvalFact], db_path: str | Path) -> Fts5MemoryBackend:
    backend = Fts5MemoryBackend(db_path)
    backend.clear()
    for fact in facts:
        backend.store(fact.text, {"fact_id": fact.id, "source": fact.source})
    return backend


class ReadOnlyFts5Backend(MemoryBackend):
    """Read-only view of an existing memory DB (never writes to ~/.jarvis)."""

    def __init__(self, db_path: str | Path):
        path = Path(db_path).expanduser()
        if not path.exists():
            raise EvalError(f"memory DB not found: {path}")
        self.conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)

    def store(self, text, metadata=None):
        raise EvalError("read-only eval backend")

    def delete(self, id):
        raise EvalError("read-only eval backend")

    def clear(self):
        raise EvalError("read-only eval backend")

    def retrieve(self, query: str, k: int = 5) -> list[MemoryHit]:
        # Same query construction and ranking as the shipped backend: the
        # eval must measure production behaviour, not a copy of it.
        return search_memory_fts(self.conn, query, k)

    def search_match(self, expression: str, k: int = 5) -> list[MemoryHit]:
        return run_match_expression(self.conn, expression, k)

    def close(self):
        self.conn.close()


def live_corpus_texts(db_path: str | Path) -> list[str]:
    path = Path(db_path).expanduser()
    if not path.exists():
        raise EvalError(f"memory DB not found: {path}")
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        return [row[0] for row in conn.execute("SELECT content FROM memory_fts")]
    finally:
        conn.close()


def _content_tokens(text: str) -> list[str]:
    """Content words for miss classification (same policy as retrieval)."""
    return query_terms(text)


def _rrf_merge(ranked_lists: list[list[MemoryHit]], k: int) -> list[MemoryHit]:
    """Reciprocal Rank Fusion over ranked hit lists (diagnostic only)."""
    scores: dict[int, float] = {}
    hits: dict[int, MemoryHit] = {}
    for ranked in ranked_lists:
        for rank, hit in enumerate(ranked):
            scores[hit.id] = scores.get(hit.id, 0.0) + 1.0 / (RRF_K + rank + 1)
            hits.setdefault(hit.id, hit)
    ordered = sorted(scores, key=lambda i: scores[i], reverse=True)[:k]
    return [
        MemoryHit(id=hits[i].id, text=hits[i].text, metadata=hits[i].metadata, score=scores[i])
        for i in ordered
    ]


class _Fts5Variant(MemoryBackend):
    """Delegating base for diagnostic query variants over a real backend."""

    def __init__(self, inner: Fts5MemoryBackend):
        self.inner = inner

    def store(self, text, metadata=None):
        return self.inner.store(text, metadata)

    def delete(self, id):
        return self.inner.delete(id)

    def clear(self):
        return self.inner.clear()


class LegacyAndBackend(_Fts5Variant):
    """Pre-fix query construction: quote every whitespace token, implicit AND.

    This is the behaviour measured at 0/45 recall@5 on 2026-12-14. Kept only
    so the harness can report the before/after delta of the 2026-12-15 fix.
    """

    def retrieve(self, query: str, k: int = 5) -> list[MemoryHit]:
        tokens = [t for t in (query or "").split() if t]
        if not tokens:
            return []
        return self.inner.search_match(" ".join(quote_term(t) for t in tokens), k)


class StopwordStrippedBackend(_Fts5Variant):
    """Diagnostic variant only: drop stopwords, then quoted tokens + AND."""

    def retrieve(self, query: str, k: int = 5) -> list[MemoryHit]:
        terms = query_terms(query)
        if not terms:
            return self.inner.retrieve(query, k)
        return self.inner.search_match(" ".join(quote_term(t) for t in terms), k)


class OrBagBackend(MemoryBackend):
    """Diagnostic variant only: one retrieve per content token, RRF merge."""

    def __init__(self, inner: MemoryBackend):
        self.inner = inner

    def store(self, text, metadata=None):
        return self.inner.store(text, metadata)

    def delete(self, id):
        return self.inner.delete(id)

    def clear(self):
        return self.inner.clear()

    def retrieve(self, query: str, k: int = 5) -> list[MemoryHit]:
        tokens = list(dict.fromkeys(_content_tokens(query)))
        if not tokens:
            return self.inner.retrieve(query, k)
        ranked = [self.inner.retrieve(token, k=max(k * 2, 10)) for token in tokens]
        return _rrf_merge(ranked, k)


class OrPhraseRrfBackend(_Fts5Variant):
    """Diagnostic variant only: RRF over (OR of terms) and (exact phrase)."""

    def retrieve(self, query: str, k: int = 5) -> list[MemoryHit]:
        terms = query_terms(query)
        if not terms:
            return []
        or_hits = self.inner.search_match(" OR ".join(quote_term(t) for t in terms), k)
        phrase_hits = self.inner.search_match(" ".join(quote_term(t) for t in terms), k)
        return _rrf_merge([or_hits, phrase_hits], k)


# ---------- metrics ----------


def _norm(text: str) -> str:
    return " ".join((text or "").casefold().split())


def _hit_matches(hit: MemoryHit, expected: tuple[EvalFact, ...]) -> bool:
    fid = hit.metadata.get("fact_id") if isinstance(hit.metadata, dict) else None
    if fid and any(f.id == str(fid) for f in expected):
        return True
    text = _norm(hit.text)
    return any(_norm(f.text) in text or text in _norm(f.text) for f in expected)


def _answered(hits: list[MemoryHit], terms: tuple[str, ...]) -> bool:
    return any(
        all(term.casefold() in (hit.text or "").casefold() for term in terms) for hit in hits
    )


def evaluate_query(
    backend: MemoryBackend,
    query: EvalQuery,
    facts_by_id: dict[str, EvalFact],
    k: int = 5,
) -> QueryResult:
    expected = tuple(facts_by_id[x] for x in query.expected if x in facts_by_id)
    started = time.perf_counter()
    hits = backend.retrieve(query.query, k=k)
    latency_ms = (time.perf_counter() - started) * 1000.0
    shared = max(
        (
            len(set(_content_tokens(query.query)) & set(_content_tokens(f.text)))
            for f in expected
        ),
        default=0,
    )
    result = QueryResult(
        query=query,
        hits=hits,
        latency_ms=latency_ms,
        recall=any(_hit_matches(h, expected) for h in hits),
        answered_at_1=_answered(hits[:1], query.answer_terms),
        answered_at_5=_answered(hits[:k], query.answer_terms),
        shared_content_terms=shared,
    )
    if not result.recall:
        result.reason = _miss_reason(query, expected, result)
    return result


def _miss_reason(query: EvalQuery, expected: tuple[EvalFact, ...], result: QueryResult) -> str:
    if not expected:
        return "no_expected_fact"
    if result.shared_content_terms == 0:
        # No content word in common (includes paraphrase, morphology and typos).
        return "no_content_overlap"
    return "partial_overlap"


def evaluate(
    backend: MemoryBackend,
    queries: list[EvalQuery],
    facts: list[EvalFact],
    k: int = 5,
) -> list[QueryResult]:
    by_id = {f.id: f for f in facts}
    return [evaluate_query(backend, q, by_id, k=k) for q in queries]


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, math.ceil(pct * len(ordered)) - 1)
    return ordered[min(idx, len(ordered) - 1)]


def summarize(results: list[QueryResult], k: int, corpus_chunks: int, corpus_bytes: int) -> dict:
    n = len(results) or 1
    latencies = [r.latency_ms for r in results]
    return {
        "queries": len(results),
        "paraphrase_queries": sum(1 for r in results if r.query.paraphrase),
        "recall_at_k": sum(1 for r in results if r.recall) / n,
        "answer_at_1": sum(1 for r in results if r.answered_at_1) / n,
        "answer_at_k": sum(1 for r in results if r.answered_at_5) / n,
        "latency_median_ms": percentile(latencies, 0.5),
        "latency_p95_ms": percentile(latencies, 0.95),
        "latency_max_ms": max(latencies) if latencies else 0.0,
        "misses": [r for r in results if not r.recall],
        "semantic_proxy_misses": sum(1 for r in results if r.reason == "no_content_overlap"),
        "k": k,
        "corpus_chunks": corpus_chunks,
        "corpus_bytes": corpus_bytes,
    }


def add_recovery(summary: dict, variant_results: list[QueryResult], label: str) -> None:
    """Mark baseline misses that the diagnostic variant recovered."""
    recovered = {r.query.id for r in variant_results if r.recall}
    for miss in summary["misses"]:
        if miss.query.id in recovered and not miss.recovered_by:
            miss.recovered_by = label
    summary[f"variant_{label}_recall"] = (
        sum(1 for r in variant_results if r.recall) / (len(variant_results) or 1)
    )
    summary[f"variant_{label}_answer_at_1"] = (
        sum(1 for r in variant_results if r.answered_at_1) / (len(variant_results) or 1)
    )
    summary[f"variant_{label}_latency_median_ms"] = percentile(
        [r.latency_ms for r in variant_results], 0.5
    )


def decide(summary: dict) -> dict:
    """Apply the ADR trigger thresholds to the measured baseline."""
    n = summary["queries"] or 1
    miss_rate = 1.0 - summary["recall_at_k"]
    semantic_rate = summary["semantic_proxy_misses"] / n
    stopword_recall = summary.get("variant_stopwords_recall", 0.0)
    or_recall = summary.get("variant_or_bag_recall", 0.0)
    criterion_1 = miss_rate >= 0.20 and semantic_rate >= 0.20
    criterion_2 = summary["corpus_chunks"] > 5000
    triggered = criterion_1 or criterion_2
    cheap_fix_recall = max(stopword_recall, or_recall)
    if triggered:
        verdict = "GO"
        headline = (
            "Trigger fired: >=20% of queries miss a fact that exists, and >=20% of "
            "all queries have no content-word overlap with the expected fact."
        )
    elif miss_rate >= 0.20 and cheap_fix_recall >= 0.80:
        verdict = "NO-GO (fix FTS query handling first)"
        headline = (
            f"Baseline misses {miss_rate:.0%} of queries, but a diagnostic query "
            f"variant recovers {cheap_fix_recall:.0%}; the bottleneck is FTS5's "
            "implicit AND over stopwords, not missing semantics. Fix retrieval "
            "preprocessing before adding embeddings."
        )
    else:
        verdict = "NO-GO"
        headline = (
            f"Baseline recall@{summary['k']} is {summary['recall_at_k']:.0%} and the "
            f"semantic-proxy miss rate is {semantic_rate:.0%}; below the ADR trigger "
            "(both must be >=20%). Stay on FTS5 and keep measuring."
        )
    return {
        "verdict": verdict,
        "headline": headline,
        "criterion_1_semantic_misses": criterion_1,
        "criterion_2_corpus_scale": criterion_2,
        "criterion_3_reported_misses": None,  # needs Dipesh's weekly log; unmeasured here
        "miss_rate": miss_rate,
        "semantic_proxy_rate": semantic_rate,
        "cheap_fix_recall": cheap_fix_recall,
    }


# ---------- reporting ----------


def render_markdown(
    summary: dict,
    decision: dict,
    *,
    title: str,
    corpus_label: str,
    generated: str,
    notes: list[str] | None = None,
) -> str:
    k = summary["k"]
    lines = [
        f"# {title}",
        "",
        f"- Generated: {generated}",
        f"- Corpus: {corpus_label} ({summary['corpus_chunks']} chunks, "
        f"{summary['corpus_bytes'] / 1024:.1f} KiB)",
        f"- Queries: {summary['queries']} ({summary['paraphrase_queries']} tagged paraphrase)",
        f"- k: {k}",
        "",
        "## Baseline (FTS5, shipped behaviour)",
        "",
        "| metric | value |",
        "|---|---|",
        f"| recall@{k} | {summary['recall_at_k']:.1%} "
        f"({round(summary['recall_at_k'] * summary['queries'])}/{summary['queries']}) |",
        f"| judged answer rate@1 | {summary['answer_at_1']:.1%} |",
        f"| judged answer rate@{k} | {summary['answer_at_k']:.1%} |",
        f"| latency median | {summary['latency_median_ms']:.2f} ms |",
        f"| latency p95 | {summary['latency_p95_ms']:.2f} ms |",
        f"| latency max | {summary['latency_max_ms']:.2f} ms |",
        "",
        "Reading the baseline: `retrieve()` drops English stopwords and ORs the",
        "quoted content terms, then ranks with BM25, so a question matches a fact",
        "that holds only some of its words; an exact-token OR that finds nothing",
        "falls back to prefix matching over the rarest terms. The pre-fix",
        "construction (quoted tokens + implicit AND) is the first diagnostic row:",
        "it needed every question word to appear in the same memory line.",
        "",
        "## Diagnostic variants (not shipped)",
        "",
        "| variant | recall@k | judged answer@1 | median latency |",
        "|---|---|---|---|",
        f"| legacy quoted-token AND (pre-fix) | {summary.get('variant_legacy_and_recall', 0):.1%} | "
        f"{summary.get('variant_legacy_and_answer_at_1', 0):.1%} | "
        f"{summary.get('variant_legacy_and_latency_median_ms', 0):.2f} ms |",
        f"| stopword-stripped AND | {summary.get('variant_stopwords_recall', 0):.1%} | "
        f"{summary.get('variant_stopwords_answer_at_1', 0):.1%} | "
        f"{summary.get('variant_stopwords_latency_median_ms', 0):.2f} ms |",
        f"| per-token OR + RRF | {summary.get('variant_or_bag_recall', 0):.1%} | "
        f"{summary.get('variant_or_bag_answer_at_1', 0):.1%} | "
        f"{summary.get('variant_or_bag_latency_median_ms', 0):.2f} ms |",
        f"| OR + phrase RRF | {summary.get('variant_or_phrase_rrf_recall', 0):.1%} | "
        f"{summary.get('variant_or_phrase_rrf_answer_at_1', 0):.1%} | "
        f"{summary.get('variant_or_phrase_rrf_latency_median_ms', 0):.2f} ms |",
        "",
        "## Misses",
        "",
    ]
    misses = summary["misses"]
    if misses:
        lines += [
            "| query | expected | reason | recovered by |",
            "|---|---|---|---|",
        ]
        for miss in misses:
            expected = ", ".join(miss.query.expected) or "-"
            lines.append(
                f"| {miss.query.id}: {miss.query.query} | {expected} | "
                f"{miss.reason} | {miss.recovered_by or '-'} |"
            )
    else:
        lines.append("No misses.")
    lines += [
        "",
        "## Trigger evaluation (ADR §2 thresholds)",
        "",
        "| criterion | threshold | measured | met |",
        "|---|---|---|---|",
        f"| 1. semantic misses | >=20% of queries, both miss rate and no-overlap rate | "
        f"{decision['miss_rate']:.1%} miss / {decision['semantic_proxy_rate']:.1%} no-overlap | "
        f"{'yes' if decision['criterion_1_semantic_misses'] else 'no'} |",
        f"| 2. corpus scale | >5,000 chunks | {summary['corpus_chunks']} chunks | "
        f"{'yes' if decision['criterion_2_corpus_scale'] else 'no'} |",
        "| 3. reported misses | >=3x/week for 2 weeks | not measured by this harness | n/a |",
        "",
        f"## Verdict: **{decision['verdict']}**",
        "",
        decision["headline"],
        "",
        "## Limitations",
        "",
        ("- The judge is a deterministic answer-term rubric, not a semantic LLM judge; "
        "it can under-credit correct paraphrases and over-credit copied strings."),
        ("- `no_content_overlap` is a proxy for \"only embeddings could recover this\", "
        "not proof: a human could still answer from context."),
        ("- Criterion 3 (user-reported misses) needs Dipesh's own log; it is not derivable "
        "from the fixture set."),
        ("- Fixture corpus is synthetic and small; re-run against the live DB once real "
        "memory use accumulates."),
    ]
    for note in notes or []:
        lines.append(f"- {note}")
    lines += [
        "",
        "## Re-run",
        "",
        "```bash",
        ".venv/bin/python scripts/eval_embeddings.py --report out/embedding-eval.md",
        ".venv/bin/python scripts/eval_embeddings.py --live-db ~/.jarvis/memory.db",
        "```",
        "",
    ]
    return "\n".join(lines)


def run_fixture_eval(corpus_path: str | Path, queries_path: str | Path, db_path) -> tuple[dict, dict]:
    """Seed a temp DB, run baseline + variants, return (summary, decision)."""
    facts = load_corpus(corpus_path)
    queries = load_queries(queries_path, facts)
    backend = seed_backend(facts, db_path)
    baseline = evaluate(backend, queries, facts)
    summary = summarize(
        baseline,
        k=5,
        corpus_chunks=len(facts),
        corpus_bytes=sum(len(f.text.encode()) for f in facts),
    )
    # Same measurement for every query construction, so the shipped choice is
    # justified by numbers rather than taste.
    add_recovery(summary, evaluate(LegacyAndBackend(backend), queries, facts), "legacy_and")
    add_recovery(summary, evaluate(StopwordStrippedBackend(backend), queries, facts), "stopwords")
    add_recovery(summary, evaluate(OrBagBackend(backend), queries, facts), "or_bag")
    add_recovery(summary, evaluate(OrPhraseRrfBackend(backend), queries, facts), "or_phrase_rrf")
    backend.close()
    return summary, decide(summary)


def run_live_eval(
    db_path: str | Path,
    corpus_path: str | Path,
    queries_path: str | Path,
    k: int = 5,
) -> tuple[dict, dict, int]:
    """Evaluate against the real DB read-only.

    Only queries whose expected fact text is actually present in the live
    corpus are counted (``answerable``); everything else is excluded rather
    than scored as a miss. Returns (summary, decision, answerable_count).
    """
    facts = load_corpus(corpus_path)
    queries = load_queries(queries_path, facts)
    texts = live_corpus_texts(db_path)
    live_norm = "\n".join(_norm(t) for t in texts)
    live_facts = [f for f in facts if _norm(f.text) and _norm(f.text) in live_norm]
    by_id = {f.id: f for f in live_facts}
    answerable = [q for q in queries if any(x in by_id for x in q.expected)]
    backend = ReadOnlyFts5Backend(db_path)
    results = [evaluate_query(backend, q, by_id, k=k) for q in answerable]
    backend.close()
    summary = summarize(
        results,
        k=k,
        corpus_chunks=len(texts),
        corpus_bytes=len(live_norm.encode()),
    )
    summary["answerable_queries"] = len(answerable)
    summary["total_queries"] = len(queries)
    return summary, decide(summary), len(answerable)
