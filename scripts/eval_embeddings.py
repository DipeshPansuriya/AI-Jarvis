#!/usr/bin/env python
"""Embedding-trigger eval CLI (ADR phase 3, WP2a).

Examples:

  # Fixture corpus, markdown report
  .venv/bin/python scripts/eval_embeddings.py --report out/embedding-eval.md

  # Read the real memory DB (read-only; never writes to ~/.jarvis)
  .venv/bin/python scripts/eval_embeddings.py --live-db ~/.jarvis/memory.db

Exit code is always 0: this is a measurement, not a gate. The verdict is
printed and, with --report, written to markdown.
"""

import argparse
import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from jarvis.embedding_eval import (  # noqa: E402
    evaluate,
    load_corpus,
    load_queries,
    render_markdown,
    run_fixture_eval,
    run_live_eval,
    summarize,
)
from jarvis.memory import SEARCH_BM25_OR, SEARCH_MODES, Fts5MemoryBackend  # noqa: E402

DEFAULT_CORPUS = REPO_ROOT / "benchmarks" / "embedding_eval" / "corpus.yaml"
DEFAULT_QUERIES = REPO_ROOT / "benchmarks" / "embedding_eval" / "queries.yaml"


def search_mode_rows(corpus: str, queries_path: str, workdir: str | Path) -> list[dict]:
    """Measure every shipped search mode on the same fixture (offline, P3-11).

    Both modes go through ``Fts5MemoryBackend``, so this is the production
    query construction, not a re-implementation. The flag is read from config
    in real use; here the mode is passed straight to the backend.
    """
    facts = load_corpus(corpus)
    queries = load_queries(queries_path, facts)
    workdir = Path(workdir)
    rows: list[dict] = []
    for mode in SEARCH_MODES:
        flag_value = "true" if mode == SEARCH_BM25_OR else "false"
        # seed_backend() always builds the default mode, so build the backend
        # here: the comparison must vary only the query construction.
        backend = Fts5MemoryBackend(workdir / f"mode-{mode}.db", search_mode=mode)
        backend.clear()
        for fact in facts:
            backend.store(fact.text, {"fact_id": fact.id, "source": fact.source})
        try:
            summary = summarize(
                evaluate(backend, queries, facts),
                k=5,
                corpus_chunks=len(facts),
                corpus_bytes=sum(len(f.text.encode()) for f in facts),
            )
        finally:
            backend.close()
        rows.append(
            {
                "mode": mode,
                "config": f"memory.search.bm25_or: {flag_value}",
                "queries": summary["queries"],
                "recall_at_5": summary["recall_at_k"],
                "recall_hits": round(summary["recall_at_k"] * summary["queries"]),
                "answer_at_1": summary["answer_at_1"],
                "answer_at_5": summary["answer_at_k"],
                "latency_median_ms": summary["latency_median_ms"],
                "misses": len(summary["misses"]),
            }
        )
    return rows


def search_mode_table(rows: list[dict], generated: str) -> str:
    """Markdown table for the mode comparison (pasted into PROGRESS)."""
    lines = [
        "",
        "## Search mode comparison (P3-11, B-19)",
        "",
        f"- Generated: {generated}",
        (
            "- Offline, same fixture corpus and queries; each row is one"
            " `Fts5MemoryBackend` search mode."
        ),
        "",
        "| mode | config | recall@5 | answer@1 | answer@5 | median | misses |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['mode']} | `{row['config']}` | {row['recall_at_5']:.1%} "
            f"({row['recall_hits']}/{row['queries']}) | {row['answer_at_1']:.1%} | "
            f"{row['answer_at_5']:.1%} | {row['latency_median_ms']:.2f} ms | {row['misses']} |"
        )
    lines += [
        "",
        (
            "`hybrid` (flag off) is the default: OR + inline prefix for long"
            " terms + rarest-term fallback."
        ),
        (
            "`bm25_or` (flag on) is the B-19 construction: stopword-stripped"
            " OR with BM25 ranking, no prefix widening, no fallback."
        ),
        "",
    ]
    return "\n".join(lines)


def _print_summary(summary: dict, decision: dict) -> None:
    print(f"queries: {summary['queries']} (paraphrase {summary['paraphrase_queries']})")
    print(f"corpus:  {summary['corpus_chunks']} chunks")
    print(f"recall@5: {summary['recall_at_k']:.1%}")
    print(f"answer@1: {summary['answer_at_1']:.1%}")
    print(f"answer@5: {summary['answer_at_k']:.1%}")
    print(
        f"latency: median {summary['latency_median_ms']:.2f} ms, "
        f"p95 {summary['latency_p95_ms']:.2f} ms"
    )
    print(f"stopword-stripped AND variant recall: {summary.get('variant_stopwords_recall', 0):.1%}")
    print(f"per-token OR + RRF variant recall:    {summary.get('variant_or_bag_recall', 0):.1%}")
    print(f"OR + phrase RRF variant recall:       {summary.get('variant_or_phrase_rrf_recall', 0):.1%}")
    print(f"legacy quoted-token AND (pre-fix):    {summary.get('variant_legacy_and_recall', 0):.1%}")
    print(f"misses: {len(summary['misses'])} "
          f"({summary['semantic_proxy_misses']} with no content-word overlap)")
    print(f"VERDICT: {decision['verdict']}")
    print(f"  {decision['headline']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Embedding trigger eval harness")
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument("--queries", default=str(DEFAULT_QUERIES))
    parser.add_argument("--live-db", default=None, help="real memory.db (opened read-only)")
    parser.add_argument("--report", default=None, help="write a markdown report here")
    parser.add_argument("--json", default=None, help="write raw metrics JSON here")
    args = parser.parse_args(argv)

    generated = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z")
    mode_rows: list[dict] = []
    if args.live_db:
        db = Path(args.live_db).expanduser()
        summary, decision, answerable = run_live_eval(db, args.corpus, args.queries, k=5)
        if answerable == 0:
            print(
                f"live DB {db} has {summary['corpus_chunks']} chunks; none of the "
                "fixture facts are present, so recall is not measurable yet."
            )
            print("Verdict: insufficient live corpus (re-run after real memory use).")
            title = "Jarvis embedding eval — live memory DB"
        else:
            _print_summary(summary, decision)
            title = "Jarvis embedding eval — live memory DB"
        label = f"live DB {db}"
        notes = [
            f"Only {answerable} of {summary.get('total_queries', 0)} queries have an "
            "expected fact present in this DB; the rest are excluded, not scored.",
        ]
    else:
        with tempfile.TemporaryDirectory() as tmp:
            summary, decision = run_fixture_eval(
                args.corpus, args.queries, Path(tmp) / "eval-memory.db"
            )
            mode_rows = search_mode_rows(args.corpus, args.queries, tmp)
        _print_summary(summary, decision)
        print()
        print(search_mode_table(mode_rows, generated))
        title = "Jarvis embedding trigger eval (WP2a)"
        label = f"fixture corpus {args.corpus}"
        notes = []

    if args.json:
        out = Path(args.json).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "generated": generated,
            "summary": {
                key: value
                for key, value in summary.items()
                if key not in {"misses"}
            },
            "misses": [
                {
                    "id": m.query.id,
                    "query": m.query.query,
                    "expected": list(m.query.expected),
                    "reason": m.reason,
                    "recovered_by": m.recovered_by,
                }
                for m in summary["misses"]
            ],
            "decision": decision,
        }
        if mode_rows:
            payload["search_modes"] = mode_rows
        out.write_text(json.dumps(payload, indent=2, default=str))
        print(f"json: {out}")

    if args.report:
        out = Path(args.report).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        text = render_markdown(
            summary,
            decision,
            title=title,
            corpus_label=label,
            generated=generated,
            notes=notes,
        )
        if mode_rows:
            text += search_mode_table(mode_rows, generated)
        out.write_text(text)
        print(f"report: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
