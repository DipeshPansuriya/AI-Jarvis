# Jarvis embedding trigger eval (WP2a)

- Generated: 2026-12-17 20:40 IST
- Corpus: fixture corpus <repo>/benchmarks/embedding_eval/corpus.yaml (66 chunks, 4.6 KiB)
- Queries: 45 (24 tagged paraphrase)
- k: 5

## Baseline (FTS5, shipped behaviour)

| metric | value |
|---|---|
| recall@5 | 88.9% (40/45) |
| judged answer rate@1 | 82.2% |
| judged answer rate@5 | 88.9% |
| latency median | 0.03 ms |
| latency p95 | 0.08 ms |
| latency max | 0.14 ms |

Reading the baseline: `retrieve()` drops English stopwords and ORs the
quoted content terms, then ranks with BM25, so a question matches a fact
that holds only some of its words; an exact-token OR that finds nothing
falls back to prefix matching over the rarest terms. The pre-fix
construction (quoted tokens + implicit AND) is the first diagnostic row:
it needed every question word to appear in the same memory line.

## Diagnostic variants (not shipped)

| variant | recall@k | judged answer@1 | median latency |
|---|---|---|---|
| legacy quoted-token AND (pre-fix) | 0.0% | 0.0% | 0.02 ms |
| stopword-stripped AND | 37.8% | 37.8% | 0.02 ms |
| per-token OR + RRF | 88.9% | 80.0% | 0.05 ms |
| OR + phrase RRF | 84.4% | 82.2% | 0.04 ms |

## Misses

| query | expected | reason | recovered by |
|---|---|---|---|
| Q20: What tax identifier do I give vendors? | F36 | no_content_overlap | - |
| Q22: What should I avoid eating? | F29 | no_content_overlap | - |
| Q29: What time is my morning meditation? | F58 | no_content_overlap | - |
| Q30: What am I currently reading? | F59 | no_content_overlap | - |
| Q40: What is the apartment name? | F01 | no_content_overlap | - |

## Trigger evaluation (ADR §2 thresholds)

| criterion | threshold | measured | met |
|---|---|---|---|
| 1. semantic misses | >=20% of queries, both miss rate and no-overlap rate | 11.1% miss / 11.1% no-overlap | no |
| 2. corpus scale | >5,000 chunks | 66 chunks | no |
| 3. reported misses | >=3x/week for 2 weeks | not measured by this harness | n/a |

## Verdict: **NO-GO**

Baseline recall@5 is 89% and the semantic-proxy miss rate is 11%; below the ADR trigger (both must be >=20%). Stay on FTS5 and keep measuring.

## Limitations

- The judge is a deterministic answer-term rubric, not a semantic LLM judge; it can under-credit correct paraphrases and over-credit copied strings.
- `no_content_overlap` is a proxy for "only embeddings could recover this", not proof: a human could still answer from context.
- Criterion 3 (user-reported misses) needs Dipesh's own log; it is not derivable from the fixture set.
- Fixture corpus is synthetic and small; re-run against the live DB once real memory use accumulates.

## Re-run

```bash
.venv/bin/python scripts/eval_embeddings.py --report out/embedding-eval.md
.venv/bin/python scripts/eval_embeddings.py --live-db ~/.jarvis/memory.db
```

## Search mode comparison (P3-11, B-19)

- Generated: 2026-12-17 20:40 IST
- Offline, same fixture corpus and queries; each row is one `Fts5MemoryBackend` search mode.

| mode | config | recall@5 | answer@1 | answer@5 | median | misses |
|---|---|---|---|---|---|---|
| hybrid | `memory.search.bm25_or: false` | 88.9% (40/45) | 82.2% | 88.9% | 0.03 ms | 5 |
| bm25_or | `memory.search.bm25_or: true` | 84.4% (38/45) | 82.2% | 84.4% | 0.03 ms | 7 |

`hybrid` (flag off) is the default: OR + inline prefix for long terms + rarest-term fallback.
`bm25_or` (flag on) is the B-19 construction: stopword-stripped OR with BM25 ranking, no prefix widening, no fallback.
