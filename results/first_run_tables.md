# Results (scripted history)

Test questions: 23 (dev: 27). Parse lineage strength lambda = 0.5, recency beta = 0.0, both chosen on dev.

## Main table (test)

| Retriever | Right answer first | 95% CI | In top 3 | MRR |
|---|---|---|---|---|
| keyword (BM25) | 9% | 0%-22% | 35% | 0.27 |
| dense, all versions | 9% | 0%-22% | 39% | 0.28 |
| dense, newest versions only | 9% | 0%-22% | 17% | 0.16 |
| dense + recency preference | 9% | 0%-22% | 39% | 0.28 |
| dense + cross-encoder re-rank | 30% | 13%-48% | 52% | 0.44 |
| dense + run logs as text | 22% | 4%-39% | 43% | 0.35 |
| Parse (similarity + lineage) | 39% | 22%-61% | 57% | 0.52 |
| Parse, question kind given | 43% | 22%-65% | 74% | 0.60 |

## Right answer first, by group (test)

| Retriever | newest is right (n=7) | older is right (n=16) | type: current (n=6) | type: last_working (n=5) | type: removed (n=3) | type: dead_end (n=3) | type: stale (n=3) | type: origin (n=3) |
|---|---|---|---|---|---|---|---|---|
| keyword (BM25) | 14% | 6% | 17% | 0% | 33% | 0% | 0% | 0% |
| dense, all versions | 14% | 6% | 17% | 0% | 0% | 33% | 0% | 0% |
| dense, newest versions only | 29% | 0% | 33% | 0% | 0% | 0% | 0% | 0% |
| dense + recency preference | 14% | 6% | 17% | 0% | 0% | 33% | 0% | 0% |
| dense + cross-encoder re-rank | 29% | 31% | 17% | 20% | 33% | 33% | 33% | 67% |
| dense + run logs as text | 29% | 19% | 33% | 20% | 33% | 33% | 0% | 0% |
| Parse (similarity + lineage) | 57% | 31% | 50% | 20% | 33% | 67% | 33% | 33% |
| Parse, question kind given | 43% | 44% | 33% | 20% | 67% | 67% | 67% | 33% |

Best baseline on test: **dense + cross-encoder re-rank**. Paired bootstrap, chance Parse is not better: p = 0.311.

Zero-shot question-kind accuracy: 66%.

## Signal removal (Parse with question kind given, test, right answer first)

| Without | Right answer first |
|---|---|
| (nothing removed) | 43% |
| abandoned | 39% |
| deleted | 35% |
| deleted_only | 43% |
| failed | 43% |
| last_working | 39% |
| live | 43% |
| replaced | 43% |
| stale_input | 39% |
| worked | 43% |
