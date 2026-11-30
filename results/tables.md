# Results (scripted history)

Test questions: 23 (dev: 27). Parse lineage strength lambda = 0.5, recency beta = 0.1, both chosen on dev.

## Main table (test)

| Retriever | Right answer first | 95% CI | In top 3 | MRR |
|---|---|---|---|---|
| keyword (BM25) | 9% | 0%-22% | 39% | 0.29 |
| dense, all versions | 13% | 0%-30% | 43% | 0.33 |
| dense, newest versions only | 9% | 0%-22% | 22% | 0.16 |
| dense + recency preference | 13% | 0%-30% | 39% | 0.31 |
| dense + cross-encoder re-rank | 30% | 13%-52% | 70% | 0.50 |
| dense + run logs as text | 13% | 0%-30% | 43% | 0.32 |
| metadata as text, prefix (ECIR 2026) | 13% | 0%-30% | 43% | 0.35 |
| metadata, unified embedding (ECIR 2026) | 17% | 4%-35% | 57% | 0.42 |
| recency + importance + relevance (Generative Agents) | 9% | 0%-22% | 26% | 0.22 |
| dense-seeded PageRank (HippoRAG 2) | 13% | 0%-26% | 35% | 0.29 |
| dense + provenance PageRank (Ives et al.) | 17% | 4%-35% | 48% | 0.35 |
| update-and-delete memory (Mem0) | 9% | 0%-22% | 22% | 0.16 |
| Parse (similarity + lineage) | 43% | 22%-65% | 61% | 0.56 |
| Parse, question kind given | 52% | 30%-74% | 78% | 0.68 |

## Right answer first, by group (test)

| Retriever | newest is right (n=7) | older is right (n=16) | type: current (n=6) | type: last_working (n=5) | type: removed (n=3) | type: dead_end (n=3) | type: stale (n=3) | type: origin (n=3) |
|---|---|---|---|---|---|---|---|---|
| keyword (BM25) | 14% | 6% | 17% | 0% | 33% | 0% | 0% | 0% |
| dense, all versions | 14% | 12% | 17% | 0% | 33% | 33% | 0% | 0% |
| dense, newest versions only | 29% | 0% | 33% | 0% | 0% | 0% | 0% | 0% |
| dense + recency preference | 14% | 12% | 17% | 0% | 33% | 33% | 0% | 0% |
| dense + cross-encoder re-rank | 29% | 31% | 17% | 20% | 67% | 33% | 0% | 67% |
| dense + run logs as text | 14% | 12% | 17% | 0% | 33% | 33% | 0% | 0% |
| metadata as text, prefix (ECIR 2026) | 14% | 12% | 17% | 0% | 33% | 33% | 0% | 0% |
| metadata, unified embedding (ECIR 2026) | 14% | 19% | 17% | 0% | 33% | 33% | 33% | 0% |
| recency + importance + relevance (Generative Agents) | 29% | 0% | 33% | 0% | 0% | 0% | 0% | 0% |
| dense-seeded PageRank (HippoRAG 2) | 14% | 12% | 17% | 20% | 0% | 33% | 0% | 0% |
| dense + provenance PageRank (Ives et al.) | 14% | 19% | 17% | 20% | 0% | 33% | 33% | 0% |
| update-and-delete memory (Mem0) | 29% | 0% | 33% | 0% | 0% | 0% | 0% | 0% |
| Parse (similarity + lineage) | 57% | 38% | 50% | 20% | 33% | 67% | 33% | 67% |
| Parse, question kind given | 43% | 56% | 33% | 40% | 67% | 67% | 67% | 67% |

Best baseline on test: **dense + cross-encoder re-rank**. Paired bootstrap, chance Parse is not better: p = 0.157.

Zero-shot question-kind accuracy: 66%.

## Signal removal (Parse with question kind given, test, right answer first)

| Without | Right answer first |
|---|---|
| (nothing removed) | 52% |
| abandoned | 52% |
| deleted | 48% |
| deleted_only | 52% |
| failed | 52% |
| last_working | 48% |
| live | 48% |
| preexisting | 52% |
| replaced | 52% |
| stale_input | 43% |
| worked | 48% |
