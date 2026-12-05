# SWE-rebench: find the change that fixed the issue

Test issues: 50. Right answers are dataset labels (hidden tests); a random version is right 6.1% of the time. Settings chosen on the dev half: {'dense + recency preference': 2.0, 'metadata, unified embedding (ECIR 2026)': 0.25, 'dense + provenance PageRank (Ives et al.)': 0.5, 'Parse, question kind given': (2.0, 10), 'Parse, question kind read by model': (2.0, 10)}.

| Method | Right answer first | 95% CI | In top 3 | MRR |
|---|---|---|---|---|
| keyword (BM25) | 0% | 0%-0% | 2% | 0.05 |
| dense, all versions | 0% | 0%-0% | 0% | 0.04 |
| dense, newest versions only | 4% | 0%-10% | 8% | 0.15 |
| dense + recency preference | 0% | 0%-0% | 6% | 0.10 |
| dense + cross-encoder re-rank | 0% | 0%-0% | 2% | 0.05 |
| dense + run logs as text | 0% | 0%-0% | 0% | 0.05 |
| metadata as text, prefix (ECIR 2026) | 0% | 0%-0% | 6% | 0.07 |
| metadata, unified embedding (ECIR 2026) | 16% | 6%-26% | 24% | 0.25 |
| recency + importance + relevance (Generative Agents) | 0% | 0%-0% | 0% | 0.06 |
| dense-seeded PageRank (HippoRAG 2) | 2% | 0%-6% | 2% | 0.06 |
| dense + provenance PageRank (Ives et al.) | 0% | 0%-0% | 2% | 0.07 |
| update-and-delete memory (Mem0) | 4% | 0%-10% | 8% | 0.15 |
| Parse, question kind given | 4% | 0%-10% | 10% | 0.11 |
| Parse, question kind read by model | 2% | 0%-6% | 6% | 0.09 |

Best other method: **metadata, unified embedding (ECIR 2026)**. Paired bootstrap, chance Parse is not better: kind given p = 0.997; kind read by model p = 0.999. The model read the question kind as: {'origin': 41, 'current': 5, 'dead_end': 1, 'removed': 3}.

## What each method put first (test issues)

| Method | a resolved run's submitted fix | resolved run, other file or earlier draft | unresolved run, final version | unresolved run, earlier draft |
|---|---|---|---|---|
| keyword (BM25) | 0 | 28 | 19 | 3 |
| dense, all versions | 0 | 26 | 18 | 6 |
| dense, newest versions only | 2 | 23 | 25 | 0 |
| dense + recency preference | 0 | 23 | 24 | 3 |
| dense + cross-encoder re-rank | 0 | 26 | 21 | 3 |
| dense + run logs as text | 0 | 29 | 17 | 4 |
| metadata as text, prefix (ECIR 2026) | 0 | 25 | 21 | 4 |
| metadata, unified embedding (ECIR 2026) | 8 | 24 | 12 | 6 |
| recency + importance + relevance (Generative Agents) | 0 | 24 | 20 | 6 |
| dense-seeded PageRank (HippoRAG 2) | 1 | 29 | 11 | 9 |
| dense + provenance PageRank (Ives et al.) | 0 | 28 | 4 | 18 |
| update-and-delete memory (Mem0) | 2 | 23 | 25 | 0 |
| Parse, question kind given | 2 | 21 | 27 | 0 |
| Parse, question kind read by model | 1 | 25 | 24 | 0 |
