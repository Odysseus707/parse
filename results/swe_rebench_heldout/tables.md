# SWE-rebench: find the change that fixed the issue

Test issues: 100. Right answers are dataset labels (hidden tests); a random version is right 6.6% of the time. Settings chosen on the dev half: {'dense + recency preference': 2.0, 'metadata, unified embedding (ECIR 2026)': 0.25, 'dense + provenance PageRank (Ives et al.)': 0.5, 'Parse, question kind given': (2.0, 1000000), "Parse, kind 'last working' (first protocol)": (2.0, 1000000), 'Parse, question kind read by model': (2.0, 1000000), "Parse, on CLIO's own record": (2.0, 1000000)}.

| Method | Right answer first | 95% CI | In top 3 | MRR |
|---|---|---|---|---|
| CLIO lookup (name -> latest) | 3% | 0%-7% | 15% | 0.15 |
| keyword (BM25) | 4% | 1%-8% | 8% | 0.09 |
| dense, all versions | 1% | 0%-3% | 2% | 0.06 |
| dense, newest versions only | 3% | 0%-7% | 16% | 0.17 |
| dense + recency preference | 7% | 2%-12% | 22% | 0.20 |
| dense + cross-encoder re-rank | 0% | 0%-0% | 1% | 0.05 |
| dense + run logs as text | 1% | 0%-3% | 3% | 0.06 |
| metadata as text, prefix (ECIR 2026) | 1% | 0%-3% | 5% | 0.07 |
| metadata, unified embedding (ECIR 2026) | 10% | 5%-16% | 23% | 0.22 |
| recency + importance + relevance (Generative Agents) | 2% | 0%-5% | 8% | 0.09 |
| dense-seeded PageRank (HippoRAG 2) | 1% | 0%-3% | 5% | 0.07 |
| dense + provenance PageRank (Ives et al.) | 1% | 0%-3% | 5% | 0.08 |
| update-and-delete memory (Mem0) | 3% | 0%-7% | 16% | 0.17 |
| Parse, question kind given | 46% | 36%-55% | 75% | 0.63 |
| Parse, question kind read by model | 46% | 36%-55% | 75% | 0.63 |
| Parse, kind 'last working' (first protocol) | 7% | 2%-13% | 17% | 0.20 |
| Parse, on CLIO's own record | 46% | 36%-55% | 75% | 0.63 |

Best other method: **metadata, unified embedding (ECIR 2026)**. Paired bootstrap, chance Parse is not better: kind given p = 0.000; kind read by model p = 0.000. The model read the question kind as: {'fix': 100}.

## What each method put first (test issues)

| Method | a resolved run's submitted fix | resolved run, other file or earlier draft | unresolved run, final version | unresolved run, earlier draft |
|---|---|---|---|---|
| CLIO lookup (name -> latest) | 3 | 52 | 31 | 14 |
| keyword (BM25) | 4 | 48 | 36 | 12 |
| dense, all versions | 1 | 56 | 29 | 14 |
| dense, newest versions only | 3 | 50 | 47 | 0 |
| dense + recency preference | 7 | 48 | 44 | 1 |
| dense + cross-encoder re-rank | 0 | 51 | 43 | 6 |
| dense + run logs as text | 1 | 55 | 30 | 14 |
| metadata as text, prefix (ECIR 2026) | 1 | 48 | 36 | 15 |
| metadata, unified embedding (ECIR 2026) | 10 | 41 | 36 | 13 |
| recency + importance + relevance (Generative Agents) | 2 | 52 | 42 | 4 |
| dense-seeded PageRank (HippoRAG 2) | 1 | 50 | 20 | 29 |
| dense + provenance PageRank (Ives et al.) | 1 | 49 | 9 | 41 |
| update-and-delete memory (Mem0) | 3 | 50 | 47 | 0 |
| Parse, question kind given | 46 | 1 | 53 | 0 |
| Parse, question kind read by model | 46 | 1 | 53 | 0 |
| Parse, kind 'last working' (first protocol) | 7 | 47 | 46 | 0 |
| Parse, on CLIO's own record | 46 | 1 | 53 | 0 |
