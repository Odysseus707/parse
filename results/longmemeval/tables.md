# LongMemEval-S, session retrieval (official metrics)

Questions: 470 (abstention skipped, as in the official script).

| Method | recall_any@5 | recall_all@5 | NDCG@5 | recall_any@10 |
|---|---|---|---|---|
| keyword (BM25) | 94.9% | 81.3% | 0.860 | 96.4% |
| dense | 96.6% | 86.4% | 0.878 | 98.3% |
| dense + recency preference | 97.4% | 85.3% | 0.879 | 98.7% |
| dense + cross-encoder re-rank | 98.5% | 90.2% | 0.944 | 99.1% |
| Parse, question kind read by model | 96.6% | 86.4% | 0.878 | 98.3% |

## recall_any@5 by question type

| Method | knowledge-update | multi-session | single-session-assistant | single-session-preference | single-session-user | temporal-reasoning |
|---|---|---|---|---|---|---|
| keyword (BM25) | 100% | 97% | 89% | 73% | 100% | 95% |
| dense | 100% | 99% | 95% | 97% | 95% | 94% |
| dense + recency preference | 100% | 98% | 96% | 93% | 95% | 98% |
| dense + cross-encoder re-rank | 100% | 100% | 95% | 93% | 100% | 98% |
| Parse, question kind read by model | 100% | 99% | 95% | 97% | 95% | 94% |
