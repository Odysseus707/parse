"""LongMemEval-S, run as published: session-level retrieval scored with the official
metrics (recall_any / recall_all / NDCG at k, copied from src/retrieval/eval_utils.py of
github.com/xiaowu0162/LongMemEval), abstention questions skipped as in their script.

A session is one document: the user's turns joined (their ``session`` granularity).
Sessions get neutral names so the dataset's ids (some contain "answer") never reach the
text. There is no file lineage here, so Parse sees one version per session; settings are
the ones tuned on the scripted history (no tuning on LongMemEval).

    uv run python -m parse.evaluate_longmemeval PATH/longmemeval_s_cleaned.json
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from parse.load_history import History, Node
from parse.retrievers import (BM25, RERANK_MODEL, Dense, DenseRecency, DenseRerank, Embedder,
                              IntentClassifier, Parse)

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "longmemeval"
KS = [5, 10]
LAMBDA, BETA = 0.5, 0.1  # tuned on the scripted history's dev half


# dcg, ndcg and evaluate_retrieval are adapted from LongMemEval, src/retrieval/eval_utils.py
# (github.com/xiaowu0162/LongMemEval), Copyright (c) 2024 Di Wu, MIT License.
# The full license text is in THIRD_PARTY_NOTICES.md.
def dcg(relevances, k):
    relevances = np.asarray(relevances, dtype=float)[:k]
    if relevances.size:
        return relevances[0] + np.sum(relevances[1:] / np.log2(np.arange(2, relevances.size + 1)))
    return 0.


def ndcg(rankings, correct_docs, corpus_ids, k=10):
    relevances = [1 if doc_id in correct_docs else 0 for doc_id in corpus_ids]
    sorted_relevances = [relevances[idx] for idx in rankings[:k]]
    ideal_dcg = dcg(sorted(relevances, reverse=True), k)
    return 0. if ideal_dcg == 0 else dcg(sorted_relevances, k) / ideal_dcg


def evaluate_retrieval(rankings, correct_docs, corpus_ids, k=10):
    recalled_docs = set(corpus_ids[idx] for idx in rankings[:k])
    recall_any = float(any(doc in recalled_docs for doc in correct_docs))
    recall_all = float(all(doc in recalled_docs for doc in correct_docs))
    return recall_any, recall_all, ndcg(rankings, correct_docs, corpus_ids, k)


def history_of(entry: dict) -> tuple[History, list[str]]:
    """One node per haystack session, ordered by date; returns the dataset id per node."""
    sessions = sorted(zip(entry["haystack_dates"], entry["haystack_session_ids"],
                          entry["haystack_sessions"]))
    nodes, chains, ids = {}, {}, []
    for k, (date, sid, turns) in enumerate(sessions):
        name = f"session {k}"
        text = " ".join(t["content"] for t in turns if t["role"] == "user")
        nodes[name] = Node(id=name, path=name, version=1, sha256="", order=k,
                           content=f"date: {date}\n{text}")
        chains[name] = [name]
        ids.append(sid)
    return History(nodes, [], chains, {}), ids


def main(path: str) -> None:
    from sentence_transformers import CrossEncoder

    RESULTS.mkdir(parents=True, exist_ok=True)
    data = [e for e in json.loads(Path(path).read_text()) if "_abs" not in e["question_id"]]
    embed, classifier, cross = Embedder(), IntentClassifier(), CrossEncoder(RERANK_MODEL)
    names = ["keyword (BM25)", "dense", "dense + recency preference",
             "dense + cross-encoder re-rank", "Parse, question kind read by model"]
    scores = {n: defaultdict(list) for n in names}
    for i, e in enumerate(data):
        h, ids = history_of(e)
        node_ids = list(h.nodes)
        correct = [sid for sid in ids if "answer" in sid]
        if not correct:
            continue
        dense = Dense(h, embed)
        retrievers = [BM25(h), dense, DenseRecency(h, dense, beta=BETA),
                      DenseRerank(h, dense, model=cross), Parse(h, dense, classifier, lam=LAMBDA)]
        for n, r in zip(names, retrievers):
            ranking = [node_ids.index(x) for x in r.rank(e["question"])]
            for k in KS:
                ra, rl, nd = evaluate_retrieval(ranking, correct, ids, k)
                for key, v in ((f"recall_any@{k}", ra), (f"recall_all@{k}", rl), (f"ndcg_any@{k}", nd)):
                    scores[n][key].append(v)
                    scores[n][f"{e['question_type']}|{key}"].append(v)
        if i % 50 == 0:
            print(i, len(data), flush=True)
    out = {n: {k: float(np.mean(v)) for k, v in s.items()} for n, s in scores.items()}
    out["_questions"] = len(scores[names[0]]["recall_any@5"])
    (RESULTS / "scores.json").write_text(json.dumps(out, indent=2) + "\n")
    types = sorted({k.split("|")[0] for k in out[names[0]] if "|" in k})
    lines = ["# LongMemEval-S, session retrieval (official metrics)", "",
             f"Questions: {out['_questions']} (abstention skipped, as in the official script).", "",
             "| Method | recall_any@5 | recall_all@5 | NDCG@5 | recall_any@10 |", "|---|---|---|---|---|"]
    for n in names:
        s = out[n]
        lines.append(f"| {n} | {s['recall_any@5']:.1%} | {s['recall_all@5']:.1%} | "
                     f"{s['ndcg_any@5']:.3f} | {s['recall_any@10']:.1%} |")
    lines += ["", "## recall_any@5 by question type", "",
              "| Method | " + " | ".join(types) + " |", "|---" * (len(types) + 1) + "|"]
    for n in names:
        lines.append(f"| {n} | " + " | ".join(f"{out[n][f'{t}|recall_any@5']:.0%}" for t in types) + " |")
    (RESULTS / "tables.md").write_text("\n".join(lines) + "\n")
    print((RESULTS / "tables.md").read_text())


if __name__ == "__main__":
    main(sys.argv[1])
