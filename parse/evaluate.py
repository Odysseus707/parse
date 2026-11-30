"""Score every retriever on the question set; write tables, a figure and every miss.

Questions are split by type into a dev half (even positions) and a test half (odd).
The one tuned knob of each retriever that has one (Parse's lineage strength, the recency
strength) is chosen on dev, then frozen; headline numbers are on test.

    uv run python -m parse.evaluate
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from parse.load_history import History, load
from parse.retrievers import (BM25, INTENTS, WEIGHTS, Dense, DenseNewest, DenseRecency,
                              DenseRerank, DenseRunLog, Embedder, IntentClassifier, Parse)
from parse.sota import (GenerativeAgents, HippoRAG2, LocalLLM, Mem0Store, MetadataPrefix,
                        MetadataUnified, ProvenancePageRank)

ROOT = Path(__file__).resolve().parent.parent
HISTORY = ROOT / "histories" / "scripted"
RESULTS = ROOT / "results"
SEED = 0
GRID = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]


def split(questions: list[dict]) -> tuple[list[dict], list[dict]]:
    dev, test = [], []
    seen: dict[str, int] = {}
    for q in questions:
        i = seen.get(q["type"], 0)
        seen[q["type"]] = i + 1
        (dev if i % 2 == 0 else test).append(q)
    return dev, test


def first_hit(ranking: list[str], answers: list[str]) -> int | None:
    """1-based rank of the first right answer, ``None`` if it is never returned."""
    return next((i + 1 for i, nid in enumerate(ranking) if nid in answers), None)


def metrics(ranks: list[int | None]) -> dict[str, float]:
    r = [x if x is not None else 10**6 for x in ranks]
    return {"hit@1": float(np.mean([x == 1 for x in r])),
            "hit@3": float(np.mean([x <= 3 for x in r])),
            "mrr": float(np.mean([1 / x for x in r]))}


def bootstrap(hits: list[float], n: int = 2000) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    a = np.array(hits)
    means = [rng.choice(a, a.size).mean() for _ in range(n)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_bootstrap(a: list[float], b: list[float], n: int = 2000) -> float:
    """Share of resamples where ``a`` does not beat ``b`` (a one-sided p-value)."""
    rng = np.random.default_rng(SEED)
    d = np.array(a) - np.array(b)
    return float(np.mean([rng.choice(d, d.size).mean() <= 0 for _ in range(n)]))


def newest_is_right(history: History, q: dict) -> bool:
    return any(history.live(a) for a in q["answers"])


def tune(make, dev: list[dict]) -> float:
    best = max(GRID, key=lambda v: (metrics([first_hit(make(v).rank(q["question"]), q["answers"])
                                             for q in dev])["mrr"], -v))
    return best


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    history = load(HISTORY / "events.jsonl")
    questions = json.loads((HISTORY / "questions.json").read_text())
    dev, test = split(questions)
    oracle = {q["question"]: q["type"] for q in questions}

    embed = Embedder()
    dense = Dense(history, embed)
    classifier = IntentClassifier()
    lam = tune(lambda v: Parse(history, dense, classifier, lam=v), dev)
    beta = tune(lambda v: DenseRecency(history, dense, beta=v), dev)
    mu = tune(lambda v: ProvenancePageRank(history, dense, mu=v), dev)
    alpha = max([0.25, 0.5, 0.75, 1.0], key=lambda v: (metrics(
        [first_hit(MetadataUnified(history, embed, alpha=v).rank(q["question"]), q["answers"])
         for q in dev])["mrr"], -v))
    llm = LocalLLM(cache_path=RESULTS / "importance_cache_scripted.json")
    retrievers = {
        "keyword (BM25)": BM25(history),
        "dense, all versions": dense,
        "dense, newest versions only": DenseNewest(history, embed),
        "dense + recency preference": DenseRecency(history, dense, beta=beta),
        "dense + cross-encoder re-rank": DenseRerank(history, dense),
        "dense + run logs as text": DenseRunLog(history, embed),
        "metadata as text, prefix (ECIR 2026)": MetadataPrefix(history, embed),
        "metadata, unified embedding (ECIR 2026)": MetadataUnified(history, embed, alpha=alpha),
        "recency + importance + relevance (Generative Agents)":
            GenerativeAgents(history, dense, llm),
        "dense-seeded PageRank (HippoRAG 2)": HippoRAG2(history, dense),
        "dense + provenance PageRank (Ives et al.)": ProvenancePageRank(history, dense, mu=mu),
        "update-and-delete memory (Mem0)": Mem0Store(history, embed),
        "Parse (similarity + lineage)": Parse(history, dense, classifier, lam=lam),
        "Parse, question kind given": Parse(history, dense, oracle.__getitem__, lam=lam),
    }

    ranks = {name: {q["id"]: first_hit(r.rank(q["question"]), q["answers"]) for q in questions}
             for name, r in retrievers.items()}
    tops = {name: {q["id"]: r.rank(q["question"])[:3] for q in questions}
            for name, r in retrievers.items()}

    def score(name: str, qs: list[dict]) -> dict:
        m = metrics([ranks[name][q["id"]] for q in qs])
        m["ci_hit@1"] = bootstrap([float(ranks[name][q["id"]] == 1) for q in qs])
        return m

    groups = {
        "test": test, "all": questions,
        "newest is right": [q for q in test if newest_is_right(history, q)],
        "older is right": [q for q in test if not newest_is_right(history, q)],
        **{f"type: {t}": [q for q in test if q["type"] == t] for t in INTENTS
           if any(q["type"] == t for q in test)},
    }
    scores = {name: {g: score(name, qs) for g, qs in groups.items()} for name in retrievers}

    baselines = [n for n in retrievers if not n.startswith("Parse")]
    best_base = max(baselines, key=lambda n: scores[n]["test"]["hit@1"])
    hit = lambda n: [float(ranks[n][q["id"]] == 1) for q in test]  # noqa: E731
    p_value = paired_bootstrap(hit("Parse (similarity + lineage)"), hit(best_base))

    ablation = {}
    for key in sorted({k for w in WEIGHTS.values() for k in w}):
        r = Parse(history, dense, oracle.__getitem__, lam=lam, drop=frozenset([key]))
        ablation[key] = metrics([first_hit(r.rank(q["question"]), q["answers"])
                                 for q in test])["hit@1"]

    intent_acc = float(np.mean([classifier(q["question"]) == q["type"] for q in questions]))
    summary = {"tuned": {"parse_lambda": lam, "recency_beta": beta, "ives_mu": mu,
                         "unified_alpha": alpha},
               "questions": {"dev": len(dev), "test": len(test)},
               "intent_accuracy": intent_acc, "best_baseline": best_base,
               "p_parse_not_better_than_best_baseline": p_value,
               "ablation_test_hit@1_without": ablation, "scores": scores}
    (RESULTS / "scores.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_tables(summary, groups)
    write_misses(questions, test, ranks, tops, classifier)
    plot(scores)
    print((RESULTS / "tables.md").read_text())


def write_tables(summary: dict, groups: dict) -> None:
    s = summary["scores"]
    names = list(s)
    lines = ["# Results (scripted history)", "",
             f"Test questions: {summary['questions']['test']} (dev: "
             f"{summary['questions']['dev']}). Parse lineage strength "
             f"lambda = {summary['tuned']['parse_lambda']}, recency beta = "
             f"{summary['tuned']['recency_beta']}, both chosen on dev.", "",
             "## Main table (test)", "",
             "| Retriever | Right answer first | 95% CI | In top 3 | MRR |", "|---|---|---|---|---|"]
    for n in names:
        m = s[n]["test"]
        lo, hi = m["ci_hit@1"]
        lines.append(f"| {n} | {m['hit@1']:.0%} | {lo:.0%}-{hi:.0%} | {m['hit@3']:.0%} | "
                     f"{m['mrr']:.2f} |")
    cols = [g for g in groups if g not in ("test", "all")]
    lines += ["", "## Right answer first, by group (test)", "",
              "| Retriever | " + " | ".join(f"{g} (n={len(groups[g])})" for g in cols) + " |",
              "|---" * (len(cols) + 1) + "|"]
    for n in names:
        lines.append(f"| {n} | " + " | ".join(f"{s[n][g]['hit@1']:.0%}" for g in cols) + " |")
    lines += ["", f"Best baseline on test: **{summary['best_baseline']}**. Paired bootstrap, "
              f"chance Parse is not better: p = "
              f"{summary['p_parse_not_better_than_best_baseline']:.3f}.", "",
              f"Zero-shot question-kind accuracy: {summary['intent_accuracy']:.0%}.", "",
              "## Signal removal (Parse with question kind given, test, right answer first)", "",
              "| Without | Right answer first |", "|---|---|"]
    full = s["Parse, question kind given"]["test"]["hit@1"]
    lines.append(f"| (nothing removed) | {full:.0%} |")
    for k, v in summary["ablation_test_hit@1_without"].items():
        lines.append(f"| {k} | {v:.0%} |")
    (RESULTS / "tables.md").write_text("\n".join(lines) + "\n")


def write_misses(questions, test, ranks, tops, classifier) -> None:
    test_ids = {q["id"] for q in test}
    lines = ["# Every miss (right answer not ranked first)", ""]
    for name in ranks:
        lines += [f"## {name}", ""]
        for q in questions:
            r = ranks[name][q["id"]]
            if r != 1:
                kind = f" (read as: {classifier(q['question'])})" if name.startswith("Parse (") else ""
                lines.append(f"- {'test' if q['id'] in test_ids else 'dev'} {q['id']}{kind}: "
                             f"\"{q['question']}\" -> got {tops[name][q['id']]}, right "
                             f"{q['answers']} at rank {r}")
        lines.append("")
    (RESULTS / "misses.md").write_text("\n".join(lines) + "\n")


def plot(scores: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [n for n in scores if n != "Parse, question kind given"]
    groups = [f"type: {t}" for t in INTENTS if f"type: {t}" in scores[names[0]]]
    x = np.arange(len(groups))
    w = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(12, 4.5))
    for i, n in enumerate(names):
        color = "#d62728" if n.startswith("Parse") else plt.cm.Greys(0.3 + 0.1 * i)
        ax.bar(x + i * w, [scores[n][g]["hit@1"] for g in groups], w, label=n, color=color,
               edgecolor="black", linewidth=0.3)
    ax.set_xticks(x + w * (len(names) - 1) / 2)
    ax.set_xticklabels([g.replace("type: ", "").replace("_", " ") for g in groups])
    ax.set_ylabel("right answer ranked first (test)")
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8, ncol=2, loc="upper right")
    ax.set_title("Which retriever finds the right version, by kind of question")
    fig.tight_layout()
    fig.savefig(RESULTS / "by_type.png", dpi=150)


if __name__ == "__main__":
    main()
