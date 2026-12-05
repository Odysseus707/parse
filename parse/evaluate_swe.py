"""Score every method on the SWE-rebench issues (protocol: histories/swe_rebench/PROTOCOL.md).

Each issue is its own history; the question asks for the code change that fixes it and
the right answers are the final patched files of runs the dataset marks resolved.

    uv run python -m parse.evaluate_swe            # first set, dev/test halves
    uv run python -m parse.evaluate_swe _heldout   # tune on the first set, test on held-out
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from parse.evaluate import GRID, bootstrap, first_hit, metrics, paired_bootstrap
from parse.load_history import History, load
from parse.retrievers import (BM25, INTENTS, RERANK_MODEL, ClioLookup, Dense, DenseNewest,
                              DenseRecency, DenseRerank, DenseRunLog, Embedder,
                              IntentClassifier, Parse)
from parse.sota import (GenerativeAgents, HippoRAG2, LocalLLM, Mem0Store, MetadataPrefix,
                        MetadataUnified, ProvenancePageRank)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "histories" / "swe_rebench"
RESULTS = ROOT / "results" / "swe_rebench"
ALPHAS = [0.25, 0.5, 0.75, 1.0]
SHELL = ("execute_bash", "shell_bash")
PARSE_GRID = [(lam, pool) for pool in (10, 25, 50, 10**6) for lam in GRID]  # 10**6: all files


def parse(h: History, d: Dense, kind, v: tuple[float, int]) -> Parse:
    """Parse with a fixed question kind (a string) or a kind model; ``v`` = (lambda, pool)."""
    intent = kind if callable(kind) else (lambda q: kind)
    return Parse(h, d, intent, lam=v[0], pool_artifacts=v[1])


def clio_view(path: Path) -> History:
    """What vanilla CLIO records: file-tool versions only; shell calls leave no transform,
    no deletion and no version (its shell outputs are never registered)."""
    events = [json.loads(line) for line in path.read_text().splitlines()]
    shell = {e["payload"]["call_id"] for e in events
             if e["event_type"] == "artifact.transform.recorded"
             and e["payload"]["instrument"]["tool"] in SHELL}
    return load(path, keep=lambda e: e["event_type"] != "artifact.deleted"
                and e["payload"].get("call_id") not in shell
                and e["payload"].get("producer", {}).get("call_id") not in shell)
PICKS = ["a resolved run's submitted fix", "resolved run, other file or earlier draft",
         "unresolved run, final version", "unresolved run, earlier draft"]


def main(tag: str = "") -> None:
    from sentence_transformers import CrossEncoder

    global RESULTS
    RESULTS = RESULTS.parent / f"swe_rebench{tag}"
    RESULTS.mkdir(parents=True, exist_ok=True)
    first = json.loads((DATA / "questions.json").read_text())
    for q in first:
        q["dir"] = "issues"
    if tag:
        dev, test = first, json.loads((DATA / f"questions{tag}.json").read_text())
        for q in test:
            q["dir"] = f"issues{tag}"
    else:
        dev, test = first[0::2], first[1::2]
    embed, classifier = Embedder(), IntentClassifier()
    cross = CrossEncoder(RERANK_MODEL)
    llm = LocalLLM(cache_path=RESULTS.parent / "swe_rebench" / "importance_cache.json")
    ctx: dict[str, tuple[History, Dense]] = {}
    clio: dict[str, tuple[History, Dense]] = {}

    def context(q):
        if q["issue"] not in ctx:
            h = load(DATA / q["dir"] / q["issue"] / "events.jsonl")
            ctx[q["issue"]] = (h, Dense(h, embed))
        return ctx[q["issue"]]

    def clio_context(q):
        if q["issue"] not in clio:
            h = clio_view(DATA / q["dir"] / q["issue"] / "events.jsonl")
            clio[q["issue"]] = (h, Dense(h, embed))
        return clio[q["issue"]]

    on_clio_record = {"CLIO lookup (name -> latest)", "Parse, on CLIO's own record"}

    methods = {  # name -> (factory(history, dense, knob), grid or None)
        "CLIO lookup (name -> latest)": (lambda h, d, v: ClioLookup(h), None),
        "keyword (BM25)": (lambda h, d, v: BM25(h), None),
        "dense, all versions": (lambda h, d, v: d, None),
        "dense, newest versions only": (lambda h, d, v: DenseNewest(h, embed), None),
        "dense + recency preference": (lambda h, d, v: DenseRecency(h, d, beta=v), GRID),
        "dense + cross-encoder re-rank": (lambda h, d, v: DenseRerank(h, d, model=cross), None),
        "dense + run logs as text": (lambda h, d, v: DenseRunLog(h, embed), None),
        "metadata as text, prefix (ECIR 2026)": (lambda h, d, v: MetadataPrefix(h, embed), None),
        "metadata, unified embedding (ECIR 2026)":
            (lambda h, d, v: MetadataUnified(h, embed, alpha=v), ALPHAS),
        "recency + importance + relevance (Generative Agents)":
            (lambda h, d, v: GenerativeAgents(h, d, llm), None),
        "dense-seeded PageRank (HippoRAG 2)": (lambda h, d, v: HippoRAG2(h, d), None),
        "dense + provenance PageRank (Ives et al.)":
            (lambda h, d, v: ProvenancePageRank(h, d, mu=v), GRID),
        "update-and-delete memory (Mem0)": (lambda h, d, v: Mem0Store(h, embed), None),
        "Parse, question kind given": (lambda h, d, v: parse(h, d, "fix", v), PARSE_GRID),
        "Parse, question kind read by model": (lambda h, d, v: parse(h, d, classifier, v), None),
        "Parse, kind 'last working' (first protocol)":
            (lambda h, d, v: parse(h, d, "last_working", v), PARSE_GRID),
        "Parse, on CLIO's own record": (lambda h, d, v: parse(h, d, "fix", v), None),
    }
    if not tag:  # round 1 exactly as first run: before the fix kind, CLIO baselines and new fact
        classifier = IntentClassifier(INTENTS[:6])
        methods["Parse, question kind given"] = (
            lambda h, d, v: parse(h, d, "last_working", v), [(lam, 10) for lam in GRID])
        methods["metadata as text, prefix (ECIR 2026)"] = (
            lambda h, d, v: MetadataPrefix(h, embed, preexisting=False), None)
        methods["metadata, unified embedding (ECIR 2026)"] = (
            lambda h, d, v: MetadataUnified(h, embed, alpha=v, preexisting=False), ALPHAS)
        for name in ["CLIO lookup (name -> latest)", "Parse, kind 'last working' (first protocol)",
                     "Parse, on CLIO's own record"]:
            del methods[name]

    def run(name, qs, v):
        out = {}
        for q in qs:
            h, d = clio_context(q) if name in on_clio_record else context(q)
            ranking = methods[name][0](h, d, v).rank(q["question"])
            out[q["id"]] = (first_hit(ranking, q["answers"]), ranking[:3])
        return out

    tuned: dict[str, float] = {}
    for name, (_, grid) in methods.items():
        if grid:
            mrr = {v: metrics([r for r, _ in run(name, dev, v).values()])["mrr"] for v in grid}
            tuned[name] = max(grid, key=lambda v: (mrr[v], -grid.index(v)))  # ties: earliest
            print(f"tuned {name}: {tuned[name]} (dev MRR {mrr[tuned[name]]:.3f})", flush=True)
    tuned["Parse, question kind read by model"] = tuned["Parse, question kind given"]
    if "Parse, on CLIO's own record" in methods:
        tuned["Parse, on CLIO's own record"] = tuned["Parse, question kind given"]

    results = {}
    for name in methods:
        results[name] = run(name, test, tuned.get(name))
        print(f"{name}: {metrics([r for r, _ in results[name].values()])['hit@1']:.0%}", flush=True)
    llm.save()

    summary = summarize(test, results, tuned, classifier, context)
    (RESULTS / "scores.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_tables(summary)
    write_misses(test, results)
    print((RESULTS / "tables.md").read_text())


def kind_of_pick(h: History, q: dict, nid: str) -> str:
    """What a method put first, in terms of the dataset labels."""
    if nid in q["answers"]:
        return PICKS[0]
    if nid.split("/")[0] in {a.split("/")[0] for a in q["answers"]}:
        return PICKS[1]
    return PICKS[2] if h.latest(h.nodes[nid].path) == nid else PICKS[3]


def summarize(test, results, tuned, classifier, context) -> dict:
    floor = float(np.mean([len(q["answers"]) / len(context(q)[0].nodes) for q in test]))
    scores, picks = {}, {}
    for name, res in results.items():
        ranks = [res[q["id"]][0] for q in test]
        m = metrics(ranks)
        m["ci_hit@1"] = bootstrap([float(r == 1) for r in ranks])
        scores[name] = m
        picks[name] = Counter(kind_of_pick(context(q)[0], q, res[q["id"]][1][0])
                              for q in test if res[q["id"]][1])
    others = [n for n in results if not n.startswith("Parse")]
    best = max(others, key=lambda n: scores[n]["hit@1"])
    hit = lambda n: [float(results[n][q["id"]][0] == 1) for q in test]  # noqa: E731
    return {
        "questions_test": len(test), "random_pick_hit@1": floor, "tuned": tuned,
        "best_other_method": best,
        "p_parse_given_not_better_than_best_other":
            paired_bootstrap(hit("Parse, question kind given"), hit(best)),
        "p_parse_model_not_better_than_best_other":
            paired_bootstrap(hit("Parse, question kind read by model"), hit(best)),
        "question_kind_read_as": dict(Counter(classifier(q["question"]) for q in test)),
        "scores": scores, "top_pick_kinds": {n: dict(c) for n, c in picks.items()},
    }


def write_tables(s: dict) -> None:
    lines = ["# SWE-rebench: find the change that fixed the issue", "",
             f"Test issues: {s['questions_test']}. Right answers are dataset labels (hidden "
             f"tests); a random version is right {s['random_pick_hit@1']:.1%} of the time. "
             f"Settings chosen on the dev half: {s['tuned']}.", "",
             "| Method | Right answer first | 95% CI | In top 3 | MRR |", "|---|---|---|---|---|"]
    for n, m in s["scores"].items():
        lo, hi = m["ci_hit@1"]
        lines.append(f"| {n} | {m['hit@1']:.0%} | {lo:.0%}-{hi:.0%} | {m['hit@3']:.0%} | {m['mrr']:.2f} |")
    lines += ["", f"Best other method: **{s['best_other_method']}**. Paired bootstrap, chance "
              f"Parse is not better: kind given p = {s['p_parse_given_not_better_than_best_other']:.3f}; "
              f"kind read by model p = {s['p_parse_model_not_better_than_best_other']:.3f}. "
              f"The model read the question kind as: {s['question_kind_read_as']}.", "",
              "## What each method put first (test issues)", "",
              "| Method | " + " | ".join(PICKS) + " |", "|---" * (len(PICKS) + 1) + "|"]
    for n, c in s["top_pick_kinds"].items():
        lines.append(f"| {n} | " + " | ".join(str(c.get(k, 0)) for k in PICKS) + " |")
    (RESULTS / "tables.md").write_text("\n".join(lines) + "\n")


def write_misses(test, results) -> None:
    lines = ["# Every miss (test)", ""]
    for name, res in results.items():
        lines += [f"## {name}", ""]
        for q in test:
            r, top = res[q["id"]]
            if r != 1:
                lines.append(f"- {q['id']} {q['issue']}: got {top}, first right answer at rank {r}")
        lines.append("")
    (RESULTS / "misses.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
