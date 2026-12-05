"""Published retrieval methods, re-implemented behind the ``rank(question)`` interface.

Each follows its paper's scoring rule. Where a step needs something our histories lack
(an LLM-built knowledge graph, an LLM judge), the substitute is named in the class doc.

- Metadata as text, prefix and unified embedding: Yousuf et al., ECIR 2026
  (github.com/raquibvt/RAGMate).
- Recency + importance + relevance: Park et al., Generative Agents, UIST 2023.
- Personalized PageRank seeded by dense retrieval: Gutierrez et al., HippoRAG 2, ICML 2025.
- PageRank over the provenance graph as a ranking prior: Ives et al., TaPP 2012.
- Update-and-delete memory store: Chhikara et al., Mem0, ECAI 2025.
"""

from __future__ import annotations

import json
import subprocess

import numpy as np

from parse.lineage_signals import compute
from parse.load_history import History, Node
from parse.retrievers import Dense, Embedder, node_text


def lineage_header(history: History, node: Node, s, preexisting: bool = True) -> str:
    """The facts Parse ranks with, written out as a metadata header (no ranking rule).
    ``preexisting=False`` gives the round-1 header, before that fact was added."""
    runs = {True: "passed", False: "failed", None: "not run"}[s.worked]
    before = (f"existed before the session: "
              f"{'yes' if history.nodes[history.chains[node.path][0]].preexisting else 'no'}; "
              if preexisting else "")
    return (f"file: {node.path}; version: {node.version}; "
            f"newest version: {'yes' if not s.replaced else 'no'}; "
            f"{before}"
            f"file deleted: {'yes' if node.path in history.deleted_at else 'no'}; "
            f"undone later: {'yes' if s.abandoned and node.path not in history.deleted_at else 'no'}; "
            f"checks: {runs}; used by later runs: {s.built_upon}; "
            f"input changed since: {'yes' if s.stale_input else 'no'}")


class MetadataPrefix(Dense):
    """Yousuf et al. 2026, metadata-as-text (prefix): embed ``concat(s(m), c)``."""

    name = "metadata as text, prefix (ECIR 2026)"

    def __init__(self, history: History, embed: Embedder, preexisting: bool = True):
        sig = compute(history)
        super().__init__(history, embed, text=lambda h, n: lineage_header(
            h, n, sig[n.id], preexisting) + "\n" + node_text(n))


class MetadataUnified:
    """Yousuf et al. 2026, unified dual-encoder: ``normalize(a*f(c) + (1-a)*f(s(m)))``."""

    name = "metadata, unified embedding (ECIR 2026)"

    def __init__(self, history: History, embed: Embedder, alpha: float = 0.5,
                 preexisting: bool = True):
        sig = compute(history)
        self.ids = list(history.nodes)
        self.embed = embed
        content = embed([node_text(history.nodes[i]) for i in self.ids])
        meta = embed([lineage_header(history, history.nodes[i], sig[i], preexisting)
                      for i in self.ids])
        m = alpha * content + (1 - alpha) * meta
        self.matrix = m / np.linalg.norm(m, axis=1, keepdims=True)

    def rank(self, question: str) -> list[str]:
        s = self.matrix @ self.embed([question])[0]
        return [self.ids[i] for i in np.argsort(-s, kind="stable")]


def _minmax(v: np.ndarray) -> np.ndarray:
    return (v - v.min()) / max(v.max() - v.min(), 1e-9)


IMPORTANCE_PROMPT = (
    "On the scale of 1 to 10, where 1 is purely mundane (e.g., a trivial whitespace edit) "
    "and 10 is extremely important (e.g., the change that makes the tests pass), rate the "
    "likely importance of the following piece of memory. Answer with a single integer.\n"
    "Memory: {memory}\nRating: ")


class LocalLLM:
    """A local model served by Ollama; answers are cached on disk so reruns are free."""

    def __init__(self, model: str = "qwen2.5:7b-instruct", cache_path=None):
        self.model, self.cache_path = model, cache_path
        self.cache = json.loads(cache_path.read_text()) if cache_path and cache_path.exists() else {}

    def __call__(self, prompt: str) -> str:
        if prompt not in self.cache:
            body = json.dumps({"model": self.model, "prompt": prompt, "stream": False,
                               "options": {"temperature": 0, "num_predict": 8}})
            out = subprocess.run(["curl", "-s", "localhost:11434/api/generate", "-d", body],
                                 capture_output=True, text=True, check=True).stdout
            self.cache[prompt] = json.loads(out)["response"]
            if len(self.cache) % 50 == 0:
                self.save()
        return self.cache[prompt]

    def save(self) -> None:
        if self.cache_path:
            self.cache_path.write_text(json.dumps(self.cache))


class GenerativeAgents:
    """Park et al. 2023: score = recency + importance + relevance, each min-max scaled,
    all weights 1. Recency decays 0.995 per step of the log (the paper's unit is a game
    hour); importance is the paper's 1-10 rating prompt over the memory's text, asked of a
    local 7B model, with "Answer with a single integer" added for an instruction model."""

    name = "recency + importance + relevance (Generative Agents)"

    def __init__(self, history: History, dense: Dense, llm: LocalLLM, decay: float = 0.995):
        self.dense = dense
        self.ids = list(history.nodes)
        last = max(n.order for n in history.nodes.values())
        self.recency = _minmax(np.array([decay ** (last - history.nodes[i].order) for i in self.ids]))
        ratings = []
        for i in self.ids:
            memory = " ".join(node_text(history.nodes[i]).split())[:400]
            digits = "".join(ch for ch in llm(IMPORTANCE_PROMPT.format(memory=memory)) if ch.isdigit())
            ratings.append(min(max(int(digits[:2] or 5), 1), 10))
        llm.save()
        self.importance = _minmax(np.array(ratings, dtype=float))

    def rank(self, question: str) -> list[str]:
        s = self.dense.scores(question)
        rel = _minmax(np.array([s[i] for i in self.ids]))
        total = self.recency + self.importance + rel
        return [self.ids[i] for i in np.argsort(-total, kind="stable")]


def _graph(history: History) -> tuple[list[str], np.ndarray]:
    """Undirected adjacency over versions: next-version, derived-from, restored-from."""
    ids = list(history.nodes)
    at = {i: k for k, i in enumerate(ids)}
    a = np.zeros((len(ids), len(ids)))
    for chain in history.chains.values():
        for x, y in zip(chain, chain[1:]):
            a[at[x], at[y]] = a[at[y], at[x]] = 1
    for n in history.nodes.values():
        for p in n.parents:
            if p in at:
                a[at[n.id], at[p]] = a[at[p], at[n.id]] = 1
        if n.restored_from is not None:
            src = f"{n.path}@v{n.restored_from}"
            if src in at:
                a[at[n.id], at[src]] = a[at[src], at[n.id]] = 1
    return ids, a


def pagerank(adj: np.ndarray, reset: np.ndarray, damping: float, iters: int = 100) -> np.ndarray:
    out = adj.sum(axis=1, keepdims=True)
    walk = np.divide(adj, out, out=np.zeros_like(adj), where=out > 0)
    r = reset.copy()
    for _ in range(iters):
        r = (1 - damping) * reset + damping * walk.T @ r
    return r


class HippoRAG2:
    """Gutierrez et al. 2025: Personalized PageRank with reset probabilities set by dense
    scores of the top passages (damping 0.5, as in their code). HippoRAG 2 builds its
    graph with LLM OpenIE triples over prose; here the graph is the provenance graph
    itself, since versions of code and plots yield no useful triples."""

    name = "dense-seeded PageRank on the graph (HippoRAG 2)"

    def __init__(self, history: History, dense: Dense, seeds: int = 5, damping: float = 0.5):
        self.dense, self.seeds, self.damping = dense, seeds, damping
        self.ids, self.adj = _graph(history)

    def rank(self, question: str) -> list[str]:
        s = self.dense.scores(question)
        sim = np.array([s[i] for i in self.ids])
        reset = np.zeros(len(self.ids))
        top = np.argsort(-sim)[: self.seeds]
        reset[top] = np.maximum(sim[top], 1e-6)
        r = pagerank(self.adj, reset / reset.sum(), self.damping)
        return [self.ids[i] for i in np.lexsort((-sim, -r))]


class ProvenancePageRank:
    """Ives et al. 2012: rank by influence in the provenance graph. Global PageRank
    (damping 0.85) is added to min-max dense similarity with weight mu."""

    name = "dense + provenance PageRank (Ives et al.)"

    def __init__(self, history: History, dense: Dense, mu: float = 0.5):
        self.dense, self.mu = dense, mu
        self.ids, adj = _graph(history)
        self.pr = _minmax(pagerank(adj, np.full(len(self.ids), 1 / len(self.ids)), 0.85))

    def rank(self, question: str) -> list[str]:
        s = self.dense.scores(question)
        total = _minmax(np.array([s[i] for i in self.ids])) + self.mu * self.pr
        return [self.ids[i] for i in np.argsort(-total, kind="stable")]


class Mem0Store(Dense):
    """Chhikara et al. 2025: memories are ADDed, UPDATEd in place or DELETEd when new
    information supersedes them, then retrieved by similarity. Mem0 asks an LLM which
    operation applies; for file versions the operation is known from the log (a new
    version UPDATEs, a deletion DELETEs), so the store keeps one live entry per file."""

    name = "update-and-delete memory (Mem0)"

    def __init__(self, history: History, embed: Embedder):
        super().__init__(history, embed, only=history.live)
