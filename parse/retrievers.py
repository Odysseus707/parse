"""Every retriever behind one interface: ``rank(question) -> [node ids, best first]``.

Baselines are what agents use today: keyword search (CLIO's own), dense similarity over
all versions, over the newest versions only (what an agent sees in its workspace), with a
recency preference, with a cross-encoder re-ranker (the standard RAG stack), and with the
run logs pasted into the text. Parse takes dense candidates and re-ranks them with the
lineage signals, weighted for what the question asks for.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import numpy as np

from parse.lineage_signals import Signals, compute
from parse.load_history import History, Node

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "BAAI/bge-reranker-base"
NLI_MODEL = "facebook/bart-large-mnli"
CONTENT_CHARS = 1500

INTENTS = ["current", "last_working", "removed", "dead_end", "stale", "origin", "fix"]
INTENT_LABELS = {
    "current": "the current, latest version of something",
    "last_working": "an earlier version that worked before something broke",
    "removed": "something that was deleted or removed",
    "dead_end": "an approach that was tried and then abandoned",
    "stale": "results that are outdated because their input data changed",
    "origin": "which script or data produced a result",
    "fix": "the change that fixed a problem or bug",
}

# How each signal moves a candidate for each kind of question. Set from the definitions
# of the question kinds, not fitted; only the overall strength (lam) is tuned on dev.
WEIGHTS: dict[str, dict[str, float]] = {
    "current": {"live": 1.0, "replaced": -0.5, "abandoned": -1.0},
    "last_working": {"last_working": 1.0, "worked": 0.3, "failed": -0.5, "abandoned": -0.3},
    "removed": {"deleted": 1.0},
    "dead_end": {"abandoned": 1.0, "deleted_only": -0.2, "live": -0.5},
    "stale": {"stale_input": 1.0, "live": -0.3},
    "origin": {"live": 0.5},  # picks the target; the answer is then read off its parents
    # Added after the SWE-rebench dev issues: a fix is the final edit to the project's own
    # files, not the scratch scripts made while finding it.
    "fix": {"live": 1.0, "preexisting": 1.0, "abandoned": -1.0, "worked": 0.3, "failed": -0.5},
}


# What kind of file each version is, in words, so a question asking for a "script" or a
# "plot" can match it (an image's bytes give an embedding nothing to work with).
KINDS = {".py": "Python script (code)", ".sh": "shell script (code)",
         ".png": "plot image (figure)", ".h5": "HDF5 data file (recording)",
         ".json": "settings file (configuration)", ".md": "notes document"}


def node_text(node: Node) -> str:
    kind = KINDS.get(Path(node.path).suffix, "file")
    return f"{node.path}: {kind}\n{node.reason}\n{node.content[:CONTENT_CHARS]}"


def run_log_text(history: History, node: Node) -> str:
    """What a careful agent could paste from its run logs next to each file."""
    lines = []
    for run in history.runs:
        if run.script == node.id or run.call_id == node.produced_by:
            last = (run.stdout.strip().splitlines() or [""])[-1]
            verdict = {True: "check passed", False: "check failed", None: ""}[run.check_passed]
            lines.append(f"run `{run.command[:80]}`: exit {run.exit_code} {last} {verdict}")
    return node_text(node) + "\n" + "\n".join(lines)


_TOKEN = re.compile(r"[a-z0-9]+")


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class BM25:
    name = "keyword (BM25)"

    def __init__(self, history: History, k1: float = 1.5, b: float = 0.75):
        self.ids = list(history.nodes)
        self.docs = [tokens(node_text(history.nodes[i])) for i in self.ids]
        self.avg = sum(map(len, self.docs)) / len(self.docs)
        df = Counter(t for d in self.docs for t in set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.tf = [Counter(d) for d in self.docs]
        self.k1, self.b = k1, b

    def rank(self, question: str) -> list[str]:
        q = tokens(question)
        scores = []
        for tf, doc in zip(self.tf, self.docs):
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    s += self.idf[t] * f * (self.k1 + 1) / (
                        f + self.k1 * (1 - self.b + self.b * len(doc) / self.avg))
            scores.append(s)
        return [self.ids[i] for i in np.argsort(-np.array(scores), kind="stable")]


class Embedder:
    """One sentence-embedding model shared by every dense retriever."""

    def __init__(self, model_name: str = EMBED_MODEL):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.cache: dict[str, np.ndarray] = {}

    def __call__(self, texts: list[str]) -> np.ndarray:
        missing = [t for t in texts if t not in self.cache]
        if missing:
            vectors = self.model.encode(missing, normalize_embeddings=True)
            self.cache.update(zip(missing, vectors))
        return np.stack([self.cache[t] for t in texts])


class Dense:
    name = "dense, all versions"

    def __init__(self, history: History, embed: Embedder,
                 text: Callable[[History, Node], str] = lambda h, n: node_text(n),
                 only: Callable[[str], bool] = lambda nid: True):
        self.history, self.embed = history, embed
        self.ids = [i for i in history.nodes if only(i)]
        self.matrix = embed([text(history, history.nodes[i]) for i in self.ids])

    def scores(self, question: str) -> dict[str, float]:
        q = self.embed([question])[0]
        return dict(zip(self.ids, (self.matrix @ q).tolist()))

    def rank(self, question: str) -> list[str]:
        s = self.scores(question)
        return sorted(s, key=lambda i: -s[i])


class DenseNewest(Dense):
    name = "dense, newest versions only"

    def __init__(self, history: History, embed: Embedder):
        super().__init__(history, embed, only=history.live)


class DenseRunLog(Dense):
    name = "dense + run logs as text"

    def __init__(self, history: History, embed: Embedder):
        super().__init__(history, embed, text=run_log_text)


class DenseRecency:
    name = "dense + recency preference"

    def __init__(self, history: History, dense: Dense, beta: float = 0.1):
        self.history, self.dense, self.beta = history, dense, beta
        orders = [n.order for n in history.nodes.values()]
        self.lo, self.hi = min(orders), max(orders)

    def rank(self, question: str) -> list[str]:
        s = self.dense.scores(question)
        span = max(self.hi - self.lo, 1)
        score = {i: v + self.beta * (self.history.nodes[i].order - self.lo) / span
                 for i, v in s.items()}
        return sorted(score, key=lambda i: -score[i])


class DenseRerank:
    name = "dense + cross-encoder re-rank"

    def __init__(self, history: History, dense: Dense, top: int = 20, model=None):
        from sentence_transformers import CrossEncoder

        self.history, self.dense, self.top = history, dense, top
        self.model = model or CrossEncoder(RERANK_MODEL)

    def rank(self, question: str) -> list[str]:
        first = self.dense.rank(question)
        head = first[: self.top]
        pairs = [(question, node_text(self.history.nodes[i])) for i in head]
        s = self.model.predict(pairs).tolist()
        head = [i for _, i in sorted(zip(s, head), key=lambda p: -p[0])]
        return head + first[self.top:]


class ClioLookup:
    """Vanilla CLIO: it has no ranked search; a reference names an artifact and resolves to
    its ``latest`` version (clio_agent/gact/artifacts/references.py, ``_resolve_named``).
    Files named in the question come first, at their latest version; the rest follow in
    registry order, as an unranked listing."""

    name = "CLIO lookup (name -> latest)"

    def __init__(self, history: History):
        self.history = history
        self.ids = list(history.nodes)

    def rank(self, question: str) -> list[str]:
        named = [p for p in self.history.chains
                 if re.search(rf"(?<![\w.]){re.escape(Path(p).name)}(?!\w)", question)]
        head = [self.history.latest(p) for p in named]
        return head + [i for i in self.ids if i not in head]


class IntentClassifier:
    """Zero-shot: which kind of prior work the question asks for (no training on our set)."""

    def __init__(self, kinds: list[str] = INTENTS):
        from transformers import pipeline

        self.pipe = pipeline("zero-shot-classification", model=NLI_MODEL)
        self.kinds = kinds
        self.labels = [INTENT_LABELS[i] for i in kinds]
        self.cache: dict[str, str] = {}

    def __call__(self, question: str) -> str:
        if question not in self.cache:
            out = self.pipe(question, self.labels,
                            hypothesis_template="This question asks about {}.")
            self.cache[question] = self.kinds[self.labels.index(out["labels"][0])]
        return self.cache[question]


def features(history: History, nid: str, s: Signals) -> dict[str, float]:
    deleted = history.nodes[nid].path in history.deleted_at
    return {
        "live": float(history.live(nid)),
        "replaced": float(s.replaced),
        "abandoned": float(s.abandoned),
        "deleted": float(deleted),
        "deleted_only": float(deleted and not s.abandoned),
        "stale_input": float(s.stale_input),
        "worked": float(s.worked is True),
        "failed": float(s.worked is False),
        "last_working": float(s.last_working),
        "built_upon": math.log1p(s.built_upon),
        "preexisting": float(history.nodes[history.chains[history.nodes[nid].path][0]].preexisting),
    }


class Parse:
    """Dense candidates over all versions, re-ranked by lineage signals."""

    name = "Parse (similarity + lineage)"

    def __init__(self, history: History, dense: Dense, intent: Callable[[str], str],
                 lam: float = 1.0, pool_artifacts: int = 10,
                 drop: frozenset[str] = frozenset()):
        self.history, self.dense, self.intent = history, dense, intent
        self.lam, self.pool_artifacts, self.drop = lam, pool_artifacts, drop
        self.signals = compute(history)

    def _pool(self, sim: dict[str, float]) -> list[str]:
        """The best-matching files, with every version of each (lineage picks among them)."""
        best: dict[str, float] = {}
        for nid, v in sim.items():
            path = self.history.nodes[nid].path
            best[path] = max(best.get(path, -1.0), v)
        paths = sorted(best, key=lambda p: -best[p])[: self.pool_artifacts]
        return [nid for p in paths for nid in self.history.chains[p]]

    def score(self, question: str, intent: str) -> dict[str, float]:
        sim = self.dense.scores(question)
        pool = self._pool(sim)
        lo, hi = min(sim[i] for i in pool), max(sim[i] for i in pool)
        weights = {k: w for k, w in WEIGHTS[intent].items() if k not in self.drop}
        out = {}
        for nid in pool:
            f = features(self.history, nid, self.signals[nid])
            lineage = sum(w * f[k] for k, w in weights.items())
            out[nid] = (sim[nid] - lo) / max(hi - lo, 1e-9) + self.lam * lineage
        return out

    def rank(self, question: str) -> list[str]:
        intent = self.intent(question)
        scored = self.score(question, intent)
        ranked = sorted(scored, key=lambda i: -scored[i])
        if intent == "origin" and ranked:
            ranked = self._origin(question, ranked)
        rest = [i for i in self.dense.rank(question) if i not in ranked]
        return ranked + rest

    def _origin(self, question: str, ranked: list[str]) -> list[str]:
        """Find the result the question names, then answer with what it was made from."""
        target = next((i for i in ranked if self.history.nodes[i].parents), None)
        if target is None:
            return ranked
        sim = self.dense.scores(question)
        parents = self.history.nodes[target].parents
        scripts = [p for p in parents if p.split("@")[0].endswith((".py", ".sh"))]
        others = sorted((p for p in parents if p not in scripts), key=lambda p: -sim.get(p, 0))
        head = scripts + others
        return head + [i for i in ranked if i not in head]
