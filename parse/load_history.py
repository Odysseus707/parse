"""CLIO event log -> history graph: one node per artifact version, with its lineage.

Edges: ``next version of`` (the chain of one file), ``derived from`` (a run's outputs
from its inputs), ``restored from`` (a direct edit that put back an older content).
Each node also carries its content, the reason given for the change, and the outcome
of the runs it took part in.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

TEXT_MAX_BYTES = 200_000


@dataclass
class Run:
    order: int
    call_id: str
    command: str
    reason: str
    used: list[str]
    generated: list[str]
    deleted: list[str]
    script: str | None  # node id of the script this run executed
    exit_code: int
    check_passed: bool | None
    stdout: str


@dataclass
class Node:
    id: str  # "path@vN"
    path: str
    version: int
    sha256: str
    order: int  # position of its event in the log
    content: str
    reason: str = ""
    command: str = ""
    produced_by: str | None = None  # call_id
    restored_from: int | None = None
    parents: list[str] = field(default_factory=list)  # derived from
    preexisting: bool = False  # the file was there before tracking began (not made in session)

    @property
    def is_binary(self) -> bool:
        return self.content.startswith("[binary")


@dataclass
class History:
    nodes: dict[str, Node]
    runs: list[Run]
    chains: dict[str, list[str]]  # path -> node ids, oldest first
    deleted_at: dict[str, int]  # path -> order of its (last) deletion

    def latest(self, path: str) -> str:
        return self.chains[path][-1]

    def live(self, node_id: str) -> bool:
        """The newest version of a file that still exists."""
        n = self.nodes[node_id]
        return self.latest(n.path) == node_id and n.path not in self.deleted_at

    def runs_of(self, node_id: str) -> list[Run]:
        return [r for r in self.runs if r.script == node_id]

    def children(self, node_id: str) -> list[str]:
        return [n.id for n in self.nodes.values() if node_id in n.parents]


def node_id(path: str, version: int) -> str:
    return f"{path}@v{version}"


def _content(cas: Path, sha: str, path: str, command: str) -> str:
    blob = cas / sha
    if blob.exists() and blob.stat().st_size <= TEXT_MAX_BYTES:
        try:
            return blob.read_bytes().decode("utf-8")
        except UnicodeDecodeError:
            pass
    return f"[binary file {Path(path).name}, made by: {command or 'unknown'}]"


def load(events_path: Path, keep=lambda event: True) -> History:
    """``keep`` drops events before the graph is built (e.g. to see only what CLIO records)."""
    events_path = Path(events_path)
    cas = events_path.parent / "cas"
    events = [json.loads(line) for line in events_path.read_text().splitlines()]
    events = [e for e in events if keep(e)]

    # Transforms first: a version's reason and command come from the call that made it.
    calls: dict[str, dict[str, Any]] = {}
    for e in events:
        if e["event_type"] == "artifact.transform.recorded":
            calls[e["payload"]["call_id"]] = e["payload"]

    nodes: dict[str, Node] = {}
    chains: dict[str, list[str]] = {}
    deleted_at: dict[str, int] = {}
    runs: list[Run] = []
    for order, e in enumerate(events):
        kind, p = e["event_type"], e["payload"]
        if kind in ("artifact.created", "artifact.version.added"):
            call = calls.get(p["producer"].get("call_id", ""), {})
            command = call.get("instrument", {}).get("cmd", "")
            nid = node_id(p["path"], p["version"])
            nodes[nid] = Node(
                id=nid, path=p["path"], version=p["version"], sha256=p["sha256"], order=order,
                content=_content(cas, p["sha256"], p["path"], command),
                reason=call.get("annotation", ""), command=command,
                produced_by=call.get("call_id"),
                restored_from=p.get("restored_from_version"),
                preexisting=p["producer"].get("note") == "recorded_after_the_fact",
            )
            chains.setdefault(p["path"], []).append(nid)
        elif kind == "artifact.deleted":
            deleted_at[p["path"]] = order
        elif kind == "artifact.transform.recorded":
            used = [node_id(u["path"], u["version"]) for u in p["used"]]
            generated = [node_id(g["path"], g["version"]) for g in p["generated"]]
            for g in generated:
                if g in nodes:
                    nodes[g].parents = used
            ins = p.get("instrument", {})
            script = next((u for u in used if u.split("@")[0].endswith((".py", ".sh"))), None)
            outcome = p.get("outcome") or {}
            check = outcome.get("check") or {}
            runs.append(Run(order, p["call_id"], ins.get("cmd", ""), p.get("annotation", ""),
                            used, generated, p.get("deleted", []), script,
                            outcome.get("exit_code", 0), check.get("passed"),
                            outcome.get("stdout_tail", "")))
    # A file re-created after its deletion is live again.
    for path, when in list(deleted_at.items()):
        if nodes[chains[path][-1]].order > when:
            del deleted_at[path]
    return History(nodes, runs, chains, deleted_at)
