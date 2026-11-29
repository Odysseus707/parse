"""Parse as agent tools (MCP): ask the history for prior work, and run with lineage on.

The agent picks the tool for what it needs -- the current version, the last version that
worked, something removed, a dropped approach, an outdated result, or what made a
result -- which is the "question kind given" setting of the benchmark. Commands run
through ``run_tracked`` and restores through ``restore_version`` are recorded, so the
history keeps growing as the agent works.

    PARSE_HOME=demo_run uv run python -m parse.mcp_server

``PARSE_HOME`` holds ``events.jsonl``, ``cas/`` and ``workspace/``; when it does not exist
yet it is seeded with a copy of the scripted history (never the committed one itself).
"""

from __future__ import annotations

import difflib
import os
import shutil
from pathlib import Path
from typing import Any, Literal

from mcp.server.fastmcp import FastMCP

from parse.capture import EventLog, run_tracked as _run_tracked
from parse.lineage_signals import compute
from parse.load_history import History, load
from parse.retrievers import Dense, Embedder, Parse

ROOT = Path(__file__).resolve().parent.parent
SEED = ROOT / "histories" / "scripted"
HOME = Path(os.environ.get("PARSE_HOME", ROOT / "demo_run")).resolve()
PREVIEW_CHARS = 1200

Kind = Literal["current", "last_working", "removed", "dead_end", "stale", "origin"]

mcp = FastMCP("parse", instructions=(
    "Parse answers questions about this project's earlier work from its recorded lineage: "
    "which version is current, which last worked, what was removed or abandoned, which "
    "results are outdated, and what produced a result. Prefer these tools over guessing "
    "from file names, and run commands through run_tracked so their lineage is recorded."))
_embed: Embedder | None = None


def _home() -> Path:
    if not HOME.exists():
        HOME.mkdir(parents=True)
        shutil.copy(SEED / "events.jsonl", HOME / "events.jsonl")
        shutil.copytree(SEED / "cas", HOME / "cas")
        shutil.copytree(SEED / "workspace", HOME / "workspace")
    return HOME


def _history() -> History:
    return load(_home() / "events.jsonl")


def _describe(h: History, nid: str, with_content: bool = False) -> dict[str, Any]:
    n, s = h.nodes[nid], compute(h)[nid]
    out = {"version": nid, "path": n.path, "reason": n.reason, "made_by": n.command[:200],
           "derived_from": n.parents, "is_current": h.live(nid), **s.as_dict()}
    if with_content and not n.is_binary:
        out["content"] = n.content[:PREVIEW_CHARS]
    return out


@mcp.tool()
def find_prior_work(query: str, kind: Kind, limit: int = 5) -> list[dict[str, Any]]:
    """Search every version of every file in the project's history, ranked by text
    similarity and lineage. ``kind`` says what you are after: ``current`` (the newest live
    version), ``last_working`` (the most recent version whose run passed its check),
    ``removed`` (deleted work), ``dead_end`` (approaches tried and dropped), ``stale``
    (results made from inputs that have since changed), ``origin`` (what produced a result)."""
    global _embed
    h = _history()
    _embed = _embed or Embedder()
    parse = Parse(h, Dense(h, _embed), intent=lambda q: kind, lam=0.5)
    return [_describe(h, nid) for nid in parse.rank(query)[:limit]]


@mcp.tool()
def last_working_version(path: str) -> dict[str, Any]:
    """The most recent version of ``path`` whose run passed its check, with the runs that
    show it, and the versions after it that failed."""
    h = _history()
    if path not in h.chains:
        return {"error": f"no history for {path}", "known": sorted(h.chains)}
    signals = compute(h)
    good = [nid for nid in h.chains[path] if signals[nid].last_working]
    if not good:
        return {"error": f"no version of {path} has a passing check"}
    nid = good[-1]
    later = [c for c in h.chains[path] if h.nodes[c].version > h.nodes[nid].version]
    runs = [{"command": r.command[:120], "passed": r.check_passed,
             "output": (r.stdout.strip().splitlines() or [""])[-1]} for r in h.runs_of(nid)]
    return {**_describe(h, nid, with_content=True), "passing_runs": runs,
            "later_versions": [{"version": c, "worked": signals[c].worked} for c in later]}


@mcp.tool()
def lineage_of(path: str, version: int | None = None) -> dict[str, Any]:
    """Where a version came from and what used it: inputs, outputs built on it, the runs it
    took part in, and its lineage signals. Defaults to the newest version."""
    h = _history()
    if path not in h.chains:
        return {"error": f"no history for {path}", "known": sorted(h.chains)}
    nid = h.chains[path][-1] if version is None else f"{path}@v{version}"
    if nid not in h.nodes:
        return {"error": f"{nid} not found", "versions": h.chains[path]}
    runs = [{"command": r.command[:120], "used": r.used, "generated": r.generated,
             "passed": r.check_passed} for r in h.runs if nid in r.used or nid in r.generated]
    return {**_describe(h, nid), "used_by": h.children(nid), "runs": runs,
            "all_versions": h.chains[path]}


@mcp.tool()
def what_changed(path: str, from_version: int, to_version: int) -> str:
    """Unified diff between two recorded versions of a text file."""
    h = _history()
    a, b = h.nodes.get(f"{path}@v{from_version}"), h.nodes.get(f"{path}@v{to_version}")
    if a is None or b is None:
        return f"unknown version; recorded: {h.chains.get(path, [])}"
    return "".join(difflib.unified_diff(a.content.splitlines(True), b.content.splitlines(True),
                                        f"{path}@v{from_version}", f"{path}@v{to_version}"))


@mcp.tool()
def restore_version(path: str, version: int, reason: str) -> dict[str, Any]:
    """Put an earlier version of ``path`` back into the workspace. The restore is itself a
    recorded step, so the history shows the agent went back to it and why."""
    home = _home()
    h = _history()
    node = h.nodes.get(f"{path}@v{version}")
    if node is None:
        return {"error": f"unknown version; recorded: {h.chains.get(path, [])}"}
    log = EventLog(home / "events.jsonl", "sess_agent")
    blob = home / "cas" / node.sha256
    run = _run_tracked(f"cp {blob} {path}", home / "workspace", log, intent=reason)
    return {"restored": f"{path}@v{version}", **run.as_dict()}


@mcp.tool()
def run_tracked(command: str, intent: str) -> dict[str, Any]:
    """Run a shell command in the project workspace and record what it read, wrote and
    deleted (so later questions about this work can be answered). ``intent`` is why."""
    home = _home()
    log = EventLog(home / "events.jsonl", "sess_agent")
    return _run_tracked(command, home / "workspace", log, intent=intent).as_dict()


if __name__ == "__main__":
    mcp.run()
