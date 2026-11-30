"""The six lineage signals, each computed from the history graph alone."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from parse.load_history import History, Run


@dataclass
class Signals:
    replaced: bool  # a newer version of the same file exists
    abandoned: bool  # the file was deleted later, or a later edit went back past this version
    built_upon: int  # how many later runs used this version
    stale_input: bool  # something upstream changed after this version was made
    worked: bool | None  # its checked runs passed (True), all failed (False), or none checked
    last_working: bool  # the most recent version in its chain that worked

    def as_dict(self) -> dict:
        return asdict(self)


CODE = (".py", ".sh")


def _worked(history: History, node_id: str) -> bool | None:
    """Code works when the checked runs that used it pass (as the script, or as code the
    script imported, e.g. a module under test); an output when the run that made it did."""
    is_code = history.nodes[node_id].path.endswith(CODE)
    runs: list[Run] = [r for r in history.runs if r.check_passed is not None
                       and (r.script == node_id or (is_code and node_id in r.used))]
    if not runs:
        node = history.nodes[node_id]
        runs = [r for r in history.runs if r.call_id == node.produced_by
                and r.check_passed is not None]
    if not runs:
        return None
    return any(r.check_passed for r in runs)


def _reverted(history: History) -> set[str]:
    """Versions a later direct edit went back past (an output re-made with the same bytes
    is a re-production, not a reversal, so only edits that ran no script count)."""
    gone: set[str] = set()
    for path, chain in history.chains.items():
        for nid in chain:
            node = history.nodes[nid]
            run = next((r for r in history.runs if r.call_id == node.produced_by), None)
            if node.restored_from is None or (run is not None and run.script is not None):
                continue
            gone.update(c for c in chain
                        if node.restored_from < history.nodes[c].version < node.version)
    return gone


def _ancestors(history: History, node_id: str) -> set[str]:
    seen: set[str] = set()
    stack = list(history.nodes[node_id].parents)
    while stack:
        nid = stack.pop()
        if nid not in seen and nid in history.nodes:
            seen.add(nid)
            stack.extend(history.nodes[nid].parents)
    return seen


def compute(history: History) -> dict[str, Signals]:
    reverted = _reverted(history)
    worked = {nid: _worked(history, nid) for nid in history.nodes}
    signals: dict[str, Signals] = {}
    for nid, node in history.nodes.items():
        chain = history.chains[node.path]
        later = [c for c in chain if history.nodes[c].version > node.version]
        stale = any(
            history.latest(history.nodes[a].path) != a
            and history.nodes[history.latest(history.nodes[a].path)].order > node.order
            for a in _ancestors(history, nid)
        )
        signals[nid] = Signals(
            replaced=bool(later),
            abandoned=node.path in history.deleted_at or nid in reverted,
            built_upon=sum(1 for r in history.runs if nid in r.used and r.generated),
            stale_input=stale,
            worked=worked[nid],
            last_working=worked[nid] is True and not any(worked[c] is True for c in later),
        )
    return signals
