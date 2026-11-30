"""SWE-rebench agent runs -> Parse histories + questions whose answers are dataset labels.

Source: nebius/SWE-rebench-openhands-trajectories (CC-BY-4.0): OpenHands agents fixing
real GitHub issues; several runs per issue; each run's ``resolved`` flag comes from the
dataset's hidden tests and its ``model_patch`` is what it submitted.

One history per issue holds every run on it (paths prefixed ``r<k>/``). From each run's
tool log:

- ``str_replace_editor`` create / str_replace / insert / undo_edit -> a new file version.
  The log holds the edit, not the whole file, so a version's content is its edit.
- ``execute_bash``: ``rm`` -> deletion; ``cat > f <<EOF`` -> a new version of f; a
  ``pytest`` or ``python`` run -> a run that used the files named on its command line plus
  the run's live Python files. A pytest run is a check that passes on exit code 0. These
  are the agent's own tests, not the hidden ones.

The question for each issue: "the code change that fixes this issue: <issue>". Its
answers are the final versions of the existing source files that each *resolved* run
changed in its ``model_patch``. No rule of ours decides what is right.

    uv run --with pyarrow python -m histories.swe_rebench.build PARQUET [N_ISSUES]
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "issues"
SCHEMA = "clio.semantic_event.v1"
QUESTION = "the code change that fixes this issue: {issue}"


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class Run:
    """Replays one trajectory into events under the path prefix ``r<k>/``."""

    def __init__(self, prefix: str, cas: Path, ids):
        self.prefix, self.cas, self.ids = prefix, cas, ids
        self.events: list[dict] = []
        self.versions: dict[str, list[str]] = {}  # path -> sha per version
        self.contents: dict[str, list[str]] = {}
        self.stack: dict[str, list[int]] = {}
        self.last_edit: dict[str, tuple[str, str]] = {}
        self.deleted: set[str] = set()

    def rel(self, path: str) -> str:
        return self.prefix + re.sub(r"^/workspace/[^/]+/", "", path).lstrip("/")

    def emit(self, kind: str, payload: dict) -> None:
        self.events.append({"schema_version": SCHEMA, "event_id": self.ids("sem"),
                            "event_type": kind, "payload": payload})

    def version(self, path: str, content: str, cmd: str, restored: int | None = None) -> None:
        chain = self.versions.setdefault(path, [])
        self.contents.setdefault(path, []).append(content)
        v = len(chain) + 1
        h = chain[restored - 1] if restored else sha(f"{path}:{v}:{content}")
        chain.append(h)
        self.deleted.discard(path)
        (self.cas / h).write_text(content)
        call = self.ids("call")
        producer = {"call_id": call}
        if cmd == "checkout":  # the repo's file, seen before its first edit
            producer["note"] = "recorded_after_the_fact"
        payload = {"path": path, "name": Path(path).name, "version": v, "sha256": h,
                   "producer": producer}
        if restored:
            payload["restored_from_version"] = restored
        self.emit("artifact.created" if v == 1 else "artifact.version.added", payload)
        self.emit("artifact.transform.recorded", {
            "call_id": call, "annotation": cmd, "instrument": {"tool": "str_replace_editor", "cmd": cmd},
            "used": [], "generated": [{"path": path, "version": v}], "deleted": []})

    def create(self, path: str, text: str, cmd: str) -> None:
        self.version(path, text, cmd)
        self.stack[path] = [len(self.versions[path])]
        self.last_edit.pop(path, None)

    def edit(self, path: str, old: str, new: str, cmd: str) -> None:
        if path not in self.versions:
            self.create(path, f"(original file {path})", "checkout")
        stack = self.stack.setdefault(path, [])
        if self.last_edit.get(path) == (new, old) and len(stack) >= 2:
            return self.undo(path, cmd)
        self.version(path, f"edit {path}\n- {old}\n+ {new}", cmd)
        stack.append(len(self.versions[path]))
        self.last_edit[path] = (old, new)

    def undo(self, path: str, cmd: str) -> None:
        stack = self.stack.get(path, [])
        if len(stack) < 2:
            return
        stack.pop()
        back = stack[-1]
        self.version(path, self.contents[path][back - 1], cmd, restored=back)
        self.last_edit.pop(path, None)

    def named(self, cmd: str) -> list[str]:
        toks = {t.lstrip("./") for t in re.findall(r"[\w./-]+\.\w+", cmd)}
        return [p for p in self.versions
                if any(p[len(self.prefix):] == t or p.endswith("/" + t) for t in toks)]

    def bash(self, cmd: str, out: str) -> None:
        m = re.search(r"exit code (-?\d+)", out)
        code = int(m.group(1)) if m else 0
        for seg in re.split(r"&&|;|\|\|", cmd.split("<<")[0]):
            if seg.strip().startswith("rm "):
                gone = [p for p in self.named(seg) if p not in self.deleted]
                for p in gone:
                    self.deleted.add(p)
                    self.emit("artifact.deleted", {"path": p, "version": len(self.versions[p])})
                if gone:
                    self.emit("artifact.transform.recorded", {
                        "call_id": self.ids("call"), "annotation": seg.strip(),
                        "instrument": {"tool": "execute_bash", "cmd": seg.strip()},
                        "used": [], "generated": [], "deleted": gone})
        here = re.search(r"cat\s*>\s*(\S+)\s*<<\s*'?(\w+)'?\n(.*?)\n\2", cmd, re.S)
        if here:
            self.create(self.rel(here.group(1)), here.group(3), cmd[:200])
        elif re.search(r"\b(pytest|python3?)\b", cmd):
            live = [p for p in self.versions if p.endswith(".py") and p not in self.deleted]
            used = sorted(set(self.named(cmd)) | set(live))
            check = {"passed": code == 0} if "pytest" in cmd else None
            self.emit("artifact.transform.recorded", {
                "call_id": self.ids("call"), "annotation": cmd[:120],
                "instrument": {"tool": "execute_bash", "cmd": cmd[:500]},
                "used": [{"path": p, "version": len(self.versions[p])} for p in used],
                "generated": [], "deleted": [],
                "outcome": {"exit_code": code, "check": check, "stdout_tail": out[-300:]}})

    def replay(self, trajectory: list[dict]) -> None:
        pending: dict[str, tuple[str, dict]] = {}
        for m in trajectory:
            for tc in m.get("tool_calls") or []:
                try:
                    pending[tc["id"]] = (tc["function"]["name"], json.loads(tc["function"]["arguments"]))
                except (json.JSONDecodeError, TypeError):
                    pass
            if m["role"] != "tool" or m.get("tool_call_id") not in pending:
                continue
            name, a = pending.pop(m["tool_call_id"])
            res = m["content"] or ""
            if name == "str_replace_editor":
                cmd, path = a.get("command"), self.rel(a.get("path", ""))
                if cmd == "create" and "created successfully" in res:
                    self.create(path, a.get("file_text", ""), f"create {path}")
                elif cmd in ("str_replace", "insert") and "has been edited" in res:
                    self.edit(path, a.get("old_str", "") if cmd == "str_replace" else "",
                              a.get("new_str", ""), f"{cmd} {path}")
                elif cmd == "undo_edit" and path in self.versions:
                    self.undo(path, f"undo_edit {path}")
            elif name == "execute_bash":
                self.bash(a.get("command", ""), res)


def issue_text(trajectory: list[dict]) -> str:
    first = next((m["content"] for m in trajectory if m["role"] == "user" and m["content"]), "")
    m = re.search(r"<issue_description>\s*(.*?)\s*</issue_description>", first, re.S)
    return " ".join((m.group(1) if m else first).split())[:400]


def patched_sources(patch: str) -> list[str]:
    """Existing files the submitted patch changes (new files are tests or scratch)."""
    out = []
    for block in re.split(r"^diff --git ", patch or "", flags=re.M)[1:]:
        m = re.match(r"a/(\S+) b/", block)
        if m and "new file mode" not in block.split("@@")[0]:
            out.append(m.group(1))
    return out


def main(parquet: str, n_issues: int = 100, seed: int = 0, tag: str = "") -> None:
    """``tag`` builds a separate set (``issues<tag>/``, ``questions<tag>.json``) from issues
    not in the first set, shuffled with ``seed``."""
    import pyarrow.parquet as pq

    out_dir, q_file = HERE / f"issues{tag}", HERE / f"questions{tag}.json"
    seen = {q["issue"] for q in json.loads((HERE / "questions.json").read_text())} if tag else set()

    pf = pq.ParquetFile(parquet)
    meta = []
    for g in range(pf.num_row_groups):
        meta += pf.read_row_group(g, columns=["trajectory_id", "instance_id", "resolved",
                                              "exit_status"]).to_pylist()
    runs = defaultdict(list)
    for r in meta:
        if r["exit_status"] == "submit":
            runs[r["instance_id"]].append(r)
    mixed = sorted(k for k, v in runs.items()
                   if {0, 1} <= {r["resolved"] for r in v} and k not in seen)
    random.Random(seed).shuffle(mixed)
    picked = set(mixed[: n_issues * 2])  # spare issues: some yield no answer we can locate
    want = {r["trajectory_id"] for k in picked for r in runs[k]}

    rows = defaultdict(list)
    for g in range(pf.num_row_groups):
        for r in pf.read_row_group(g, columns=["trajectory_id", "instance_id", "trajectory",
                                               "model_patch", "resolved"]).to_pylist():
            if r["trajectory_id"] in want:
                rows[r["instance_id"]].append(r)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    questions = []
    for inst in [k for k in mixed if k in picked]:
        out = out_dir / inst
        (out / "cas").mkdir(parents=True)
        counter = iter(range(10**9))
        ids = lambda p: f"{p}_{sha(f'{inst}:{next(counter)}')[:16]}"  # noqa: E731
        events, answers, issue = [], [], ""
        for k, r in enumerate(sorted(rows[inst], key=lambda r: r["trajectory_id"])):
            run = Run(f"r{k}/", out / "cas", ids)
            run.replay(r["trajectory"])
            events += run.events
            issue = issue or issue_text(r["trajectory"])
            if r["resolved"]:
                for p in patched_sources(r["model_patch"]):
                    path = run.prefix + p
                    if path in run.versions:
                        answers.append(f"{path}@v{len(run.versions[path])}")
        n_resolved = sum(r["resolved"] for r in rows[inst])
        if not answers or not events or not issue:
            shutil.rmtree(out)
            continue
        with open(out / "events.jsonl", "w") as f:
            for e in events:
                f.write(json.dumps(e) + "\n")
        questions.append({"id": f"fix-{len(questions):03d}", "issue": inst, "type": "last_working",
                          "question": QUESTION.format(issue=issue), "answers": answers,
                          "runs": len(rows[inst]), "resolved_runs": n_resolved})
        if len(questions) == n_issues:
            break
    for d in out_dir.iterdir():
        if d.name not in {q["issue"] for q in questions}:
            shutil.rmtree(d)
    text = json.dumps(questions, indent=1) + "\n"
    q_file.write_text(text)
    print(len(questions), "issues; questions sha256", sha(text))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 100,
         int(sys.argv[3]) if len(sys.argv) > 3 else 0, sys.argv[4] if len(sys.argv) > 4 else "")
