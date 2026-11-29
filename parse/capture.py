"""Tracked runs: record what a shell command read, wrote and deleted, as CLIO events.

CLIO links a shell call to its inputs only when they are already registered artifacts,
and never registers what a shell call writes, so shell work leaves no lineage at all.
A tracked run closes that gap:

- the workspace is hashed before and after the command; new or changed files become
  ``generated`` versions, vanished files become deletions (evidence ``snapshot-diff``);
- Python processes started by the command run with an audit hook that logs every file
  opened for reading (evidence ``audit-hook``);
- paths named on the command line that already exist count as inputs too (evidence
  ``command-line``) -- this is how reads inside C libraries such as HDF5 are caught.

Everything is written in CLIO's own ``clio.semantic_event.v1`` format, so the same
loader reads CLIO's traces and ours. Each version's bytes are kept in a content store
next to the event log.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

SCHEMA = "clio.semantic_event.v1"
HOOK_DIR = Path(__file__).parent / "_hook"
SCRIPT_SUFFIXES = (".py", ".sh")
CAS_MAX_BYTES = 5_000_000


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def snapshot(root: Path) -> dict[str, str]:
    """``{relative path: sha256}`` for every file in the workspace (hidden dirs skipped)."""
    found: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not d.startswith(".") and d != "__pycache__"]
        for name in filenames:
            if name.startswith("."):
                continue
            path = Path(dirpath) / name
            found[path.relative_to(root).as_posix()] = sha256_file(path)
    return found


class FakeClock:
    """A clock that ticks a fixed step per reading, so generated histories are reproducible."""

    def __init__(self, start: datetime, step: timedelta = timedelta(seconds=30)):
        self.now, self.step = start, step

    def __call__(self) -> datetime:
        self.now += self.step
        return self.now


@dataclass
class Version:
    artifact_id: str
    path: str
    version: int
    sha256: str


@dataclass
class Registry:
    """Every artifact's versions, rebuilt from the event log on start."""

    versions: dict[str, list[Version]] = field(default_factory=dict)  # path -> versions
    deleted: set[str] = field(default_factory=set)

    def latest(self, path: str) -> Version | None:
        chain = self.versions.get(path)
        return chain[-1] if chain else None

    def by_sha(self, path: str, sha: str) -> Version | None:
        return next((v for v in self.versions.get(path, []) if v.sha256 == sha), None)


class EventLog:
    """Append-only CLIO-format event log with its content store."""

    def __init__(self, path: Path, session_id: str, clock: Callable[[], datetime] | None = None):
        self.path = Path(path)
        self.cas = self.path.parent / "cas"
        self.session_id = session_id
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.cas.mkdir(exist_ok=True)
        self.registry = Registry()
        self.count = 0
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                self._replay(json.loads(line))
                self.count += 1

    def _replay(self, event: dict[str, Any]) -> None:
        kind, p = event["event_type"], event["payload"]
        if kind in ("artifact.created", "artifact.version.added"):
            chain = self.registry.versions.setdefault(p["path"], [])
            chain.append(Version(p["artifact_id"], p["path"], p["version"], p["sha256"]))
            self.registry.deleted.discard(p["path"])
        elif kind == "artifact.deleted":
            self.registry.deleted.add(p["path"])

    def _new_id(self, prefix: str) -> str:
        seed = f"{self.session_id}:{self.count}:{prefix}"
        return f"{prefix}_{hashlib.sha256(seed.encode()).hexdigest()[:16]}"

    def emit(self, event_type: str, payload: dict[str, Any], summary: str) -> dict[str, Any]:
        event = {
            "schema_version": SCHEMA,
            "event_id": self._new_id("sem"),
            "event_type": event_type,
            "occurred_at": self.clock().isoformat(),
            "session_id": self.session_id,
            "summary": summary,
            "payload": payload,
        }
        with open(self.path, "a") as f:
            f.write(json.dumps(event) + "\n")
        self.count += 1
        self._replay(event)
        return event

    def store(self, path: Path, sha: str) -> None:
        target = self.cas / sha
        if not target.exists() and path.stat().st_size <= CAS_MAX_BYTES:
            shutil.copyfile(path, target)

    def mint(self, root: Path, rel: str, sha: str, call_id: str, note: str = "") -> Version:
        """Register a new version of ``rel`` (or its first one) and emit the event."""
        self.store(root / rel, sha)
        prior = self.registry.latest(rel)
        producer = {"call_id": call_id, "note": note} if note else {"call_id": call_id}
        if prior is None:
            payload = {"artifact_id": self._new_id("art"), "name": Path(rel).name, "path": rel,
                       "version": 1, "sha256": sha, "producer": producer}
            self.emit("artifact.created", payload, f"Artifact {rel} created (v1).")
            return self.registry.latest(rel)  # type: ignore[return-value]
        number = prior.version + 1
        restored = self.registry.by_sha(rel, sha)
        payload = {"artifact_id": prior.artifact_id, "name": Path(rel).name, "path": rel,
                   "version": number, "sha256": sha, "prior_version": prior.version,
                   "prior_sha256": prior.sha256, "producer": producer,
                   "restored_from_version": restored.version if restored else None}
        self.emit("artifact.version.added", payload, f"Artifact {rel} v{number} added.")
        if restored is not None:
            self.emit("artifact.alias.moved",
                      {"artifact_id": prior.artifact_id, "path": rel,
                       "from_version": prior.version, "to_version": number,
                       "restored_from_version": restored.version},
                      f"Artifact {rel} went back to the content of v{restored.version}.")
        return self.registry.latest(rel)  # type: ignore[return-value]


def _edge(v: Version, role: str, evidence: str) -> dict[str, Any]:
    return {"role": role, "evidence": evidence, "artifact_id": v.artifact_id,
            "version": v.version, "sha256": v.sha256, "path": v.path}


def _inside(root: Path, raw: str) -> str | None:
    """``raw`` as a workspace-relative path if it names a file inside ``root``."""
    try:
        rel = (root / raw).resolve().relative_to(root)
    except (ValueError, OSError):
        return None
    if any(part.startswith(".") or part == "__pycache__" for part in rel.parts):
        return None
    return rel.as_posix()


def command_paths(command: str) -> list[str]:
    """Tokens of a command line that look like paths (none when it does not split).

    A here-document's body is data, not part of the command, so only the line that
    opens it is read: ``cat > notes.md <<'EOF'`` naming ``analyze.py`` in the text is no edge.
    """
    if "<<" in command:
        command = command.split("\n", 1)[0].split("<<", 1)[0]
    try:
        tokens = shlex.split(command, comments=False, posix=True)
    except ValueError:
        return []
    return [t for t in tokens if ("/" in t or Path(t).suffix) and not t.startswith("-")]


@dataclass
class TrackedRun:
    call_id: str
    exit_code: int
    stdout: str
    stderr: str
    used: list[dict[str, Any]]
    generated: list[dict[str, Any]]
    deleted: list[str]
    check_passed: bool | None

    def as_dict(self) -> dict[str, Any]:
        return {"call_id": self.call_id, "exit_code": self.exit_code,
                "stdout_tail": self.stdout[-2000:], "stderr_tail": self.stderr[-2000:],
                "used": self.used, "generated": self.generated, "deleted": self.deleted,
                "check_passed": self.check_passed}


def run_tracked(
    command: str,
    root: Path,
    log: EventLog,
    *,
    intent: str = "",
    check: Callable[[str], bool | None] | None = None,
    check_name: str = "",
    tool: str = "shell_bash",
    timeout: float = 600,
) -> TrackedRun:
    """Run ``command`` in ``root`` and record what it read, wrote and deleted."""
    root = Path(root).resolve()
    call_id = log._new_id("call")
    started = log.clock()
    before = snapshot(root)

    # Files that exist but were never recorded (or changed outside a tracked run) are
    # registered now and marked as such, so later edges can point at them.
    for rel, sha in before.items():
        latest = log.registry.latest(rel)
        if latest is None or latest.sha256 != sha or rel in log.registry.deleted:
            log.mint(root, rel, sha, call_id, note="recorded_after_the_fact")

    with tempfile.NamedTemporaryFile("w", suffix=".reads", delete=False) as reads_file:
        reads_path = Path(reads_file.name)
    env = dict(os.environ)
    env["PARSE_READ_LOG"] = str(reads_path)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(HOOK_DIR), env.get("PYTHONPATH")]))
    env["PATH"] = os.pathsep.join([str(Path(sys.executable).parent), env.get("PATH", "")])
    proc = subprocess.run(command, shell=True, cwd=root, env=env, capture_output=True,
                          text=True, timeout=timeout)
    after = snapshot(root)
    raw_reads = reads_path.read_text().splitlines() if reads_path.exists() else []
    reads_path.unlink(missing_ok=True)

    written = sorted(rel for rel, sha in after.items() if before.get(rel) != sha)
    deleted = sorted(rel for rel in before if rel not in after)

    # Inputs: named on the command line or read by the process (audit hook); existing
    # before the call and neither written nor deleted by it (precision over recall).
    evidence: dict[str, str] = {}
    for raw in command_paths(command):
        rel = _inside(root, raw)
        if rel and rel in before:
            evidence.setdefault(rel, "command-line")
    for raw in raw_reads:
        rel = _inside(root, raw)
        if rel and rel in before:
            evidence.setdefault(rel, "audit-hook")
    used = [_edge(v, "used", evidence[rel]) for rel in sorted(evidence)
            if rel not in written and rel not in deleted and (v := log.registry.latest(rel))]

    generated = [_edge(log.mint(root, rel, after[rel], call_id), "generated", "snapshot-diff")
                 for rel in written]
    for rel in deleted:
        last = log.registry.latest(rel)
        log.emit("artifact.deleted",
                 {"artifact_id": last.artifact_id if last else "", "path": rel,
                  "last_version": last.version if last else None, "call_id": call_id},
                 f"Artifact {rel} deleted.")

    passed = check(proc.stdout) if check else None
    script = next((e for e in used if e["path"].endswith(SCRIPT_SUFFIXES)), None)
    payload = {
        "call_id": call_id,
        "session_id": log.session_id,
        "kind": "ordinary",
        "status": "success" if proc.returncode == 0 else "failed",
        "started_at": started.isoformat(),
        "ended_at": log.clock().isoformat(),
        "annotation": intent,
        "instrument": {
            "tool": tool,
            "cmd": command,
            "script_artifact_id": script["artifact_id"] if script else "",
            "script_version": script["version"] if script else None,
            "script_hash": script["sha256"] if script else "",
        },
        "used": used,
        "generated": generated,
        "deleted": deleted,
        "outcome": {
            "exit_code": proc.returncode,
            "stdout_tail": proc.stdout[-2000:],
            "stderr_tail": proc.stderr[-2000:],
            "check": {"name": check_name, "passed": passed} if check else None,
        },
    }
    log.emit("artifact.transform.recorded", payload,
             f"Transform {tool} recorded ({len(used)} used, {len(generated)} generated).")
    return TrackedRun(call_id, proc.returncode, proc.stdout, proc.stderr, used, generated,
                      deleted, passed)
