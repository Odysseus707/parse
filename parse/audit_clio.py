"""How much lineage do tool calls leave? Real CLIO sessions against Parse tracked runs.

Counts ``artifact.transform.recorded`` events and how many name any input or output,
per tool. Only counts are written; no session content leaves the trace files.

    uv run python -m parse.audit_clio [TRACE_DIR]
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
CLIO_TRACES = (Path.home() / "Library/Application Support/ai.iowarp.clio.desktop/workspace"
               / ".clio/agent/semantic_traces")
SCRIPTED = ROOT / "histories/scripted/events.jsonl"
SHELL_TOOLS = {"shell_bash", "bash", "run_code"}


def audit(files: list[Path]) -> dict:
    calls, linked = Counter(), Counter()
    kinds = Counter()
    for path in files:
        for line in path.read_text(errors="replace").splitlines():
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            kinds[e.get("event_type", "")] += 1
            if e.get("event_type") != "artifact.transform.recorded":
                continue
            p = e.get("payload", {})
            tool = (p.get("instrument") or {}).get("tool") or "?"
            calls[tool] += 1
            if p.get("used") or p.get("generated") or p.get("deleted"):
                linked[tool] += 1
    shell = sum(calls[t] for t in SHELL_TOOLS)
    shell_linked = sum(linked[t] for t in SHELL_TOOLS)
    return {
        "sessions": len(files),
        "transforms": sum(calls.values()),
        "with_lineage": sum(linked.values()),
        "shell_and_code_calls": shell,
        "shell_and_code_with_lineage": shell_linked,
        "versions_added": kinds["artifact.version.added"],
        "artifacts_created": kinds["artifact.created"],
        "by_tool": {t: {"calls": c, "with_lineage": linked[t]} for t, c in calls.most_common()},
    }


def main() -> None:
    trace_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else CLIO_TRACES
    RESULTS.mkdir(exist_ok=True)
    out = {"clio_real": audit(sorted(trace_dir.glob("*.jsonl"))),
           "parse_tracked": audit([SCRIPTED])}
    (RESULTS / "capture_audit.json").write_text(json.dumps(out, indent=2) + "\n")
    for name, a in out.items():
        share = a["with_lineage"] / max(a["transforms"], 1)
        shell = a["shell_and_code_with_lineage"] / max(a["shell_and_code_calls"], 1)
        print(f"{name}: {a['sessions']} sessions, {a['transforms']} tool calls, "
              f"{a['with_lineage']} with lineage ({share:.1%}); shell/code calls "
              f"{a['shell_and_code_calls']}, with lineage {shell:.0%}; versions added "
              f"{a['versions_added']}")
    plot(out)


def plot(out: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ["all tool calls", "shell / code calls"]
    clio, ours = out["clio_real"], out["parse_tracked"]
    vals = {
        f"CLIO today ({clio['sessions']} real sessions)":
            [clio["with_lineage"] / max(clio["transforms"], 1),
             clio["shell_and_code_with_lineage"] / max(clio["shell_and_code_calls"], 1)],
        "with Parse tracked runs":
            [ours["with_lineage"] / max(ours["transforms"], 1),
             ours["shell_and_code_with_lineage"] / max(ours["shell_and_code_calls"], 1)],
    }
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    for i, (name, v) in enumerate(vals.items()):
        bars = ax.bar([x + i * 0.38 for x in range(2)], v, 0.36, label=name,
                      color="#999999" if i == 0 else "#d62728")
        ax.bar_label(bars, labels=[f"{x:.1%}" for x in v], fontsize=9)
    ax.set_xticks([0.19, 1.19])
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("share recording inputs/outputs")
    ax.set_title("Lineage captured per tool call")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(RESULTS / "capture_audit.png", dpi=150)


if __name__ == "__main__":
    main()
