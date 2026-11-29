# Parse: provenance-aware retrieval for scientific exploration

When an agent works on a science task it leaves many versions of scripts, plots and data.
Later versions overwrite earlier ones, and sometimes the earlier one is the one worth
building on: the filter that worked before a refactor broke it, the analysis that was
deleted, the plot made before the data changed. Text search cannot tell these versions
apart; only the history of what was run, on what, and whether it worked can. Parse
records that history and ranks with it, and gives it to agents as tools.

## Results

**1. Agents today leave almost no lineage.** In 35 real CLIO sessions on this machine,
2,692 tool calls were recorded, but only 10 (0.4%) name any file they read or wrote, and
none of the 36 shell / code calls do. CLIO links a shell call to its inputs only if they
are already registered artifacts, and never registers what a shell call writes.
Parse's tracked runs record inputs, outputs and deletions for 100% of the same kind of
calls ([`results/capture_audit.png`](results/capture_audit.png)).

**2. Lineage finds the right version where similarity cannot.** On a 36-step history
with planted truth (a working band-pass analysis, a refactor that breaks it, deleted and
abandoned work, a data change), 50 questions, answers committed before any retriever ran,
test half shown (23 questions):

| Retriever | Right answer first | In top 3 |
|---|---|---|
| keyword (BM25), what CLIO has | 9% | 39% |
| dense similarity, all versions | 13% | 43% |
| dense, newest versions only | 9% | 22% |
| dense + recency preference | 13% | 39% |
| dense + run logs pasted as text | 13% | 43% |
| dense + cross-encoder re-rank (standard RAG) | 30% | 70% |
| **Parse** (similarity + lineage, question kind read by a zero-shot model) | **43%** | **61%** |
| **Parse, question kind given** (what an agent does by choosing a tool) | **52%** | **78%** |

Breakdown by question kind, confidence intervals, signal removal and every miss:
[`results/tables.md`](results/tables.md), [`results/misses.md`](results/misses.md),
[`results/by_type.png`](results/by_type.png). With 23 test questions the intervals are
wide (Parse 22-65%, best baseline 13-52%); treat this as a first result, not a proof.

**3. In use.** Given the tools, an agent asks `last_working_version("analyze.py")`, gets
v3 (three passing runs; v4-v6 failed after the refactor), restores it, and reruns it on
the new recording: 30.00 Hz, where the newest version reports the 60 Hz mains hum.

## How it works

```
agent tool call ──> run_tracked: hash workspace before/after + Python read hook
                         │   (inputs, outputs, deletions, exit code, check result)
                         v
        CLIO-format events (clio.semantic_event.v1) + content store
                         v
history graph: version nodes; next-version / derived-from / restored-from edges
                         v
lineage signals: replaced, abandoned, built upon, stale input, worked, last that worked
                         v
ranking: dense similarity over ALL versions -> re-rank by signals for the question kind
                         v
MCP tools: find_prior_work, last_working_version, lineage_of, what_changed,
           restore_version, run_tracked
```

| File | What it does |
|---|---|
| `parse/capture.py` | tracked runs; writes CLIO events (closes the shell gap) |
| `parse/_hook/sitecustomize.py` | logs files a Python process opens for reading |
| `parse/load_history.py` | event log -> history graph |
| `parse/lineage_signals.py` | the six signals |
| `parse/retrievers.py` | six baselines and Parse behind one interface |
| `parse/evaluate.py` | dev/test split, scores, bootstrap CIs, signal removal, misses |
| `parse/audit_clio.py` | lineage coverage of real CLIO sessions vs tracked runs |
| `parse/mcp_server.py` | Parse as agent tools |
| `histories/scripted/` | generator, events, content store, planted truth, questions |

## Reproduce

```
uv sync
uv run pytest                      # capture tests
uv run python make_report.py       # regenerate history, audit, tables, figures
```

Models are local (`all-MiniLM-L6-v2`, `bge-reranker-base`, `bart-large-mnli`, from the
Hugging Face cache). Fixed seeds and a fake clock: regenerating gives identical events.

## Use the tools from an agent

Open this folder in Claude Code; `.mcp.json` starts the `parse` server, which works on
a copy of the scripted history in `demo_run/` (delete it to start over). Try: *"The
analysis now reports 60 Hz. Find the last version that worked, restore it and rerun it
on data.h5."* Any MCP client, CLIO included, can add the same server.

## Limits

- The benchmark history is scripted, though every step was a real run captured by
  `run_tracked`. Real agent sessions are the next test.
- 50 questions, written by the author; small numbers, wide intervals.
- One change was made after the first run, motivated by dev misses and applied to every
  retriever: each file's text names its kind ("Python script", "plot image"). First-run
  numbers: Parse 39%, best baseline 30% (`results/first_run_tables.md`).
- The read hook sees Python only; reads inside other programs count only when the file
  is named on the command line. Files outside the workspace are not tracked.
- Proposed upstream fix for CLIO: mint shell / `run_code` outputs and inputs at
  `observe_tool_transform` (`clio_agent/gact/artifacts/transforms.py`).
