# Experiments: how to reproduce every result

Every number in the paper and slides comes from the commands below. All questions, right
answers, recorded histories and results are in this repository, except two public
datasets that are too large to store (downloaded by `scripts/download_data.sh`).

```bash
uv sync
scripts/download_data.sh      # about 2.3 GB, only for SWE-rebench rebuild and LongMemEval
scripts/reproduce_all.sh      # reruns everything; then: git diff --stat results/
```

## The experiments

| # | Experiment | Command | Results | Headline |
|---|---|---|---|---|
| 1 | CLIO capture audit | `uv run python -m parse.audit_clio` | `results/capture_audit.*` | 0 of 36 shell calls recorded |
| 2 | Scripted history, 14 methods | `uv run python -m parse.evaluate` | `results/tables.md` | PARSE 52%, next best 30% |
| 3 | SWE-rebench, round 1 | `uv run python -m parse.evaluate_swe` | `results/swe_rebench/` | PARSE 4%, best 16% |
| 4 | SWE-rebench, 100 unseen bugs | `uv run python -m parse.evaluate_swe _heldout` | `results/swe_rebench_heldout/` | PARSE 46%, best 10% |
| 5 | LongMemEval-S | `uv run python -m parse.evaluate_longmemeval data/longmemeval_s_cleaned.json` | `results/longmemeval/` | PARSE 86.4%, best 90.2% |

Each results folder holds `tables.md` (the tables in the paper), `scores.json` (every
score, confidence interval and tuned setting) and, where there are misses, `misses.md`
(every question a method got wrong, with what it ranked first).

## Where the questions and answers are

| Benchmark | Questions and right answers | Recorded history | Who set the answers |
|---|---|---|---|
| Scripted | `histories/scripted/questions.json` (50 questions, 6 kinds) | `histories/scripted/events.jsonl`, every version in `cas/`, planted facts in `truth.json` | us, committed before any method ran |
| SWE-rebench | `histories/swe_rebench/questions.json` (100 bugs) and `questions_heldout.json` (100 unseen bugs) | one folder per bug in `issues/` and `issues_heldout/` | the dataset's hidden tests (`resolved` and `model_patch`) |
| LongMemEval | the dataset's own questions and answer sessions | the dataset's chat sessions | the dataset's authors |
| CLIO audit | not a question set | your own CLIO sessions (private; only the counts are stored) | not applicable |

`histories/swe_rebench/PROTOCOL.md` was written before any method ran. It records the
SHA-256 of both question files, the settings, and one dated amendment. Rebuilding the
histories from the dataset (`histories/swe_rebench/build.py`, run by
`reproduce_all.sh`) must give the same hashes.

## Settings that matter

- **Tuning:** only on development data. Scripted: even-numbered questions of each kind.
  SWE-rebench round 1: even-numbered bugs. Round 2: all 100 first-round bugs, tested
  once on the 100 unseen bugs.
- **Round 1 vs round 2:** `evaluate_swe` with no argument reproduces round 1 as first run:
  PARSE asked the "last working" kind and reordering the 10 most similar files, the
  question-kind model choosing among the original six kinds, and the metadata header
  without the "existed before the session" fact. Round 2 adds the "fix" kind, that fact
  and the tuned pool size.
- **Models:** `all-MiniLM-L6-v2` (search), `bge-reranker-base` (cross-encoder),
  `bart-large-mnli` (question kind), all downloaded from Hugging Face on first use.
  Generative Agents' importance ratings came from a local `qwen2.5:7b-instruct` (Ollama);
  every answer is cached in `results/*importance_cache*.json`, so reruns need no LLM.
- **Determinism:** the scripted history uses fixed seeds and a fake clock, so it
  regenerates identically. SWE-rebench issues are chosen with a fixed seed.

## Verification

On 2026-12-04 the full pipeline was rerun from a clean checkout of this repository
(steps 2 to 6 of `reproduce_all.sh`, about 15 minutes on an M3 Pro laptop):

- both question files rebuilt from the dataset with the SHA-256 recorded in
  `PROTOCOL.md`, and every SWE-rebench history rebuilt byte for byte;
- the scripted history regenerated identically;
- every score in `results/` came out the same (round 1 only prints its tuned setting in
  full: weight 2.0 and the 10 most similar files).

The CLIO audit was not rerun, because it reads the live CLIO sessions on the machine.

## Known limits

- The six published methods are our re-implementations of the papers' scoring rules
  (`parse/sota.py` lists every change).
- SWE-rebench logs hold each edit, not whole files, so a version's content is its edit.
- The CLIO audit reads the sessions on the machine where it runs, so its counts will
  differ on another machine.
