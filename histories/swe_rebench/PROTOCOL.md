# SWE-rebench benchmark protocol (fixed before any method was run)

Written 2026-11-30, before running any retriever on these questions.
`questions.json` sha256: `2ae41187f53ea3a35cf836fa3953b0f75d639bccee886b174507cd278f49a35d`

## Data
- Source: `nebius/SWE-rebench-openhands-trajectories` (CC-BY-4.0), OpenHands agents
  fixing real GitHub issues.
- Issues: those where some submitted runs were resolved and some were not, by the
  dataset's hidden tests. Shuffled with seed 0; the first 100 for which a resolved run's
  patched file appears in its edit log were kept.
- One history per issue holds all its runs (on average 9.6 runs, 111 file versions).
  How the logs become events is in `build.py`.

## Question and answer
- One question per issue: "the code change that fixes this issue: <issue text>".
- Right answers: the final versions of the existing files changed in the `model_patch`
  of each run the dataset marks `resolved`. Both are dataset labels; no rule of ours
  decides what is right.
- Nothing the methods see contains the hidden tests or the `resolved` flag. They see the
  edits and the agents' own command runs (pytest exit codes).
- Floor: a random version is right 6.4% of the time.

## Methods and settings
- Ours: keyword (BM25), dense (all-MiniLM-L6-v2), dense newest only, dense + recency,
  dense + cross-encoder (bge-reranker-base), dense + run logs as text.
- From papers (`parse/sota.py`): metadata as text, prefix, and unified embedding
  (Yousuf et al., ECIR 2026); recency + importance + relevance (Park et al., UIST 2023),
  importance rated by a local qwen2.5:7b-instruct; dense-seeded PageRank, damping 0.5
  (HippoRAG 2, ICML 2025) on the provenance graph instead of an LLM-built fact graph;
  dense + provenance PageRank (Ives et al., TaPP 2012); update-and-delete store (Mem0,
  ECAI 2025) with the update rule taken from the log instead of an LLM.
- Parse: unchanged except the `worked` signal now counts runs that used a code file, not
  only the script named (made before this protocol; scripted results unchanged).
  Question kind given = `last_working` (a version that worked), decided now. Also run
  with the zero-shot question-kind model.
- Split: issues alternate dev / test. Knobs tuned on dev by MRR, then frozen: Parse
  lambda, recency beta, Ives mu (grid 0, 0.1, 0.25, 0.5, 1, 2); unified alpha (0.25,
  0.5, 0.75, 1). All other settings are the papers' defaults.
- Reported on test: right answer first, in top 3, MRR, 95% bootstrap intervals, paired
  bootstrap against the best other method, and every miss.

## Second round: improving Parse without fitting the test (fixed before any held-out run)

Written 2026-11-30 after the first round's results, before running anything on the
held-out set. `questions_heldout.json` sha256:
`c2aa119128bf249fc415b985d36ee1e09eeccdbb210075c5fa5ccacd77b48afe`

- First round outcome: Parse 4% (random 6.1%). Diagnosis on the first 100 issues (now
  development data only): the agents' own tests passed for 81% of resolved runs' final
  files and 79% of unresolved ones; the question kind model read 41/50 questions as
  "origin"; text methods ranked the agents' scratch scripts first.
- Held-out set: 100 new issues, same rules as `build.py`, seed 1, none from the first set.
- Changes to Parse, all designed on the first set:
  1. A question kind `fix` (the change that fixed a problem): prefers the live version of
     files that existed before the session; pushes down abandoned versions; small weight
     for passing / failing checks. Parse with the kind given now uses `fix`; the first
     round's `last_working` setting is also reported.
  2. A fact `existed before the session` (files recorded after the fact, i.e. the repo's
     own files). The metadata-as-text methods get the same fact in their header.
- Vanilla CLIO added: (a) CLIO's lookup, a named artifact's latest version, else an
  unranked listing; (b) Parse run on only what vanilla CLIO records (no shell runs,
  deletions or shell-made versions). The editor tool stands in for CLIO's file tools.
- Tuning: all knobs on the first 100 issues; reported on the 100 held-out issues once.
- Amendment, 05:12, still before any held-out run: Parse re-ranks only the
  10 files most similar to the question (a limit set on the scripted history, ~12 files);
  here an issue has ~80 files and on the first dev issue no right answer reached that
  pool. The pool size is now tuned on the first set together with lambda, from
  {10, 25, 50, all}.
