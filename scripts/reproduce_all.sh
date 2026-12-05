#!/usr/bin/env bash
# Rerun every experiment in the paper. Results are written to results/; compare with the
# committed files using `git diff --stat results/`.
#
# Needs: uv; the datasets from scripts/download_data.sh (for steps 3 and 6); a local CLIO
# install (step 1 only). Models download from Hugging Face on first use. The Generative
# Agents importance ratings are cached in results/; a cache miss calls a local Ollama
# model (qwen2.5:7b-instruct).
set -euo pipefail
cd "$(dirname "$0")/.."

# 1. CLIO capture audit (reads your own CLIO sessions; skip if CLIO is not installed)
uv run python -m parse.audit_clio || echo "skipped: no local CLIO sessions"

# 2. Scripted history: regenerate it (36 real runs), then score all 14 methods
uv run python -m histories.scripted.generate
uv run python -m parse.evaluate

# 3. SWE-rebench histories and questions, rebuilt from the dataset. The question files'
#    sha256 must match histories/swe_rebench/PROTOCOL.md.
uv run --with pyarrow python -m histories.swe_rebench.build data/trajectories.parquet 100 0
uv run --with pyarrow python -m histories.swe_rebench.build data/trajectories.parquet 100 1 _heldout
shasum -a 256 histories/swe_rebench/questions.json histories/swe_rebench/questions_heldout.json

# 4. SWE-rebench round 1 (first 100 bugs, dev/test halves, round-1 settings)
uv run python -m parse.evaluate_swe

# 5. SWE-rebench round 2 (tuned on the first 100 bugs, tested on 100 unseen bugs)
uv run python -m parse.evaluate_swe _heldout

# 6. LongMemEval-S with the official metrics
uv run python -m parse.evaluate_longmemeval data/longmemeval_s_cleaned.json

git diff --stat results/ histories/
