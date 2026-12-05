#!/usr/bin/env bash
# Download the two public datasets that are too large to keep in the repository.
#   SWE-rebench agent runs (CC-BY-4.0, about 2 GB): needed only to rebuild histories/swe_rebench
#   LongMemEval-S (MIT, about 280 MB): needed for the LongMemEval experiment
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
curl -L -C - -o data/trajectories.parquet \
  https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories/resolve/main/trajectories.parquet
curl -L -C - -o data/longmemeval_s_cleaned.json \
  https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json
ls -la data
