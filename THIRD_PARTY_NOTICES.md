# Credits and third-party notices

## CLIO (IOWarp)

PARSE is built on [CLIO](https://github.com/iowarp/clio-agent), the AI workspace for
scientific data from the IOWarp project at the Gnosis Research Center, Illinois Institute
of Technology. PARSE writes CLIO's provenance event format (`clio.semantic_event.v1`),
reads CLIO session logs for the capture audit, and is designed to add to CLIO. Its
analysis of CLIO's behaviour (shell provenance, artifact lookup) comes from reading CLIO's
source.

This repository contains no CLIO source code. CLIO is distributed under the BSD 3-Clause
License, Copyright (c) 2024-2025, Illinois Institute of Technology, Gnosis Research
Center. PARSE is an independent project and is not endorsed by the CLIO or IOWarp authors.

## SWE-rebench agent runs (Nebius), CC-BY-4.0

`histories/swe_rebench/` contains data derived from
[nebius/SWE-rebench-openhands-trajectories](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories)
(Badertdinov et al., "SWE-rebench", NeurIPS 2025), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Changes: we selected 200 issues, converted each run's tool log into CLIO-format events
(file edits as versions, shell commands as runs), and wrote questions whose answers come
from the dataset's `resolved` and `model_patch` fields (`histories/swe_rebench/build.py`).

## LongMemEval, MIT License

`parse/evaluate_longmemeval.py` contains the retrieval metrics (`dcg`, `ndcg`,
`evaluate_retrieval`) adapted from
[LongMemEval](https://github.com/xiaowu0162/LongMemEval) (`src/retrieval/eval_utils.py`).
The dataset itself is downloaded, not included.

```
MIT License

Copyright (c) 2024 Di Wu

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Other work used

- The six comparison methods in `parse/sota.py` are our re-implementations from the
  papers (Generative Agents, HippoRAG 2, Mem0, Yousuf et al., Ives et al.); no code from
  their repositories is included. Full citations are in the paper.
- The slides (`docs/slides/parse.pdf`) show figures from PROV-AGENT (Souza et al., IEEE
  eScience 2025) and HippoRAG 2 (Gutiérrez et al., ICML 2025), credited on the slide.
- Models used at run time, not included: all-MiniLM-L6-v2 (Apache-2.0),
  bge-reranker-base (MIT), bart-large-mnli (MIT), qwen2.5:7b-instruct (Apache-2.0). The
  importance ratings qwen2.5 produced are cached in `results/`.
