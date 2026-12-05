# PARSE: Provenance-Aware Retrieval for Scientific Exploration

AI agents doing science save many versions of their scripts, plots and data. When
something breaks, the version worth going back to is often an older one that looks
almost the same as the broken one. PARSE records what every command an agent runs reads,
writes and deletes, and whether it passed a check, then uses that history to find the
right version.

**[Paper (PDF)](docs/report/parse_report.pdf)** · **[Slides (PDF)](docs/slides/parse.pdf)**

![PARSE finds the last version that worked](docs/figures/example.png)

## How it works

![The PARSE pipeline](docs/figures/pipeline.png)

1. **Record:** every command runs through a wrapper that notes the files it read, wrote
   and deleted, and its pass/fail result, in [CLIO](https://github.com/iowarp/clio-agent)'s
   provenance format.
2. **Connect:** the records form a family tree of versions.
3. **Tag:** each version gets labels such as *worked*, *replaced* or *abandoned*.
4. **Rank:** `score = text match + weight × history points`, where the points depend on
   the question ("which version last worked?", "what did we delete?").

Agents use it through six MCP tools: `run_tracked`, `find_prior_work`,
`last_working_version`, `what_changed`, `lineage_of`, `restore_version`.

## Results

![Results on three benchmarks](docs/figures/results.png)

| Test | Judge | PARSE | Best other | Random |
|---|---|---|---|---|
| Scripted history (23 questions) | us, answers fixed first | **52%** | 30% | – |
| [LongMemEval](https://github.com/xiaowu0162/LongMemEval) (470 questions) | its authors | 86.4% | **90.2%** | – |
| [SWE-rebench](https://huggingface.co/datasets/nebius/SWE-rebench-openhands-trajectories), 100 unseen bugs | hidden tests | **46%** | 10% | 6.6% |

PARSE finds the right version when the history records what worked, and matches plain
search when there is no history. On real bugs it finds the actual fix, but cannot yet
tell which of several attempts passed: the agents' own tests pass as often for wrong
fixes as for right ones. Details are in the paper.

## Reproduce

```bash
uv sync
scripts/download_data.sh      # public datasets too large for the repo (about 2.3 GB)
scripts/reproduce_all.sh      # reruns every experiment, then diffs against results/
```

**[EXPERIMENTS.md](EXPERIMENTS.md)** lists each experiment, its command, where its
questions and answers are, and where its results land. To give an agent the tools, open
this folder in Claude Code: `.mcp.json` starts the server on a copy of the scripted
history.

## Layout

| Path | Contents |
|---|---|
| `parse/` | recorder, history graph, tags, ranking, MCP server, published baselines, evaluations |
| `histories/` | scripted history and SWE-rebench histories (with the fixed protocol) |
| `results/` | tables, scores and every miss for each benchmark |
| `scripts/` | dataset download and full reproduction |
| `docs/` | paper and slides (PDF) |

## Credits

PARSE is built on [CLIO](https://github.com/iowarp/clio-agent), the AI workspace for
scientific data from the IOWarp project (Gnosis Research Center, Illinois Institute of
Technology; BSD 3-Clause). It uses CLIO's provenance format but includes none of its code,
and is not endorsed by its authors. SWE-rebench data: Nebius, CC BY 4.0. LongMemEval
scoring code: Di Wu, MIT. Details and license texts:
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
