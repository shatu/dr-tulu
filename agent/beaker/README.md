# Running DR-Tulu evaluations on Beaker

This directory packages the DR-Tulu agent evaluation (the `generate-dataset` +
`evaluate.py` flow from [`../evaluation/README.md`](../evaluation/README.md)) as
a self-contained **Beaker batch job** — no `mason.py`, no interactive session.

A single 2-GPU job brings up everything the eval needs and runs it end to end:

```
GPU 0  ->  vLLM search agent  (rl-research/DR-Tulu-8B)  :30001
GPU 1  ->  vLLM browse agent  (Qwen/Qwen3-8B)           :30002
(CPU)  ->  MCP tool backend   (serper / s2 / jina)      :8000
        -> for each task: generate-dataset -> evaluate.py -> /output
```

## Files

| File | Role |
|------|------|
| [`../Dockerfile.eval`](../Dockerfile.eval) | Image that bakes the validated env (Python 3.10, `dr-agent[vllm]`, pinned `vllm==0.19.1` / `torch==2.10.0+cu128`, clean `litellm`, `python3.10-dev` headers). |
| `build_image.sh` | Build the image and push it to Beaker (`<user>/dr-tulu-eval-latest` + a git-hash tag). |
| `eval_job.yaml` | The **config** — a concrete, self-contained Beaker **v2 experiment spec**. Edit values here directly (tasks, num_examples, cluster, image, secrets, ...). |
| `submit_eval.sh` | Thin wrapper around `beaker experiment create eval_job.yaml`. |
| `run_eval.sh` | Runs **inside** the container: launches the 3 services, waits for health, loops the benchmarks, writes results to `/output`. |

## One-time setup

1. **Beaker secrets** must exist in your workspace (defaults assume names
   `<user>_SERPER_API_KEY`, `<user>_S2_API_KEY`, `<user>_JINA_API_KEY`,
   `<user>_OPENAI_API_KEY` — same convention as the DR-Tulu RL scripts):

   ```bash
   beaker secret write -w ai2/general-tool-use ${USER}_SERPER_API_KEY  "$SERPER_API_KEY"
   beaker secret write -w ai2/general-tool-use ${USER}_S2_API_KEY      "$S2_API_KEY"
   beaker secret write -w ai2/general-tool-use ${USER}_JINA_API_KEY    "$JINA_API_KEY"
   beaker secret write -w ai2/general-tool-use ${USER}_OPENAI_API_KEY  "$OPENAI_API_KEY"
   ```

2. **Build & push the image** (from the `agent/` directory):

   ```bash
   ./beaker/build_image.sh
   ```

## Launching evals

Edit `beaker/eval_job.yaml` to set what you want, then:

```bash
./beaker/submit_eval.sh
# equivalently:
beaker experiment create beaker/eval_job.yaml -w ai2/general-tool-use
```

Common edits in `eval_job.yaml`:
- `TASKS` envVar — space-separated benchmarks, e.g.
  `"healthbench research_qa genetic_diseases simpleqa 2wiki webwalker"`.
- `NUM_EXAMPLES` envVar — an integer (smoke test) or `final_run` (full benchmark).
- `constraints.cluster` — e.g. `ai2/saturn` or `ai2/jupiter`.
- `image.beaker` — pin to a git-hash tag instead of `-latest` for reproducibility.

Results land in the task's Beaker **result dataset** under `/output`:
`/output/eval_output/<task>.jsonl` (predictions),
`/output/eval_output/<task>_eval_results.json` (scores), and
`/output/logs/` (vLLM + MCP logs). The job's final log prints a score summary.

## Config reference (`eval_job.yaml`)

| Field | Where | Notes |
|-------|-------|-------|
| `TASKS` | envVar | Space-separated benchmark list. |
| `NUM_EXAMPLES` | envVar | Integer, or `final_run` for the full benchmark. |
| `MAX_CONCURRENT` | envVar | Concurrency + batch size. |
| `SEARCH_MODEL` | envVar | Model under test (GPU 0). |
| `BROWSE_MODEL` | envVar | Browse/reader agent (GPU 1). |
| `CONFIG_OVERRIDES` | envVar | Passed to `generate-dataset`. |
| `HF_HOME` | envVar | On the weka mount, so model downloads persist across runs. |
| `*_API_KEY` | envVar `secret:` | Beaker secret names (default `shashankg_*`). |
| `image.beaker` | task | `<user>/dr-tulu-eval-latest` or a git-hash tag. |
| `constraints.cluster` | task | e.g. `ai2/saturn`, `ai2/jupiter`. |
| `budget` | top-level | e.g. `ai2/oe-omai`. |
| `resources.gpuCount` | task | `2` (search + browse agents). |
| `context.priority` / `preemptible` | task | scheduling. |
| `datasets[].source.weka` | task | weka fileset mounted for the HF cache. |

## Notes

- **Judge keys**: most benchmarks score with `OPENAI_API_KEY`.
  `deep_research_bench` needs `GEMINI_API_KEY` and `sqa_cs_v2` needs
  `GOOGLE_API_KEY` — add those secrets and uncomment the corresponding
  `envVars` block in `eval_job.yaml` before running those tasks.
- **Why the version pins?** The Ai2 cluster driver is CUDA 12.8; the latest
  vLLM (0.22) pulls `torch 2.11`/CUDA 13 and fails to init CUDA. `vllm==0.19.1`
  + `torch==2.10.0+cu128` is the matching stack. `crawl4ai` also drags in a
  broken `unclecode-litellm` fork, so the image reinstalls a clean `litellm`.
- **GPUs**: both models are 8B; 2× any ≥40 GB GPU (L40S, H100, …) is plenty.
