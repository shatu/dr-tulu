#!/usr/bin/env python3
"""Aggregate per-task DR-Tulu eval results into a flat metrics.json.

Beaker renders a metrics.json found at the root of a task's result dataset
(/output/metrics.json) in its UI, as a flat map of metric name -> number.

This scans a directory for `*_eval_results.json` files (written by
scripts/evaluate.py) and emits one flat JSON object, e.g.:

    {
      "simpleqa/score": 0.6,
      "simpleqa/is_correct": 0.6,
      "simpleqa/num_examples": 10,
      "average_score": 0.6,
      "score": 0.6            # convenience, only when there is a single task
    }

Usage:
    python aggregate_metrics.py <results_dir> <output_metrics_json>
"""
import glob
import json
import os
import sys

SUFFIX = "_eval_results.json"


def main() -> int:
    if len(sys.argv) != 3:
        print(f"usage: {sys.argv[0]} <results_dir> <output_metrics_json>", file=sys.stderr)
        return 2
    results_dir, out_path = sys.argv[1], sys.argv[2]

    metrics: dict[str, float] = {}
    scores: list[float] = []

    for path in sorted(glob.glob(os.path.join(results_dir, f"*{SUFFIX}"))):
        task = os.path.basename(path)[: -len(SUFFIX)]
        try:
            with open(path) as f:
                data = json.load(f)
        except Exception as e:  # noqa: BLE001 - never let one bad file break aggregation
            print(f"!!! skipping {path}: {e}", file=sys.stderr)
            continue

        score = data.get("score")
        if isinstance(score, (int, float)) and not isinstance(score, bool):
            metrics[f"{task}/score"] = score
            scores.append(score)

        sub = data.get("metrics")
        if isinstance(sub, dict):
            for k, v in sub.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    metrics[f"{task}/{k}"] = v

        n = data.get("num_examples")
        if isinstance(n, (int, float)) and not isinstance(n, bool):
            metrics[f"{task}/num_examples"] = n

    if scores:
        metrics["average_score"] = sum(scores) / len(scores)
        if len(scores) == 1:
            metrics["score"] = scores[0]

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Wrote {out_path} with {len(metrics)} metrics from {len(scores)} task(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
