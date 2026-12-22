#!/usr/bin/env python3
"""Paired 300-episode LIBERO validation using one shared LeRobot eval harness.

Both backends use the same checkpoint, env wrapper, task IDs, start seed,
steps and pre/postprocessing. Backends run sequentially for 6 GB VRAM.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from vla_gpu_bench.core import save_json


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--export", type=Path, default=Path("exports/smolvla_libero_lang16"))
    ap.add_argument("--suite", choices=["libero_spatial", "libero_object"], required=True)
    ap.add_argument("--episodes", type=int, default=30, help="Episodes per task, default 10×30=300/suite")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--task-ids", default="", help="Comma-separated task indices, e.g. 0,1")
    ap.add_argument("--output-dir", type=Path, default=Path("results/local/paired"))
    args = ap.parse_args()
    if args.episodes < 1:
        ap.error("--episodes must be positive")
    task_ids = [int(v) for v in args.task_ids.split(",")] if args.task_ids else None
    from vla_gpu_bench.libero_eval import evaluate_shared
    reports = {}
    for backend in ("pytorch", "onnx"):
        reports[backend] = evaluate_shared(
            backend=backend, export=args.export if backend == "onnx" else None,
            suite=args.suite, n_episodes=args.episodes, seed=args.seed,
            output=args.output_dir / backend / args.suite, task_ids=task_ids,
        )
    report = {"protocol": "shared_le_robot_harness", "suite": args.suite,
              "seed": args.seed, "episodes_per_task": args.episodes,
              "results": reports,
              "spatial_or_object_delta_percentage_points":
                  reports["onnx"]["pc_success"] - reports["pytorch"]["pc_success"]}
    save_json(args.output_dir / f"{args.suite}_paired_summary.json", report)
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
