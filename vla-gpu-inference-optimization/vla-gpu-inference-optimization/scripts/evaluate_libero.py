#!/usr/bin/env python3
"""LIBERO Spatial/Object closed-loop evaluation (PyTorch+AMP or ONNX CUDA)."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from vla_gpu_bench.core import MODEL_ID, save_json


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", choices=["pytorch", "onnx"], required=True)
    ap.add_argument("--suite", choices=["libero_spatial", "libero_object"], required=True)
    ap.add_argument("--export", type=Path, default=Path("exports/smolvla_libero_lang16"))
    ap.add_argument("--episodes", type=int, default=10, help="Per task; 10 LIBERO tasks per suite")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--task-ids", type=str, default="", help="Comma-separated quick-test task indices")
    ap.add_argument("--output", type=Path)
    ap.add_argument("--shared-harness", action="store_true", help="Use same internal LeRobot harness for both backends")
    args = ap.parse_args()
    if args.episodes < 1:
        ap.error("--episodes must be >= 1")
    out = args.output or Path("results/local") / args.backend / args.suite
    out.mkdir(parents=True, exist_ok=True)
    if args.shared_harness:
        from vla_gpu_bench.libero_eval import evaluate_shared
        tasks = [int(x.strip()) for x in args.task_ids.split(",")] if args.task_ids else None
        result = evaluate_shared(backend=args.backend, export=args.export if args.backend == "onnx" else None,
                                 suite=args.suite, n_episodes=args.episodes, seed=args.seed,
                                 task_ids=tasks, output=out)
        print(json.dumps(result, indent=2))
        return
    if args.backend == "pytorch":
        cmd = ["lerobot-eval", f"--policy.path={MODEL_ID}",
               "--policy.load_vlm_weights=false", "--env.type=libero",
               f"--env.task={args.suite}", f"--eval.n_episodes={args.episodes}",
               "--eval.batch_size=1", "--policy.n_action_steps=1",
               "--policy.num_steps=10", "--policy.device=cuda",
               "--policy.use_amp=true", f"--output_dir={out}", f"--seed={args.seed}"]
        if args.task_ids:
            # LeRobot CLI and internal LiberoEnv task-id flags may differ by version.
            cmd.append(f"--env.task_ids=[{args.task_ids}]")
        subprocess.run(cmd, check=True)
    else:
        from vla_gpu_bench.libero_eval import evaluate_onnx
        tasks = [int(x.strip()) for x in args.task_ids.split(",")] if args.task_ids else None
        outcome = evaluate_onnx(export=args.export, suite=args.suite,
                                n_episodes=args.episodes, seed=args.seed,
                                task_ids=tasks, output=out)
        print(json.dumps(outcome, indent=2))

if __name__ == "__main__":
    main()
