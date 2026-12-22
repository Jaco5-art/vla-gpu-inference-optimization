#!/usr/bin/env python3
"""Run controlled width 16 / 24 / 32 export, CUDA benchmark and LIBERO eval."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def commands(root: Path, width: int, *, episodes: int, seed: int) -> list[list[str]]:
    scripts = root / "scripts"
    export = root / "exports" / f"smolvla_libero_lang{width}"
    dest = root / "results" / "local" / f"width{width}"
    cmds = [[sys.executable, str(scripts / "export_onnx.py"), "--width", str(width), "--output", str(export)],
            [sys.executable, str(scripts / "inspect_graph.py"), "--export", str(export),
             "--output", str(dest / "graph.json")],
            [sys.executable, str(scripts / "gpu_benchmark.py"), "--export", str(export),
             "--output", str(dest / "latency.json"), "--seed", str(seed)]]
    for suite in ("libero_spatial", "libero_object"):
        cmds.append([sys.executable, str(scripts / "evaluate_libero.py"), "--backend", "onnx",
                     "--suite", suite, "--export", str(export),
                     "--episodes", str(episodes), "--seed", str(seed),
                     "--output", str(dest / suite)])
    return cmds


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--widths", type=int, nargs="+", choices=[16, 24, 32], default=[16, 24, 32])
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--stage", choices=["all", "export", "benchmark", "eval"], default="all",
                    help="Choose stage so export/benchmark and LIBERO eval can use separate Conda environments")
    ap.add_argument("--skip-export", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    for width in args.widths:
        for idx, cmd in enumerate(commands(root, width, episodes=args.episodes, seed=args.seed)):
            stage = "export" if idx == 0 else "benchmark" if idx in (1, 2) else "eval"
            if args.stage != "all" and args.stage != stage:
                continue
            if args.skip_export and idx == 0 or args.skip_eval and idx >= 3:
                continue
            if args.dry_run:
                print(" ".join(cmd))
            else:
                subprocess.run(cmd, check=True)

if __name__ == "__main__":
    main()
