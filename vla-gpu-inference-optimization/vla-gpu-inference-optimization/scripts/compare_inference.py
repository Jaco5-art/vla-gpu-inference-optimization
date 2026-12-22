#!/usr/bin/env python3
"""Compare ONNX vs PyTorch on exactly matched deterministic numerical inputs.

Each backend runs in a separate process to avoid loading both models into 6 GB.
"""
import argparse
import subprocess
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--export", type=Path, required=True)
    ap.add_argument("--samples", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output-dir", type=Path, default=Path("results/local/backend_parity"))
    ap.add_argument("--amp", action="store_true")
    args = ap.parse_args()
    scripts = Path(__file__).parent
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for backend in ("onnx", "pytorch"):
        command = [sys.executable, str(scripts / "model_inference.py"),
                   "--backend", backend, "--export", str(args.export),
                   "--samples", str(args.samples), "--seed", str(args.seed),
                   "--output", str(args.output_dir / f"{backend}.npz")]
        if args.amp and backend == "pytorch":
            command.append("--amp")
        subprocess.run(command, check=True)
    subprocess.run([sys.executable, str(scripts / "numerical_parity.py"),
                    "--reference", str(args.output_dir / "pytorch.npz"),
                    "--candidate", str(args.output_dir / "onnx.npz"),
                    "--output", str(args.output_dir / "summary.json")], check=True)

if __name__ == "__main__":
    main()
