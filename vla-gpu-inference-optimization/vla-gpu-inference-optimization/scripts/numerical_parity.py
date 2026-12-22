#!/usr/bin/env python3
"""Compare paired action tensors from PyTorch and ONNX numerical checks."""
import argparse
import json
from pathlib import Path
import numpy as np
from vla_gpu_bench.core import compare_arrays, save_json


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--reference", required=True, type=Path)
    ap.add_argument("--candidate", required=True, type=Path)
    ap.add_argument("--output", type=Path, default=Path("results/local/parity.json"))
    ap.add_argument("--atol", type=float, default=1e-2)
    ap.add_argument("--rtol", type=float, default=1e-2)
    args = ap.parse_args()
    with np.load(args.reference, allow_pickle=False) as f:
        ref = f["actions"]
    with np.load(args.candidate, allow_pickle=False) as f:
        cand = f["actions"]
    summary = compare_arrays(ref, cand)
    summary.update({"reference_path": str(args.reference), "candidate_path": str(args.candidate),
                    "atol": args.atol, "rtol": args.rtol,
                    "allclose": bool(np.allclose(ref, cand, atol=args.atol, rtol=args.rtol))})
    save_json(args.output, summary)
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
