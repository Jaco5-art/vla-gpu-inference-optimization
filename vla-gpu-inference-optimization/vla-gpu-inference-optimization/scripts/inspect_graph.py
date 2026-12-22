#!/usr/bin/env python3
"""Audit ONNX graph, datatype distribution, quantization ops and file identity."""
import argparse
import json
from pathlib import Path
from vla_gpu_bench.graph_audit import inspect_onnx
from vla_gpu_bench.core import save_json


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--export", type=Path, required=True)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    summary = inspect_onnx(args.export / "model.onnx")
    if args.output:
        save_json(args.output, summary)
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
