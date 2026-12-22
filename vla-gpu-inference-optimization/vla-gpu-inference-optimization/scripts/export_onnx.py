#!/usr/bin/env python3
"""Export a static-width SmolVLA action sampler to ONNX (Tether 0.12 path)."""
import argparse
import json
from pathlib import Path
from vla_gpu_bench.core import MODEL_ID
from vla_gpu_bench.exporter import export_model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default=MODEL_ID)
    p.add_argument("--width", type=int, choices=[16, 24, 32], default=16)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    output = args.output or Path("exports") / f"smolvla_libero_lang{args.width}"
    print(json.dumps(export_model(model_id=args.model, width=args.width,
                                  output=output, steps=args.steps), indent=2))

if __name__ == "__main__":
    main()
