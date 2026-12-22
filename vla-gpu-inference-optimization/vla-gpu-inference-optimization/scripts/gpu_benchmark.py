#!/usr/bin/env python3
"""Batch-1 synchronous ONNX Runtime CUDA Execution Provider latency benchmark."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from vla_gpu_bench.core import latency_stats, save_json
from vla_gpu_bench.ort_backend import session_from_export, input_signature, seeded_feeds, process_gpu_memory_mb


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--export", type=Path, required=True)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--iterations", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", type=Path, default=Path("results/local/gpu_benchmark.json"))
    args = ap.parse_args()
    if args.iterations < 1 or args.warmup < 0:
        ap.error("iterations must be positive and warmup nonnegative")
    session = session_from_export(str(args.export))
    feeds = seeded_feeds(input_signature(session), args.seed, masked_third_camera=False)
    for _ in range(args.warmup):
        session.run(None, feeds)
    times = []
    for _ in range(args.iterations):
        start = time.perf_counter()
        session.run(None, feeds)
        times.append((time.perf_counter() - start) * 1000)
    lang_len = feeds["lang_tokens"].shape[1]
    result = {"backend": "ONNX Runtime CUDAExecutionProvider", "timing": "synchronous host wall-clock Session.run", "batch_size": 1,
              "export": str(args.export), "static_language_width": lang_len,
              "warmup": args.warmup, "iterations": args.iterations,
              "seed": args.seed, "gpu_process_memory_mb": process_gpu_memory_mb(),
              **latency_stats(times)}
    save_json(args.output, result)
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
