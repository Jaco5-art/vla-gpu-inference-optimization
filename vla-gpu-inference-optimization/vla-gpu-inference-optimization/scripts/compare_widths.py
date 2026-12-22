#!/usr/bin/env python3
"""Summarize local exported benchmark and LIBERO evaluation JSON files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from vla_gpu_bench.core import save_json


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", type=Path, default=Path("results/local"))
    ap.add_argument("--output", type=Path, default=Path("results/local/width_summary.json"))
    args = ap.parse_args()
    rows = []
    for width in (16, 24, 32):
        base = args.results_dir / f"width{width}"
        record = {"width": width}
        bench = base / "latency.json"
        if bench.exists():
            b = json.loads(bench.read_text())
            record.update({"p50_ms": b["p50_ms"], "p99_ms": b["p99_ms"],
                           "gpu_process_memory_mb": b.get("gpu_process_memory_mb")})
        for suite in ("libero_spatial", "libero_object"):
            path = base / suite / "eval_info.json"
            if path.exists():
                value = json.loads(path.read_text())
                record[f"{suite}_success_pct"] = value["overall"]["pc_success"]
        rows.append(record)
    save_json(args.output, {"width_ablation": rows})
    print(json.dumps(rows, indent=2))

if __name__ == "__main__":
    main()
