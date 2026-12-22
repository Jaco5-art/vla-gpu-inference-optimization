"""Shared, backend-independent numerical and experiment utilities."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

MODEL_ID = "HuggingFaceVLA/smolvla_libero"
DEFAULT_SEED = 42
WIDTHS = (16, 24, 32)
SUITES = ("libero_spatial", "libero_object")


def save_json(path: str | Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")


def latency_stats(times_ms: list[float] | np.ndarray) -> dict[str, float]:
    a = np.asarray(times_ms, dtype=np.float64)
    if not a.size or not np.isfinite(a).all() or (a < 0).any():
        raise ValueError("Require finite, nonnegative, nonempty latencies")
    return {"mean_ms": round(float(a.mean()), 3),
            "p50_ms": round(float(np.percentile(a, 50)), 3),
            "p95_ms": round(float(np.percentile(a, 95)), 3),
            "p99_ms": round(float(np.percentile(a, 99)), 3),
            "min_ms": round(float(a.min()), 3),
            "max_ms": round(float(a.max()), 3)}


def compare_arrays(reference: np.ndarray, candidate: np.ndarray) -> dict[str, Any]:
    a = np.asarray(reference, dtype=np.float64)
    b = np.asarray(candidate, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        raise ValueError(f"Action tensor shape mismatch: {a.shape} vs {b.shape}")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Non-finite action outputs")
    e = a - b
    return {"shape": list(a.shape), "mae": float(np.abs(e).mean()),
            "rmse": float(np.sqrt(np.mean(e * e))),
            "max_abs": float(np.abs(e).max()),
            "reference_rms": float(math.sqrt(float(np.mean(a * a))))}


def fixed_length_tokens(tokens: np.ndarray, masks: np.ndarray, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Clip or right-pad language tensors without re-tokenization."""
    if width <= 0:
        raise ValueError("width must be positive")
    tokens = np.asarray(tokens, dtype=np.int64)
    masks = np.asarray(masks, dtype=np.bool_)
    if tokens.ndim != 2 or tokens.shape != masks.shape:
        raise ValueError("Expected matching [B, L] token and attention-mask arrays")
    t, m = tokens[:, :width], masks[:, :width]
    extra = width - t.shape[1]
    if extra:
        t = np.pad(t, ((0, 0), (0, extra)), constant_values=0)
        m = np.pad(m, ((0, 0), (0, extra)), constant_values=False)
    return t, m


def count_successes(episode_results: list[bool]) -> dict[str, Any]:
    if not episode_results:
        raise ValueError("Need at least one episode")
    wins = sum(bool(x) for x in episode_results)
    return {"successes": wins, "episodes": len(episode_results),
            "success_pct": round(wins * 100 / len(episode_results), 3)}
