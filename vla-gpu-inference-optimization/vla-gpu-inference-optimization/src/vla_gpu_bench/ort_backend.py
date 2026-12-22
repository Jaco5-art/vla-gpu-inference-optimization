"""Strict CUDA-EP session creation and reproducible ONNX input generation."""
from __future__ import annotations

import os
import subprocess

import numpy as np


def session_from_export(export_dir: str, *, allow_cpu: bool = False):
    from pathlib import Path
    import onnxruntime as ort

    path = Path(export_dir) / "model.onnx"
    if not path.is_file():
        raise FileNotFoundError(f"ONNX export not found: {path}")
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if not allow_cpu else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(path), sess_options=opts, providers=providers)
    if not allow_cpu and sess.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError(f"CUDA EP was not activated: {sess.get_providers()}")
    return sess


def input_signature(session) -> dict[str, dict]:
    return {item.name: {"shape": list(item.shape), "type": item.type} for item in session.get_inputs()}


def seeded_feeds(signature: dict[str, dict], seed: int, *, masked_third_camera: bool = False) -> dict[str, np.ndarray]:
    """Deterministic ONNX-shaped tensors for performance/parity, not robot episodes."""
    rng = np.random.default_rng(seed)
    result: dict[str, np.ndarray] = {}
    for name, spec in signature.items():
        dims = tuple(d if isinstance(d, int) and d > 0 else 1 for d in spec["shape"])
        dtype = spec["type"]
        if name.startswith("img_cam"):
            data = rng.uniform(-1, 1, dims).astype(np.float32)
            if masked_third_camera and name == "img_cam3":
                data.fill(-1.0)
        elif name.startswith("mask_cam") or name == "lang_masks":
            data = np.ones(dims, dtype=np.bool_)
            if masked_third_camera and name == "mask_cam3":
                data.fill(False)
        elif name == "lang_tokens":
            data = rng.integers(0, 49152, dims, dtype=np.int64)
        elif name in ("state", "noise"):
            data = rng.standard_normal(dims).astype(np.float32)
        else:
            raise ValueError(f"Unrecognized model input: {name}")
        expected = {"tensor(float)": np.float32, "tensor(int64)": np.int64, "tensor(bool)": np.bool_}
        if dtype not in expected:
            raise ValueError(f"Unsupported ONNX input type: {name} {dtype}")
        result[name] = data.astype(expected[dtype], copy=False)
    return result


def process_gpu_memory_mb() -> int | None:
    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            check=False, capture_output=True, text=True, timeout=8,
        ).stdout
        for line in output.splitlines():
            parts = [v.strip() for v in line.split(",")]
            if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) == os.getpid():
                return int(parts[1])
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass
    return None
