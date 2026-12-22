#!/usr/bin/env python3
"""Inspect Python, GPU and optional ML packages without installing or changing files."""
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys


def main():
    names = ["numpy", "torch", "lerobot", "mujoco", "onnx", "onnxruntime-gpu", "fastcrest-tether"]
    packages = {}
    for n in names:
        try:
            packages[n] = importlib.metadata.version(n)
        except importlib.metadata.PackageNotFoundError:
            packages[n] = None
    gpu = None
    if shutil.which("nvidia-smi"):
        proc = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                               "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        gpu = proc.stdout.strip() if proc.returncode == 0 else proc.stderr.strip()
    print(json.dumps({"python": sys.version.split()[0], "os": platform.platform(),
                      "packages": packages, "gpu": gpu}, indent=2))

if __name__ == "__main__":
    main()
