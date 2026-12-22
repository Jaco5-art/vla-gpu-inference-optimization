# Environment and dependency setup

## Hardware / host

Target: NVIDIA RTX 2060 6 GB, CUDA compute capability 7.5, Linux or Ubuntu 24.04 on Windows 11 WSL2. The reference study used native Linux. For WSL2 do **not** install a separate Linux NVIDIA kernel driver; use the host Windows GPU driver and check `nvidia-smi` inside WSL.

```bash
nvidia-smi
sudo apt update
sudo apt install -y git build-essential cmake pkg-config libegl1 libgl1 libglvnd0 libglib2.0-0 ffmpeg
```

For headless MuJoCo, start with `MUJOCO_GL=egl`; if WSL graphics cannot initialize, test software rendering with `MUJOCO_GL=osmesa` and the appropriate OSMesa system packages. Keep renderer choice fixed across compared task suites.

## Reference software

| Component | Reference | Notes |
| --- | --- | --- |
| Python | 3.12 | Separate runtime/export environments |
| PyTorch | 2.5.1+cu121 | Paper's recorded version |
| LeRobot | 0.6.1 evaluation; 0.5.1 export-related pin | Version-sensitive APIs |
| MuJoCo | 3.3.2 | LIBERO physics |
| Tether | fastcrest-tether 0.12.0 | Monolithic export path |
| ONNX Runtime GPU | 1.22.0 | CUDA execution provider |
| Checkpoint | HuggingFaceVLA/smolvla_libero | Public model |

**Resolver compatibility:** Some published package releases of LeRobot 0.6.1 and 0.5.1 declare PyTorch `>=2.7` while the paper records 2.5.1+cu121. A single generic pip install cannot guarantee that entire combination. Run in two isolated environments and capture `pip freeze`/`nvidia-smi`; when pins conflict, prioritize a compatible LeRobot+torch combination and verify that the exported checkpoint and interfaces still work. Do not silently conflate two software stacks.

## Environment commands

```bash
conda create -n vla python=3.12 -y
conda activate vla
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts/check_environment.py

conda create -n vla-export python=3.12 -y
conda activate vla-export
python -m pip install --upgrade pip
python -m pip install -r requirements-export.txt
python scripts/check_environment.py
```

For NVIDIA GPU support, install a **compatible CUDA-enabled PyTorch build** for your GPU and driver in each environment as needed. Confirm `torch.cuda.is_available()` and `onnxruntime.get_available_providers()`; merely importing either package is insufficient. Export uses Tether private internal APIs and has to match version 0.12.0. If packaging constraints block its dependencies, use the original export workflow described at `https://github.com/rafiqul713/smolvla-libero-onnx/blob/main/docs/REPRODUCE.md` and then run the independent benchmark/evaluation tools here against its ONNX output.

## Check system

```bash
python scripts/check_environment.py
python -c "import torch; print(torch.cuda.is_available())"
python -c "import onnxruntime as ort; print(ort.get_available_providers())"
```

SmolVLA's monolithic ONNX graph can exceed 2 GB, and ONNX Runtime CUDA initialization plus MuJoCo rendering can put pressure on 6 GB VRAM. Leave additional disk space (e.g. 40 GB) and run backend comparisons in separate processes. No TensorRT engine build is required.
