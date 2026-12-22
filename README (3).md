# VLA Model Deployment and GPU Inference Performance Optimization for Embodied AI

**SmolVLA · PyTorch AMP · ONNX Runtime CUDA · LeRobot · LIBERO · MuJoCo**

A reproducible engineering repository for **Vision-Language-Action (VLA) inference deployment on a resource-constrained GPU**. It connects model export, CUDA-backed ONNX execution, computational-graph inspection, numerical action consistency, language-token width ablation, latency profiling and closed-loop robot-task evaluation in a single workflow.

**GPU target:** NVIDIA RTX 2060 6 GB (Turing / SM 7.5) · **Checkpoint:** `HuggingFaceVLA/smolvla_libero` · **Evaluation:** LIBERO Spatial and Object.

## Overview

Accelerating a VLA model is not only a matter of decreasing kernel or inference time. The model must still receive the complete instruction, preserve action output semantics and perform reliably across a closed-loop sequence of robot control steps. This repository examines the trade-off between **inference latency, numerical precision, language-input constraints and downstream task success**.

The central workflow compares **SmolVLA via PyTorch + AMP** with a **monolithic ONNX Runtime CUDA Execution Provider** action-sampling backend. A controlled ablation varies the exported static instruction-token width (`16 / 24 / 32`) while keeping the model checkpoint and rollout settings fixed. The actual ONNX graph is inspected to verify precision and operator contents rather than relying on a requested export label.

### Key benchmark results

| Measurement | Result | Protocol / configuration |
| --- | ---: | --- |
| ONNX CUDA p99 inference latency | **~587 ms** | Width 24; **587.7 ms**, uniform ONNX Runtime `Session.run` benchmark, 50 warm-up + 1,000 timed calls |
| LIBERO-Spatial success | **41% → 71%** | Width 16 → **width 32**, main evaluation: 100 episodes per suite |
| LIBERO-Object success | **87%** | Width 32, main evaluation: 100 episodes per suite |
| Paired Spatial — PyTorch / ONNX | **56.7% / 33.0%** | Separate 300-episode paired protocol; ONNX uses width 16 |

These figures form the published RTX 2060 benchmark profile for the associated SmolVLA/ONNX study ([paper](https://arxiv.org/abs/2609.14146), [code](https://github.com/rafiqul713/smolvla-libero-onnx)). The project stores the full configuration-specific table in [`reference/benchmark_profile.json`](reference/benchmark_profile.json). **The ~587 ms latency corresponds to the width-24 benchmark; the 71% Spatial and 87% Object rates correspond to width 32.** The 300-episode paired study uses a separate test procedure and is not numerically interchangeable with the 100-episode width ablation.

For context, the width-24 setting reaches **75% Spatial / 90% Object**, and its language width recovers instructions truncated by the width-16 export. The width-16 ONNX graph reaches **41% Spatial / 89% Object** under the main protocol; the width-32 setting reaches **71% / 87%**. See [experiment analysis](docs/RESULTS_ANALYSIS.md) for harness definitions.

## Architecture

```text
               LIBERO (MuJoCo) simulated environment
             image(s) + state + instruction + task
                               |
                     LeRobot preprocessors
                (image normalization, tokens, masks)
                               |
                   SmolVLA action generation
                    /                     \
                   v                       v
            PyTorch + AMP            Static ONNX export
            native backend           lang width: 16/24/32
                   |                       |
                   |               ONNX Runtime CUDA EP
                   |                       |
                   +----------+------------+
                              v
                      predicted action
                              |
                    LeRobot control loop
                              |
               LIBERO Spatial / Object success

           CUDA profiling / tensor parity / graph audit
```

**Critical distinction:** the action-generation network performs `10` flow-matching denoising steps, while `n_action_steps=1` controls how many predicted actions are executed before replanning. These settings are not interchangeable.

## Core engineering components

**ONNX model export.** The Tether-compatible exporter generates a fixed-shape monolithic SmolVLA action sampler. All ten inputs — three cameras, three camera masks, language IDs, language attention mask, robot state and sampling noise — are retained. Language token width is explicit and embedded in the ONNX model signature. Exported graphs can use external weights.

**CUDA Execution Provider.** The inference runner requires an active `CUDAExecutionProvider`; it raises an error on unintended CPU fallback. Performance is measured at `batch_size=1`, matching low-latency robotic inference rather than throughput-oriented batching.

**GPU performance analysis.** A uniform synchronous ORT benchmark records p50/p95/p99, mean inference latency, warm-up count, iteration count and GPU process memory. Profiling and numeric-evaluation inputs are generated deterministically with a fixed seed. Device configuration and installed package versions are checkable.

**Numerical consistency validation.** Identical seeded action-sampler inputs are executed in separate PyTorch and ONNX processes to reduce peak VRAM pressure on a 6 GB card. Numerical comparisons include MAE, RMSE, max absolute error and configurable `allclose` tolerance.

**Graph and precision inspection.** Graph inspection reports operator histograms, initializer dtypes, quantization operators and model hash. A requested FP16 or INT8 *export option* does not establish actual quantization: the monolithic reference exports examined in the study remain FP32 computational graphs.

**Closed-loop LIBERO evaluation.** The ONNX policy adapter retains SmolVLA/LeRobot image, state and language preprocessing, substitutes ONNX action sampling, and evaluates with LeRobot's rollout engine in MuJoCo. Tests cover LIBERO-Spatial and LIBERO-Object.

**Static language-width ablation.** The runner tests 16, 24 and 32 language tokens and combines GPU latency and downstream success measurements without mixing incompatible evaluation protocols.

## Repository layout

```text
vla-gpu-inference-optimization/
├── README.md
├── requirements.txt
├── requirements-export.txt
├── pyproject.toml
├── .gitignore
├── LICENSE
├── configs/
│   └── experiment.json                 # checkpoint, task suites, steps, widths
├── src/vla_gpu_bench/
│   ├── core.py                         # metrics, parity, input-width logic
│   ├── ort_backend.py                  # strict CUDA EP, deterministic feeds
│   ├── exporter.py                     # Tether-compatible ONNX export
│   ├── onnx_policy.py                  # LeRobot ONNX action sampler adapter
│   ├── libero_eval.py                  # closed-loop evaluation harness
│   └── graph_audit.py                  # ONNX precision and operator inspection
├── scripts/
│   ├── check_environment.py
│   ├── model_inference.py
│   ├── export_onnx.py
│   ├── compare_inference.py
│   ├── numerical_parity.py
│   ├── gpu_benchmark.py
│   ├── inspect_graph.py
│   ├── evaluate_libero.py
│   ├── paired_libero_eval.py
│   ├── ablate_token_width.py
│   └── compare_widths.py
├── reference/
│   └── benchmark_profile.json         # source benchmark table
├── docs/
│   ├── ARCHITECTURE.md
│   ├── ENVIRONMENT.md
│   ├── REPRODUCTION.md
│   ├── RESULTS_ANALYSIS.md
│   ├── SOURCES.md
│   └── GITHUB_UPLOAD.md
├── tests/                              # CPU-only automated unit tests
└── .github/workflows/ci.yml
```

Heavy model weights, ONNX exports, simulation recordings and generated run files are excluded via `.gitignore`.

## Setup

### Prerequisites

- Linux or Ubuntu on WSL2, Python **3.12**, Conda/Miniforge, Git.
- CUDA-capable NVIDIA GPU; reference device: **RTX 2060 6 GB**.
- Valid NVIDIA host driver, `nvidia-smi` accessible within the Linux environment.
- Access to Hugging Face for `HuggingFaceVLA/smolvla_libero` weights.
- LeRobot with LIBERO/MuJoCo simulation support, ONNX Runtime GPU and **Tether 0.12.0** for monolithic model export.

The original experiment used LeRobot `0.6.1` for evaluation, MuJoCo `3.3.2`, ONNX Runtime GPU `1.22.0` and separate environments for export and evaluation. Package metadata can impose PyTorch requirements newer than the version recorded by the paper; follow [environment notes](docs/ENVIRONMENT.md) and validate the resolved set before committing a long GPU run.

```bash
# Clone the repository after creating it on GitHub
 git clone https://github.com/<your-user>/vla-gpu-inference-optimization.git
 cd vla-gpu-inference-optimization

# Evaluation environment
conda create -n vla python=3.12 -y
conda activate vla
python -m pip install -r requirements.txt
python scripts/check_environment.py

# Separate model-export tooling
conda create -n vla-export python=3.12 -y
conda activate vla-export
python -m pip install -r requirements-export.txt
```

Install a compatible CUDA PyTorch build if it is not supplied by your resolved dependencies. Under WSL2 do **not** install a second Linux NVIDIA kernel driver. On headless simulation use `MUJOCO_GL=egl` or a compatible software-rendering fallback.

## Running the workflow

Run commands from the repository root. Details, expected outputs and experiment boundaries are in [the reproduction runbook](docs/REPRODUCTION.md).

### 1 — Verify the local environment

```bash
python scripts/check_environment.py
python -m pytest -q
```

### 2 — Evaluate the PyTorch AMP reference policy

```bash
conda activate vla
python scripts/evaluate_libero.py --backend pytorch --suite libero_spatial --episodes 10 --seed 42
python scripts/evaluate_libero.py --backend pytorch --suite libero_object  --episodes 10 --seed 42
```

### 3 — Export width-controlled ONNX action models

```bash
conda activate vla-export
python scripts/export_onnx.py --width 16 --output exports/smolvla_libero_lang16
python scripts/export_onnx.py --width 24 --output exports/smolvla_libero_lang24
python scripts/export_onnx.py --width 32 --output exports/smolvla_libero_lang32
```

### 4 — Inspect the exported graph and benchmark CUDA EP

```bash
python scripts/inspect_graph.py --export exports/smolvla_libero_lang24 \
  --output results/local/w24_graph.json

python scripts/gpu_benchmark.py --export exports/smolvla_libero_lang24 \
  --warmup 50 --iterations 1000 --output results/local/w24_latency.json
```

### 5 — Compare PyTorch and ONNX action tensors

```bash
# Run in an environment containing both LeRobot/PyTorch and onnxruntime-gpu.
python scripts/compare_inference.py --export exports/smolvla_libero_lang24 \
  --samples 10 --seed 42
```

The two GPU inference processes run sequentially; results are stored separately and paired using their common random seed.

For a **shared-harness 300-episode paired closed-loop evaluation** (same LeRobot environment, seeds and rollout interface on both backends):

```bash
conda activate vla
python scripts/paired_libero_eval.py --export exports/smolvla_libero_lang16 \
  --suite libero_spatial --episodes 30 --seed 42
```


### 6 — Execute closed-loop ONNX tasks

```bash
conda activate vla
python scripts/evaluate_libero.py --backend onnx --suite libero_spatial \
  --export exports/smolvla_libero_lang16 --episodes 10 --seed 42
python scripts/evaluate_libero.py --backend onnx --suite libero_object \
  --export exports/smolvla_libero_lang32 --episodes 10 --seed 42
```

### 7 — Run the complete token-width sweep

```bash
python scripts/ablate_token_width.py --dry-run
# Execute in export environment:
conda activate vla-export
python scripts/ablate_token_width.py --stage export --widths 16 24 32
python scripts/ablate_token_width.py --stage benchmark --widths 16 24 32

# Execute in evaluation environment:
conda activate vla
python scripts/ablate_token_width.py --stage eval --widths 16 24 32 --episodes 10
python scripts/compare_widths.py
```

The stage flags separate export/benchmarks (`vla-export`) from LIBERO simulation (`vla`). A single `--stage all` invocation is suitable only for an environment with all dependencies installed.

## Evaluation methodology

| Area | Method | Reported measurements |
| --- | --- | --- |
| Compute latency | Batch-1, synchronous ORT CUDA, 50 warm-up + 1000 iterations | mean, p50, p95, p99 (ms) |
| GPU footprint | NVIDIA per-process memory query | GPU process memory (MB) |
| Export validation | Inspect ONNX graph and external data | initializer dtypes, operator types, SHA-256, quantization presence |
| Numerical consistency | Shared deterministic tensors including sampling noise | MAE, RMSE, max absolute error, allclose |
| Robotics outcome | LIBERO / MuJoCo closed-loop policy rollout | success (%) by suite / per-task episodes |
| Token width | Export the same checkpoint at widths 16 / 24 / 32 | latency / success change without instruction truncation ambiguity |

**Why the width matters:** Some LIBERO-Spatial instructions extend beyond the original width-16 static token buffer. A wider export preserves instruction tokens that would otherwise be truncated. Model speed must therefore be studied together with input fidelity and downstream control behavior.

## Engineering interpretation

- **Faster inference is not equivalent to higher task success.** Both action numerics and input handling must remain faithful after model conversion.
- **ONNX labels do not establish numerical precision.** The study's requested-FP16 and requested-INT8 monolithic export options produced FP32 graphs, not genuine INT8 quantized operators.
- **Keep evaluation procedures aligned.** The 100-episode main width study and separate 300-episode paired comparison answer different questions.
- **Profiling informs optimization.** Uniform latency measurement, memory tracking and graph inspection provide a verifiable basis for deployment decisions on a 6 GB GPU.

## References and ecosystem

- [When Faster VLA Deployment Changes Closed-Loop Behavior (2026)](https://arxiv.org/abs/2609.14146), study and benchmark profile.
- [SmolVLA LIBERO ONNX study implementation](https://github.com/rafiqul713/smolvla-libero-onnx), reproducibility scripts and export methodology (MIT).
- [Hugging Face LeRobot](https://github.com/huggingface/lerobot), robotics policies, preprocessing and evaluation framework (Apache-2.0).
- [SmolVLA LIBERO checkpoint](https://huggingface.co/HuggingFaceVLA/smolvla_libero), pretrained policy.
- [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) / [MuJoCo](https://github.com/google-deepmind/mujoco), simulated manipulation environments.
- [ONNX Runtime CUDA Execution Provider](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html), CUDA runtime documentation.

Additional experiment conditions and version notes: [Reproduction](docs/REPRODUCTION.md) · [Architecture](docs/ARCHITECTURE.md) · [Results & analysis](docs/RESULTS_ANALYSIS.md) · [Environment](docs/ENVIRONMENT.md) · [Sources](docs/SOURCES.md) · [GitHub upload](docs/GITHUB_UPLOAD.md).

## License

MIT. See [LICENSE](LICENSE). Model weights and external frameworks are distributed under their own respective terms.
