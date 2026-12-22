# Reproduction runbook

Work from the repository root. Activate the **matching environment** at each stage; use `vla` for LeRobot + LIBERO and `vla-export` for ONNX export / CUDA EP benchmarks. The source paper's environment pins and possible version conflicts are explained in `ENVIRONMENT.md`.

## Gate 0: hardware / dependency checks

```bash
python scripts/check_environment.py
python -m pytest -q
```

## Gate 1: PyTorch AMP baseline

```bash
conda activate vla
python scripts/evaluate_libero.py --backend pytorch --suite libero_spatial --episodes 10 --seed 42
python scripts/evaluate_libero.py --backend pytorch --suite libero_object  --episodes 10 --seed 42
```

10 episodes per task × 10 tasks per suite (100 episodes per suite); `--policy.n_action_steps=1`, `--policy.num_steps=10`, `--policy.use_amp=true`. Pass `--episodes 1 --task-ids 0` to check a single task quickly.

## Gate 2: static-width ONNX export

```bash
conda activate vla-export
python scripts/export_onnx.py --width 16 --output exports/smolvla_libero_lang16
python scripts/export_onnx.py --width 24 --output exports/smolvla_libero_lang24
python scripts/export_onnx.py --width 32 --output exports/smolvla_libero_lang32
```

The static language width is embedded into `lang_tokens` / `lang_masks` ONNX shapes. The output `model.onnx` may include external weights. Export requires Tether 0.12.0 internals; see `ENVIRONMENT.md` for compatibility notes.

## Gate 3: graph audit and real CUDA EP benchmarking

```bash
python scripts/inspect_graph.py --export exports/smolvla_libero_lang24 --output results/local/w24_graph.json
python scripts/gpu_benchmark.py --export exports/smolvla_libero_lang24 --warmup 50 --iterations 1000 --output results/local/w24_latency.json
```

CUDA EP is checked strictly, preventing accidental CPU fallback. The benchmark uses a fixed generated tensor *shape* and data to measure inference performance; not a LIBERO rollout.

## Gate 4: numerical consistency

```bash
# Requires torch+LeRobot and ORT together; if VRAM is limiting, each backend runs in a separate process.
python scripts/compare_inference.py --export exports/smolvla_libero_lang24 --samples 10 --seed 42
```

The command writes `pytorch.npz`, `onnx.npz` and `summary.json` in `results/local/backend_parity/`. Do not compare precision-mismatched model exports using the same tolerance without reporting each setting.

## Gate 5: ONNX LIBERO closed-loop

```bash
conda activate vla
python scripts/evaluate_libero.py --backend onnx --suite libero_spatial --export exports/smolvla_libero_lang16 --episodes 10
python scripts/evaluate_libero.py --backend onnx --suite libero_object --export exports/smolvla_libero_lang32 --episodes 10
```

LeRobot preprocessors and the SmolVLA model configuration remain the same; only the action sampling path is replaced by ONNX Runtime CUDA.

## Gate 6: width sweep

```bash
# Full sweep; it exports and benches all three widths and runs two LIBERO suites per width.
# In vla-export:
python scripts/ablate_token_width.py --stage export --widths 16 24 32
python scripts/ablate_token_width.py --stage benchmark --widths 16 24 32
# In vla:
python scripts/ablate_token_width.py --stage eval --widths 16 24 32 --episodes 10
python scripts/compare_widths.py

# Inspect all commands without running anything:
python scripts/ablate_token_width.py --dry-run
```

The stages correspond to the two documented Conda environments. To verify just performance use `--stage benchmark`. The full sweep is substantial on RTX 2060.

## Paired protocol

The separate 300-episode paired comparison in `docs/RESULTS_ANALYSIS.md` uses 30 episodes per task and a matched evaluation procedure. Use this repository's shared LeRobot harness so both backends receive the same environment wrapper, seed, task selection, policy preprocessing and action-step setting:

```bash
conda activate vla
python scripts/paired_libero_eval.py --suite libero_spatial --export exports/smolvla_libero_lang16 --episodes 30 --seed 42
python scripts/paired_libero_eval.py --suite libero_object  --export exports/smolvla_libero_lang16 --episodes 30 --seed 42
```

The two backend evaluations run sequentially on a 6 GB GPU. Save the two `eval_info.json` records and the paired summary for each suite. The original publication's separate paired runner is available in its upstream repository if exact procedural reproduction is required; any remaining procedure differences must be retained in the analysis.

## Output convention

- `exports/` ONNX graphs and weights (gitignored)
- `results/local/` actual generated JSON and numerical checks (gitignored)
- `reference/benchmark_profile.json` literature benchmark target
- `docs/RESULTS_ANALYSIS.md` protocol and technical interpretation
