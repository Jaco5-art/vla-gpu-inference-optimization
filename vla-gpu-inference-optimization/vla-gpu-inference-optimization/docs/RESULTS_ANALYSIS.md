# Experiment metrics and technical analysis

## Protocol A — Main LIBERO / static language-width study

**Model:** `HuggingFaceVLA/smolvla_libero`; RTX 2060 6 GB; 100 evaluation episodes per suite (10 tasks × 10); seed 42; batch 1; 10 flow steps; one action step before replanning.

| Backend/configuration | Spatial success | Object success | p99 latency | Latency harness |
| --- | ---: | ---: | ---: | --- |
| PyTorch + AMP | 70.0% | 88.0% | 1181 ms | PyTorch paper baseline |
| ONNX CUDA, width 16 | 41.0% | 89.0% | 601 ms | Tether inspect |
| ONNX CUDA, width 16 | 41.0% | 89.0% | 583.6 ms | Uniform ORT |
| ONNX CUDA, width 24 | 75.0% | 90.0% | **587.7 ms (~587 ms)** | Uniform ORT |
| ONNX CUDA, width 32 | **71.0%** | **87.0%** | 591.3 ms | Uniform ORT |

The **41% → 71%** improvement compares ONNX static language input widths **16 → 32** within the main evaluation protocol. The **87% Object** outcome is the width-32 Object value. The **approximately 587 ms p99** figure corresponds to the **width-24 uniform ONNX Runtime test**; it is not the exact width-32 latency. Width 24 reaches 75% Spatial and 90% Object success. Widths 16/24/32 should be assessed with the **same** uniform ORT latency harness.

## Protocol B — 300-episode paired validation

Separate paired-rollout protocol, 10 tasks × 30 episodes, consistent conditions *within* the pair:

| Backend/configuration | Spatial success | Object success |
| --- | ---: | ---: |
| PyTorch + AMP | **56.7%** | 73.3% |
| ONNX CUDA, width 16 | **33.0%** | 74.0% |

This paired comparison uses the width-16 ONNX configuration and a distinct evaluation procedure. Do not compare its absolute 33.0% against 71.0% from the main width-32 test as if they came from a matched run.

## ONNX precision / quantization inspection

The study reports that Tether's monolithic requested-FP16 and requested-INT8 exports contain byte-identical **FP32** graphs and no genuine operator-level INT8 quantization. Accordingly, operator and initializer dtype inspections (`scripts/inspect_graph.py`) are part of the verification. Do **not** label requested-INT8 as a measured INT8 speedup.

## Measurement definitions

- **p99 latency:** the 99th percentile of synchronized ONNX Runtime `InferenceSession.run` host-wall duration, after 50 warm-up calls and 1000 recorded calls; batch 1. The performance test processes synchronous outputs, including host transfer.
- **GPU memory:** process-level `nvidia-smi` CUDA memory; includes model/runtime/context, not solely weights. This is not comparable to an isolated PyTorch allocator metric without alignment.
- **Numerical consistency:** MAE, RMSE, max absolute action error and `allclose` on paired tensors with the **same** random noise, masks and other inputs. Numerical test input generation is separate from robot-task evaluation.
- **Closed-loop success:** percentage of LIBERO task episodes completed, per suite under a specified evaluation procedure. Task success must come from environment rollouts, never from model latency or a numerical smoke test.

## Interpretation

An exported VLA graph can run faster while truncating language instructions or changing closed-loop success. Wider static language inputs preserve more task semantics, but a width increase alone does not explain every PyTorch/ONNX difference. The graph inspection also prevents mistakenly attributing a latency difference to quantization that did not occur.

## Source

R. Islam, *When Faster VLA Deployment Changes Closed-Loop Behavior*, arXiv:2609.14146 (2026); code: https://github.com/rafiqul713/smolvla-libero-onnx . Values above match the paper's published benchmark profile and are stored in `reference/benchmark_profile.json`. Runtime scripts save future execution outputs separately under `results/local/`.
