# System architecture

## Model and backend boundary

```text
LIBERO Spatial / Object (MuJoCo)
     |  RGB images, robot state, language instruction
     v
LeRobot environment / preprocessors
     |  normalized images, states, language tokens and masks
     +-------------------------------+
     |                               |
     v                               v
SmolVLA policy                   ONNX CUDA adapter
(PyTorch + AMP)                  (SmolVLA preprocessors retained)
     |                               |
Flow-matching action sampler        `model.onnx` (10 flow steps)
     |                               |  ONNX Runtime CUDA EP
     +---------------+---------------+
                     v
            Action chunk / step
                     v
       LeRobot closed-loop rollout
                     v
    Success rate / episode statistics
```

## Computation / deployment track

1. Load checkpoint `HuggingFaceVLA/smolvla_libero`.
2. Export the **action-sampling** graph with a static language width of 16, 24, or 32, maintaining the 10-input Tether monolithic signature.
3. Check precision, output shape, operators and external-data files by inspecting the actual ONNX graph.
4. Run CUDA EP inference (fail if the provider falls back to CPU).
5. Report batch-1 `Session.run` host-wall p50/p95/p99 latency and process GPU memory.
6. For numerical consistency, send **the same deterministic image/state/language/noise tensors** through both backends. Backend processes are separated to respect 6 GB VRAM.
7. For task behavior, run **real closed-loop rollouts** in LIBERO; random numerical-test inputs do not generate task success metrics.

## Fixed variables

`batch=1`, `seed=42`, `n_action_steps=1`, `num_steps=10`, model checkpoint unchanged, LIBERO MuJoCo environment. Static language width is the single variable in the ONNX ablation.

## Important distinctions

- `num_steps=10` = flow-matching denoising iterations inside the action generator.
- `n_action_steps=1` = environment steps executed before replanning.
- A requested precision label is not proof of the graph's operator types. Inspect the ONNX graph.
- A latency change is not automatically a control-success improvement.
