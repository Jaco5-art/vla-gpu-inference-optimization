# Technical references

1. **SmolVLA / LeRobot** — https://github.com/huggingface/lerobot (Apache-2.0). Pretrained model loading, policy preprocessors, environment evaluation helpers and robotics simulation integrations.
2. **SmolVLA LIBERO model** — https://huggingface.co/HuggingFaceVLA/smolvla_libero (model checkpoint; check model card for current terms and release).
3. **Rafiqul Islam, 2026** — *When Faster VLA Deployment Changes Closed-Loop Behavior: Task Success-Latency Analysis of SmolVLA Across PyTorch and ONNX Variants*. https://arxiv.org/abs/2609.14146 . Experiment protocol and benchmark numbers.
4. **Study code** — https://github.com/rafiqul713/smolvla-libero-onnx (MIT). Tether 0.12 monolithic export, language-width ablations and LIBERO ONNX adapter methodology.
5. **MuJoCo** — https://github.com/google-deepmind/mujoco . Simulator.
6. **ONNX Runtime** — https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html . CUDA backend documentation.

This repository packages the deployment/evaluation workflow around the above model and ecosystem. No pretrained weights or external project files are vendored into the ZIP.
