#!/usr/bin/env python3
"""Run real SmolVLA ONNX or PyTorch action inference on shared seeded inputs.

The inputs are generated from the exported ONNX signature to test compute path
and numerical parity. Closed-loop task success uses evaluate_libero.py instead.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from vla_gpu_bench.core import MODEL_ID, save_json
from vla_gpu_bench.ort_backend import seeded_feeds, input_signature, session_from_export


def torch_actions(model, feed: dict[str, np.ndarray], device, *, amp: bool = False) -> np.ndarray:
    import torch
    imgs = [torch.from_numpy(feed[f"img_cam{i}"]).to(device) for i in (1, 2, 3)]
    masks = [torch.from_numpy(feed[f"mask_cam{i}"]).to(device) for i in (1, 2, 3)]
    tokens = torch.from_numpy(feed["lang_tokens"]).to(device)
    token_masks = torch.from_numpy(feed["lang_masks"]).to(device)
    state = torch.from_numpy(feed["state"]).to(device)
    noise = torch.from_numpy(feed["noise"]).to(device)
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
        result = model.sample_actions(imgs, masks, tokens, token_masks, state, noise=noise)
    return result.detach().float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", choices=["onnx", "pytorch"], required=True)
    ap.add_argument("--export", type=Path, required=True)
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--amp", action="store_true", help="Use PyTorch mixed precision (not for strict FP32 parity)")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.samples <= 0:
        ap.error("--samples must be positive")

    # Obtain the exact ONNX signature before loading either backend.
    from onnx import load
    from onnx import TensorProto
    graph = load(str(args.export / "model.onnx"), load_external_data=False).graph
    types = {1: "tensor(float)", 7: "tensor(int64)", 9: "tensor(bool)"}
    signature = {}
    for x in graph.input:
        shape = [d.dim_value if d.HasField("dim_value") else 1 for d in x.type.tensor_type.shape.dim]
        signature[x.name] = {"shape": shape, "type": types[x.type.tensor_type.elem_type]}
    results = []
    if args.backend == "onnx":
        sess = session_from_export(str(args.export))
        for idx in range(args.samples):
            feed = seeded_feeds(signature, args.seed + idx, masked_third_camera=True)
            results.append(np.asarray(sess.run(None, feed)[0], dtype=np.float32))
    else:
        import torch
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is required")
        policy = SmolVLAPolicy.from_pretrained(args.model)
        policy.eval().to("cuda").to(torch.float32)
        policy.model.config.num_steps = 10
        for idx in range(args.samples):
            feed = seeded_feeds(signature, args.seed + idx, masked_third_camera=True)
            results.append(torch_actions(policy.model, feed, "cuda", amp=args.amp))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, actions=np.stack(results, axis=0))
    save_json(args.output.with_suffix(".json"),
              {"backend": args.backend, "samples": args.samples, "seed": args.seed,
               "amp": args.amp if args.backend == "pytorch" else False,
               "model": args.model, "export": str(args.export),
               "actions_shape": list(np.stack(results).shape)})
    print(json.dumps({"output": str(args.output), "shape": list(np.stack(results).shape)}, indent=2))

if __name__ == "__main__":
    main()
