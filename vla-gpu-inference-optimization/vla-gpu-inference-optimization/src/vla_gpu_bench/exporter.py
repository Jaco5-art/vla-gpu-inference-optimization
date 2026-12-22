"""Static-width SmolVLA monolithic ONNX export using Tether 0.12.0 internals.

The ten-tensor signature and Tether post-processing follow the published
SmolVLA/LIBERO ONNX export methodology. Tether APIs are version-sensitive.
"""
from __future__ import annotations

import json
from pathlib import Path


def export_model(*, model_id: str, width: int, output: Path, steps: int = 10, target: str = "desktop") -> dict:
    if width not in (16, 24, 32):
        raise ValueError("Expected a static language width of 16, 24, or 32")
    import torch
    from torch import nn
    from tether.exporters import monolithic as tether_monolithic
    from onnx_diagnostic.torch_export_patches import torch_export_patches
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    tether_monolithic._require_monolithic_deps()
    tether_monolithic.apply_export_patches()
    tether_monolithic._raise_if_smolvla_export_patches_failed()
    policy = SmolVLAPolicy.from_pretrained(model_id)
    policy = policy.eval().to("cpu").to(torch.float32)
    policy.model.config.num_steps = steps
    tether_monolithic._force_eager_attn(policy.model)

    class ActionSampler(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, cam1, cam2, cam3, mask1, mask2, mask3, tokens, token_mask, state, noise):
            return self.model.sample_actions(
                [cam1, cam2, cam3], [mask1, mask2, mask3], tokens, token_mask, state, noise=noise
            )

    cfg = policy.config
    chunk = int(cfg.chunk_size)
    a_dim = int(cfg.max_action_dim)
    s_dim = int(getattr(cfg, "max_state_dim", 32))
    args = (
        torch.randn(1, 3, 512, 512), torch.randn(1, 3, 512, 512), torch.randn(1, 3, 512, 512),
        torch.ones(1, dtype=torch.bool), torch.ones(1, dtype=torch.bool), torch.ones(1, dtype=torch.bool),
        torch.randint(0, 49152, (1, width), dtype=torch.long), torch.ones(1, width, dtype=torch.bool),
        torch.randn(1, s_dim), torch.randn(1, chunk, a_dim),
    )
    names = ["img_cam1", "img_cam2", "img_cam3", "mask_cam1", "mask_cam2", "mask_cam3",
             "lang_tokens", "lang_masks", "state", "noise"]
    output.mkdir(parents=True, exist_ok=True)
    path = output / "model.onnx"
    with torch_export_patches(patch_transformers=True):
        program = torch.export.export(ActionSampler(policy.model).eval(), args, dynamic_shapes=None, strict=False)
    torch.onnx.export(program, args, str(path), input_names=names, output_names=["actions"], opset_version=19)
    fixes = tether_monolithic._fix_onnx_where_dtype_mismatches(path)
    tether_monolithic._write_tether_config(
        output, cfg, num_steps=steps, model_id=model_id, model_type="smolvla", target=target
    )
    config_path = output / "tether_config.json"
    metadata = json.loads(config_path.read_text())
    metadata.update({"lang_max_tokens": width, "export_opset": 19,
                     "precision_note": "FP32 monolithic graph; flags do not imply quantized operators"})
    config_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    try:
        from tether.exporters.weight_fusion import fuse_weights
        fuse_weights(str(path), num_steps=steps)
    except Exception as exc:
        print(f"Optional weight fusion not applied: {exc}")
    return {"onnx": str(path), "static_token_width": width, "flow_steps": steps,
            "dtype": "float32_graph", "dtype_fixes": int(fixes)}
