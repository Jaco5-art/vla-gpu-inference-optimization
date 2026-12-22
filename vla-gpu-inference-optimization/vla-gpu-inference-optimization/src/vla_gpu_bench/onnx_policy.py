"""LeRobot policy adapter: ONNX action sampler with standard SmolVLA preprocessing.

Requires LeRobot 0.6.x, onnxruntime-gpu and a matching Tether export.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK

from vla_gpu_bench.core import fixed_length_tokens
from vla_gpu_bench.ort_backend import session_from_export


class SmolVLAOnnxPolicy(SmolVLAPolicy):
    """Replace SmolVLA's per-chunk action sampler with the ONNX CUDA sampler."""

    name = "smolvla_onnx"

    def __init__(self, export_dir: Path, model_id: str = "HuggingFaceVLA/smolvla_libero"):
        cfg = SmolVLAConfig.from_pretrained(model_id)
        cfg.device = "cuda"
        cfg.load_vlm_weights = False
        cfg.use_amp = False
        super().__init__(cfg)
        self.session = session_from_export(str(export_dir))
        signature = {x.name: x for x in self.session.get_inputs()}
        self.width = int(signature["lang_tokens"].shape[1])
        export_cfg = json.loads((export_dir / "tether_config.json").read_text())
        self.chunk_size_onnx = int(export_cfg.get("chunk_size", cfg.chunk_size))
        self.action_dim_onnx = int(export_cfg.get("action_dim", cfg.max_action_dim))
        self.state_dim_onnx = int(export_cfg.get("max_state_dim", getattr(cfg, "max_state_dim", 32)))
        del self.model
        torch.cuda.empty_cache()
        self.eval()

    def _get_action_chunk(self, batch: dict[str, Tensor], noise: Tensor | None = None, **kwargs) -> Tensor:
        for name in list(batch):
            if name in self._queues and name != ACTION:
                batch[name] = torch.stack(list(self._queues[name]), dim=1)
        batch = self._prepare_batch(batch)
        images, image_masks = self.prepare_images(batch)
        state = self.prepare_state(batch)
        tokens, token_masks = fixed_length_tokens(
            batch[OBS_LANGUAGE_TOKENS].detach().cpu().numpy(),
            batch[OBS_LANGUAGE_ATTENTION_MASK].detach().cpu().numpy(),
            self.width,
        )
        cams = [x[:1].detach().cpu().numpy().astype(np.float32) for x in images]
        masks = [x[:1].detach().cpu().numpy().astype(np.bool_) for x in image_masks]
        while len(cams) < 3:
            cams.append(np.full_like(cams[0], -1.0))
            masks.append(np.zeros((1,), dtype=np.bool_))
        states = state[:1].detach().cpu().numpy().astype(np.float32)
        if states.shape[1] < self.state_dim_onnx:
            states = np.pad(states, ((0, 0), (0, self.state_dim_onnx - states.shape[1])))
        else:
            states = states[:, :self.state_dim_onnx]
        if noise is None:
            noise_array = np.random.randn(1, self.chunk_size_onnx, self.action_dim_onnx).astype(np.float32)
        else:
            noise_array = noise.detach().cpu().numpy().astype(np.float32)
            if noise_array.ndim == 2:
                noise_array = noise_array[None]
        feeds = {"img_cam1": cams[0], "img_cam2": cams[1], "img_cam3": cams[2],
                 "mask_cam1": masks[0], "mask_cam2": masks[1], "mask_cam3": masks[2],
                 "lang_tokens": tokens, "lang_masks": token_masks,
                 "state": states, "noise": noise_array}
        inputs = {x.name for x in self.session.get_inputs()}
        feeds = {name: value for name, value in feeds.items() if name in inputs}
        actions = np.asarray(self.session.run(None, feeds)[0], dtype=np.float32)
        if actions.ndim == 2:
            actions = actions[None]
        a_dim = self.config.action_feature.shape[0]
        return torch.as_tensor(actions[:, :, :a_dim], device=state.device)
