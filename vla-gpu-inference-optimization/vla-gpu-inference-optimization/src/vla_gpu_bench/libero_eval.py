"""Shared LeRobot eval_policy_all harness for PyTorch+AMP and ONNX CUDA.

Same checkpoint, env creation, task IDs, seed, episode counts and preprocessors.
"""
from __future__ import annotations

from pathlib import Path


def evaluate_shared(*, backend: str, export: Path | None, suite: str,
                    n_episodes: int, seed: int, output: Path,
                    task_ids: list[int] | None = None) -> dict:
    import numpy as np
    import torch
    from lerobot.configs.default import EvalConfig
    from lerobot.configs.eval import EvalPipelineConfig
    from lerobot.envs.configs import LiberoEnv
    from lerobot.envs import close_envs, make_env, make_env_pre_post_processors
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.scripts.lerobot_eval import eval_policy_all
    from vla_gpu_bench.core import MODEL_ID, save_json

    if backend not in ("onnx", "pytorch"):
        raise ValueError("backend must be pytorch or onnx")
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    checkpoint = Path(MODEL_ID)
    cfg = SmolVLAConfig.from_pretrained(MODEL_ID)
    cfg.pretrained_path = checkpoint
    cfg.device = "cuda"
    cfg.load_vlm_weights = False
    cfg.use_amp = backend == "pytorch"
    cfg.n_action_steps = 1
    cfg.num_steps = 10
    env_cfg = LiberoEnv(task=suite, task_ids=task_ids)
    eval_cfg = EvalConfig(n_episodes=n_episodes, batch_size=1, use_async_envs=False)
    config = EvalPipelineConfig(env=env_cfg, eval=eval_cfg, policy=cfg, output_dir=output, seed=seed)
    envs = make_env(config.env, n_envs=1, use_async_envs=False)
    try:
        if backend == "onnx":
            if export is None:
                raise ValueError("An ONNX export folder is required")
            from vla_gpu_bench.onnx_policy import SmolVLAOnnxPolicy
            policy = SmolVLAOnnxPolicy(export)
        else:
            from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
            policy = SmolVLAPolicy.from_pretrained(MODEL_ID)
            policy.config.use_amp = True
            policy.config.device = "cuda"
            policy.config.n_action_steps = 1
            policy.config.num_steps = 10
            policy.model.config.num_steps = 10
            policy = policy.eval().to("cuda")
        preprocessor, postprocessor = make_pre_post_processors(
            policy_cfg=config.policy, pretrained_path=config.policy.pretrained_path,
            preprocessor_overrides={"device_processor": {"device": "cuda"},
                                    "rename_observations_processor": {"rename_map": config.rename_map}},
        )
        env_pre, env_post = make_env_pre_post_processors(env_cfg=config.env, policy_cfg=config.policy)
        with torch.no_grad():
            info = eval_policy_all(
                envs=envs, policy=policy, env_preprocessor=env_pre, env_postprocessor=env_post,
                preprocessor=preprocessor, postprocessor=postprocessor,
                n_episodes=config.eval.n_episodes,
                max_episodes_rendered=0, videos_dir=None, return_episode_data=False,
                start_seed=config.seed, max_parallel_tasks=config.env.max_parallel_tasks,
            )
    finally:
        close_envs(envs)
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "eval_info.json", info)
    return {"backend": backend, "suite": suite, "export": str(export) if export else None,
            "episodes_per_task": n_episodes, "seed": seed,
            "pc_success": info["overall"]["pc_success"],
            "path": str(output / "eval_info.json")}


def evaluate_onnx(*, export: Path, suite: str, n_episodes: int, seed: int,
                  output: Path, task_ids: list[int] | None = None) -> dict:
    return evaluate_shared(backend="onnx", export=export, suite=suite,
                           n_episodes=n_episodes, seed=seed, output=output, task_ids=task_ids)
