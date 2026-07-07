from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from typing import Any

import jax
import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "policy"))
sys.path.insert(0, str(REPO_ROOT / "description" / "utils"))

from envs import CONFIGS_PATH  # noqa: E402
from generate_episode_instructions import generate_episode_descriptions  # noqa: E402


def _load_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.load(f.read(), Loader=yaml.FullLoader)


def _get_embodiment_file(embodiment_type: str) -> str:
    embodiment_config_path = Path(CONFIGS_PATH) / "_embodiment_config.yml"
    embodiment_types = _load_yaml(embodiment_config_path)
    robot_file = embodiment_types[embodiment_type]["file_path"]
    if robot_file is None:
        raise RuntimeError(f"No embodiment file for {embodiment_type}")
    return robot_file


def _get_embodiment_config(robot_file: str) -> dict:
    return _load_yaml(Path(robot_file) / "config.yml")


def _episode_id_from_seed(seed: int, seed_index: int, start_seed: int, mode: str) -> int:
    if mode in {"seed_delta", "seed-delta", "delta"} and int(seed) >= int(start_seed):
        return int(seed) - int(start_seed)
    return int(seed_index)


def _build_task_args(task_name: str, task_config: str) -> dict:
    args = _load_yaml(REPO_ROOT / "task_config" / f"{task_config}.yml")
    args["task_name"] = task_name
    args["task_config"] = task_config
    embodiment_type = args["embodiment"]
    if len(embodiment_type) == 1:
        args["left_robot_file"] = _get_embodiment_file(embodiment_type[0])
        args["right_robot_file"] = _get_embodiment_file(embodiment_type[0])
        args["dual_arm_embodied"] = True
    elif len(embodiment_type) == 3:
        args["left_robot_file"] = _get_embodiment_file(embodiment_type[0])
        args["right_robot_file"] = _get_embodiment_file(embodiment_type[1])
        args["embodiment_dis"] = embodiment_type[2]
        args["dual_arm_embodied"] = False
    else:
        raise ValueError("embodiment items should be 1 or 3")
    args["left_embodiment_config"] = _get_embodiment_config(args["left_robot_file"])
    args["right_embodiment_config"] = _get_embodiment_config(args["right_robot_file"])

    camera_cfg = _load_yaml(Path(CONFIGS_PATH) / "_camera_config.yml")
    head_camera_type = args["camera"]["head_camera_type"]
    args["head_camera_h"] = camera_cfg[head_camera_type]["h"]
    args["head_camera_w"] = camera_cfg[head_camera_type]["w"]
    args["policy_name"] = "PI05_LatentCorr"
    args["ckpt_setting"] = "pi05_compare_openloop_stage1_step0"
    args["eval_mode"] = True
    args["eval_video_log"] = False
    args["render_freq"] = 0
    return args


def _load_env(task_name: str):
    import importlib

    envs_module = importlib.import_module(f"envs.{task_name}")
    env_class = getattr(envs_module, task_name)
    return env_class()


def _array_hash(value: Any) -> str:
    arr = np.asarray(value, dtype=np.float32)
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


def _stats_summary(name: str, actions: np.ndarray, qpos: np.ndarray | None = None) -> dict[str, Any]:
    arr = np.asarray(actions, dtype=np.float32)
    action14 = arr[..., :14]
    flat = action14.reshape(-1, action14.shape[-1])
    result: dict[str, Any] = {
        "name": name,
        "shape": list(arr.shape),
        "first": flat[0].astype(float).tolist(),
        "min": flat.min(axis=0).astype(float).tolist(),
        "max": flat.max(axis=0).astype(float).tolist(),
        "mean": flat.mean(axis=0).astype(float).tolist(),
        "std": flat.std(axis=0).astype(float).tolist(),
        "left_gripper_range": [float(flat[:, 6].min()), float(flat[:, 6].max())],
        "right_gripper_range": [float(flat[:, 13].min()), float(flat[:, 13].max())],
    }
    if qpos is not None:
        delta = flat - np.asarray(qpos, dtype=np.float32).reshape(1, -1)
        result["delta_abs_mean"] = np.abs(delta).mean(axis=0).astype(float).tolist()
        result["delta_abs_max"] = np.abs(delta).max(axis=0).astype(float).tolist()
    return result


def _transform_name(transform: Any) -> str:
    cls = type(transform)
    fields = []
    for attr in ("adapt_to_pi", "use_quantiles", "mask", "model_action_dim", "action_horizon", "action_dim"):
        if hasattr(transform, attr):
            value = getattr(transform, attr)
            if attr == "mask" and value is not None:
                value = "".join("1" if bool(v) else "0" for v in value)
            fields.append(f"{attr}={value}")
    suffix = f"({', '.join(fields)})" if fields else ""
    return f"{cls.__module__}.{cls.__name__}{suffix}"


def _set_torch_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-name", default="pick_dual_bottles")
    parser.add_argument("--task-config", default="demo_clean")
    parser.add_argument("--seed", type=int, default=100000)
    parser.add_argument("--seed-index", type=int, default=0)
    parser.add_argument("--seed-episode-mode", default="seed_delta")
    parser.add_argument("--train-config-name", default="pi05_aloha_robotwin_singleview_base")
    parser.add_argument("--model-name", default="pi05_incoming_multitask5_headonly_20000_20260630")
    parser.add_argument("--checkpoint-id", default="20000")
    parser.add_argument("--checkpoint-base-dir", default="/data/weights/pi05_latentcorr_checkpoints")
    parser.add_argument("--assets-base-dir", default=str(REPO_ROOT / "policy" / "PI05_LatentCorr" / "outputs" / "assets"))
    parser.add_argument("--asset-repo-id", default="multitask5_demo_clean_50_headonly")
    parser.add_argument("--stage1-ckpt", required=True)
    parser.add_argument("--camera-mode", default="head_only")
    parser.add_argument("--pi0-step", type=int, default=50)
    parser.add_argument("--action-horizon", type=int, default=50)
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--torch-seed", type=int, default=0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    task_args = _build_task_args(args.task_name, args.task_config)
    env = _load_env(args.task_name)
    episode_id = _episode_id_from_seed(args.seed, args.seed_index, 100000, args.seed_episode_mode)

    env.setup_demo(now_ep_num=episode_id, seed=args.seed, is_test=True, **task_args)
    episode_info = env.play_once()
    env.close_env()
    if not (env.plan_success and env.check_success()):
        raise RuntimeError(f"Expert check failed for seed={args.seed}, episode_id={episode_id}")

    env.setup_demo(now_ep_num=episode_id, seed=args.seed, is_test=True, **task_args)
    episode_meta = episode_info.get("info", {}) if isinstance(episode_info, dict) else {}
    random.seed(args.seed)
    np.random.seed(args.seed)
    generated = generate_episode_descriptions(args.task_name, [episode_meta], 1)
    instruction_candidates = generated[0].get("unseen", []) if generated else []
    instruction = np.random.choice(instruction_candidates) if instruction_candidates else None
    env.set_instruction(instruction=instruction)
    observation = env.get_obs()
    instruction = env.get_instruction()
    env.close_env()

    from policy.PI05_LatentCorr.deploy_policy import (
        PI0LatentStage1Deploy,
        PI0OpenLoopModel,
        _extract_runtime_obs,
        _load_checkpoint_norm_stats,
        encode_obs,
    )
    from policy.PI05_LatentCorr.common import resolve_checkpoint_dir
    from openpi.models import model as openpi_model
    from openpi.shared import normalize as openpi_normalize

    common_args = {
        "train_config_name": args.train_config_name,
        "camera_mode": args.camera_mode,
        "pi0_step": args.pi0_step,
        "assets_base_dir": args.assets_base_dir,
        "asset_repo_id": args.asset_repo_id,
        "device": args.device,
        "action_horizon": args.action_horizon,
    }
    openloop_args = {
        **common_args,
        "model_name": args.model_name,
        "checkpoint_id": args.checkpoint_id,
        "checkpoint_base_dir": args.checkpoint_base_dir,
        "inference_mode": "base",
    }
    stage1_args = {
        **common_args,
        "stage1_ckpt": args.stage1_ckpt,
        "latent_ckpt_path": args.stage1_ckpt,
        "inference_mode": "base",
        "num_steps": args.num_steps,
    }

    original = PI0OpenLoopModel(openloop_args)
    original.set_language(instruction)
    images, qpos = encode_obs(observation, args.camera_mode)
    original.update_observation_window(images, qpos)

    stage1 = PI0LatentStage1Deploy(stage1_args)
    stage1.set_language(instruction)
    runtime_obs = _extract_runtime_obs(observation, args.camera_mode)

    stage1_load_meta = stage1.load_meta

    obs = {
        "state": np.asarray(qpos, dtype=np.float32),
        "images": {name: np.asarray(image) for name, image in images.items()},
        "prompt": instruction,
    }
    original_inputs = jax.tree.map(lambda x: x, obs)
    original_inputs = original.policy._input_transform(original_inputs)
    original_torch_inputs = jax.tree.map(
        lambda x: torch.from_numpy(np.array(x)).to(args.device)[None, ...],
        original_inputs,
    )
    original_observation = openpi_model.Observation.from_dict(original_torch_inputs)

    _set_torch_seed(args.torch_seed)
    with torch.no_grad():
        original_norm = original.policy._sample_actions(args.device, original_observation, num_steps=args.num_steps)
    original_norm_np = original_norm[0].detach().cpu().numpy()
    original_outputs = {
        "state": original_torch_inputs["state"][0].detach().cpu().numpy(),
        "actions": original_norm_np,
    }
    original_transformed: list[dict[str, Any]] = [_stats_summary("original_norm_model_output", original_norm_np)]
    current = jax.tree.map(lambda x: x, original_outputs)
    for idx, transform in enumerate(original.policy._output_transform.transforms):
        current = transform(current)
        original_transformed.append(
            _stats_summary(f"original_{idx:02d}_{_transform_name(transform)}", current["actions"], np.asarray(qpos))
        )
    original_final = np.asarray(current["actions"], dtype=np.float32)

    _set_torch_seed(args.torch_seed)
    with torch.no_grad():
        stage1_norm = stage1._predict_chunk(runtime_obs)
    stage1_norm_np = stage1_norm[0].detach().cpu().numpy()
    stage1_denorm = stage1._post_process(stage1_norm)
    stage1_qpos_norm = stage1._normalize_state(np.asarray(qpos, dtype=np.float32))[0].detach().cpu().numpy()

    # Check the actual eval-facing get_action result as well.
    stage1.reset_observation_windows()
    stage1.set_language(instruction)
    _set_torch_seed(args.torch_seed)
    stage1_get_action = np.asarray(stage1.get_action(observation), dtype=np.float32)

    checkpoint_dir = resolve_checkpoint_dir(
        train_config_name=args.train_config_name,
        exp_name=args.model_name,
        checkpoint_id=args.checkpoint_id,
        checkpoint_base_dir=args.checkpoint_base_dir,
    )
    original_stats = _load_checkpoint_norm_stats(Path(checkpoint_dir), args.asset_repo_id)
    stage1_stats_root = Path(args.assets_base_dir).expanduser().resolve() / args.train_config_name / args.asset_repo_id
    stage1_stats = openpi_normalize.load(stage1_stats_root)

    original_final_14 = original_final[:, :14]
    stage1_denorm_14 = stage1_denorm[:, :14]
    horizon = min(original_final_14.shape[0], stage1_denorm_14.shape[0])
    diff = original_final_14[:horizon] - stage1_denorm_14[:horizon]

    result = {
        "task_name": args.task_name,
        "seed": args.seed,
        "episode_id": episode_id,
        "instruction": None if instruction is None else str(instruction),
        "torch_seed": args.torch_seed,
        "num_steps": args.num_steps,
        "qpos_raw": np.asarray(qpos, dtype=np.float32).astype(float).tolist(),
        "original": {
            "checkpoint_dir": str(checkpoint_dir),
            "input_state_after_transforms": np.asarray(original_inputs["state"], dtype=np.float32).astype(float).tolist(),
            "input_state_hash": _array_hash(original_inputs["state"]),
            "output_transforms": [_transform_name(t) for t in original.policy._output_transform.transforms],
            "summaries": original_transformed,
            "final_summary": _stats_summary("original_final_denorm", original_final, np.asarray(qpos)),
            "norm_stats": {
                "state_mean_hash": _array_hash(original_stats["state"].mean),
                "state_std_hash": _array_hash(original_stats["state"].std),
                "action_mean_hash": _array_hash(original_stats["actions"].mean),
                "action_std_hash": _array_hash(original_stats["actions"].std),
            },
        },
        "stage1": {
            "stage1_ckpt": str(Path(args.stage1_ckpt).expanduser().resolve()),
            "qpos_norm": stage1_qpos_norm.astype(float).tolist(),
            "qpos_norm_hash": _array_hash(stage1_qpos_norm),
            "norm_summary": _stats_summary("stage1_norm_model_output", stage1_norm_np),
            "denorm_summary": _stats_summary("stage1_denorm", stage1_denorm, np.asarray(qpos)),
            "get_action_summary": _stats_summary("stage1_get_action_eval_facing", stage1_get_action, np.asarray(qpos)),
            "norm_stats": {
                "root": str(stage1_stats_root),
                "state_mean_hash": _array_hash(stage1_stats["state"].mean),
                "state_std_hash": _array_hash(stage1_stats["state"].std),
                "action_mean_hash": _array_hash(stage1_stats["actions"].mean),
                "action_std_hash": _array_hash(stage1_stats["actions"].std),
            },
            "load_meta": {
                "missing_count": len(stage1_load_meta["missing_keys"]),
                "unexpected_count": len(stage1_load_meta["unexpected_keys"]),
                "missing_first50": stage1_load_meta["missing_keys"][:50],
                "unexpected_first50": stage1_load_meta["unexpected_keys"][:50],
                "latent_heads_initialized": stage1_load_meta["latent_heads_initialized"],
                "step": stage1_load_meta["step"],
            },
        },
        "diff": {
            "horizon": int(horizon),
            "l2": float(np.linalg.norm(diff)),
            "mean_abs": float(np.abs(diff).mean()),
            "max_abs": float(np.abs(diff).max()),
            "first_action_diff": diff[0].astype(float).tolist(),
            "per_dim_mean_abs": np.abs(diff).mean(axis=0).astype(float).tolist(),
        },
    }

    out = Path(args.output).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    np.savez_compressed(
        out.with_suffix(".npz"),
        qpos=np.asarray(qpos, dtype=np.float32),
        original_norm=original_norm_np,
        original_final=original_final,
        stage1_norm=stage1_norm_np,
        stage1_denorm=stage1_denorm,
        stage1_get_action=stage1_get_action,
        diff=diff,
    )
    print(json.dumps({
        "output": str(out),
        "original_final_shape": list(original_final.shape),
        "stage1_denorm_shape": list(stage1_denorm.shape),
        "stage1_get_action_shape": list(stage1_get_action.shape),
        "diff_l2": result["diff"]["l2"],
        "diff_mean_abs": result["diff"]["mean_abs"],
        "diff_max_abs": result["diff"]["max_abs"],
        "original_state_hash": result["original"]["input_state_hash"],
        "stage1_qpos_norm_hash": result["stage1"]["qpos_norm_hash"],
        "original_action_stats_hash": result["original"]["norm_stats"]["action_mean_hash"],
        "stage1_action_stats_hash": result["stage1"]["norm_stats"]["action_mean_hash"],
        "missing_count": result["stage1"]["load_meta"]["missing_count"],
        "unexpected_count": result["stage1"]["load_meta"]["unexpected_count"],
    }, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("OPENPI_DISABLE_TORCH_COMPILE", "1")
    main()
