from __future__ import annotations

import argparse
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
    args["ckpt_setting"] = "pi05_trace_action_pipeline"
    args["eval_mode"] = True
    args["eval_video_log"] = False
    args["render_freq"] = 0
    return args


def _load_env(task_name: str):
    import importlib

    envs_module = importlib.import_module(f"envs.{task_name}")
    env_class = getattr(envs_module, task_name)
    return env_class()


def _summarize(name: str, outputs: dict[str, Any], qpos: np.ndarray | None = None) -> dict[str, Any]:
    actions = np.asarray(outputs["actions"], dtype=np.float32)
    action14 = actions[:, :14]
    result: dict[str, Any] = {
        "name": name,
        "shape": list(actions.shape),
        "first": action14[0].astype(float).tolist(),
        "min": action14.min(axis=0).astype(float).tolist(),
        "max": action14.max(axis=0).astype(float).tolist(),
        "mean": action14.mean(axis=0).astype(float).tolist(),
        "left_gripper_range": [float(action14[:, 6].min()), float(action14[:, 6].max())],
        "right_gripper_range": [float(action14[:, 13].min()), float(action14[:, 13].max())],
    }
    if qpos is not None:
        delta = action14 - qpos.reshape(1, -1)
        result["delta_abs_mean"] = np.abs(delta).mean(axis=0).astype(float).tolist()
    if "state" in outputs:
        state = np.asarray(outputs["state"], dtype=np.float32)
        result["state_first14"] = state.reshape(-1, state.shape[-1])[0, :14].astype(float).tolist()
    return result


def _transform_name(transform: Any) -> str:
    cls = type(transform)
    fields = []
    for attr in ("adapt_to_pi", "use_quantiles", "mask"):
        if hasattr(transform, attr):
            value = getattr(transform, attr)
            if attr == "mask" and value is not None:
                value = "".join("1" if bool(v) else "0" for v in value)
            fields.append(f"{attr}={value}")
    suffix = f"({', '.join(fields)})" if fields else ""
    return f"{cls.__module__}.{cls.__name__}{suffix}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-name", required=True)
    parser.add_argument("--task-config", default="demo_clean")
    parser.add_argument("--seed", type=int, default=100000)
    parser.add_argument("--seed-index", type=int, default=0)
    parser.add_argument("--seed-episode-mode", default="index")
    parser.add_argument("--train-config-name", default="pi05_aloha_full_base")
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--checkpoint-id", required=True)
    parser.add_argument("--asset-repo-id", required=True)
    parser.add_argument("--camera-mode", default="head_only")
    parser.add_argument("--pi0-step", type=int, default=50)
    parser.add_argument("--action-horizon", type=int, default=None)
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--checkpoint-base-dir", default=str(REPO_ROOT / "policy" / "PI05_LatentCorr" / "outputs" / "checkpoints"))
    parser.add_argument("--assets-base-dir", default=str(REPO_ROOT / "policy" / "PI05_LatentCorr" / "outputs" / "assets"))
    parser.add_argument("--device", default="cuda:0")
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

    usr_args = {
        "train_config_name": args.train_config_name,
        "model_name": args.model_name,
        "checkpoint_id": args.checkpoint_id,
        "camera_mode": args.camera_mode,
        "pi0_step": args.pi0_step,
        "checkpoint_base_dir": args.checkpoint_base_dir,
        "assets_base_dir": args.assets_base_dir,
        "asset_repo_id": args.asset_repo_id,
        "device": args.device,
        "inference_mode": "base",
    }
    if args.action_horizon is not None:
        usr_args["action_horizon"] = args.action_horizon
    from policy.PI05_LatentCorr.deploy_policy import encode_obs, get_model

    model = get_model(usr_args)
    model.set_language(env.get_instruction())
    observation = env.get_obs()
    images, qpos = encode_obs(observation, args.camera_mode)
    obs = {
        "state": np.asarray(qpos, dtype=np.float32),
        "images": {name: np.asarray(image) for name, image in images.items()},
        "prompt": model.instruction,
    }
    env.close_env()

    policy = model.policy
    inputs = jax.tree.map(lambda x: x, obs)
    inputs = policy._input_transform(inputs)
    torch_inputs = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(args.device)[None, ...], inputs)
    observation_obj = policy._model.Observation.from_dict(torch_inputs) if hasattr(policy._model, "Observation") else None
    if observation_obj is None:
        from openpi.models import model as openpi_model

        observation_obj = openpi_model.Observation.from_dict(torch_inputs)

    with torch.no_grad():
        actions = policy._sample_actions(args.device, observation_obj, num_steps=args.num_steps)
    outputs = {
        "state": torch_inputs["state"][0].detach().cpu().numpy(),
        "actions": actions[0].detach().cpu().numpy(),
    }

    summaries = [_summarize("raw_model_output", outputs)]
    current = jax.tree.map(lambda x: x, outputs)
    for idx, transform in enumerate(policy._output_transform.transforms):
        current = transform(current)
        summaries.append(_summarize(f"{idx:02d}_{_transform_name(transform)}", current, qpos=np.asarray(qpos, dtype=np.float32)))

    result = {
        "task_name": args.task_name,
        "seed": args.seed,
        "episode_id": episode_id,
        "instruction": None if instruction is None else str(instruction),
        "train_config_name": args.train_config_name,
        "model_name": args.model_name,
        "checkpoint_id": args.checkpoint_id,
        "asset_repo_id": args.asset_repo_id,
        "camera_mode": args.camera_mode,
        "action_horizon": args.action_horizon,
        "num_steps": args.num_steps,
        "qpos": np.asarray(qpos, dtype=np.float32).astype(float).tolist(),
        "input_state_after_transforms": np.asarray(inputs["state"], dtype=np.float32).astype(float).tolist(),
        "output_transforms": [_transform_name(t) for t in policy._output_transform.transforms],
        "summaries": summaries,
    }
    out = Path(args.output).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("train_config_name", "model_name", "checkpoint_id", "output_transforms")}, indent=2))
    for summary in summaries:
        print(summary["name"], "left_gripper_range=", summary["left_gripper_range"], "right_gripper_range=", summary["right_gripper_range"])


if __name__ == "__main__":
    os.environ.setdefault("OPENPI_DISABLE_TORCH_COMPILE", "1")
    main()
