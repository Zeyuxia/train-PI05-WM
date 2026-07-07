from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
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
    args["ckpt_setting"] = "pi05_dump_initial_action"
    args["eval_mode"] = True
    args["eval_video_log"] = False
    args["render_freq"] = 0
    return args


def _load_env(task_name: str):
    import importlib

    envs_module = importlib.import_module(f"envs.{task_name}")
    env_class = getattr(envs_module, task_name)
    return env_class()


def _load_policy(args: argparse.Namespace):
    from policy.PI05_LatentCorr.deploy_policy import get_model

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
    return get_model(usr_args)


def _summarize_actions(actions: np.ndarray, qpos: np.ndarray) -> dict:
    action14 = actions[:, :14]
    delta = action14 - qpos.reshape(1, -1)
    return {
        "shape": list(actions.shape),
        "first_action": action14[0].astype(float).tolist(),
        "last_action": action14[-1].astype(float).tolist(),
        "qpos": qpos.astype(float).tolist(),
        "delta_first": delta[0].astype(float).tolist(),
        "action_min": action14.min(axis=0).astype(float).tolist(),
        "action_max": action14.max(axis=0).astype(float).tolist(),
        "delta_abs_mean": np.abs(delta).mean(axis=0).astype(float).tolist(),
        "delta_abs_max": np.abs(delta).max(axis=0).astype(float).tolist(),
        "left_gripper_range": [float(action14[:, 6].min()), float(action14[:, 6].max())],
        "right_gripper_range": [float(action14[:, 13].min()), float(action14[:, 13].max())],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-name", required=True)
    parser.add_argument("--task-config", default="demo_clean")
    parser.add_argument("--seed", type=int, default=100000)
    parser.add_argument("--seed-index", type=int, default=0)
    parser.add_argument("--seed-episode-mode", default="index")
    parser.add_argument("--train-config-name", default="pi05_aloha_robotwin_singleview_base")
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--checkpoint-id", required=True)
    parser.add_argument("--asset-repo-id", required=True)
    parser.add_argument("--camera-mode", default="head_only")
    parser.add_argument("--pi0-step", type=int, default=32)
    parser.add_argument("--action-horizon", type=int, default=None)
    parser.add_argument("--checkpoint-base-dir", default=str(REPO_ROOT / "policy" / "PI05_LatentCorr" / "outputs" / "checkpoints"))
    parser.add_argument("--assets-base-dir", default=str(REPO_ROOT / "policy" / "PI05_LatentCorr" / "outputs" / "assets"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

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
    instruction_candidates = []
    generated = generate_episode_descriptions(args.task_name, [episode_meta], 1)
    if generated:
        instruction_candidates = generated[0].get("unseen", []) or []
    instruction = np.random.choice(instruction_candidates) if instruction_candidates else None
    env.set_instruction(instruction=instruction)

    model = _load_policy(args)
    model.set_language(env.get_instruction())
    observation = env.get_obs()
    from policy.PI05_LatentCorr.deploy_policy import encode_obs

    images, qpos = encode_obs(observation, args.camera_mode)
    model.update_observation_window(images, qpos)
    actions = np.asarray(model.get_action(), dtype=np.float32)
    env.close_env()

    summary = {
        "task_name": args.task_name,
        "task_config": args.task_config,
        "seed": args.seed,
        "episode_id": episode_id,
        "instruction": None if instruction is None else str(instruction),
        "model_name": args.model_name,
        "checkpoint_id": args.checkpoint_id,
        "asset_repo_id": args.asset_repo_id,
        "action_horizon": args.action_horizon,
        "pi0_step": args.pi0_step,
        "actions": _summarize_actions(actions, np.asarray(qpos, dtype=np.float32)),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    np.savez_compressed(out_dir / "action_dump.npz", actions=actions, qpos=np.asarray(qpos, dtype=np.float32))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    os.environ.setdefault("OPENPI_DISABLE_TORCH_COMPILE", "1")
    main()
