from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np

from .common import build_train_config, prepare_openpi_imports


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("Compute PI0/OpenPI state/action norm stats from converted RoboTwin hdf5 episodes")
    parser.add_argument("--processed-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--train-config-name", default=None)
    parser.add_argument("--repo-id", default=None)
    parser.add_argument("--camera-mode", default="head_only")
    parser.add_argument(
        "--apply-openpi-transforms",
        action="store_true",
        help="Apply the train config's data transforms before computing stats.",
    )
    return parser


def _build_transform(args: argparse.Namespace):
    if not args.apply_openpi_transforms:
        return None
    if not args.train_config_name or not args.repo_id:
        raise ValueError("--apply-openpi-transforms requires --train-config-name and --repo-id")

    prepare_openpi_imports()
    import openpi.transforms as openpi_transforms

    cfg = build_train_config(
        train_config_name=args.train_config_name,
        repo_id=args.repo_id,
        exp_name="norm_stats",
        camera_mode=args.camera_mode,
    )
    data_cfg = cfg.data.create(cfg.assets_dirs, cfg.model)
    return openpi_transforms.compose(
        [
            *data_cfg.repack_transforms.inputs,
            *data_cfg.data_transforms.inputs,
        ]
    )


def main() -> None:
    args = build_argparser().parse_args()
    prepare_openpi_imports()
    from openpi.shared import normalize

    processed_dir = Path(args.processed_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    norm_path = output_dir / "norm_stats.json"
    if norm_path.is_file() and not args.overwrite:
        print(f"[PI05_LatentCorr] norm stats already exist: {norm_path}", flush=True)
        return

    hdf5_files = sorted(processed_dir.glob("episode_*/episode_*.hdf5"))
    if not hdf5_files:
        hdf5_files = sorted(processed_dir.glob("episode_*.hdf5"))
    if not hdf5_files:
        raise FileNotFoundError(f"No converted episode hdf5 files found under {processed_dir}")

    stats = {"state": normalize.RunningStats(), "actions": normalize.RunningStats()}
    transform = _build_transform(args)
    frames_seen = 0
    for hdf5_path in hdf5_files:
        with h5py.File(hdf5_path, "r") as root:
            state_batch = np.asarray(root["observations/qpos"][()], dtype=np.float32)
            action_batch = np.asarray(root["action"][()], dtype=np.float32)

        if args.max_frames is not None and frames_seen + state_batch.shape[0] > int(args.max_frames):
            keep = int(args.max_frames) - frames_seen
            if keep <= 0:
                break
            state_batch = state_batch[:keep]
            action_batch = action_batch[:keep]
        if state_batch.size == 0:
            continue

        if transform is not None:
            transformed_states = []
            transformed_actions = []
            dummy_image = np.zeros((3, 1, 1), dtype=np.uint8)
            for state, action in zip(state_batch, action_batch):
                sample = {
                    "observation.state": state.copy(),
                    "observation.images.cam_high": dummy_image,
                    "action": action[None, :].copy(),
                    "prompt": "",
                }
                out = transform(sample)
                transformed_states.append(np.asarray(out["state"], dtype=np.float32))
                transformed_actions.append(np.asarray(out["actions"], dtype=np.float32)[0])
            state_batch = np.stack(transformed_states, axis=0)
            action_batch = np.stack(transformed_actions, axis=0)

        stats["state"].update(state_batch)
        stats["actions"].update(action_batch)
        frames_seen += int(state_batch.shape[0])
        if args.max_frames is not None and frames_seen >= int(args.max_frames):
            break

    if frames_seen < 2:
        raise ValueError(f"Cannot compute norm stats from fewer than 2 frames under {processed_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    normalize.save(output_dir, {key: value.get_statistics() for key, value in stats.items()})
    print(f"[PI05_LatentCorr] wrote norm stats: {norm_path} frames={frames_seen}", flush=True)


if __name__ == "__main__":
    main()
