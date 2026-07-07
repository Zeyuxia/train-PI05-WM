from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from torch.utils.data import Dataset

from .common import DEFAULT_ASSETS_BASE_DIR, build_train_config
from .multitask_utils import MultiTaskSpec
from .stage1_dataset import _decode_jpeg


def _episode_hdf5_path(processed_dir: str | Path, episode_id: int) -> Path:
    episode_dir = Path(processed_dir).expanduser().resolve() / f"episode_{episode_id}"
    nested = episode_dir / f"episode_{episode_id}.hdf5"
    if nested.is_file():
        return nested
    direct = Path(processed_dir).expanduser().resolve() / f"episode_{episode_id}.hdf5"
    if direct.is_file():
        return direct
    raise FileNotFoundError(f"episode_{episode_id}.hdf5 not found under {processed_dir}")


class PI05OpenLoopMultiTaskDataset(Dataset):
    """Offline HDF5 multitask imitation dataset for PI0.5 open-loop base training."""

    def __init__(
        self,
        task_specs: list[MultiTaskSpec],
        *,
        action_horizon: int = 50,
        prompt_mode: str = "random",
        samples_per_epoch: int | None = None,
        task_sampling: str = "frame_balanced",
        train_config_name: str = "pi05_aloha_robotwin_singleview_base",
        assets_base_dir: str | Path = DEFAULT_ASSETS_BASE_DIR,
    ):
        self.task_specs = list(task_specs)
        self.action_horizon = int(action_horizon)
        self.prompt_mode = str(prompt_mode)
        self.task_sampling = str(task_sampling)
        self.train_config_name = str(train_config_name)
        self.assets_base_dir = assets_base_dir
        self._sample_index: list[tuple[int, int, Path, int]] = []
        self._sample_index_by_task: list[list[tuple[int, int, Path, int]]] = []
        self._transforms: dict[int, Any] = {}

        if self.task_sampling not in {"frame_balanced", "task_balanced"}:
            raise ValueError(f"Unsupported task_sampling={self.task_sampling!r}")

        for task_idx, spec in enumerate(self.task_specs):
            self._transforms[task_idx] = self._build_transform(spec)
            task_samples: list[tuple[int, int, Path, int]] = []
            processed_dir = Path(spec.processed_dir)
            episode_dirs = sorted(path for path in processed_dir.glob("episode_*") if path.is_dir())
            for episode_dir in episode_dirs:
                episode_id = int(episode_dir.name.split("_")[-1])
                hdf5_path = _episode_hdf5_path(processed_dir, episode_id)
                with h5py.File(hdf5_path, "r") as root:
                    ep_len = int(root["action"].shape[0])
                if ep_len <= 0:
                    continue
                for start_ts in range(ep_len):
                    sample_ref = (task_idx, episode_id, hdf5_path, start_ts)
                    self._sample_index.append(sample_ref)
                    task_samples.append(sample_ref)
            if not task_samples:
                raise ValueError(f"No valid open-loop samples found for task={spec.task_name}")
            self._sample_index_by_task.append(task_samples)

        if not self._sample_index:
            raise ValueError("No valid multitask open-loop samples found")
        self.samples_per_epoch = int(samples_per_epoch or len(self._sample_index))

    def _build_transform(self, spec: MultiTaskSpec):
        import openpi.transforms as openpi_transforms

        cfg = build_train_config(
            train_config_name=self.train_config_name,
            repo_id=spec.repo_id,
            exp_name="openloop_multitask_transform_probe",
            camera_mode=spec.camera_mode,
            asset_id=spec.repo_id,
            assets_base_dir=self.assets_base_dir,
            action_horizon=self.action_horizon,
        )
        data_cfg = cfg.data.create(cfg.assets_dirs, cfg.model)
        if data_cfg.norm_stats is None:
            raise FileNotFoundError(
                f"Norm stats not found for {spec.repo_id} under {cfg.assets_dirs / spec.repo_id}"
            )
        return openpi_transforms.compose(
            [
                *data_cfg.repack_transforms.inputs,
                *data_cfg.data_transforms.inputs,
                openpi_transforms.Normalize(data_cfg.norm_stats, use_quantiles=data_cfg.use_quantile_norm),
                *data_cfg.model_transforms.inputs,
            ]
        )

    def __len__(self) -> int:
        return self.samples_per_epoch

    def _choose_prompt(self, episode_dir: Path, default_task_name: str) -> str:
        instruction_path = episode_dir / "instructions.json"
        if not instruction_path.is_file():
            return default_task_name.replace("_", " ")
        payload = json.loads(instruction_path.read_text())
        instructions = payload.get("instructions", [])
        if not instructions:
            return default_task_name.replace("_", " ")
        if self.prompt_mode == "first":
            return str(instructions[0])
        return str(random.choice(instructions))

    @staticmethod
    def _pad_action_window(actions: np.ndarray, start_ts: int, horizon: int) -> np.ndarray:
        action_dim = int(actions.shape[1])
        padded = np.zeros((horizon, action_dim), dtype=np.float32)
        if start_ts < actions.shape[0]:
            action_slice = actions[start_ts : start_ts + horizon].astype(np.float32)
            padded[: int(action_slice.shape[0])] = action_slice
        return padded

    def __getitem__(self, index: int) -> dict[str, Any]:
        if self.task_sampling == "task_balanced":
            task_idx = int(index) % len(self._sample_index_by_task)
            task_samples = self._sample_index_by_task[task_idx]
            sample_idx = (int(index) // len(self._sample_index_by_task)) % len(task_samples)
            _, episode_id, hdf5_path, start_ts = task_samples[sample_idx]
        else:
            sample_idx = int(index) % len(self._sample_index)
            task_idx, episode_id, hdf5_path, start_ts = self._sample_index[sample_idx]
        spec = self.task_specs[task_idx]
        prompt = self._choose_prompt(hdf5_path.parent, spec.task_name)

        with h5py.File(hdf5_path, "r") as root:
            actions_raw = root["action"][()]
            qpos_raw = root["observations/qpos"][()]
            image_ds = root["observations/images/cam_high"]

            image = _decode_jpeg(image_ds[start_ts])
            image_chw = np.transpose(image, (2, 0, 1))
            qpos = qpos_raw[start_ts].astype(np.float32)
            action_chunk = self._pad_action_window(actions_raw, start_ts, self.action_horizon)

        sample = {
            "observation.state": qpos,
            "observation.images.cam_high": image_chw.astype(np.uint8),
            "action": action_chunk,
            "prompt": prompt,
        }
        return self._transforms[task_idx](sample)


def build_openloop_multitask_dataset(
    *,
    task_specs: list[MultiTaskSpec],
    action_horizon: int = 50,
    prompt_mode: str = "random",
    samples_per_epoch: int | None = None,
    task_sampling: str = "frame_balanced",
    train_config_name: str = "pi05_aloha_robotwin_singleview_base",
    assets_base_dir: str | Path = DEFAULT_ASSETS_BASE_DIR,
) -> PI05OpenLoopMultiTaskDataset:
    return PI05OpenLoopMultiTaskDataset(
        task_specs,
        action_horizon=action_horizon,
        prompt_mode=prompt_mode,
        samples_per_epoch=samples_per_epoch,
        task_sampling=task_sampling,
        train_config_name=train_config_name,
        assets_base_dir=assets_base_dir,
    )
