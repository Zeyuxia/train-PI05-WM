from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data._utils.collate import default_collate

from .act_aligned_correction import ACTAlignedCorrectionBuilder, build_act_aligned_cfg_from_args
from .evac_interface import EvacLatentTeacher
from .multitask_failure_dataset import build_multitask_failure_table_dataset
from .multitask_utils import resolve_multitask_specs
from .stage1_multitask_dataset import build_multitask_stage1_dataset
from .train_stage1 import cleanup_distributed, init_distributed_if_needed, set_seed, split_batch_device
from .train_stage1_unified_failure_multitask_latent import (
    build_argparser as build_train_argparser,
    build_model,
    build_normal_wm_rollout_latent,
    prepare_failure_batch,
)
from .train_stage2_latent import PI0NormAdapter
from .utils_latent import load_raw_episode


def build_argparser():
    parser = build_train_argparser()
    parser.description = "Precompute PI0.5 normal/failure WM rollout latent cache"
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--num-normal-cache-samples", type=int, default=40000)
    parser.add_argument("--num-failure-cache-samples", type=int, default=20000)
    parser.add_argument("--cache-normal", type=lambda x: str(x).lower() in {"1", "true", "yes", "y"}, default=True)
    parser.add_argument("--cache-failure", type=lambda x: str(x).lower() in {"1", "true", "yes", "y"}, default=True)
    parser.add_argument("--cache-dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    parser.add_argument("--cache-shard-size", type=int, default=64)
    parser.add_argument("--max-failure-attempt-factor", type=float, default=5.0)
    parser.set_defaults(output_dir="/tmp/pi05_latent_cache_unused_train_output")
    return parser


def _dtype_from_name(name: str) -> torch.dtype:
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    return torch.float32


def _to_cpu_cache(value: Any, dtype: torch.dtype) -> Any:
    if isinstance(value, torch.Tensor):
        out = value.detach().cpu()
        if out.is_floating_point():
            out = out.to(dtype=dtype)
        return out
    if isinstance(value, dict):
        return {k: _to_cpu_cache(v, dtype) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_cpu_cache(v, dtype) for v in value]
    return value


def _metadata_from_batch(batch: dict[str, Any]) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    for key in (
        "task_name",
        "episode_id",
        "start_ts",
        "task_idx",
        "sampled_phase_id",
        "sampled_phase_bin_id",
        "sampled_phase_instance_id",
        "forced_error_mode_id",
        "sampled_active_arm_pattern_id",
        "forced_dir_bin_id",
        "forced_mag_bin_id",
        "sampled_unit_prob",
    ):
        if key not in batch:
            continue
        value = batch[key]
        if isinstance(value, torch.Tensor):
            meta[key] = value.detach().cpu()
        else:
            meta[key] = list(value) if isinstance(value, (list, tuple)) else value
    return meta


def _save_shard(
    *,
    cache_dir: Path,
    kind: str,
    rank: int,
    shard_idx: int,
    payload: dict[str, Any],
    cache_dtype: torch.dtype,
) -> Path:
    shard_dir = cache_dir / kind / f"rank{rank:02d}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    path = shard_dir / f"shard_{shard_idx:06d}.pt"
    torch.save(_to_cpu_cache(payload, cache_dtype), path)
    return path


def _rank_target(total: int, rank: int, world_size: int) -> int:
    if total <= 0:
        return 0
    base = total // world_size
    rem = total % world_size
    return base + (1 if rank < rem else 0)


def _global_indices_for_rank(total: int, rank: int, world_size: int):
    idx = rank
    while idx < total:
        yield idx
        idx += world_size


def _balanced_dataset_index(dataset, global_idx: int) -> int:
    cached = getattr(dataset, "_latentcorr_balanced_sample_indices", None)
    if cached:
        task_to_indices = cached
    else:
        task_to_indices = None
    sample_index = getattr(dataset, "_sample_index", None)
    task_specs = getattr(dataset, "task_specs", None)
    if task_to_indices is None and (not sample_index or not task_specs):
        return int(global_idx) % len(dataset)

    if task_to_indices is None:
        task_to_indices = [[] for _ in range(len(task_specs))]
        for sample_idx, item in enumerate(sample_index):
            task_idx = int(item[0])
            if 0 <= task_idx < len(task_to_indices):
                task_to_indices[task_idx].append(sample_idx)
        task_to_indices = [indices for indices in task_to_indices if indices]
        setattr(dataset, "_latentcorr_balanced_sample_indices", task_to_indices)

    if not task_to_indices:
        return int(global_idx) % len(dataset)

    task_slot = int(global_idx) % len(task_to_indices)
    within_task_slot = int(global_idx) // len(task_to_indices)
    indices = task_to_indices[task_slot]
    return indices[within_task_slot % len(indices)]


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def _cache_normal(
    *,
    args,
    dataset,
    teacher,
    correction_builder,
    raw_cache,
    device: torch.device,
    rank: int,
    world_size: int,
    cache_dir: Path,
    cache_dtype: torch.dtype,
) -> dict[str, Any]:
    target = _rank_target(int(args.num_normal_cache_samples), rank, world_size)
    if target <= 0:
        return {"target": 0, "saved": 0, "shards": 0}
    shard_idx = 0
    saved = 0
    batch_items = []
    batch_global_indices: list[int] = []
    t0 = time.time()

    for global_idx in _global_indices_for_rank(int(args.num_normal_cache_samples), rank, world_size):
        set_seed(int(args.seed) + int(global_idx))
        batch_items.append(dataset[_balanced_dataset_index(dataset, int(global_idx))])
        batch_global_indices.append(int(global_idx))
        if len(batch_items) < int(args.cache_shard_size) and saved + len(batch_items) < target:
            continue

        batch = default_collate(batch_items)
        prompts, tensors = split_batch_device(batch, device)
        with torch.no_grad():
            future_latent = build_normal_wm_rollout_latent(
                normal_batch=batch,
                normal_tensors=tensors,
                teacher=teacher,
                correction_builder=correction_builder,
                raw_cache=raw_cache,
                args=args,
                device=device,
            )
        tensors["future_teacher_latent"] = future_latent
        payload = {
            "kind": "normal",
            "rank": int(rank),
            "global_indices": torch.tensor(batch_global_indices, dtype=torch.long),
            "prompts": prompts,
            "metadata": _metadata_from_batch(batch),
            "tensors": tensors,
        }
        _save_shard(
            cache_dir=cache_dir,
            kind="normal",
            rank=rank,
            shard_idx=shard_idx,
            payload=payload,
            cache_dtype=cache_dtype,
        )
        saved += len(batch_items)
        shard_idx += 1
        batch_items = []
        batch_global_indices = []
        if rank == 0 and (saved == target or shard_idx % 10 == 0):
            elapsed = max(1e-6, time.time() - t0)
            print(f"[cache-normal] rank={rank} saved={saved}/{target} rate={saved/elapsed:.2f}/s", flush=True)
        if saved >= target:
            break
    return {"target": int(target), "saved": int(saved), "shards": int(shard_idx)}


def _cache_failure(
    *,
    args,
    dataset,
    failure_norm_stats,
    raw_model,
    correction_builder,
    teacher,
    pi0_norm_by_task,
    raw_cache,
    device: torch.device,
    rank: int,
    world_size: int,
    cache_dir: Path,
    cache_dtype: torch.dtype,
) -> dict[str, Any]:
    target = _rank_target(int(args.num_failure_cache_samples), rank, world_size)
    if target <= 0:
        return {"target": 0, "saved": 0, "skipped": 0, "attempts": 0, "shards": 0}
    shard_idx = 0
    saved = 0
    skipped = 0
    skipped_no_candidate = 0
    attempts = 0
    batch_items = []
    batch_global_indices: list[int] = []
    max_attempts = int(math.ceil(target * float(args.max_failure_attempt_factor)))
    t0 = time.time()

    while saved < target and attempts < max_attempts:
        global_idx = rank + attempts * world_size
        set_seed(int(args.seed) + 10_000_000 + int(global_idx))
        np.random.seed(int(args.seed) + 10_000_000 + int(global_idx))
        random.seed(int(args.seed) + 10_000_000 + int(global_idx))
        attempts += 1
        try:
            item = dataset[int(global_idx) % len(dataset)]
        except RuntimeError as exc:
            if "Failure unit has no local candidate" not in str(exc):
                raise
            skipped_no_candidate += 1
            if rank == 0 and (skipped_no_candidate <= 5 or skipped_no_candidate % 100 == 0):
                print(
                    f"[cache-failure] rank={rank} skip_no_candidate={skipped_no_candidate} "
                    f"attempt={attempts}/{max_attempts}: {exc}",
                    flush=True,
                )
            continue
        batch_items.append(item)
        batch_global_indices.append(int(global_idx))
        if len(batch_items) < int(args.cache_shard_size) and attempts < max_attempts:
            continue

        batch = default_collate(batch_items)
        with torch.no_grad():
            prepared, prompts, skipped_batch = prepare_failure_batch(
                batch=batch,
                raw_model=raw_model,
                correction_builder=correction_builder,
                teacher=teacher,
                task_norm_stats=failure_norm_stats,
                pi0_norm_by_task=pi0_norm_by_task,
                raw_cache=raw_cache,
                args=args,
                device=device,
            )
        skipped += int(skipped_batch)
        if prepared is not None:
            kept = int(prepared["image_t"].shape[0])
            payload = {
                "kind": "failure",
                "rank": int(rank),
                "global_indices_attempted": torch.tensor(batch_global_indices, dtype=torch.long),
                "prompts": prompts,
                "input_metadata": _metadata_from_batch(batch),
                "tensors": prepared,
            }
            _save_shard(
                cache_dir=cache_dir,
                kind="failure",
                rank=rank,
                shard_idx=shard_idx,
                payload=payload,
                cache_dtype=cache_dtype,
            )
            saved += kept
            shard_idx += 1
        batch_items = []
        batch_global_indices = []
        if rank == 0 and (saved >= target or shard_idx % 10 == 0):
            elapsed = max(1e-6, time.time() - t0)
            print(
                f"[cache-failure] rank={rank} saved={saved}/{target} skipped={skipped} "
                f"skip_no_candidate={skipped_no_candidate} attempts={attempts}/{max_attempts} "
                f"rate={saved/elapsed:.2f}/s",
                flush=True,
            )
    return {
        "target": int(target),
        "saved": int(saved),
        "skipped": int(skipped),
        "skipped_no_candidate": int(skipped_no_candidate),
        "attempts": int(attempts),
        "shards": int(shard_idx),
    }


def main() -> None:
    args = build_argparser().parse_args()
    distributed, rank, world_size, resolved_device = init_distributed_if_needed(args)
    args.device = resolved_device
    if args.teacher_device is None:
        args.teacher_device = resolved_device
    device = torch.device(args.device)
    set_seed(int(args.seed) + rank)
    cache_dir = Path(args.cache_dir).expanduser().resolve()
    cache_dtype = _dtype_from_name(str(args.cache_dtype))

    task_specs = resolve_multitask_specs(
        task_names=list(args.multi_task_names),
        processed_dirs=list(args.processed_dirs),
        repo_ids=list(args.repo_ids),
        raw_data_dirs=args.raw_data_dirs,
        camera_mode=args.camera_mode,
    )
    if len(task_specs) != len(args.failure_table_paths):
        raise ValueError("failure_table_paths must have the same length as multi_task_names")

    if rank == 0:
        cache_dir.mkdir(parents=True, exist_ok=True)
        _write_json(
            cache_dir / "cache_args.json",
            {
                "args": vars(args),
                "world_size": world_size,
                "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
        )

    model, pytorch_weight_path, init_meta = build_model(args, device)
    model.eval()
    teacher = EvacLatentTeacher(args.evac_ckpt, args.evac_config, device=(args.teacher_device or args.device))
    correction_builder = ACTAlignedCorrectionBuilder(
        cfg=build_act_aligned_cfg_from_args(args, max_action_len=args.action_horizon),
        urdf_path=args.urdf_path,
        curobo_left_yml=args.curobo_left_yml,
        curobo_right_yml=args.curobo_right_yml,
        device=device,
        shared_evac_model=teacher.model,
        shared_evac_config=teacher.cfg,
    )
    raw_cache: dict[tuple[str, int], dict[str, Any]] = {}
    raw_model = model

    manifest: dict[str, Any] = {
        "rank": int(rank),
        "world_size": int(world_size),
        "device": str(device),
        "pytorch_weight_path": None if pytorch_weight_path is None else str(pytorch_weight_path),
        "base_init_meta": init_meta,
        "normal": None,
        "failure": None,
    }

    if args.cache_normal:
        normal_dataset, _ = build_multitask_stage1_dataset(
            task_specs=task_specs,
            prefix_steps=args.prefix_steps,
            future_offset=args.future_offset,
            action_horizon=args.action_horizon,
            model_action_dim=args.model_action_dim,
            prompt_mode=args.prompt_mode,
            samples_per_epoch=None,
            train_config_name=args.train_config_name,
            assets_base_dir=args.assets_base_dir,
        )
        manifest["normal_dataset_len"] = len(normal_dataset)
        manifest["normal"] = _cache_normal(
            args=args,
            dataset=normal_dataset,
            teacher=teacher,
            correction_builder=correction_builder,
            raw_cache=raw_cache,
            device=device,
            rank=rank,
            world_size=world_size,
            cache_dir=cache_dir,
            cache_dtype=cache_dtype,
        )

    if args.cache_failure:
        failure_dataset, failure_norm_stats = build_multitask_failure_table_dataset(
            task_specs=task_specs,
            failure_table_paths=list(args.failure_table_paths),
            act_chunk_size=args.action_horizon,
            prefix_steps=args.prefix_steps,
            future_offset=args.future_offset,
            sample_phase_window_len=args.sample_phase_window_len,
            sample_skip_head_ratio=args.sample_skip_head_ratio,
            start_margin=0,
            failure_mode="train",
            failure_phase_bins=args.failure_phase_bins,
            failure_translation_dir_bins=args.failure_translation_dir_bins,
            failure_translation_mag_bins=args.failure_translation_mag_bins,
            failure_rotation_dir_bins=args.failure_rotation_dir_bins,
            failure_rotation_mag_bins=args.failure_rotation_mag_bins,
            failure_explore_k=args.failure_explore_k,
            samples_per_epoch=None,
        )
        pi0_norm_by_task = {
            spec.task_name: PI0NormAdapter(
                repo_id=spec.repo_id,
                train_config_name=args.train_config_name,
                assets_base_dir=args.assets_base_dir,
                model_action_dim=args.model_action_dim,
            ).to(device)
            for spec in task_specs
        }
        manifest["failure_dataset_len"] = len(failure_dataset)
        manifest["failure"] = _cache_failure(
            args=args,
            dataset=failure_dataset,
            failure_norm_stats=failure_norm_stats,
            raw_model=raw_model,
            correction_builder=correction_builder,
            teacher=teacher,
            pi0_norm_by_task=pi0_norm_by_task,
            raw_cache=raw_cache,
            device=device,
            rank=rank,
            world_size=world_size,
            cache_dir=cache_dir,
            cache_dtype=cache_dtype,
        )

    manifest["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _write_json(cache_dir / f"rank{rank:02d}_manifest.json", manifest)
    if distributed:
        cleanup_distributed(use_barrier=True)


if __name__ == "__main__":
    main()
