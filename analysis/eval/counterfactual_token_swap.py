#!/usr/bin/env python3
"""Counterfactual token swap analysis for SmolVLA latent correction.

This script runs an offline action analysis over cached stage1 normal and
correction samples.  It builds matched normal/correction pairs, predicts
condition tokens for both observations, then keeps observation/qpos fixed while
swapping the token passed through the existing external_prefix_tokens path.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

THIS_FILE = Path(__file__).resolve()
REPO_ROOT = THIS_FILE.parents[2]
SMOLVLA_ROOT = REPO_ROOT / "policy" / "SmolVLA"
SMOLVLA_SRC = SMOLVLA_ROOT / "src"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SMOLVLA_SRC) not in sys.path:
    sys.path.insert(0, str(SMOLVLA_SRC))

from lerobot.utils.constants import ACTION, OBS_STATE
from policy.SmolVLA.latentcorr.smolvla_data_utils import stack_smolvla_batches
from policy.SmolVLA.latentcorr.smolvla_latent_policy import (
    ActionConditionedPredictor,
    SmolVLALatentPolicy,
)
from policy.SmolVLA.latentcorr.train_smolvla import (
    Stage1CachedRolloutDataset,
    build_base_policy,
    build_bridge_config,
    build_stage1_warmup_config,
)


@dataclass
class Candidate:
    split: str
    record_index: int
    path: str
    task: str
    episode_id: int
    start_ts: int
    source_episode_id: int
    source_start_ts: int
    correction_data_path: str
    raw_data_dir: str
    state: np.ndarray
    image_embed: np.ndarray
    action: np.ndarray
    metadata: dict[str, Any]


@dataclass
class PairRecord:
    pair_id: int
    task: str
    normal: Candidate
    failure: Candidate
    visual_distance: float
    qpos_distance: float
    action_distance: float
    match_score: float
    pattern_group: str = "unavailable"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Counterfactual Token Swap for Normal/Correction Action Distribution Switching."
    )
    parser.add_argument("--combined-ckpt", required=True, help="Stage1 combined checkpoint to analyze.")
    parser.add_argument("--latent-only-ckpt", default="", help="Optional latent-only checkpoint for comparison.")
    parser.add_argument(
        "--cache-root",
        required=True,
        help="Stage1 cached rollout root containing normal_manifest_rank*.jsonl and correction_manifest_rank*.jsonl.",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=20260613)
    parser.add_argument("--tasks", nargs="*", default=[], help="Optional task filter, full or short task names.")
    parser.add_argument("--max-normal-per-task", type=int, default=256)
    parser.add_argument("--max-correction-per-task", type=int, default=256)
    parser.add_argument("--num-pairs-per-task", type=int, default=50)
    parser.add_argument("--visual-embed-size", type=int, default=8)
    parser.add_argument("--match-visual-weight", type=float, default=1.0)
    parser.add_argument("--match-qpos-weight", type=float, default=1.0)
    parser.add_argument("--match-action-separation-weight", type=float, default=0.25)
    parser.add_argument("--min-action-distance", type=float, default=0.0)
    parser.add_argument(
        "--min-action-quantile",
        type=float,
        default=0.50,
        help="Per-task action-distance quantile used as a minimum separation filter.",
    )
    parser.add_argument("--action-distance", choices=["l2", "l1"], default="l2")
    parser.add_argument(
        "--action-dim-weights",
        default="",
        help="Comma-separated action-dimension weights. Defaults to uniform weights.",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--pairs-only", action="store_true", help="Only build matched_pairs.csv and exit.")
    parser.add_argument(
        "--allow-action-conditioned-predictor",
        action="store_true",
        help="Allow legacy action-conditioned predictors by feeding cached action_prefix. Off by default.",
    )
    parser.add_argument("--include-no-token-control", action="store_true")
    parser.add_argument(
        "--pattern-csv",
        default="",
        help="Optional per_seed_success_bits.csv. Used only when cache metadata exposes compatible seed keys.",
    )
    parser.add_argument("--plot", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def tensor_to_device(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: tensor_to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [tensor_to_device(item, device) for item in value]
    return value


def short_task_name(task: str) -> str:
    value = str(task)
    if value.startswith("sim-"):
        value = value[4:]
    parts = value.split("-")
    if len(parts) >= 1:
        return parts[0]
    return value


def task_from_raw_data_dir(raw_data_dir: str) -> str:
    path = Path(str(raw_data_dir))
    parts = list(path.parts)
    # Common shape: .../<task_only>/<task_config>/data
    if len(parts) >= 3 and parts[-1] == "data":
        task_config = parts[-2]
        task_only = parts[-3]
        return f"sim-{task_only}-{task_config}-50"
    if len(parts) >= 2:
        return f"sim-{parts[-2]}-{parts[-1]}-50"
    return ""


def canonical_task(metadata: dict[str, Any], sample: dict[str, Any] | None = None) -> str:
    task = str(metadata.get("task_name") or "").strip()
    if task:
        return task
    task = task_from_raw_data_dir(str(metadata.get("raw_data_dir") or ""))
    if task:
        return task
    if sample is not None:
        task_text = sample.get("task")
        if isinstance(task_text, list) and task_text:
            return str(task_text[0]).strip()
    return "unknown"


def task_allowed(task: str, requested: set[str]) -> bool:
    if not requested:
        return True
    return task in requested or short_task_name(task) in requested


def scalar_int(value: Any, default: int = -1) -> int:
    try:
        if isinstance(value, torch.Tensor):
            return int(value.detach().cpu().reshape(-1)[0].item())
        if isinstance(value, np.generic):
            return int(value.item())
        if value is None:
            return int(default)
        return int(value)
    except Exception:
        return int(default)


def scalar_str(value: Any, default: str = "") -> str:
    if value is None:
        return default
    return str(value)


def visual_key(sample: dict[str, Any]) -> str:
    keys = [key for key in sample if str(key).startswith("observation.images.")]
    if not keys:
        raise KeyError("Cached sample has no observation.images.* key.")
    return sorted(keys)[0]


def image_embedding(sample: dict[str, Any], size: int) -> np.ndarray:
    image = sample[visual_key(sample)].detach().float().cpu()
    if image.ndim != 4:
        raise ValueError(f"Expected cached image tensor (B,C,H,W), got {tuple(image.shape)}")
    image = image[:1]
    pooled = F.adaptive_avg_pool2d(image, output_size=(int(size), int(size))).flatten()
    means = image.mean(dim=(0, 2, 3)).flatten()
    stds = image.std(dim=(0, 2, 3)).flatten()
    feat = torch.cat([pooled, means, stds], dim=0)
    return feat.numpy().astype(np.float32)


def parse_action_weights(value: str, action_dim: int) -> np.ndarray:
    if not str(value).strip():
        return np.ones((int(action_dim),), dtype=np.float32)
    weights = [float(item.strip()) for item in str(value).split(",") if item.strip()]
    if len(weights) != int(action_dim):
        raise ValueError(f"--action-dim-weights must contain {action_dim} values, got {len(weights)}")
    arr = np.asarray(weights, dtype=np.float32)
    if np.any(arr < 0):
        raise ValueError("Action weights must be non-negative.")
    if not np.any(arr > 0):
        raise ValueError("At least one action weight must be positive.")
    return arr


def weighted_action_distance(
    a: np.ndarray,
    b: np.ndarray,
    weights: np.ndarray,
    kind: str,
) -> float:
    steps = min(int(a.shape[0]), int(b.shape[0]))
    dims = min(int(a.shape[1]), int(b.shape[1]), int(weights.shape[0]))
    diff = np.asarray(a[:steps, :dims] - b[:steps, :dims], dtype=np.float64)
    w = np.asarray(weights[:dims], dtype=np.float64).reshape(1, dims)
    denom = max(float(np.sum(w) * max(1, steps)), 1e-12)
    if kind == "l1":
        return float(np.sum(np.abs(diff) * w) / denom)
    return float(math.sqrt(np.sum((diff**2) * w) / denom))


def weighted_flatten_delta(delta: np.ndarray, weights: np.ndarray) -> np.ndarray:
    dims = min(int(delta.shape[-1]), int(weights.shape[0]))
    scale = np.sqrt(np.asarray(weights[:dims], dtype=np.float64)).reshape(1, dims)
    return (np.asarray(delta[:, :dims], dtype=np.float64) * scale).reshape(-1)


def weighted_delta_norm(delta: np.ndarray, weights: np.ndarray) -> float:
    flat = weighted_flatten_delta(delta, weights)
    return float(np.linalg.norm(flat) / math.sqrt(max(1, flat.size)))


def weighted_cosine(delta: np.ndarray, direction: np.ndarray, weights: np.ndarray) -> float:
    a = weighted_flatten_delta(delta, weights)
    b = weighted_flatten_delta(direction, weights)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-12:
        return float("nan")
    return float(np.dot(a, b) / denom)


def load_payload(path: str) -> dict[str, Any]:
    return torch.load(str(path), map_location="cpu", weights_only=False)


def candidate_from_record(
    dataset: Stage1CachedRolloutDataset,
    record_index: int,
    split: str,
    embed_size: int,
) -> Candidate:
    record = dataset.records[int(record_index)]
    payload = load_payload(str(record["path"]))
    sample = payload["sample"]
    metadata = dict(payload.get("metadata") or record.get("metadata") or {})
    task = canonical_task(metadata, sample=sample)
    state = sample[OBS_STATE].detach().float().cpu().reshape(-1).numpy().astype(np.float32)
    action = sample[ACTION].detach().float().cpu()[0].numpy().astype(np.float32)
    embed = image_embedding(sample, embed_size)
    return Candidate(
        split=split,
        record_index=int(record_index),
        path=str(record["path"]),
        task=task,
        episode_id=scalar_int(metadata.get("episode_id")),
        start_ts=scalar_int(metadata.get("start_ts")),
        source_episode_id=scalar_int(metadata.get("source_episode_id")),
        source_start_ts=scalar_int(metadata.get("source_start_ts")),
        correction_data_path=scalar_str(metadata.get("correction_data_path")),
        raw_data_dir=scalar_str(metadata.get("raw_data_dir")),
        state=state,
        image_embed=embed,
        action=action,
        metadata=metadata,
    )


def collect_candidates(
    cache_root: Path,
    split: str,
    max_per_task: int,
    embed_size: int,
    requested_tasks: set[str],
    seed: int,
) -> dict[str, list[Candidate]]:
    dataset = Stage1CachedRolloutDataset(data_root=str(cache_root), split=split)
    grouped_records: dict[str, list[int]] = defaultdict(list)
    unknown: list[int] = []
    for idx, record in enumerate(dataset.records):
        metadata = dict(record.get("metadata") or {})
        task = canonical_task(metadata)
        if task == "unknown":
            unknown.append(idx)
            continue
        if task_allowed(task, requested_tasks):
            grouped_records[task].append(idx)

    # If a legacy manifest lacks task names entirely, fall back to cheap loading.
    if unknown and not grouped_records:
        for idx in unknown:
            try:
                payload = load_payload(str(dataset.records[idx]["path"]))
                task = canonical_task(dict(payload.get("metadata") or {}), payload.get("sample"))
            except Exception:
                continue
            if task_allowed(task, requested_tasks):
                grouped_records[task].append(idx)

    rng = random.Random(int(seed) + (17 if split == "normal" else 31))
    candidates: dict[str, list[Candidate]] = {}
    for task, indices in sorted(grouped_records.items()):
        rng.shuffle(indices)
        selected = indices[: int(max_per_task)]
        task_candidates = []
        for record_index in selected:
            try:
                task_candidates.append(candidate_from_record(dataset, record_index, split, embed_size))
            except Exception as exc:
                print(f"[warn] failed to load {split} record {record_index}: {exc}", file=sys.stderr)
        if task_candidates:
            candidates[task] = task_candidates
    return candidates


def median_scale(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    finite = finite[finite > 0]
    if finite.size == 0:
        return 1.0
    return float(np.median(finite))


def pair_candidates(
    normal_by_task: dict[str, list[Candidate]],
    failure_by_task: dict[str, list[Candidate]],
    args: argparse.Namespace,
    action_weights: np.ndarray,
) -> list[PairRecord]:
    pairs: list[PairRecord] = []
    pair_id = 0
    common_tasks = sorted(set(normal_by_task) & set(failure_by_task))
    for task in common_tasks:
        normals = normal_by_task[task]
        failures = failure_by_task[task]
        if not normals or not failures:
            continue
        n_state = np.stack([item.state for item in normals], axis=0).astype(np.float64)
        f_state = np.stack([item.state for item in failures], axis=0).astype(np.float64)
        n_embed = np.stack([item.image_embed for item in normals], axis=0).astype(np.float64)
        f_embed = np.stack([item.image_embed for item in failures], axis=0).astype(np.float64)

        qpos_dist = np.linalg.norm(f_state[:, None, :] - n_state[None, :, :], axis=2)
        visual_dist = np.linalg.norm(f_embed[:, None, :] - n_embed[None, :, :], axis=2)
        action_dist = np.zeros((len(failures), len(normals)), dtype=np.float64)
        for fi, failure in enumerate(failures):
            for ni, normal in enumerate(normals):
                action_dist[fi, ni] = weighted_action_distance(
                    failure.action,
                    normal.action,
                    action_weights,
                    args.action_distance,
                )

        quantile = float(np.clip(float(args.min_action_quantile), 0.0, 1.0))
        min_action = max(float(args.min_action_distance), float(np.quantile(action_dist.reshape(-1), quantile)))
        q_scale = median_scale(qpos_dist)
        v_scale = median_scale(visual_dist)
        a_scale = median_scale(action_dist)
        score = (
            float(args.match_visual_weight) * (visual_dist / v_scale)
            + float(args.match_qpos_weight) * (qpos_dist / q_scale)
            - float(args.match_action_separation_weight) * (action_dist / a_scale)
        )
        valid = action_dist >= min_action
        candidates: list[tuple[float, int, int]] = []
        for fi in range(len(failures)):
            for ni in range(len(normals)):
                if bool(valid[fi, ni]):
                    candidates.append((float(score[fi, ni]), fi, ni))
        candidates.sort(key=lambda x: x[0])
        used_f: set[int] = set()
        used_n: set[int] = set()
        for match_score, fi, ni in candidates:
            if fi in used_f or ni in used_n:
                continue
            failure = failures[fi]
            normal = normals[ni]
            pairs.append(
                PairRecord(
                    pair_id=pair_id,
                    task=task,
                    normal=normal,
                    failure=failure,
                    visual_distance=float(visual_dist[fi, ni]),
                    qpos_distance=float(qpos_dist[fi, ni]),
                    action_distance=float(action_dist[fi, ni]),
                    match_score=float(match_score),
                )
            )
            pair_id += 1
            used_f.add(fi)
            used_n.add(ni)
            if len(used_f) >= int(args.num_pairs_per_task):
                break
    return pairs


def maybe_load_pattern_map(pattern_csv: str) -> dict[tuple[str, int], str]:
    if not str(pattern_csv).strip():
        return {}
    path = Path(pattern_csv)
    if not path.is_file():
        raise FileNotFoundError(f"Pattern CSV not found: {path}")
    out: dict[tuple[str, int], str] = {}
    with path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            try:
                out[(str(row["task"]), int(row["seed"]))] = str(row["pattern"])
            except Exception:
                continue
    return out


def attach_pattern_groups(pairs: list[PairRecord], pattern_map: dict[tuple[str, int], str]) -> None:
    if not pattern_map:
        return
    for pair in pairs:
        seed = pair.failure.metadata.get("seed")
        if seed is None:
            seed = pair.normal.metadata.get("seed")
        if seed is None:
            pair.pattern_group = "unavailable"
            continue
        pattern = pattern_map.get((short_task_name(pair.task), int(seed))) or pattern_map.get((pair.task, int(seed)))
        pair.pattern_group = pattern or "unavailable"


def pair_to_row(pair: PairRecord) -> dict[str, Any]:
    return {
        "pair_id": pair.pair_id,
        "task": pair.task,
        "task_short": short_task_name(pair.task),
        "normal_episode": pair.normal.episode_id,
        "normal_frame": pair.normal.start_ts,
        "normal_seed": pair.normal.metadata.get("seed", ""),
        "normal_cache_path": pair.normal.path,
        "failure_episode": pair.failure.episode_id,
        "failure_frame": pair.failure.start_ts,
        "failure_seed": pair.failure.metadata.get("seed", ""),
        "failure_source_episode": pair.failure.source_episode_id,
        "failure_source_frame": pair.failure.source_start_ts,
        "failure_cache_path": pair.failure.path,
        "failure_correction_data_path": pair.failure.correction_data_path,
        "visual_distance": pair.visual_distance,
        "qpos_distance": pair.qpos_distance,
        "action_distance": pair.action_distance,
        "match_score": pair.match_score,
        "pattern_group": pair.pattern_group,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def namespace_from_checkpoint_args(ckpt_args: dict[str, Any], device: str) -> argparse.Namespace:
    data = dict(ckpt_args)
    data["device"] = str(device)
    return argparse.Namespace(**data)


def load_model_for_checkpoint(
    checkpoint_path: Path,
    init_payload_path: str,
    device: torch.device,
) -> tuple[SmolVLALatentPolicy, tuple[int, int], dict[str, Any]]:
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    ckpt_args = checkpoint.get("args")
    if not isinstance(ckpt_args, dict):
        raise ValueError(f"Checkpoint missing args dict: {checkpoint_path}")
    model_args = namespace_from_checkpoint_args(ckpt_args, str(device))
    base_policy, _preprocess, _postprocess = build_base_policy(model_args)
    model = SmolVLALatentPolicy(
        base_policy=base_policy,
        bridge_cfg=build_bridge_config(model_args),
        warmup_cfg=build_stage1_warmup_config(model_args),
    ).to(device)

    init_payload = load_payload(init_payload_path)
    init_sample = tensor_to_device(init_payload["sample"], device)
    teacher_latent = init_payload.get("teacher_latent")
    if teacher_latent is None:
        raise ValueError(f"Cached item missing teacher_latent: {init_payload_path}")
    teacher_latent = torch.as_tensor(teacher_latent, dtype=torch.float32, device=device)
    if teacher_latent.ndim == 3:
        teacher_latent = teacher_latent.unsqueeze(0)
    model.initialize_from_batch(init_sample, teacher_latent=teacher_latent)
    state = checkpoint.get("model", checkpoint)
    model.load_state_dict(state, strict=True)
    model.eval()
    target_hw_value = checkpoint.get("target_hw")
    if target_hw_value is not None:
        target_hw = tuple(int(v) for v in target_hw_value)
    else:
        target_hw = (int(teacher_latent.shape[-2]), int(teacher_latent.shape[-1]))
    return model, target_hw, checkpoint


def load_samples_batch(paths: list[str], device: torch.device) -> tuple[dict[str, Any], torch.Tensor | None]:
    samples = []
    prefixes = []
    for path in paths:
        payload = load_payload(path)
        samples.append(tensor_to_device(payload["sample"], device))
        prefix = payload.get("action_prefix")
        if prefix is not None:
            prefixes.append(torch.as_tensor(prefix, dtype=torch.float32, device=device))
    batch = stack_smolvla_batches(samples)
    if len(prefixes) == len(paths):
        action_prefix = torch.cat(prefixes, dim=0)
    else:
        action_prefix = None
    return batch, action_prefix


def load_teacher_latents(paths: list[str], device: torch.device) -> torch.Tensor:
    latents = []
    for path in paths:
        payload = load_payload(path)
        latent = torch.as_tensor(payload["teacher_latent"], dtype=torch.float32, device=device)
        if latent.ndim == 4 and int(latent.shape[0]) == 1:
            latent = latent[0]
        if latent.ndim != 3:
            raise ValueError(f"teacher_latent must be (C,H,W), got {tuple(latent.shape)} in {path}")
        latents.append(latent)
    return torch.stack(latents, dim=0)


@torch.inference_mode()
def predicted_tokens_for_batch(
    model: SmolVLALatentPolicy,
    batch: dict[str, Any],
    action_prefix: torch.Tensor | None,
    target_hw: tuple[int, int],
    allow_action_conditioned: bool,
) -> torch.Tensor:
    if isinstance(model.predictor, ActionConditionedPredictor):
        if not allow_action_conditioned:
            raise RuntimeError(
                "Checkpoint uses a legacy action-conditioned predictor. This experiment requires "
                "no-action predicted tokens by default. Re-run with --allow-action-conditioned-predictor "
                "only for legacy diagnostic runs."
            )
        if action_prefix is None:
            raise ValueError("action_prefix is required for action-conditioned predictor.")
        pred_latent = model.predict_next_latent(batch, action_prefix=action_prefix, target_hw=target_hw)
    else:
        pred_latent = model.predict_next_latent(batch, target_hw=target_hw)
    token, _mask, _att = model.build_predicted_condition_token(pred_latent, scale=1.0)
    return token.detach().float().cpu()


@torch.inference_mode()
def oracle_tokens_for_paths(
    model: SmolVLALatentPolicy,
    paths: list[str],
    device: torch.device,
) -> torch.Tensor:
    teacher_latent = load_teacher_latents(paths, device)
    shared = model.shared_teacher_latent(teacher_latent)
    token, _mask, _att = model.build_condition_token(shared, scale=1.0)
    return token.detach().float().cpu()


def compute_tokens_for_pairs(
    model: SmolVLALatentPolicy,
    pairs: list[PairRecord],
    target_hw: tuple[int, int],
    device: torch.device,
    batch_size: int,
    allow_action_conditioned: bool,
) -> dict[str, torch.Tensor]:
    pred_normal = []
    pred_failure = []
    oracle_normal = []
    oracle_failure = []
    for start in range(0, len(pairs), int(batch_size)):
        chunk = pairs[start : start + int(batch_size)]
        normal_paths = [pair.normal.path for pair in chunk]
        failure_paths = [pair.failure.path for pair in chunk]
        batch_n, prefix_n = load_samples_batch(normal_paths, device)
        batch_f, prefix_f = load_samples_batch(failure_paths, device)
        pred_normal.append(predicted_tokens_for_batch(model, batch_n, prefix_n, target_hw, allow_action_conditioned))
        pred_failure.append(predicted_tokens_for_batch(model, batch_f, prefix_f, target_hw, allow_action_conditioned))
        oracle_normal.append(oracle_tokens_for_paths(model, normal_paths, device))
        oracle_failure.append(oracle_tokens_for_paths(model, failure_paths, device))
    return {
        "pred_normal": torch.cat(pred_normal, dim=0),
        "pred_failure": torch.cat(pred_failure, dim=0),
        "oracle_normal": torch.cat(oracle_normal, dim=0),
        "oracle_failure": torch.cat(oracle_failure, dim=0),
    }


def choose_shuffle_indices(
    pairs: list[PairRecord],
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(int(seed))
    n = len(pairs)
    tasks = np.asarray([pair.task for pair in pairs])
    same = np.zeros((n,), dtype=np.int64)
    cross = np.zeros((n,), dtype=np.int64)
    split_pick = rng.integers(0, 2, size=n, dtype=np.int64)
    for i, task in enumerate(tasks):
        same_candidates = np.where((tasks == task) & (np.arange(n) != i))[0]
        if same_candidates.size == 0:
            same_candidates = np.where(tasks == task)[0]
        cross_candidates = np.where(tasks != task)[0]
        if cross_candidates.size == 0:
            cross_candidates = np.arange(n)
        same[i] = int(rng.choice(same_candidates))
        cross[i] = int(rng.choice(cross_candidates))
    return same, cross, split_pick


def build_control_tokens(
    tokens: dict[str, torch.Tensor],
    pairs: list[PairRecord],
    seed: int,
    include_no_token: bool,
) -> tuple[list[str], dict[str, torch.Tensor | None]]:
    pred_n = tokens["pred_normal"]
    pred_f = tokens["pred_failure"]
    all_pred = torch.cat([pred_n, pred_f], dim=0)
    mean_all = all_pred.mean(dim=0, keepdim=True)
    std_all = all_pred.std(dim=0, keepdim=True).clamp_min(1e-6)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) + 701)
    random_token = mean_all + torch.randn(pred_n.shape, generator=gen) * std_all
    same_idx, cross_idx, split_pick = choose_shuffle_indices(pairs, seed=int(seed) + 811)
    same_tokens = []
    cross_tokens = []
    for i in range(len(pairs)):
        same_source = pred_n if int(split_pick[i]) == 0 else pred_f
        cross_source = pred_f if int(split_pick[i]) == 0 else pred_n
        same_tokens.append(same_source[int(same_idx[i])])
        cross_tokens.append(cross_source[int(cross_idx[i])])
    shuffle_same = torch.stack(same_tokens, dim=0)
    shuffle_cross = torch.stack(cross_tokens, dim=0)
    mean_normal = pred_n.mean(dim=0, keepdim=True).expand_as(pred_n).clone()
    mean_failure = pred_f.mean(dim=0, keepdim=True).expand_as(pred_f).clone()
    zero = torch.zeros_like(pred_n)
    controls: dict[str, torch.Tensor | None] = {
        "pred_normal": pred_n,
        "pred_failure": pred_f,
        "zero": zero,
        "random": random_token,
        "shuffle_same_task": shuffle_same,
        "shuffle_cross_task": shuffle_cross,
        "mean_normal": mean_normal,
        "mean_failure": mean_failure,
        "oracle_normal": tokens["oracle_normal"],
        "oracle_failure": tokens["oracle_failure"],
    }
    names = list(controls.keys())
    if include_no_token:
        controls["no_token"] = None
        names.append("no_token")
    return names, controls


@torch.inference_mode()
def sample_actions_with_token(
    model: SmolVLALatentPolicy,
    batch: dict[str, Any],
    token: torch.Tensor | None,
    noise: torch.Tensor,
) -> torch.Tensor:
    images, img_masks, lang_tokens, lang_masks, state = model._policy_inputs_from_batch(batch)
    if token is None:
        chunk = model.base_policy.model.sample_actions(
            images,
            img_masks,
            lang_tokens,
            lang_masks,
            state,
            noise=noise,
        )
    else:
        token = token.to(device=state.device, dtype=state.dtype if token.dtype == torch.float64 else token.dtype)
        mask = torch.ones(token.shape[:2], dtype=torch.bool, device=state.device)
        att = torch.ones(token.shape[:2], dtype=torch.bool, device=state.device)
        chunk = model.base_policy.model.sample_actions(
            images,
            img_masks,
            lang_tokens,
            lang_masks,
            state,
            noise=noise,
            external_prefix_tokens=token,
            external_prefix_mask=mask,
            external_prefix_att_mask=att,
        )
    return chunk[:, :, : int(model.bridge_cfg.action_dim)].detach().float().cpu()


def sample_all_actions(
    model: SmolVLALatentPolicy,
    pairs: list[PairRecord],
    condition_names: list[str],
    control_tokens: dict[str, torch.Tensor | None],
    device: torch.device,
    batch_size: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(pairs)
    action_dim = int(model.bridge_cfg.action_dim)
    chunk_size = int(model.base_policy.config.chunk_size)
    x_n_actions = np.zeros((n, len(condition_names), chunk_size, action_dim), dtype=np.float32)
    x_f_actions = np.zeros_like(x_n_actions)
    target_n = np.zeros((n, chunk_size, action_dim), dtype=np.float32)
    target_f = np.zeros_like(target_n)

    for start in range(0, n, int(batch_size)):
        end = min(n, start + int(batch_size))
        chunk = pairs[start:end]
        normal_paths = [pair.normal.path for pair in chunk]
        failure_paths = [pair.failure.path for pair in chunk]
        batch_n, _ = load_samples_batch(normal_paths, device)
        batch_f, _ = load_samples_batch(failure_paths, device)
        target_n[start:end] = batch_n[ACTION][:, :chunk_size, :action_dim].detach().float().cpu().numpy()
        target_f[start:end] = batch_f[ACTION][:, :chunk_size, :action_dim].detach().float().cpu().numpy()

        actions_shape = (end - start, chunk_size, int(model.base_policy.config.max_action_dim))
        gen_n = torch.Generator(device=device)
        gen_n.manual_seed(int(seed) + 1009 + start)
        gen_f = torch.Generator(device=device)
        gen_f.manual_seed(int(seed) + 2003 + start)
        noise_n = torch.randn(actions_shape, generator=gen_n, device=device)
        noise_f = torch.randn(actions_shape, generator=gen_f, device=device)

        for ci, name in enumerate(condition_names):
            token_cpu = control_tokens[name]
            token = None if token_cpu is None else token_cpu[start:end]
            x_n_actions[start:end, ci] = sample_actions_with_token(model, batch_n, token, noise_n).numpy()
            x_f_actions[start:end, ci] = sample_actions_with_token(model, batch_f, token, noise_f).numpy()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return x_n_actions, x_f_actions, target_n, target_f


def s_corr(action: np.ndarray, target_n: np.ndarray, target_f: np.ndarray, weights: np.ndarray, kind: str) -> float:
    return weighted_action_distance(action, target_n, weights, kind) - weighted_action_distance(
        action, target_f, weights, kind
    )


def compute_metrics(
    pairs: list[PairRecord],
    condition_names: list[str],
    x_n_actions: np.ndarray,
    x_f_actions: np.ndarray,
    target_n: np.ndarray,
    target_f: np.ndarray,
    weights: np.ndarray,
    kind: str,
) -> list[dict[str, Any]]:
    idx = {name: i for i, name in enumerate(condition_names)}
    rows: list[dict[str, Any]] = []
    control_names = [
        "zero",
        "random",
        "shuffle_same_task",
        "shuffle_cross_task",
        "mean_normal",
        "mean_failure",
        "oracle_normal",
        "oracle_failure",
    ]
    if "no_token" in idx:
        control_names.append("no_token")
    for i, pair in enumerate(pairs):
        row: dict[str, Any] = {
            "pair_id": pair.pair_id,
            "task": pair.task,
            "task_short": short_task_name(pair.task),
            "pattern_group": pair.pattern_group,
            "visual_distance": pair.visual_distance,
            "qpos_distance": pair.qpos_distance,
            "target_action_distance": pair.action_distance,
        }
        sc_xn: dict[str, float] = {}
        sc_xf: dict[str, float] = {}
        for name in condition_names:
            sc_xn[name] = s_corr(x_n_actions[i, idx[name]], target_n[i], target_f[i], weights, kind)
            sc_xf[name] = s_corr(x_f_actions[i, idx[name]], target_n[i], target_f[i], weights, kind)
            row[f"S_corr_xN_{name}"] = sc_xn[name]
            row[f"S_corr_xF_{name}"] = sc_xf[name]

        row["S_corr_xN_cN"] = sc_xn["pred_normal"]
        row["S_corr_xN_cF"] = sc_xn["pred_failure"]
        row["S_corr_xF_cN"] = sc_xf["pred_normal"]
        row["S_corr_xF_cF"] = sc_xf["pred_failure"]
        row["delta_N"] = sc_xn["pred_failure"] - sc_xn["pred_normal"]
        row["delta_F"] = sc_xf["pred_failure"] - sc_xf["pred_normal"]
        row["oracle_delta_N"] = sc_xn["oracle_failure"] - sc_xn["oracle_normal"]
        row["oracle_delta_F"] = sc_xf["oracle_failure"] - sc_xf["oracle_normal"]

        delta_action_n = x_n_actions[i, idx["pred_failure"]] - x_n_actions[i, idx["pred_normal"]]
        delta_action_f = x_f_actions[i, idx["pred_failure"]] - x_f_actions[i, idx["pred_normal"]]
        correction_dir = target_f[i] - target_n[i]
        row["action_delta_norm_N"] = weighted_delta_norm(delta_action_n, weights)
        row["action_delta_norm_F"] = weighted_delta_norm(delta_action_f, weights)
        row["correction_direction_cosine_N"] = weighted_cosine(delta_action_n, correction_dir, weights)
        row["correction_direction_cosine_F"] = weighted_cosine(delta_action_f, correction_dir, weights)

        for name in control_names:
            if name in idx:
                row[f"delta_N_{name}_vs_cN"] = sc_xn[name] - sc_xn["pred_normal"]
                row[f"delta_F_{name}_vs_cN"] = sc_xf[name] - sc_xf["pred_normal"]
        rows.append(row)
    return rows


def finite_array(rows: list[dict[str, Any]], key: str) -> np.ndarray:
    vals = []
    for row in rows:
        try:
            val = float(row[key])
        except Exception:
            continue
        if np.isfinite(val):
            vals.append(val)
    return np.asarray(vals, dtype=np.float64)


def bootstrap_ci(arr: np.ndarray, samples: int, seed: int) -> list[float] | None:
    arr = np.asarray(arr, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    if arr.size == 1 or int(samples) <= 0:
        mean = float(arr.mean())
        return [mean, mean]
    rng = np.random.default_rng(int(seed))
    means = np.empty((int(samples),), dtype=np.float64)
    for i in range(int(samples)):
        means[i] = rng.choice(arr, size=arr.size, replace=True).mean()
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def summarize_values(arr: np.ndarray, bootstrap_samples: int, seed: int) -> dict[str, Any]:
    arr = np.asarray(arr, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"n": 0}
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "std": float(arr.std(ddof=0)),
        "q25": float(np.quantile(arr, 0.25)),
        "q75": float(np.quantile(arr, 0.75)),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "bootstrap_mean_ci95": bootstrap_ci(arr, bootstrap_samples, seed),
    }


def build_summary(
    rows: list[dict[str, Any]],
    condition_names: list[str],
    bootstrap_samples: int,
    seed: int,
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "num_pairs": len(rows),
        "metrics": {},
        "by_task": {},
        "by_pattern_group": {},
        "condition_names": list(condition_names),
    }
    keys = [
        "delta_N",
        "delta_F",
        "oracle_delta_N",
        "oracle_delta_F",
        "action_delta_norm_N",
        "action_delta_norm_F",
        "correction_direction_cosine_N",
        "correction_direction_cosine_F",
        "delta_N_random_vs_cN",
        "delta_F_random_vs_cN",
        "delta_N_shuffle_same_task_vs_cN",
        "delta_F_shuffle_same_task_vs_cN",
        "delta_N_shuffle_cross_task_vs_cN",
        "delta_F_shuffle_cross_task_vs_cN",
    ]
    for key in keys:
        arr = finite_array(rows, key)
        if arr.size:
            summary["metrics"][key] = summarize_values(arr, bootstrap_samples, seed + len(key))
            if key in {"delta_N", "delta_F"}:
                summary["metrics"][f"pct_{key}_gt_0"] = float(np.mean(arr > 0.0))

    delta_n = finite_array(rows, "delta_N")
    delta_f = finite_array(rows, "delta_F")
    random_n = finite_array(rows, "delta_N_random_vs_cN")
    random_f = finite_array(rows, "delta_F_random_vs_cN")
    shuffle_n = finite_array(rows, "delta_N_shuffle_same_task_vs_cN")
    shuffle_f = finite_array(rows, "delta_F_shuffle_same_task_vs_cN")
    if delta_n.size and random_n.size:
        summary["metrics"]["mean_delta_N_minus_random"] = float(delta_n.mean() - random_n.mean())
    if delta_f.size and random_f.size:
        summary["metrics"]["mean_delta_F_minus_random"] = float(delta_f.mean() - random_f.mean())
    if delta_n.size and shuffle_n.size:
        summary["metrics"]["mean_delta_N_minus_shuffle_same"] = float(delta_n.mean() - shuffle_n.mean())
    if delta_f.size and shuffle_f.size:
        summary["metrics"]["mean_delta_F_minus_shuffle_same"] = float(delta_f.mean() - shuffle_f.mean())

    for group_key, output_key in [("task", "by_task"), ("pattern_group", "by_pattern_group")]:
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            grouped[str(row.get(group_key, ""))].append(row)
        for group, group_rows in sorted(grouped.items()):
            summary[output_key][group] = {
                "num_pairs": len(group_rows),
                "delta_N": summarize_values(finite_array(group_rows, "delta_N"), bootstrap_samples, seed + 13),
                "delta_F": summarize_values(finite_array(group_rows, "delta_F"), bootstrap_samples, seed + 17),
                "cosine_N": summarize_values(
                    finite_array(group_rows, "correction_direction_cosine_N"), bootstrap_samples, seed + 19
                ),
                "cosine_F": summarize_values(
                    finite_array(group_rows, "correction_direction_cosine_F"), bootstrap_samples, seed + 23
                ),
            }
    summary["decision_hints"] = {
        "supports_switching_if": [
            "mean(delta_F) > 0 and pct_delta_F_gt_0 is clearly above 0.5",
            "mean(delta_N) > 0 and pct_delta_N_gt_0 is clearly above 0.5",
            "correction_direction_cosine_N/F are positive",
            "delta_N/F exceed random and shuffled controls",
            "combined checkpoint effects exceed latent-only checkpoint effects if latent-only is provided",
        ],
        "does_not_support_if": [
            "delta_N/F are near zero",
            "random/shuffled controls match the correction-token effect",
            "cosines are near zero or negative",
        ],
    }
    return summary


def save_npz(
    path: Path,
    pairs: list[PairRecord],
    condition_names: list[str],
    x_n_actions: np.ndarray,
    x_f_actions: np.ndarray,
    target_n: np.ndarray,
    target_f: np.ndarray,
    tokens: dict[str, torch.Tensor],
    controls: dict[str, torch.Tensor | None],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    token_names = [name for name in condition_names if controls.get(name) is not None]
    token_array = np.stack([controls[name].detach().float().cpu().numpy() for name in token_names], axis=1)
    np.savez_compressed(
        path,
        pair_ids=np.asarray([pair.pair_id for pair in pairs], dtype=np.int64),
        tasks=np.asarray([pair.task for pair in pairs]),
        condition_names=np.asarray(condition_names),
        token_condition_names=np.asarray(token_names),
        xN_actions=x_n_actions,
        xF_actions=x_f_actions,
        normal_targets=target_n,
        failure_targets=target_f,
        tokens=token_array,
        pred_normal_tokens=tokens["pred_normal"].detach().float().cpu().numpy(),
        pred_failure_tokens=tokens["pred_failure"].detach().float().cpu().numpy(),
        oracle_normal_tokens=tokens["oracle_normal"].detach().float().cpu().numpy(),
        oracle_failure_tokens=tokens["oracle_failure"].detach().float().cpu().numpy(),
    )


def save_plots(output_dir: Path, rows: list[dict[str, Any]], condition_names: list[str]) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        (output_dir / "plots").mkdir(parents=True, exist_ok=True)
        (output_dir / "plots" / "plot_error.txt").write_text(repr(exc), encoding="utf-8")
        return

    plot_dir = output_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    for key, title, filename in [
        ("delta_F", "Delta_F: S_corr(x_F,c_F) - S_corr(x_F,c_N)", "delta_F_hist.png"),
        ("delta_N", "Delta_N: S_corr(x_N,c_F) - S_corr(x_N,c_N)", "delta_N_hist.png"),
        ("correction_direction_cosine_F", "Correction-direction cosine on x_F", "cosine_F_hist.png"),
        ("correction_direction_cosine_N", "Correction-direction cosine on x_N", "cosine_N_hist.png"),
    ]:
        arr = finite_array(rows, key)
        if arr.size == 0:
            continue
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(arr, bins=30, color="#4C78A8", alpha=0.85)
        ax.axvline(0.0, color="black", linewidth=1)
        ax.set_title(title)
        ax.set_xlabel(key)
        ax.set_ylabel("count")
        fig.tight_layout()
        fig.savefig(plot_dir / filename, dpi=160)
        plt.close(fig)

    bar_conditions = [
        name
        for name in [
            "pred_normal",
            "pred_failure",
            "zero",
            "random",
            "shuffle_same_task",
            "shuffle_cross_task",
            "mean_normal",
            "mean_failure",
        ]
        if name in condition_names
    ]
    if bar_conditions:
        xn_means = [finite_array(rows, f"S_corr_xN_{name}").mean() for name in bar_conditions]
        xf_means = [finite_array(rows, f"S_corr_xF_{name}").mean() for name in bar_conditions]
        x = np.arange(len(bar_conditions))
        width = 0.38
        fig, ax = plt.subplots(figsize=(max(8, len(bar_conditions) * 1.2), 4.6))
        ax.bar(x - width / 2, xn_means, width, label="x_N", color="#59A14F")
        ax.bar(x + width / 2, xf_means, width, label="x_F", color="#E15759")
        ax.axhline(0.0, color="black", linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels(bar_conditions, rotation=30, ha="right")
        ax.set_ylabel("mean S_corr")
        ax.set_title("Correction-likeness under token controls")
        ax.legend()
        fig.tight_layout()
        fig.savefig(plot_dir / "s_corr_grouped_bar.png", dpi=160)
        plt.close(fig)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("pattern_group", "unavailable"))].append(row)
    if len(grouped) > 1 or "unavailable" not in grouped:
        labels = sorted(grouped)
        means_f = [finite_array(grouped[label], "delta_F").mean() for label in labels]
        means_n = [finite_array(grouped[label], "delta_N").mean() for label in labels]
        x = np.arange(len(labels))
        fig, ax = plt.subplots(figsize=(max(6, len(labels) * 0.8), 4))
        ax.bar(x - 0.2, means_f, 0.4, label="Delta_F")
        ax.bar(x + 0.2, means_n, 0.4, label="Delta_N")
        ax.axhline(0.0, color="black", linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.set_title("Switch effect by pattern group")
        ax.legend()
        fig.tight_layout()
        fig.savefig(plot_dir / "switch_by_pattern_group.png", dpi=160)
        plt.close(fig)


def run_checkpoint_analysis(
    name: str,
    checkpoint_path: Path,
    pairs: list[PairRecord],
    output_dir: Path,
    args: argparse.Namespace,
    action_weights: np.ndarray,
) -> dict[str, Any]:
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ckpt_dir = output_dir / name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model, target_hw, checkpoint = load_model_for_checkpoint(checkpoint_path, pairs[0].normal.path, device)
    tokens = compute_tokens_for_pairs(
        model=model,
        pairs=pairs,
        target_hw=target_hw,
        device=device,
        batch_size=int(args.batch_size),
        allow_action_conditioned=bool(args.allow_action_conditioned_predictor),
    )
    condition_names, controls = build_control_tokens(
        tokens=tokens,
        pairs=pairs,
        seed=int(args.seed),
        include_no_token=bool(args.include_no_token_control),
    )
    x_n_actions, x_f_actions, target_n, target_f = sample_all_actions(
        model=model,
        pairs=pairs,
        condition_names=condition_names,
        control_tokens=controls,
        device=device,
        batch_size=int(args.batch_size),
        seed=int(args.seed),
    )
    rows = compute_metrics(
        pairs=pairs,
        condition_names=condition_names,
        x_n_actions=x_n_actions,
        x_f_actions=x_f_actions,
        target_n=target_n,
        target_f=target_f,
        weights=action_weights,
        kind=str(args.action_distance),
    )
    write_csv(ckpt_dir / "token_swap_metrics.csv", rows)
    save_npz(
        ckpt_dir / "token_swap_actions.npz",
        pairs=pairs,
        condition_names=condition_names,
        x_n_actions=x_n_actions,
        x_f_actions=x_f_actions,
        target_n=target_n,
        target_f=target_f,
        tokens=tokens,
        controls=controls,
    )
    summary = build_summary(
        rows=rows,
        condition_names=condition_names,
        bootstrap_samples=int(args.bootstrap_samples),
        seed=int(args.seed),
    )
    summary.update(
        {
            "checkpoint_name": name,
            "checkpoint_path": str(checkpoint_path),
            "global_step": int(checkpoint.get("global_step", -1)),
            "target_hw": list(target_hw),
        }
    )
    (ckpt_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    if bool(args.plot):
        save_plots(ckpt_dir, rows, condition_names)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


def jsonable_args(args: argparse.Namespace) -> dict[str, Any]:
    out = {}
    for key, value in vars(args).items():
        if isinstance(value, Path):
            out[key] = str(value)
        else:
            out[key] = value
    return out


def main() -> None:
    args = parse_args()
    random.seed(int(args.seed))
    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(args.seed))

    cache_root = Path(args.cache_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    requested_tasks = {str(task) for task in args.tasks}
    requested_tasks |= {short_task_name(task) for task in args.tasks}

    normal_by_task = collect_candidates(
        cache_root=cache_root,
        split="normal",
        max_per_task=int(args.max_normal_per_task),
        embed_size=int(args.visual_embed_size),
        requested_tasks=requested_tasks,
        seed=int(args.seed),
    )
    failure_by_task = collect_candidates(
        cache_root=cache_root,
        split="correction",
        max_per_task=int(args.max_correction_per_task),
        embed_size=int(args.visual_embed_size),
        requested_tasks=requested_tasks,
        seed=int(args.seed),
    )
    action_dim = 14
    first_task = next(iter(normal_by_task), None)
    if first_task and normal_by_task[first_task]:
        action_dim = int(normal_by_task[first_task][0].action.shape[1])
    action_weights = parse_action_weights(args.action_dim_weights, action_dim)
    pairs = pair_candidates(normal_by_task, failure_by_task, args, action_weights)
    attach_pattern_groups(pairs, maybe_load_pattern_map(args.pattern_csv))
    if not pairs:
        raise RuntimeError("No matched normal/correction pairs were constructed.")

    matched_rows = [pair_to_row(pair) for pair in pairs]
    write_csv(output_dir / "matched_pairs.csv", matched_rows)
    metadata = {
        "args": jsonable_args(args),
        "cache_root": str(cache_root),
        "num_pairs": len(pairs),
        "normal_candidates_by_task": {task: len(items) for task, items in normal_by_task.items()},
        "failure_candidates_by_task": {task: len(items) for task, items in failure_by_task.items()},
        "action_dim_weights": action_weights.astype(float).tolist(),
        "checkpoint_outputs": {
            "combined": str(output_dir / "combined"),
            "latent_only": str(output_dir / "latent_only") if str(args.latent_only_ckpt).strip() else "",
        },
        "matched_pairs_csv": str(output_dir / "matched_pairs.csv"),
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"matched pairs: {len(pairs)}")
    print(f"wrote: {output_dir / 'matched_pairs.csv'}")

    if bool(args.pairs_only):
        print("pairs-only mode; skipping policy forward.")
        return

    summaries: dict[str, Any] = {}
    summaries["combined"] = run_checkpoint_analysis(
        name="combined",
        checkpoint_path=Path(args.combined_ckpt).resolve(),
        pairs=pairs,
        output_dir=output_dir,
        args=args,
        action_weights=action_weights,
    )
    if str(args.latent_only_ckpt).strip():
        summaries["latent_only"] = run_checkpoint_analysis(
            name="latent_only",
            checkpoint_path=Path(args.latent_only_ckpt).resolve(),
            pairs=pairs,
            output_dir=output_dir,
            args=args,
            action_weights=action_weights,
        )

    if "latent_only" in summaries:
        c_delta_f = summaries["combined"]["metrics"].get("delta_F", {}).get("mean")
        l_delta_f = summaries["latent_only"]["metrics"].get("delta_F", {}).get("mean")
        c_delta_n = summaries["combined"]["metrics"].get("delta_N", {}).get("mean")
        l_delta_n = summaries["latent_only"]["metrics"].get("delta_N", {}).get("mean")
        summaries["combined_minus_latent_only"] = {
            "mean_delta_F_diff": None if c_delta_f is None or l_delta_f is None else float(c_delta_f - l_delta_f),
            "mean_delta_N_diff": None if c_delta_n is None or l_delta_n is None else float(c_delta_n - l_delta_n),
        }
    (output_dir / "summary_all_checkpoints.json").write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"wrote: {output_dir / 'summary_all_checkpoints.json'}")


if __name__ == "__main__":
    main()
