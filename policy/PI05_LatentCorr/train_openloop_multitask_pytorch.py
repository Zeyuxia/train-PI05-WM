from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Any

import jax
import numpy as np
import torch
import torch.distributed as dist
from safetensors.torch import save_model
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

try:
    import wandb
except Exception:  # pragma: no cover
    wandb = None

from .common import (
    DEFAULT_ASSETS_BASE_DIR,
    DEFAULT_CAMERA_MODE,
    DEFAULT_CHECKPOINT_BASE_DIR,
    build_train_config,
    prepare_openpi_imports,
    timestamp,
)
from .multitask_utils import resolve_multitask_specs
from .openloop_multitask_dataset import build_openloop_multitask_dataset
from .train_openloop_pytorch import (
    cosine_lr,
    latest_step_dir,
    set_optimizer_lr,
    str2bool,
)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser("Train PI0.5 open-loop base on RoboTwin multitask HDF5 data")
    parser.add_argument("--train-config-name", default="pi05_aloha_robotwin_singleview_base")
    parser.add_argument("--camera-mode", default=DEFAULT_CAMERA_MODE, choices=["head_only", "tri_view"])
    parser.add_argument("--multi-task-names", nargs="+", required=True)
    parser.add_argument("--processed-dirs", nargs="+", required=True)
    parser.add_argument("--repo-ids", nargs="+", required=True)
    parser.add_argument("--exp-name", default=f"pi05_openloop_multitask_{timestamp()}")
    parser.add_argument("--assets-base-dir", default=str(DEFAULT_ASSETS_BASE_DIR))
    parser.add_argument("--checkpoint-base-dir", default=str(DEFAULT_CHECKPOINT_BASE_DIR))
    parser.add_argument("--pytorch-weight-path", required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--num-train-steps", type=int, default=70000)
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--save-interval", type=int, default=5000)
    parser.add_argument("--keep-period", type=int, default=5000)
    parser.add_argument("--action-horizon", type=int, default=50)
    parser.add_argument("--samples-per-epoch", type=int, default=None)
    parser.add_argument("--task-sampling", default="frame_balanced", choices=["frame_balanced", "task_balanced"])
    parser.add_argument("--prompt-mode", default="random", choices=["random", "first"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", type=str2bool, default=False)
    parser.add_argument("--resume", type=str2bool, default=False)
    parser.add_argument("--wandb-enabled", type=str2bool, default=False)
    parser.add_argument("--project-name", default="RoboTwin_PI05_LatentCorr")
    parser.add_argument("--pytorch-training-precision", default="bfloat16", choices=["bfloat16", "float32"])
    parser.add_argument("--gradient-checkpointing", type=str2bool, default=True)
    parser.add_argument("--find-unused-parameters", type=str2bool, default=True)
    return parser


def is_dist() -> bool:
    return int(os.environ.get("WORLD_SIZE", "1")) > 1


def get_rank() -> int:
    return int(os.environ.get("RANK", "0"))


def get_local_rank() -> int:
    return int(os.environ.get("LOCAL_RANK", "0"))


def is_main_process() -> bool:
    return get_rank() == 0


def setup_distributed() -> torch.device:
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{get_local_rank()}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    if is_dist() and not dist.is_initialized():
        backend = "nccl" if device.type == "cuda" else "gloo"
        dist.init_process_group(backend=backend)
    return device


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def dist_barrier(device: torch.device) -> None:
    if not is_dist():
        return
    if device.type == "cuda" and device.index is not None:
        dist.barrier(device_ids=[device.index])
    else:
        dist.barrier()


def move_tree_to_device(tree: Any, device: torch.device) -> Any:
    def _move(x: Any) -> Any:
        if not hasattr(x, "to"):
            return x
        target = x.to(device=device, non_blocking=True)
        if torch.is_floating_point(target) and target.dtype == torch.float64:
            target = target.to(torch.float32)
        return target

    return jax.tree.map(_move, tree)


def collate_openpi_items(items: list[dict[str, Any]]) -> dict[str, Any]:
    return jax.tree.map(lambda *xs: torch.as_tensor(np.stack(xs, axis=0)), *items)


def copy_multitask_norm_stats(
    *,
    checkpoint_dir: Path,
    assets_base_dir: str | Path,
    train_config_name: str,
    repo_ids: list[str],
) -> None:
    assets_root = Path(assets_base_dir).expanduser().resolve() / train_config_name
    for repo_id in repo_ids:
        src = assets_root / repo_id / "norm_stats.json"
        if not src.is_file():
            raise FileNotFoundError(f"Norm stats not found for checkpoint export: {src}")
        dst = checkpoint_dir / "assets" / repo_id / "norm_stats.json"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def save_training_checkpoint(
    *,
    raw_model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    experiment_dir: Path,
    args: argparse.Namespace,
) -> Path:
    checkpoint_dir = experiment_dir / str(step)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    save_model(raw_model, str(checkpoint_dir / "model.safetensors"))
    copy_multitask_norm_stats(
        checkpoint_dir=checkpoint_dir,
        assets_base_dir=args.assets_base_dir,
        train_config_name=args.train_config_name,
        repo_ids=list(args.repo_ids),
    )
    torch.save(
        {
            "step": int(step),
            "optimizer": optimizer.state_dict(),
            "args": vars(args),
        },
        checkpoint_dir / "training_state.pt",
    )
    (experiment_dir / "latest_step.txt").write_text(str(step), encoding="utf-8")
    return checkpoint_dir


def maybe_init_wandb(cfg: Any, args: argparse.Namespace) -> None:
    if wandb is None or not args.wandb_enabled or not is_main_process():
        return
    wandb.init(
        name=args.exp_name,
        config={**dataclasses.asdict(cfg), **vars(args)},
        project=args.project_name,
    )


def log_wandb(payload: dict[str, Any], step: int) -> None:
    if wandb is not None and wandb.run is not None and is_main_process():
        wandb.log(payload, step=step)


def main() -> None:
    args = build_argparser().parse_args()
    prepare_openpi_imports()
    from openpi.models.model import Observation

    device = setup_distributed()
    torch.manual_seed(args.seed + get_rank())
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed + get_rank())

    if not Path(args.pytorch_weight_path).expanduser().is_file():
        raise FileNotFoundError(f"PyTorch weight file not found: {args.pytorch_weight_path}")

    task_specs = resolve_multitask_specs(
        task_names=list(args.multi_task_names),
        processed_dirs=list(args.processed_dirs),
        repo_ids=list(args.repo_ids),
        camera_mode=args.camera_mode,
    )
    for repo_id in args.repo_ids:
        norm_path = Path(args.assets_base_dir).expanduser().resolve() / args.train_config_name / repo_id / "norm_stats.json"
        if not norm_path.is_file():
            raise FileNotFoundError(f"Missing norm stats: {norm_path}")

    cfg = build_train_config(
        train_config_name=args.train_config_name,
        repo_id=args.repo_ids[0],
        exp_name=args.exp_name,
        camera_mode=args.camera_mode,
        asset_id=args.repo_ids[0],
        assets_base_dir=args.assets_base_dir,
        checkpoint_base_dir=args.checkpoint_base_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        num_train_steps=args.num_train_steps,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        keep_period=args.keep_period,
        seed=args.seed,
        overwrite=args.overwrite,
        resume=args.resume,
        wandb_enabled=args.wandb_enabled,
        project_name=args.project_name,
        pytorch_weight_path=args.pytorch_weight_path,
        pytorch_training_precision=args.pytorch_training_precision,
        action_horizon=args.action_horizon,
    )
    experiment_dir = cfg.checkpoint_dir
    if is_main_process():
        if args.overwrite and experiment_dir.exists() and not args.resume:
            shutil.rmtree(experiment_dir)
        experiment_dir.mkdir(parents=True, exist_ok=True)
        (experiment_dir / "args.json").write_text(
            json.dumps(vars(args), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    dist_barrier(device)

    dataset = build_openloop_multitask_dataset(
        task_specs=task_specs,
        action_horizon=args.action_horizon,
        prompt_mode=args.prompt_mode,
        samples_per_epoch=args.samples_per_epoch,
        task_sampling=args.task_sampling,
        train_config_name=args.train_config_name,
        assets_base_dir=args.assets_base_dir,
    )
    sampler = None
    if is_dist():
        sampler = DistributedSampler(
            dataset,
            num_replicas=dist.get_world_size(),
            rank=dist.get_rank(),
            shuffle=True,
            drop_last=True,
            seed=args.seed,
        )
        local_batch_size = max(1, args.batch_size // dist.get_world_size())
    else:
        local_batch_size = args.batch_size
    loader = DataLoader(
        dataset,
        batch_size=local_batch_size,
        sampler=sampler,
        shuffle=(sampler is None),
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
        collate_fn=collate_openpi_items,
        persistent_workers=args.num_workers > 0,
    )

    start_step = 0
    load_weight_path = Path(args.pytorch_weight_path).expanduser().resolve()
    resume_dir: Path | None = None
    if args.resume:
        resume_dir = latest_step_dir(experiment_dir)
        if resume_dir is None:
            raise FileNotFoundError(f"No numeric checkpoint directories found under {experiment_dir}")
        load_weight_path = resume_dir / "model.safetensors"

    if is_main_process():
        print("[openloop_multitask] tasks:", " ".join(args.multi_task_names), flush=True)
        print(f"[openloop_multitask] train_config={args.train_config_name}", flush=True)
        print(
            f"[openloop_multitask] dataset_samples={len(dataset)} "
            f"task_sampling={args.task_sampling} local_batch_size={local_batch_size}",
            flush=True,
        )
        print(f"[openloop_multitask] loading weights: {load_weight_path}", flush=True)

    model = cfg.model.load_pytorch(cfg, str(load_weight_path))
    model.paligemma_with_expert.to_bfloat16_for_selected_params(args.pytorch_training_precision)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    else:
        model.gradient_checkpointing_disable()
    model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-8,
        betas=(cfg.optimizer.b1, cfg.optimizer.b2),
        eps=cfg.optimizer.eps,
        weight_decay=cfg.optimizer.weight_decay,
    )
    if args.resume:
        assert resume_dir is not None
        state_path = resume_dir / "training_state.pt"
        if state_path.is_file():
            state = torch.load(state_path, map_location="cpu")
            optimizer.load_state_dict(state["optimizer"])
            start_step = int(state.get("step", 0))

    if is_dist():
        model = DDP(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            output_device=device.index if device.type == "cuda" else None,
            find_unused_parameters=args.find_unused_parameters,
        )
    raw_model = model.module if isinstance(model, DDP) else model
    maybe_init_wandb(cfg, args)

    sampler_epoch = 0
    if sampler is not None:
        sampler.set_epoch(sampler_epoch)
    data_iter = iter(loader)
    running_loss = 0.0
    running_grad = 0.0
    running_steps = 0
    start_time = time.time()
    autocast_enabled = device.type == "cuda" and args.pytorch_training_precision == "bfloat16"

    try:
        for step in range(start_step, args.num_train_steps):
            lr = cosine_lr(
                step,
                warmup_steps=cfg.lr_schedule.warmup_steps,
                peak_lr=cfg.lr_schedule.peak_lr,
                decay_steps=max(cfg.lr_schedule.decay_steps, args.num_train_steps),
                decay_lr=cfg.lr_schedule.decay_lr,
            )
            set_optimizer_lr(optimizer, lr)

            try:
                batch = next(data_iter)
            except StopIteration:
                sampler_epoch += 1
                if sampler is not None:
                    sampler.set_epoch(sampler_epoch)
                data_iter = iter(loader)
                batch = next(data_iter)
            observation = move_tree_to_device(Observation.from_dict(batch), device)
            actions = move_tree_to_device(batch["actions"], device)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=autocast_enabled):
                loss = model(observation, actions).mean()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg.optimizer.clip_gradient_norm)
            optimizer.step()

            running_loss += float(loss.detach().item())
            running_grad += float(grad_norm.detach().item() if torch.is_tensor(grad_norm) else grad_norm)
            running_steps += 1
            completed_step = step + 1

            if completed_step % args.log_interval == 0 and is_main_process():
                avg_loss = running_loss / max(running_steps, 1)
                avg_grad = running_grad / max(running_steps, 1)
                elapsed = time.time() - start_time
                print(
                    f"[openloop_multitask] step={completed_step}/{args.num_train_steps} "
                    f"loss={avg_loss:.6f} grad_norm={avg_grad:.6f} lr={lr:.8f} elapsed={elapsed:.1f}s",
                    flush=True,
                )
                log_wandb(
                    {"train/loss": avg_loss, "train/grad_norm": avg_grad, "train/lr": lr},
                    completed_step,
                )
                running_loss = 0.0
                running_grad = 0.0
                running_steps = 0

            should_save = completed_step % args.save_interval == 0 or completed_step == args.num_train_steps
            if should_save:
                dist_barrier(device)
                if is_main_process():
                    ckpt_dir = save_training_checkpoint(
                        raw_model=raw_model,
                        optimizer=optimizer,
                        step=completed_step,
                        experiment_dir=experiment_dir,
                        args=args,
                    )
                    print(f"[openloop_multitask] saved checkpoint -> {ckpt_dir}", flush=True)
                dist_barrier(device)
    finally:
        if wandb is not None and wandb.run is not None and is_main_process():
            wandb.finish()
        cleanup_distributed()


if __name__ == "__main__":
    main()
