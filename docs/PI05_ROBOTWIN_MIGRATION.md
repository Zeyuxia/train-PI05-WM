# PI0.5 LatentCorr RoboTwin Migration

This note defines the minimal code/data boundary for moving PI0.5 LatentCorr RoboTwin training to a new machine.

## Goal

The new machine only needs to run:

1. PI0.5 open-loop / Stage1 LatentCorr training on RoboTwin.
2. PI0.5 Stage1 evaluation on RoboTwin.
3. WM/EVAC rollout latent generation for normal and failure correction data.
4. Failure-table generation and latent-cache generation.

SmolVLA, ACT ablations, historical one-off sweeps, old checkpoints, local logs, processed hdf5 copies, videos, and cache shards should not be part of the GitHub code migration.

## Code to Keep in Git

Required code directories:

- `policy/PI05_LatentCorr/`
  PI0.5 LatentCorr implementation, including failure table, latent cache, Stage1 training, deployment, and evaluation wrappers.
- `policy/pi05/`
  Local OpenPI / PI0.5 fork used by `PI05_LatentCorr.common.prepare_openpi_imports()`.
- `external/EVAC_new/`
  WM/EVAC source code and RobotWin EVAC config files.
- `envs/`
  RoboTwin task and robot environment code. The `envs/curobo/` vendor tree is intentionally not tracked and should be installed separately.
- `script/eval_policy.py`
  RoboTwin evaluation entrypoint used by PI0.5 deploy wrappers.
- `description/`
  RoboTwin task instruction metadata used by the environment/eval code.
- `assets/files/`
  Small README/display assets only.

Useful analysis code that can stay, but is not required for PI0.5 training:

- `analysis/eval/`
- `analysis/eval_success_patterns/`
- `analysis/counterfactual_token_swap/`

## Do Not Put in Git

These should live under `/data` or another artifact store:

- PI0.5 base weights and Stage1 checkpoints: `*.pt`, `*.ckpt`, `*.safetensors`.
- EVAC/WM checkpoints.
- RoboTwin raw data and processed hdf5 data.
- Failure tables if they are large or experiment-specific.
- Latent cache shards.
- Eval videos.
- Logs and summaries from individual runs.
- HuggingFace model cache directories.

The `.gitignore` intentionally keeps `policy/PI05_LatentCorr/outputs/`, checkpoint formats, hdf5 files, and videos out of Git.

## Default Output Policy

PI0.5 LatentCorr code now defaults experiment artifacts to:

```bash
/data/users/$USER/pi05_latentcorr
```

Override it with:

```bash
export PI05_LATENTCORR_OUTPUT_ROOT=/data/users/$USER/pi05_latentcorr
```

Core default subdirectories:

- Failure tables: `$PI05_LATENTCORR_OUTPUT_ROOT/pi05_failure_explore/`
- Latent cache: `$PI05_LATENTCORR_OUTPUT_ROOT/stage1_latent_cache/`
- Stage1 checkpoints: `$PI05_LATENTCORR_OUTPUT_ROOT/stage1_unified_multitask/`
- Eval logs: `$PI05_LATENTCORR_OUTPUT_ROOT/eval_logs/`
- Eval results: `$PI05_LATENTCORR_OUTPUT_ROOT/eval_result/`

## Required External Artifacts on New Machine

Prepare these paths, or pass equivalent paths through environment variables:

```bash
export ROBOTWIN_DATA_ROOT=/data/zhenyangfan/RoboTwin/data
export ROBOTWIN_ASSET_ROOT=/data/users/$USER/wm-latentcorr-vla-recovery/RoboTwin/recovery_export_full_20260529/assets/robotwin_assets_full
export EVAC_CKPT=/data/public/6698085105_juffyang/hf_export_latentcorr_20260529/evac/evac_robotwin_new_mixed50p12_plus_pi05_rollout_epoch333_step10000.ckpt
export EVAC_CONFIG=/data/public/6698085105_juffyang/hf_export_latentcorr_20260529/evac/train_config_robotwin_new_mixed50p12_plus_pi05_rollout.yaml
export PYTORCH_WEIGHT_PATH=/data/weights/incoming_pi05_weights_20260630/20000/model.safetensors
```

The current five-task PI0.5 setup uses:

```bash
pick_dual_bottles open_laptop place_burger_fries put_bottles_dustbin handover_block
```

The shared PI0.5/OpenPI repo id for norm stats is:

```bash
multitask5_demo_clean_50_headonly
```

## CuRobo Requirement

`policy/PI05_LatentCorr` adds `envs/curobo/src` to `PYTHONPATH`. The CuRobo source tree is not tracked in Git because it is a large vendor dependency.

On a new machine, install or clone CuRobo so this exists:

```bash
envs/curobo/src/curobo
```

or make an equivalent path available before running correction/failure-table code.

## New Machine Bootstrap Checklist

1. Clone this repository.
2. Install the PI0.5 environment:

```bash
cd policy/PI05_LatentCorr
bash setup_uv_env.sh
bash fix_transformers_replace.sh
bash fix_evac_deps.sh
```

3. Install/clone CuRobo under `envs/curobo`.
4. Copy or mount external artifacts under `/data`.
5. Prepare PI0.5 processed data and norm stats if not already copied:

```bash
cd /path/to/wm-latentcorr-vla
bash policy/PI05_LatentCorr/prepare_multitask_headonly_assets.sh
```

6. Generate or copy failure tables.
7. Generate or copy latent caches.
8. Train Stage1.
9. Evaluate Stage1.

## Main Commands

Failure table:

```bash
PI05_LATENTCORR_OUTPUT_ROOT=/data/users/$USER/pi05_latentcorr \
PYTORCH_WEIGHT_PATH=/data/weights/incoming_pi05_weights_20260630/20000/model.safetensors \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
NPROC_PER_NODE=8 \
bash policy/PI05_LatentCorr/explore_failure_multitask_ddp.sh
```

Latent cache:

```bash
PI05_LATENTCORR_OUTPUT_ROOT=/data/users/$USER/pi05_latentcorr \
PYTORCH_WEIGHT_PATH=/data/weights/incoming_pi05_weights_20260630/20000/model.safetensors \
FAILURE_TABLE_ROOT=/data/users/$USER/pi05_latentcorr/pi05_failure_explore/<run>/failure_explore \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
NPROC_PER_NODE=8 \
bash policy/PI05_LatentCorr/cache_stage1_latents_multitask_ddp.sh
```

Stage1 training:

```bash
PI05_LATENTCORR_OUTPUT_ROOT=/data/users/$USER/pi05_latentcorr \
PYTORCH_WEIGHT_PATH=/data/weights/incoming_pi05_weights_20260630/20000/model.safetensors \
FAILURE_TABLE_ROOT=/data/users/$USER/pi05_latentcorr/pi05_failure_explore/<run>/failure_explore \
LATENT_CACHE_DIR=/data/users/$USER/pi05_latentcorr/stage1_latent_cache/<run> \
REPO_IDS="multitask5_demo_clean_50_headonly multitask5_demo_clean_50_headonly multitask5_demo_clean_50_headonly multitask5_demo_clean_50_headonly multitask5_demo_clean_50_headonly" \
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
NPROC_PER_NODE=8 \
bash policy/PI05_LatentCorr/train_stage1_unified_multitask_ddp.sh
```

Stage1 eval:

```bash
PI05_LATENTCORR_OUTPUT_ROOT=/data/users/$USER/pi05_latentcorr \
STAGE1_CKPT=/data/users/$USER/pi05_latentcorr/stage1_unified_multitask/<run>/stage1_step_XXXXXXX.pt \
INFERENCE_MODE=pred \
TASK_NAME=open_laptop \
TARGET_VALID_COUNT=30 \
bash policy/PI05_LatentCorr/launch_parallel_eval_stage1.sh
```

## Current Sanity Result

The transform-fixed small failure-cache sanity run completed on 2026-07-06:

- Failure table root: `/data/users/yujie/pi05_failure_explore/20260706_sanity_transformfix_smallgrid/failure_explore`
- Cache root: `/data/users/yujie/pi05_stage1_latent_cache/20260706_sanity_transformfix_smallgrid_failure_cache_retry`
- Cache shards: 64
- Value check:
  - `qpos_t_norm`: about `[-1.15, 1.27]`
  - `act_action_chunk`: about `[-1.29, 1.0]`
  - cache range check passed

This supports the current OpenPI quantile-normalization / DeltaActions fix.

## Cleanup Policy

Do not delete local historical outputs until the corresponding code state is pushed and the important run metadata is copied to `/data`.

Safe to leave out of Git:

- root-level one-off `run_eval_*202606*.sh` and `run_stage1_*202606*.sh` scripts;
- `policy/SmolVLA/outputs`, `.hf_home`, and old SmolVLA caches;
- `policy/PI05_LatentCorr/outputs`;
- `analysis/*` large generated result folders unless needed for paper figures.

For a clean branch, commit only source code, small configs, and this migration doc.
