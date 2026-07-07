# PI05 / WM / RoboTwin Environment Reproduction

This document records the environment that was actually used on the old server for PI0.5 RoboTwin training/evaluation, WM latent cache generation, and failure-table construction.

It only covers software environment. Model weights, datasets, failure tables, latent caches, and logs should live under `/data` and are documented separately.

## Old Server Snapshot

- OS: Ubuntu 22.04 style userspace, Linux `5.15.0-161-generic`, glibc `2.35`.
- GPU: 8 x NVIDIA GeForce RTX 4090, each about 48 GB.
- NVIDIA driver: `570.86.10`.
- `nvidia-smi` CUDA runtime: `12.8`.
- GCC: `11.4.0`.
- Main conda env: `/data/miniconda3/envs/pi05_latentcorr`.
- Python actually used by PI05 scripts: `Python 3.10.20`.

Important note: `policy/PI05_LatentCorr/pyproject.toml` and OpenPI upstream prefer Python `>=3.11`, but the environment that has been used successfully on this server is Python `3.10.20` with manually installed packages. For strict reproduction on the new server, start from the old conda environment spec rather than changing to py311 immediately.

## Generated Lock Files

The following files were exported from the old server:

- `docs/env/pi05_latentcorr_pip_freeze_20260707.txt`
- `docs/env/pi05_latentcorr_conda_no_builds_20260707.yml`

Use the conda yaml as the closest full reproduction source. Use the pip freeze file for debugging exact package differences.

## Key Python Packages

Core training/runtime:

- `torch==2.4.0+cu121`
- `torchvision==0.19.0+cu121`
- `numpy==1.26.4`
- `scipy==1.15.3`
- `pandas==2.0.3`
- `opencv-python==4.10.0.84`
- `pillow==11.1.0`
- `h5py==3.11.0`
- `zarr==2.18.3`
- `safetensors==0.7.0`
- `einops==0.8.0`
- `matplotlib==3.10.9`
- `accelerate==1.10.0`
- `datasets==4.1.1`
- `huggingface-hub==0.35.3`

PI0.5 / OpenPI related:

- `jax==0.5.0`
- `jaxlib==0.5.0`
- `jax-cuda12-plugin==0.5.0`
- `flax==0.10.2`
- `orbax-checkpoint==0.11.1`
- `tyro==1.0.15`
- `draccus==0.10.0`
- `lerobot==0.1.0`
- `transformers==4.53.2`
- `tokenizers==0.21.4`
- `timm==1.0.27`

RoboTwin / simulation:

- `sapien==3.0.0b1`
- `mplib==0.2.1`
- `gymnasium==0.29.1`
- `trimesh==4.4.3`
- `open3d==0.18.0`
- `mujoco==3.8.1`
- `dm-control==1.0.41`
- `rtree==1.4.1`
- `transforms3d` is required by `envs/` code and should be checked after install.
- `curobo==0.7.8` was importable in the old environment.

WM / EVAC related:

- `diffusers==0.30.3`
- `pytorch-lightning==1.9.5`
- `open-clip-torch==2.22.0`
- `xformers==0.0.27.post2`
- `kornia==0.8.2`
- `moviepy==1.0.3`
- `imageio-ffmpeg==0.5.1`
- `omegaconf==2.3.0`

Observed missing/non-critical modules in the old environment:

- `torchaudio` missing.
- `pytorch3d` missing.
- `mmcv` missing.
- `openpi_client` import name missing, despite OpenPI code being present locally.

Do not treat those as mandatory unless a new code path imports them.

## Recommended New Server Setup

Clone the clean code repo first:

```bash
cd /home/yujie/projects
git clone https://github.com/Zeyuxia/train-PI05-WM.git
cd train-PI05-WM
```

Create the conda env from the exported yaml:

```bash
conda env create -f docs/env/pi05_latentcorr_conda_no_builds_20260707.yml
conda activate pi05_latentcorr
python -V
```

If solving the full yaml fails, use a staged install:

```bash
conda create -n pi05_latentcorr python=3.10.20 -y
conda activate pi05_latentcorr

pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r docs/env/pi05_latentcorr_pip_freeze_20260707.txt
```

If the full freeze conflicts on the new machine, install the key packages listed above first, then run the validation commands below and patch missing packages one by one.

## Local Code Packages

The clean repo keeps OpenPI code locally under:

- `policy/pi05`
- `policy/pi05/packages/openpi-client`

The PI05 wrapper code lives under:

- `policy/PI05_LatentCorr`

The WM / EVAC source lives under:

- `external/EVAC_new`

For current PI05 training/eval, prefer the checked-in conda env plus explicit `PYTHON_BIN`:

```bash
export PYTHON_BIN=/data/miniconda3/envs/pi05_latentcorr/bin/python
```

The legacy `setup_uv_env.sh` path can still be used later, but the old server did not have global `uv` available during this audit. For migration, the conda route is less surprising.

## External Runtime Assets

These are not Python packages, but the environment will not run without them:

- RoboTwin assets under a path like:
  `/data/users/$USER/wm-latentcorr-vla-recovery/RoboTwin/recovery_export_full_20260529/assets/robotwin_assets_full`
- CuRobo source or installed package. The code expects either importable `curobo` or a source tree such as:
  `envs/curobo/src/curobo`
- EVAC / WM checkpoint and config under `/data`, passed by `EVAC_CKPT` and `EVAC_CONFIG`.
- PI05 base checkpoint and OpenPI norm-stat assets under `/data`.

## System Packages To Check

Old server had only a small visible set of relevant system packages:

- `libgl1`
- `libglib2.0-0`
- `libx11-6`
- `libxi6`
- `libxinerama1`
- `libxrandr2`
- `libxrender1`

For a fresh Ubuntu server, install the usual headless simulation/video helpers:

```bash
sudo apt-get update
sudo apt-get install -y \
  git git-lfs tmux htop rsync curl wget \
  libgl1 libglib2.0-0 libegl1 libvulkan1 vulkan-tools \
  libx11-6 libxi6 libxrender1 libxrandr2 libxcursor1 libxinerama1 \
  ffmpeg
```

SAPIEN on the old server printed warnings about missing system Vulkan and used its builtin fallback. That can still work, but installing Vulkan packages on the new server is better.

## Environment Variables

Common variables for PI05 scripts:

```bash
export PYTHON_BIN=/data/miniconda3/envs/pi05_latentcorr/bin/python
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OPENPI_DATA_HOME=/data/users/$USER/openpi_cache
export TMPDIR=/data/users/$USER/tmp

export ROBOTWIN_ASSET_ROOT=/data/users/$USER/wm-latentcorr-vla-recovery/RoboTwin/recovery_export_full_20260529/assets/robotwin_assets_full
export CUROBO_LEFT_YML=$ROBOTWIN_ASSET_ROOT/embodiments/aloha-agilex/curobo_left.yml
export CUROBO_RIGHT_YML=$ROBOTWIN_ASSET_ROOT/embodiments/aloha-agilex/curobo_right.yml
```

## Validation Commands

Run these after installing the env on the new server:

```bash
conda activate pi05_latentcorr
cd /home/yujie/projects/train-PI05-WM

python - <<'PY'
import torch
import torchvision
import jax
import jaxlib
import transformers
import diffusers
import sapien
import gymnasium
import h5py
import zarr
import cv2

print("python ok")
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
print("torchvision", torchvision.__version__)
print("jax", jax.__version__, "jaxlib", jaxlib.__version__)
print("transformers", transformers.__version__)
print("diffusers", diffusers.__version__)
print("sapien", sapien.__version__)
print("gymnasium", gymnasium.__version__)
print("h5py", h5py.__version__, "zarr", zarr.__version__, "cv2", cv2.__version__)
PY
```

Then validate project imports:

```bash
python -m py_compile \
  policy/PI05_LatentCorr/common.py \
  policy/PI05_LatentCorr/cache_stage1_latents_multitask.py \
  policy/PI05_LatentCorr/train_stage1_unified_failure_multitask_latent.py \
  policy/PI05_LatentCorr/deploy_policy.py \
  policy/PI05_LatentCorr/explore_failure_multitask.py \
  policy/PI05_LatentCorr/act_aligned_correction.py
```

Check RoboTwin/CuRobo imports:

```bash
python - <<'PY'
import sapien
import mplib
import envs.open_laptop
try:
    import curobo
    print("curobo import ok", getattr(curobo, "__version__", "unknown"))
except Exception as exc:
    print("curobo import failed:", repr(exc))
print("robotwin imports ok")
PY
```

Check WM imports:

```bash
PYTHONPATH=$PWD/external/EVAC_new:$PWD/external/EVAC_new/evac:$PYTHONPATH python - <<'PY'
import torch
import diffusers
import pytorch_lightning
import open_clip
import kornia
import xformers
print("wm imports ok")
PY
```

## Practical Recommendation

For the new server, first reproduce the conda Python 3.10 environment and pass `PYTHON_BIN` explicitly to PI05 scripts. Do not switch to a pure `uv` / Python 3.11 setup until the base PI05 eval path, failure-table generation, latent cache, and one short training smoke test all work.
