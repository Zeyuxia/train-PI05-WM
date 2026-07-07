#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROBOTWIN_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${ROBOTWIN_ROOT}"

PYTHON_BIN=${PYTHON_BIN:-/data/miniconda3/envs/pi05_latentcorr/bin/python}
TRAIN_CONFIG_NAME=${TRAIN_CONFIG_NAME:-pi05_aloha_robotwin_singleview_base}
CAMERA_MODE=${CAMERA_MODE:-head_only}
ASSETS_BASE_DIR=${ASSETS_BASE_DIR:-${SCRIPT_DIR}/outputs/assets}
CHECKPOINT_BASE_DIR=${CHECKPOINT_BASE_DIR:-${SCRIPT_DIR}/outputs/checkpoints}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
MASTER_PORT=${MASTER_PORT:-29641}

DEFAULT_TASKS="pick_dual_bottles open_laptop place_burger_fries put_bottles_dustbin handover_block"
MULTI_TASK_NAMES=${MULTI_TASK_NAMES:-${DEFAULT_TASKS}}
PROCESSED_DIRS=${PROCESSED_DIRS:-}
REPO_IDS=${REPO_IDS:-}

EXP_NAME=${EXP_NAME:-pi05_openloop_5task_base_$(date +"%Y%m%d_%H%M%S")}
PYTORCH_WEIGHT_PATH=${PYTORCH_WEIGHT_PATH:-/data/public/6698085105_juffyang/hf_export_latentcorr_20260529/pi05/pi05_robotwin2_model.safetensors}
BATCH_SIZE=${BATCH_SIZE:-64}
NUM_WORKERS=${NUM_WORKERS:-4}
NUM_TRAIN_STEPS=${NUM_TRAIN_STEPS:-70000}
LOG_INTERVAL=${LOG_INTERVAL:-20}
SAVE_INTERVAL=${SAVE_INTERVAL:-5000}
KEEP_PERIOD=${KEEP_PERIOD:-5000}
ACTION_HORIZON=${ACTION_HORIZON:-50}
SAMPLES_PER_EPOCH=${SAMPLES_PER_EPOCH:-}
TASK_SAMPLING=${TASK_SAMPLING:-frame_balanced}
PROMPT_MODE=${PROMPT_MODE:-random}
SEED=${SEED:-42}
OVERWRITE=${OVERWRITE:-false}
RESUME=${RESUME:-false}
WANDB_ENABLED=${WANDB_ENABLED:-false}
PROJECT_NAME=${PROJECT_NAME:-RoboTwin_PI05_LatentCorr}
PYTORCH_TRAINING_PRECISION=${PYTORCH_TRAINING_PRECISION:-bfloat16}
PYTORCH_GRADIENT_CHECKPOINTING=${PYTORCH_GRADIENT_CHECKPOINTING:-true}
PYTORCH_FIND_UNUSED_PARAMETERS=${PYTORCH_FIND_UNUSED_PARAMETERS:-true}
DRY_RUN=${DRY_RUN:-false}

if [ ! -x "${PYTHON_BIN}" ]; then
  echo "[PI05_LatentCorr] python not found: ${PYTHON_BIN}" >&2
  exit 1
fi
if [ ! -f "${PYTORCH_WEIGHT_PATH}" ]; then
  echo "[PI05_LatentCorr] PYTORCH_WEIGHT_PATH not found: ${PYTORCH_WEIGHT_PATH}" >&2
  exit 1
fi

# shellcheck disable=SC2206
TASK_NAME_ARR=(${MULTI_TASK_NAMES})

if [ -z "${PROCESSED_DIRS}" ]; then
  PROCESSED_DIR_ARR=()
  for task in "${TASK_NAME_ARR[@]}"; do
    PROCESSED_DIR_ARR+=("${SCRIPT_DIR}/outputs/processed_data/${task}-demo_clean-50-${CAMERA_MODE}")
  done
else
  # shellcheck disable=SC2206
  PROCESSED_DIR_ARR=(${PROCESSED_DIRS})
fi

if [ -z "${REPO_IDS}" ]; then
  REPO_ID_ARR=()
  for task in "${TASK_NAME_ARR[@]}"; do
    REPO_ID_ARR+=("robotwin/${task}_demo_clean_50_headonly")
  done
else
  # shellcheck disable=SC2206
  REPO_ID_ARR=(${REPO_IDS})
fi

if [ "${#TASK_NAME_ARR[@]}" -ne "${#PROCESSED_DIR_ARR[@]}" ] \
  || [ "${#TASK_NAME_ARR[@]}" -ne "${#REPO_ID_ARR[@]}" ]; then
  echo "[PI05_LatentCorr] multitask arrays must have same length" >&2
  echo "  tasks=${#TASK_NAME_ARR[@]} processed=${#PROCESSED_DIR_ARR[@]} repo=${#REPO_ID_ARR[@]}" >&2
  exit 1
fi

for path in "${PROCESSED_DIR_ARR[@]}"; do
  if [ ! -d "${path}" ]; then
    echo "[PI05_LatentCorr] missing processed data: ${path}" >&2
    exit 1
  fi
done
for repo_id in "${REPO_ID_ARR[@]}"; do
  norm_path="${ASSETS_BASE_DIR}/${TRAIN_CONFIG_NAME}/${repo_id}/norm_stats.json"
  if [ ! -f "${norm_path}" ]; then
    echo "[PI05_LatentCorr] missing norm stats: ${norm_path}" >&2
    exit 1
  fi
done

echo "[PI05_LatentCorr] open-loop 5-task base config"
echo "  train_config: ${TRAIN_CONFIG_NAME}"
echo "  tasks: ${TASK_NAME_ARR[*]}"
echo "  processed_dirs: ${PROCESSED_DIR_ARR[*]}"
echo "  repo_ids: ${REPO_ID_ARR[*]}"
echo "  exp_name: ${EXP_NAME}"
echo "  init_weight: ${PYTORCH_WEIGHT_PATH}"
echo "  task_sampling: ${TASK_SAMPLING}"
echo "  gpus: ${CUDA_VISIBLE_DEVICES}"

if [ "${DRY_RUN}" = "true" ]; then
  echo "[PI05_LatentCorr] DRY_RUN=true, config check passed."
  exit 0
fi

EXTRA_ARGS=()
if [ -n "${SAMPLES_PER_EPOCH}" ]; then
  EXTRA_ARGS+=(--samples-per-epoch "${SAMPLES_PER_EPOCH}")
fi

IFS=',' read -r -a GPU_LIST <<< "${CUDA_VISIBLE_DEVICES}"
NPROC_PER_NODE=${NPROC_PER_NODE:-${#GPU_LIST[@]}}
export CUDA_VISIBLE_DEVICES
export OPENPI_DISABLE_TORCH_COMPILE=${OPENPI_DISABLE_TORCH_COMPILE:-1}
export PYTHONUNBUFFERED=1

"${PYTHON_BIN}" -m torch.distributed.run \
  --nproc_per_node="${NPROC_PER_NODE}" \
  --master_port="${MASTER_PORT}" \
  -m policy.PI05_LatentCorr.train_openloop_multitask_pytorch \
  --train-config-name "${TRAIN_CONFIG_NAME}" \
  --camera-mode "${CAMERA_MODE}" \
  --multi-task-names "${TASK_NAME_ARR[@]}" \
  --processed-dirs "${PROCESSED_DIR_ARR[@]}" \
  --repo-ids "${REPO_ID_ARR[@]}" \
  --exp-name "${EXP_NAME}" \
  --assets-base-dir "${ASSETS_BASE_DIR}" \
  --checkpoint-base-dir "${CHECKPOINT_BASE_DIR}" \
  --pytorch-weight-path "${PYTORCH_WEIGHT_PATH}" \
  --batch-size "${BATCH_SIZE}" \
  --num-workers "${NUM_WORKERS}" \
  --num-train-steps "${NUM_TRAIN_STEPS}" \
  --log-interval "${LOG_INTERVAL}" \
  --save-interval "${SAVE_INTERVAL}" \
  --keep-period "${KEEP_PERIOD}" \
  --action-horizon "${ACTION_HORIZON}" \
  --task-sampling "${TASK_SAMPLING}" \
  --prompt-mode "${PROMPT_MODE}" \
  --seed "${SEED}" \
  --overwrite "${OVERWRITE}" \
  --resume "${RESUME}" \
  --wandb-enabled "${WANDB_ENABLED}" \
  --project-name "${PROJECT_NAME}" \
  --pytorch-training-precision "${PYTORCH_TRAINING_PRECISION}" \
  --gradient-checkpointing "${PYTORCH_GRADIENT_CHECKPOINTING}" \
  --find-unused-parameters "${PYTORCH_FIND_UNUSED_PARAMETERS}" \
  "${EXTRA_ARGS[@]}"
