#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROBOTWIN_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${ROBOTWIN_ROOT}"

PYTHON_BIN=${PYTHON_BIN:-/data/miniconda3/envs/pi05_latentcorr/bin/python}
TRAIN_CONFIG_NAME=${TRAIN_CONFIG_NAME:-pi05_aloha_robotwin_singleview_base}
CAMERA_MODE=${CAMERA_MODE:-head_only}
ASSETS_BASE_DIR=${ASSETS_BASE_DIR:-${SCRIPT_DIR}/outputs/assets}
ROBOTWIN_DATA_ROOT=${ROBOTWIN_DATA_ROOT:-/data/zhenyangfan/RoboTwin/data}
EVAC_CKPT=${EVAC_CKPT:-/data/public/6698085105_juffyang/hf_export_latentcorr_20260529/evac/evac_robotwin_new_mixed50p12_plus_pi05_rollout_epoch333_step10000.ckpt}
EVAC_CONFIG=${EVAC_CONFIG:-/data/public/6698085105_juffyang/hf_export_latentcorr_20260529/evac/train_config_robotwin_new_mixed50p12_plus_pi05_rollout.yaml}
PYTORCH_WEIGHT_PATH=${PYTORCH_WEIGHT_PATH:-/data/public/6698085105_juffyang/hf_export_latentcorr_20260529/pi05/expanded/openloop_headonly_bg4_step24000_model.safetensors}
PI05_LATENTCORR_OUTPUT_ROOT=${PI05_LATENTCORR_OUTPUT_ROOT:-/data/users/${USER}/pi05_latentcorr}
CACHE_DIR=${CACHE_DIR:-${PI05_LATENTCORR_OUTPUT_ROOT}/stage1_latent_cache/$(date +%Y%m%d_%H%M%S)}
CACHE_DTYPE=${CACHE_DTYPE:-float32}
CACHE_SHARD_SIZE=${CACHE_SHARD_SIZE:-8}
MAX_FAILURE_ATTEMPT_FACTOR=${MAX_FAILURE_ATTEMPT_FACTOR:-5.0}
NUM_NORMAL_CACHE_SAMPLES=${NUM_NORMAL_CACHE_SAMPLES:-40000}
NUM_FAILURE_CACHE_SAMPLES=${NUM_FAILURE_CACHE_SAMPLES:-20000}
CACHE_NORMAL=${CACHE_NORMAL:-true}
CACHE_FAILURE=${CACHE_FAILURE:-true}
OPENPI_DISABLE_TORCH_COMPILE=${OPENPI_DISABLE_TORCH_COMPILE:-1}
PREFIX_STEPS=${PREFIX_STEPS:-16}
FUTURE_OFFSET=${FUTURE_OFFSET:-16}
ACTION_HORIZON=${ACTION_HORIZON:-50}
MODEL_ACTION_DIM=${MODEL_ACTION_DIM:-32}
ACT_ALIGNED_SAMPLE_TIMEOUT_SEC=${ACT_ALIGNED_SAMPLE_TIMEOUT_SEC:-30.0}
PROMPT_MODE=${PROMPT_MODE:-first}
SEED=${SEED:-0}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
NPROC_PER_NODE=${NPROC_PER_NODE:-8}
MASTER_PORT=${MASTER_PORT:-29645}
DRY_RUN=${DRY_RUN:-false}

DEFAULT_TASKS="pick_dual_bottles open_laptop place_burger_fries put_bottles_dustbin handover_block"
MULTI_TASK_NAMES=${MULTI_TASK_NAMES:-${DEFAULT_TASKS}}
PROCESSED_DIRS=${PROCESSED_DIRS:-}
REPO_IDS=${REPO_IDS:-}
RAW_DATA_DIRS=${RAW_DATA_DIRS:-}
FAILURE_TABLE_ROOT=${FAILURE_TABLE_ROOT:-}
FAILURE_TABLE_PATHS=${FAILURE_TABLE_PATHS:-}

ROBOTWIN_ASSET_ROOT=${ROBOTWIN_ASSET_ROOT:-/data/users/yujie/wm-latentcorr-vla-recovery/RoboTwin/recovery_export_full_20260529/assets/robotwin_assets_full}
URDF_PATH=${URDF_PATH:-${ROBOTWIN_ASSET_ROOT}/embodiments/aloha-agilex/urdf/arx5_description_isaac.urdf}
CUROBO_LEFT_YML=${CUROBO_LEFT_YML:-${ROBOTWIN_ASSET_ROOT}/embodiments/aloha-agilex/curobo_left.yml}
CUROBO_RIGHT_YML=${CUROBO_RIGHT_YML:-${ROBOTWIN_ASSET_ROOT}/embodiments/aloha-agilex/curobo_right.yml}

if [ ! -x "${PYTHON_BIN}" ]; then
  echo "[PI05_LatentCorr] python not found: ${PYTHON_BIN}" >&2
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

if [ -z "${FAILURE_TABLE_PATHS}" ]; then
  if [ -z "${FAILURE_TABLE_ROOT}" ]; then
    echo "[PI05_LatentCorr] FAILURE_TABLE_ROOT or FAILURE_TABLE_PATHS is required." >&2
    exit 1
  fi
  FAILURE_TABLE_ARR=()
  for task in "${TASK_NAME_ARR[@]}"; do
    FAILURE_TABLE_ARR+=("${FAILURE_TABLE_ROOT}/${task}/failure_table.json")
  done
else
  # shellcheck disable=SC2206
  FAILURE_TABLE_ARR=(${FAILURE_TABLE_PATHS})
fi

# shellcheck disable=SC2206
RAW_DATA_DIR_ARR=(${RAW_DATA_DIRS})
if [ "${#RAW_DATA_DIR_ARR[@]}" -eq 0 ]; then
  for task in "${TASK_NAME_ARR[@]}"; do
    RAW_DATA_DIR_ARR+=("${ROBOTWIN_DATA_ROOT}/${task}/demo_clean/data")
  done
fi

if [ "${#TASK_NAME_ARR[@]}" -ne "${#PROCESSED_DIR_ARR[@]}" ] \
  || [ "${#TASK_NAME_ARR[@]}" -ne "${#REPO_ID_ARR[@]}" ] \
  || [ "${#TASK_NAME_ARR[@]}" -ne "${#FAILURE_TABLE_ARR[@]}" ] \
  || [ "${#TASK_NAME_ARR[@]}" -ne "${#RAW_DATA_DIR_ARR[@]}" ]; then
  echo "[PI05_LatentCorr] multitask arrays must have same length" >&2
  exit 1
fi

for path in "${PROCESSED_DIR_ARR[@]}" "${FAILURE_TABLE_ARR[@]}" "${RAW_DATA_DIR_ARR[@]}" "${EVAC_CKPT}" "${EVAC_CONFIG}" "${URDF_PATH}" "${CUROBO_LEFT_YML}" "${CUROBO_RIGHT_YML}"; do
  if [ ! -e "${path}" ]; then
    echo "[PI05_LatentCorr] missing required path: ${path}" >&2
    exit 1
  fi
done

echo "[PI05_LatentCorr] stage1 latent cache config"
echo "  cache_dir: ${CACHE_DIR}"
echo "  tasks: ${TASK_NAME_ARR[*]}"
echo "  normal/failure: ${NUM_NORMAL_CACHE_SAMPLES}/${NUM_FAILURE_CACHE_SAMPLES}"
echo "  gpus: ${CUDA_VISIBLE_DEVICES} nproc=${NPROC_PER_NODE}"
echo "  failure_tables: ${FAILURE_TABLE_ARR[*]}"
if [ "${DRY_RUN}" = "true" ]; then
  echo "[PI05_LatentCorr] DRY_RUN=true, config check passed."
  exit 0
fi

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" \
OPENPI_DISABLE_TORCH_COMPILE="${OPENPI_DISABLE_TORCH_COMPILE}" \
"${PYTHON_BIN}" -m torch.distributed.run \
  --nproc_per_node="${NPROC_PER_NODE}" \
  --master_port="${MASTER_PORT}" \
  -m policy.PI05_LatentCorr.cache_stage1_latents_multitask \
  --output-dir "${CACHE_DIR}/unused_train_output" \
  --cache-dir "${CACHE_DIR}" \
  --evac-ckpt "${EVAC_CKPT}" \
  --evac-config "${EVAC_CONFIG}" \
  --train-config-name "${TRAIN_CONFIG_NAME}" \
  --camera-mode "${CAMERA_MODE}" \
  --assets-base-dir "${ASSETS_BASE_DIR}" \
  --pytorch-weight-path "${PYTORCH_WEIGHT_PATH}" \
  --multi-task-names "${TASK_NAME_ARR[@]}" \
  --processed-dirs "${PROCESSED_DIR_ARR[@]}" \
  --repo-ids "${REPO_ID_ARR[@]}" \
  --raw-data-dirs "${RAW_DATA_DIR_ARR[@]}" \
  --failure-table-paths "${FAILURE_TABLE_ARR[@]}" \
  --cache-dtype "${CACHE_DTYPE}" \
  --cache-shard-size "${CACHE_SHARD_SIZE}" \
  --max-failure-attempt-factor "${MAX_FAILURE_ATTEMPT_FACTOR}" \
  --num-normal-cache-samples "${NUM_NORMAL_CACHE_SAMPLES}" \
  --num-failure-cache-samples "${NUM_FAILURE_CACHE_SAMPLES}" \
  --cache-normal "${CACHE_NORMAL}" \
  --cache-failure "${CACHE_FAILURE}" \
  --prefix-steps "${PREFIX_STEPS}" \
  --future-offset "${FUTURE_OFFSET}" \
  --action-horizon "${ACTION_HORIZON}" \
  --model-action-dim "${MODEL_ACTION_DIM}" \
  --act-aligned-sample-timeout-sec "${ACT_ALIGNED_SAMPLE_TIMEOUT_SEC}" \
  --prompt-mode "${PROMPT_MODE}" \
  --seed "${SEED}" \
  --urdf-path "${URDF_PATH}" \
  --curobo-left-yml "${CUROBO_LEFT_YML}" \
  --curobo-right-yml "${CUROBO_RIGHT_YML}"
