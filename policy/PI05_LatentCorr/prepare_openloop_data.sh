#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROBOTWIN_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${ROBOTWIN_ROOT}"

UV_PROJECT=${UV_PROJECT:-${SCRIPT_DIR}}
PYTHON_BIN=${PYTHON_BIN:-${SCRIPT_DIR}/.venv/bin/python}
ROBOTWIN_DATA_ROOT=${ROBOTWIN_DATA_ROOT:-${ROBOTWIN_ROOT}/data}
TASK_NAME=${TASK_NAME:-open_laptop}
TASK_CONFIG=${TASK_CONFIG:-demo_clean}
EXPERT_DATA_NUM=${EXPERT_DATA_NUM:-50}
CAMERA_MODE=${CAMERA_MODE:-head_only}
DEFAULT_REPO_SUFFIX=""
if [ "${CAMERA_MODE}" = "head_only" ]; then
  DEFAULT_REPO_SUFFIX="_headonly"
fi
REPO_ID=${REPO_ID:-robotwin/${TASK_NAME}_${TASK_CONFIG}_${EXPERT_DATA_NUM}${DEFAULT_REPO_SUFFIX}}
PROCESSED_DIR=${PROCESSED_DIR:-}
DESCRIPTION_TYPE=${DESCRIPTION_TYPE:-seen}
MODE=${MODE:-image}
OVERWRITE=${OVERWRITE:-false}

EXTRA_ARGS=()
if [ -n "${PROCESSED_DIR}" ]; then
  EXTRA_ARGS+=(--processed-dir "${PROCESSED_DIR}")
fi
if [ "${OVERWRITE}" = "true" ]; then
  EXTRA_ARGS+=(--overwrite)
fi

RUN_CMD=()
if [ -x "${PYTHON_BIN}" ]; then
  RUN_CMD=("${PYTHON_BIN}")
elif command -v uv >/dev/null 2>&1; then
  RUN_CMD=(uv run --project "${UV_PROJECT}" python)
else
  echo "[PI05_LatentCorr] python not found: ${PYTHON_BIN}; uv is also unavailable" >&2
  exit 1
fi

"${RUN_CMD[@]}" -m policy.PI05_LatentCorr.prepare_openloop_data \
  --task-name "${TASK_NAME}" \
  --task-config "${TASK_CONFIG}" \
  --expert-data-num "${EXPERT_DATA_NUM}" \
  --raw-root "${ROBOTWIN_DATA_ROOT}/${TASK_NAME}/${TASK_CONFIG}" \
  --repo-id "${REPO_ID}" \
  --description-type "${DESCRIPTION_TYPE}" \
  --camera-mode "${CAMERA_MODE}" \
  --mode "${MODE}" \
  "${EXTRA_ARGS[@]}"
