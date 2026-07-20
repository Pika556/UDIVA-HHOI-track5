#!/usr/bin/env bash
set -euo pipefail

# Submission V2: visual base -> deterministic family rules -> transcript and
# metadata text judge -> conservative fusion -> session graph -> export.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
DATA_ROOT="${DATA_ROOT:?Set DATA_ROOT to the directory containing the official HHOI test package.}"
export DATA_ROOT
MODEL="${MODEL:-Qwen/Qwen3.6-27B}"
RUN_TAG="${RUN_TAG:-submission_v2_full_safe}"
BASE_RUN_TAG="${BASE_RUN_TAG:-${RUN_TAG}_base_vlm}"
UPLOAD_OUT_ROOT="${UPLOAD_OUT_ROOT:-outputs_upload}"

MAX_FRAMES="${MAX_FRAMES:-8}"
FPS="${FPS:-0.5}"
WINDOW_NAME="${WINDOW_NAME:-short_window}"
DTYPE="${DTYPE:-bf16}"
USE_4BIT="${USE_4BIT:-0}"
START_INDEX="${START_INDEX:-0}"
LIMIT="${LIMIT:-0}"
RESUME="${RESUME:-1}"

# Text can override the visual base only when it is especially confident.
MIN_TEXT_CONFIDENCE="${MIN_TEXT_CONFIDENCE:-0.92}"
TEXT_SAMPLES="${TEXT_SAMPLES:-1}"
TEXT_TEMPERATURE="${TEXT_TEMPERATURE:-0.0}"
TEXT_MAX_NEW_TOKENS="${TEXT_MAX_NEW_TOKENS:-384}"
ENABLE_SESSION_GRAPH="${ENABLE_SESSION_GRAPH:-1}"

cd "${PROJECT_DIR}"

echo "[1/2] Test visual base: ${BASE_RUN_TAG}"
PROJECT_DIR="${PROJECT_DIR}" \
MODEL_ID="${MODEL}" \
RUN_TAG="${BASE_RUN_TAG}" \
UPLOAD_OUT_ROOT="${UPLOAD_OUT_ROOT}" \
MAX_FRAMES="${MAX_FRAMES}" \
FPS="${FPS}" \
WINDOW_NAME="${WINDOW_NAME}" \
DTYPE="${DTYPE}" \
USE_4BIT="${USE_4BIT}" \
START_INDEX="${START_INDEX}" \
LIMIT="${LIMIT}" \
RESUME="${RESUME}" \
bash scripts/run_test_vlm_only.sh

BASE_DIR="${UPLOAD_OUT_ROOT}/${BASE_RUN_TAG}"
BASE_PREDICTIONS="${BASE_DIR}/predictions.json"
BASE_RAW="${BASE_DIR}/raw.jsonl"
if [[ ! -s "${BASE_PREDICTIONS}" || ! -s "${BASE_RAW}" ]]; then
  echo "Missing visual base artifacts under ${BASE_DIR}" >&2
  exit 2
fi

echo "[2/2] Family/text/session fusion: ${RUN_TAG}"
PROJECT_DIR="${PROJECT_DIR}" \
MODEL="${MODEL}" \
RUN_TAG="${RUN_TAG}" \
UPLOAD_OUT_ROOT="${UPLOAD_OUT_ROOT}" \
BASE_PREDICTIONS="${BASE_PREDICTIONS}" \
BASE_RAW="${BASE_RAW}" \
MIN_TEXT_CONFIDENCE="${MIN_TEXT_CONFIDENCE}" \
NUM_SAMPLES="${TEXT_SAMPLES}" \
TEMPERATURE="${TEXT_TEMPERATURE}" \
MAX_NEW_TOKENS="${TEXT_MAX_NEW_TOKENS}" \
DTYPE="${DTYPE}" \
LOAD_IN_4BIT="${USE_4BIT}" \
START_INDEX="${START_INDEX}" \
LIMIT="${LIMIT}" \
RESUME="${RESUME}" \
ENABLE_SESSION_GRAPH="${ENABLE_SESSION_GRAPH}" \
bash scripts/run_test_fusion.sh

echo "Done. The official StartingKit scorer validates the nested causal JSON:"
echo "  ${UPLOAD_OUT_ROOT}/${RUN_TAG}/submission/${RUN_TAG}_causal.json"
echo "The exporter also emits segment and flat wrappers. Select the file requested by the"
echo "live Codabench upload form; do not assume the webpage flat example overrides scorer code."
