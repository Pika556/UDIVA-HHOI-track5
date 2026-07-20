#!/usr/bin/env bash
set -euo pipefail

# Submission V2 visual-evidence stage.
# Override any path/model parameter by exporting the variable before running.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
DATA_ROOT="${DATA_ROOT:?Set DATA_ROOT to the directory containing the official HHOI test package.}"

MODEL_ID="${MODEL_ID:-Qwen/Qwen3.6-27B}"
WINDOW_NAME="${WINDOW_NAME:-short_window}"
MAX_FRAMES="${MAX_FRAMES:-16}"
FPS="${FPS:-0.5}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-512}"
LIMIT="${LIMIT:-0}"
START_INDEX="${START_INDEX:-0}"
RESUME="${RESUME:-1}"
INCLUDE_EGO="${INCLUDE_EGO:-1}"
USE_4BIT="${USE_4BIT:-1}"
CLEAR_CACHE_EACH="${CLEAR_CACHE_EACH:-1}"
RUN_TAG="${RUN_TAG:-qwen36_27b_vlm_short}"
DTYPE="${DTYPE:-auto}"
UPLOAD_OUT_ROOT="${UPLOAD_OUT_ROOT:-outputs_upload}"

cd "${PROJECT_DIR}"
mkdir -p "${UPLOAD_OUT_ROOT}" logs

find_first_existing() {
  for path in "$@"; do
    if [[ -e "${path}" ]]; then
      printf '%s\n' "${path}"
      return 0
    fi
  done
  return 1
}

TEST_MCQS="${TEST_MCQS:-}"
TEST_TEMPLATE="${TEST_TEMPLATE:-}"
TEST_EXO_DIR="${TEST_EXO_DIR:-}"
TEST_EGO_E1_DIR="${TEST_EGO_E1_DIR:-}"

if [[ -z "${TEST_MCQS}" ]]; then
  TEST_MCQS="$(find_first_existing \
    "${DATA_ROOT}/test/causal_MCQS.json" \
    "${DATA_ROOT}/test/causal/causal_MCQS.json" \
    "${DATA_ROOT}/testing/causal_MCQS.json" \
    "${DATA_ROOT}/testing/causal/causal_MCQS.json" \
    "${DATA_ROOT}/test_set/causal_MCQS.json" \
    "${DATA_ROOT}/test_set/causal/causal_MCQS.json" \
    "${DATA_ROOT}/test/starting_kit/causal_MCQS.json" \
    "${DATA_ROOT}/testing/starting_kit/causal_MCQS.json" \
    "${DATA_ROOT}/test/annotated_sessions/causal/causal_MCQS.json" \
    "${DATA_ROOT}/testing/annotated_sessions/causal/causal_MCQS.json" \
  )" || {
    echo "Could not find causal_MCQS.json. Set TEST_MCQS=/path/to/causal_MCQS.json" >&2
    exit 2
  }
fi

if [[ -z "${TEST_TEMPLATE}" ]]; then
  TEST_TEMPLATE="$(find_first_existing \
    "${DATA_ROOT}/test/causal_template.json" \
    "${DATA_ROOT}/test/causal/causal_template.json" \
    "${DATA_ROOT}/testing/causal_template.json" \
    "${DATA_ROOT}/testing/causal/causal_template.json" \
    "${DATA_ROOT}/test_set/causal_template.json" \
    "${DATA_ROOT}/test_set/causal/causal_template.json" \
    "${DATA_ROOT}/test/starting_kit/causal_template.json" \
    "${DATA_ROOT}/testing/starting_kit/causal_template.json" \
    "${DATA_ROOT}/test/annotated_sessions/causal/causal_template.json" \
    "${DATA_ROOT}/testing/annotated_sessions/causal/causal_template.json" \
  )" || {
    echo "Could not find causal_template.json. Set TEST_TEMPLATE=/path/to/causal_template.json" >&2
    exit 2
  }
fi

if [[ -z "${TEST_EXO_DIR}" ]]; then
  TEST_EXO_DIR="$(find_first_existing \
    "${DATA_ROOT}/test/audiovisual/exo" \
    "${DATA_ROOT}/testing/audiovisual/exo" \
    "${DATA_ROOT}/test_set/audiovisual/exo" \
    "${DATA_ROOT}/test/GF/GF" \
    "${DATA_ROOT}/testing/GF/GF" \
    "${DATA_ROOT}/test_set/GF/GF" \
    "${DATA_ROOT}/test/GF" \
    "${DATA_ROOT}/testing/GF" \
    "${DATA_ROOT}/test_set/GF" \
  )" || {
    echo "Could not find test exocentric video dir. Set TEST_EXO_DIR=/path/to/test/GF" >&2
    exit 2
  }
fi

if [[ -z "${TEST_EGO_E1_DIR}" ]]; then
  TEST_EGO_E1_DIR="$(find_first_existing \
    "${DATA_ROOT}/test/audiovisual/ego/E1" \
    "${DATA_ROOT}/testing/audiovisual/ego/E1" \
    "${DATA_ROOT}/test_set/audiovisual/ego/E1" \
    "${DATA_ROOT}/test/E1/E1" \
    "${DATA_ROOT}/testing/E1/E1" \
    "${DATA_ROOT}/test_set/E1/E1" \
    "${DATA_ROOT}/test/E1" \
    "${DATA_ROOT}/testing/E1" \
    "${DATA_ROOT}/test_set/E1" \
  )" || true
fi

echo "PROJECT_DIR=${PROJECT_DIR}"
echo "DATA_ROOT=${DATA_ROOT}"
echo "TEST_MCQS=${TEST_MCQS}"
echo "TEST_TEMPLATE=${TEST_TEMPLATE}"
echo "TEST_EXO_DIR=${TEST_EXO_DIR}"
echo "TEST_EGO_E1_DIR=${TEST_EGO_E1_DIR:-}"
echo "MODEL_ID=${MODEL_ID}"
echo "RUN_TAG=${RUN_TAG}"
echo "UPLOAD_OUT_ROOT=${UPLOAD_OUT_ROOT}"

RUN_DIR="${UPLOAD_OUT_ROOT}/${RUN_TAG}"
SUBDIR="${RUN_DIR}/submission"
mkdir -p "${RUN_DIR}" "${SUBDIR}"

TEST_PATHS="${RUN_DIR}/test_paths_auto.json"
python - <<PY
import json
from pathlib import Path
obj = {
  "exo_video_dir": "${TEST_EXO_DIR}",
  "ego_e1_video_dir": "${TEST_EGO_E1_DIR:-}",
  "test_mcqs": "${TEST_MCQS}",
  "test_template": "${TEST_TEMPLATE}",
}
Path("${TEST_PATHS}").parent.mkdir(parents=True, exist_ok=True)
Path("${TEST_PATHS}").write_text(json.dumps(obj, indent=2) + "\n")
print(json.dumps(obj, indent=2))
PY

JOBS="${RUN_DIR}/test_vlm_jobs.jsonl"
RAW="${RUN_DIR}/raw.jsonl"
PRED="${RUN_DIR}/predictions.json"
DIAG="${RUN_DIR}/diagnostics.json"

BUILD_ARGS=(--paths "${TEST_PATHS}" --mcqs "${TEST_MCQS}" --out "${JOBS}")
if [[ "${INCLUDE_EGO}" == "1" && -n "${TEST_EGO_E1_DIR:-}" ]]; then
  BUILD_ARGS+=(--include-ego)
fi
python -m hhoi_track5.build_vlm_jobs "${BUILD_ARGS[@]}"

VLM_ARGS=(
  --jobs "${JOBS}"
  --out "${RAW}"
  --model "${MODEL_ID}"
  --window-name "${WINDOW_NAME}"
  --max-frames "${MAX_FRAMES}"
  --fps "${FPS}"
  --max-new-tokens "${MAX_NEW_TOKENS}"
  --dtype "${DTYPE}"
)
if [[ "${USE_4BIT}" == "1" ]]; then
  VLM_ARGS+=(--load-in-4bit)
fi
if [[ "${CLEAR_CACHE_EACH}" == "1" ]]; then
  VLM_ARGS+=(--clear-cache-each)
fi
if [[ "${LIMIT}" != "0" ]]; then
  VLM_ARGS+=(--limit "${LIMIT}")
fi
VLM_ARGS+=(--start-index "${START_INDEX}")
if [[ "${RESUME}" == "1" ]]; then
  VLM_ARGS+=(--resume)
fi

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
python -m hhoi_track5.vlm_qwen_candidates "${VLM_ARGS[@]}"

python -m hhoi_track5.merge_model_panel \
  --inputs "${RAW}" \
  --out "${PRED}" \
  --diagnostics-out "${DIAG}"

python - <<PY
import json
d=json.load(open("${DIAG}"))
groups=d.get("groups", {})
n=len(groups)
parse_ok=sum(1 for g in groups.values() if g.get("parse_ok", 0)>0)
partial=sum(1 for g in groups.values() if g.get("parse_partial", 0)>0)
no_ts=sum(1 for g in groups.values() if g.get("timestamp_median") is None)
print(json.dumps({"jobs": n, "parse_ok": parse_ok, "parse_partial": partial, "no_timestamp": no_ts}, indent=2))
PY

python -m hhoi_track5.export_submission \
  --template "${TEST_TEMPLATE}" \
  --mcqs "${TEST_MCQS}" \
  --predictions "${PRED}" \
  --out "${SUBDIR}" \
  --name "${RUN_TAG}"

echo "Done."
echo "Official-kit causal JSON: ${SUBDIR}/${RUN_TAG}_causal.json"
echo "Alternate segment JSON: ${SUBDIR}/${RUN_TAG}_segment.json"
echo "Flat JSON:    ${SUBDIR}/${RUN_TAG}_flat.json"
echo "Flat ZIP example wrapper: ${SUBDIR}/${RUN_TAG}_flat.zip"
