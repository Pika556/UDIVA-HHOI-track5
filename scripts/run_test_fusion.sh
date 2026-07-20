#!/usr/bin/env bash
set -euo pipefail

# Submission V2 fusion stage: option-family rules plus transcript/metadata
# reasoning, using the visual base predictions from the preceding stage.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
DATA_ROOT="${DATA_ROOT:?Set DATA_ROOT to the directory containing the official HHOI test package.}"
MODEL="${MODEL:-Qwen/Qwen3.6-27B}"
RUN_TAG="${RUN_TAG:-test_claude_style}"
UPLOAD_OUT_ROOT="${UPLOAD_OUT_ROOT:-outputs_upload}"
START_INDEX="${START_INDEX:-0}"
LIMIT="${LIMIT:-0}"
RESUME="${RESUME:-1}"
FAMILY_LOCK_MODE="${FAMILY_LOCK_MODE:-claude}"
NUM_SAMPLES="${NUM_SAMPLES:-1}"
TEMPERATURE="${TEMPERATURE:-0.7}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-384}"
LOAD_IN_4BIT="${LOAD_IN_4BIT:-1}"
DTYPE="${DTYPE:-bf16}"
MIN_TEXT_CONFIDENCE="${MIN_TEXT_CONFIDENCE:-0.72}"
ENABLE_SESSION_GRAPH="${ENABLE_SESSION_GRAPH:-1}"
BASE_RAW="${BASE_RAW:-}"
DEV_TEMPORAL_PRIOR="${DEV_TEMPORAL_PRIOR:-}"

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

find_first_dir() {
  for path in "$@"; do
    if [[ -d "${path}" ]]; then
      printf '%s\n' "${path}"
      return 0
    fi
  done
  return 1
}

TEST_MCQS="${TEST_MCQS:-}"
TEST_TEMPLATE="${TEST_TEMPLATE:-}"
TRANSCRIPTS_EN_DIR="${TRANSCRIPTS_EN_DIR:-}"
METADATA_DIR="${METADATA_DIR:-}"
BASE_PREDICTIONS="${BASE_PREDICTIONS:-}"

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
  )" || {
    echo "Could not find test causal_MCQS.json. Set TEST_MCQS=/path/to/causal_MCQS.json" >&2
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
  )" || {
    echo "Could not find test causal_template.json. Set TEST_TEMPLATE=/path/to/causal_template.json" >&2
    exit 2
  }
fi

if [[ -z "${TRANSCRIPTS_EN_DIR}" ]]; then
  TRANSCRIPTS_EN_DIR="$(find_first_dir \
    "${DATA_ROOT}/test/transcripts_en" \
    "${DATA_ROOT}/testing/transcripts_en" \
    "${DATA_ROOT}/test_set/transcripts_en" \
    "${DATA_ROOT}/test/annotated_sessions/transcripts_en" \
    "${DATA_ROOT}/testing/annotated_sessions/transcripts_en" \
  )" || true
fi

if [[ -z "${METADATA_DIR}" ]]; then
  METADATA_DIR="$(find_first_dir \
    "${DATA_ROOT}/test/metadata" \
    "${DATA_ROOT}/testing/metadata" \
    "${DATA_ROOT}/test_set/metadata" \
    "${DATA_ROOT}/test/annotated_sessions/metadata" \
    "${DATA_ROOT}/testing/annotated_sessions/metadata" \
  )" || true
fi

RUN_DIR="${UPLOAD_OUT_ROOT}/${RUN_TAG}"
SUBDIR="${RUN_DIR}/submission"
mkdir -p "${RUN_DIR}" "${SUBDIR}"

# parse_srt() treats an empty existing directory as a valid transcript source.
if [[ -z "${TRANSCRIPTS_EN_DIR}" ]]; then
  TRANSCRIPTS_EN_DIR="${RUN_DIR}/empty_transcripts_en"
  mkdir -p "${TRANSCRIPTS_EN_DIR}"
fi

echo "PROJECT_DIR=${PROJECT_DIR}"
echo "DATA_ROOT=${DATA_ROOT}"
echo "TEST_MCQS=${TEST_MCQS}"
echo "TEST_TEMPLATE=${TEST_TEMPLATE}"
echo "TRANSCRIPTS_EN_DIR=${TRANSCRIPTS_EN_DIR}"
echo "METADATA_DIR=${METADATA_DIR}"
echo "BASE_PREDICTIONS=${BASE_PREDICTIONS}"
echo "BASE_RAW=${BASE_RAW}"
echo "DEV_TEMPORAL_PRIOR=${DEV_TEMPORAL_PRIOR}"
echo "MODEL=${MODEL}"
echo "RUN_TAG=${RUN_TAG}"
echo "NUM_SAMPLES=${NUM_SAMPLES}"
echo "LOAD_IN_4BIT=${LOAD_IN_4BIT}"

RULE_PRIOR="${RUN_DIR}/${RUN_TAG}_rule_prior.json"
RULE_PREDICTIONS="${RUN_DIR}/${RUN_TAG}_rule_predictions.json"
RULE_SUMMARY="${RUN_DIR}/${RUN_TAG}_rule_summary.json"
TEXT_JOBS="${RUN_DIR}/${RUN_TAG}_text_jobs.jsonl"
TEXT_RAW="${RUN_DIR}/${RUN_TAG}_text_raw.jsonl"
TEXT_PREDICTIONS="${RUN_DIR}/${RUN_TAG}_text_predictions.json"
TEXT_DIAGNOSTICS="${RUN_DIR}/${RUN_TAG}_text_diagnostics.json"
PREDICTIONS="${RUN_DIR}/${RUN_TAG}_predictions.json"
DIAGNOSTICS="${RUN_DIR}/${RUN_TAG}_diagnostics.json"

echo "[1/9] Build option-family rule prior"
RULE_ARGS=(
  -m hhoi_track5.option_family_prior
  --mcqs "${TEST_MCQS}"
  --out "${RULE_PRIOR}"
  --predictions-out "${RULE_PREDICTIONS}"
  --summary-out "${RULE_SUMMARY}"
  --family-lock-mode "${FAMILY_LOCK_MODE}"
)
if [[ -n "${METADATA_DIR}" ]]; then
  RULE_ARGS+=(--metadata-dir "${METADATA_DIR}")
fi
python "${RULE_ARGS[@]}"

echo "[2/9] Build transcript/family text jobs"
TEXT_JOB_ARGS=(
  -m hhoi_track5.build_family_text_judge_jobs
  --rule-prior "${RULE_PRIOR}"
  --transcripts-en-dir "${TRANSCRIPTS_EN_DIR}"
  --out "${TEXT_JOBS}"
)
if [[ -n "${METADATA_DIR}" ]]; then
  TEXT_JOB_ARGS+=(--metadata-dir "${METADATA_DIR}")
fi
if [[ -n "${BASE_PREDICTIONS}" ]]; then
  TEXT_JOB_ARGS+=(--base-predictions "${BASE_PREDICTIONS}")
fi
python "${TEXT_JOB_ARGS[@]}"

echo "[3/9] Run Qwen text reasoner"
QWEN_ARGS=(
  -m hhoi_track5.llm_qwen_judge
  --jobs "${TEXT_JOBS}"
  --out "${TEXT_RAW}"
  --model "${MODEL}"
  --max-new-tokens "${MAX_NEW_TOKENS}"
  --num-samples "${NUM_SAMPLES}"
  --temperature "${TEMPERATURE}"
  --dtype "${DTYPE}"
  --start-index "${START_INDEX}"
)
if [[ "${LIMIT}" != "0" ]]; then
  QWEN_ARGS+=(--limit "${LIMIT}")
fi
if [[ "${RESUME}" == "1" ]]; then
  QWEN_ARGS+=(--resume)
fi
if [[ "${LOAD_IN_4BIT}" == "1" ]]; then
  QWEN_ARGS+=(--load-in-4bit)
fi
python "${QWEN_ARGS[@]}"

echo "[4/9] Merge text reasoner outputs"
python -m hhoi_track5.merge_family_text_judge \
  --inputs "${TEXT_RAW}" \
  --out "${TEXT_PREDICTIONS}" \
  --diagnostics-out "${TEXT_DIAGNOSTICS}"

echo "[5/9] Deterministic ordered fusion"
FUSION_ARGS=(
  -m hhoi_track5.family_aware_fusion
  --rule-prior "${RULE_PRIOR}"
  --text-predictions "${TEXT_PREDICTIONS}"
  --out "${PREDICTIONS}"
  --diagnostics-out "${DIAGNOSTICS}"
  --min-text-confidence "${MIN_TEXT_CONFIDENCE}"
  --allow-text-option-override
)
if [[ -n "${BASE_PREDICTIONS}" ]]; then
  FUSION_ARGS+=(--base-predictions "${BASE_PREDICTIONS}")
fi
python "${FUSION_ARGS[@]}"

if [[ "${ENABLE_SESSION_GRAPH}" == "1" ]]; then
  GRAPH_PREDICTIONS="${RUN_DIR}/${RUN_TAG}_session_graph_predictions.json"
  GRAPH_DIAGNOSTICS="${RUN_DIR}/${RUN_TAG}_session_graph_diagnostics.json"
  GRAPH_SUMMARY="${RUN_DIR}/${RUN_TAG}_session_graph_summary.json"
  echo "[6/9] Session-level graph and temporal timestamp refinement"
  GRAPH_ARGS=(
    -m hhoi_track5.session_graph_solver
    --rule-prior "${RULE_PRIOR}"
    --base-predictions "${PREDICTIONS}"
    --text-predictions "${TEXT_PREDICTIONS}"
    --keys-jsonl "${TEXT_RAW}"
    --out "${GRAPH_PREDICTIONS}"
    --diagnostics-out "${GRAPH_DIAGNOSTICS}"
    --summary-out "${GRAPH_SUMMARY}"
    --enable-safe-family-rescue
    --allow-family-timestamp-refine
    --fallback-offset 0.65
    --max-family-timestamp-shift 1.0
  )
  if [[ -n "${BASE_RAW}" && -s "${BASE_RAW}" ]]; then
    GRAPH_ARGS+=(--visual-raw "${BASE_RAW}")
  fi
  if [[ -n "${DEV_TEMPORAL_PRIOR}" && -s "${DEV_TEMPORAL_PRIOR}" ]]; then
    GRAPH_ARGS+=(--temporal-prior "${DEV_TEMPORAL_PRIOR}")
  fi
  python "${GRAPH_ARGS[@]}"
  PREDICTIONS="${GRAPH_PREDICTIONS}"
else
  echo "[6/9] Session graph disabled"
fi

echo "[7/9] Export test submission"
python -m hhoi_track5.export_submission \
  --template "${TEST_TEMPLATE}" \
  --mcqs "${TEST_MCQS}" \
  --predictions "${PREDICTIONS}" \
  --out "${SUBDIR}" \
  --name "${RUN_TAG}"

echo "[8/9] Check coverage"
python - <<PY
import json
from pathlib import Path

jobs = Path("${TEXT_JOBS}")
raw = Path("${TEXT_RAW}")
pred = json.loads(Path("${PREDICTIONS}").read_text(encoding="utf-8"))
n_pred = sum(len(effects) for effects in pred.get("SEGMENT", {}).values())
print(json.dumps({
  "text_jobs": sum(1 for line in jobs.read_text(encoding="utf-8").splitlines() if line.strip()),
  "text_raw_rows": sum(1 for line in raw.read_text(encoding="utf-8").splitlines() if line.strip()) if raw.exists() else 0,
  "predictions": n_pred,
}, indent=2))
PY

echo "[9/9] Done"
echo "Final prediction source: ${PREDICTIONS}"
echo "Official-kit causal JSON: ${SUBDIR}/${RUN_TAG}_causal.json"
echo "Alternate segment JSON: ${SUBDIR}/${RUN_TAG}_segment.json"
echo "Flat JSON:    ${SUBDIR}/${RUN_TAG}_flat.json"
echo "Flat ZIP example wrapper: ${SUBDIR}/${RUN_TAG}_flat.zip"
