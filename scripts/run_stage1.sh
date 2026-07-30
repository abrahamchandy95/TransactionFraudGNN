#!/usr/bin/env bash
#
# Stage 1 end to end: TigerGraph feature build -> export -> assemble -> XGBoost.
#
# The stages are separate on purpose. The feature build is the expensive one and
# it is resumable (`pipeline --from-index N`), so a failure late in the run does
# not mean repeating the projections. Everything after the build reads files.
#
# Usage:
#   scripts/run_stage1.sh                 full run
#   scripts/run_stage1.sh --skip-install  queries are already installed
#   scripts/run_stage1.sh --from-export   reuse the existing feature build
#   scripts/run_stage1.sh --dry-run       validate and print the plan only
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1

SKIP_INSTALL=0
FROM_EXPORT=0
DRY_RUN=0
for argument in "$@"; do
  case "${argument}" in
    --skip-install) SKIP_INSTALL=1 ;;
    --from-export)  FROM_EXPORT=1 ;;
    --dry-run)      DRY_RUN=1 ;;
    *) echo "unknown option: ${argument}" >&2; exit 2 ;;
  esac
done

mkdir -p logs/stage1 artifacts/stage1 data/stage1
STAMP="$(date +%Y%m%d-%H%M%S)"
LOG="${ROOT}/logs/stage1/stage1-${STAMP}.log"
exec > >(tee -a "${LOG}") 2>&1

on_error() {
  status=$?
  echo
  echo "Stage 1 failed with exit code ${status}."
  echo "Log: ${LOG}"
  echo
  echo "The feature build is resumable. The manifest records the last"
  echo "successful call index:"
  echo "  artifacts/stage1/feature_pipeline_manifest.json"
  echo "Resume with:"
  echo "  python -m tfgnn.tigergraph.pipeline --from-index <next index>"
  exit "${status}"
}
trap on_error ERR

echo "============================================================"
echo "Stage 1: XGBoost over TigerGraph features"
echo "Started:    $(date)"
echo "Repository: ${ROOT}"
echo "Log:        ${LOG}"
echo "============================================================"

[[ -f .env ]]        || { echo "ERROR: .env is missing (HOST, GRAPHNAME, SECRET)"; exit 2; }
[[ -f config.yaml ]] || { echo "ERROR: config.yaml is missing"; exit 2; }
[[ -d gsql ]]        || { echo "ERROR: gsql/ is missing"; exit 2; }

if [[ ! -x .venv/bin/python ]]; then
  echo
  echo "[setup] creating .venv"
  python3 -m venv .venv
fi
PYTHON="${ROOT}/.venv/bin/python"

echo
echo "[setup] installing Python dependencies"
"${PYTHON}" -m pip install --quiet --upgrade pip
"${PYTHON}" -m pip install --quiet -r requirements.txt

echo
echo "[1/8] static validation (no TigerGraph)"
"${PYTHON}" scripts/validate_stage1_static.py

echo
echo "[2/8] offline end-to-end smoke test (no TigerGraph)"
"${PYTHON}" scripts/smoke_stage1_offline.py | tail -20

echo
echo "[3/8] auth, r3 schema and installed-query preflight"
"${PYTHON}" -m tfgnn.tigergraph.preflight --report-only

if [[ "${SKIP_INSTALL}" -eq 0 && "${FROM_EXPORT}" -eq 0 ]]; then
  echo
  echo "[4/8] CREATE and INSTALL the GSQL query set"
  "${PYTHON}" -m tfgnn.tigergraph.install_gsql
else
  echo
  echo "[4/8] skipped (queries assumed installed)"
fi

echo
echo "[5/8] build plan and call list (read-only)"
"${PYTHON}" -m tfgnn.tigergraph.pipeline --list

if [[ "${DRY_RUN}" -eq 1 ]]; then
  echo
  echo "--dry-run: stopping before anything is written to the graph."
  exit 0
fi

if [[ "${FROM_EXPORT}" -eq 0 ]]; then
  echo
  echo "[6/8] feature build, one snapshot per split"
  echo "      Dimension tables are exported inside each build, because the"
  echo "      next build's reset_build destroys them."
  "${PYTHON}" -m tfgnn.tigergraph.pipeline
else
  echo
  echo "[6/8] skipped (reusing the existing feature build and its exports)"
fi

echo
echo "[7/8] fact table export, then assembly into the training matrix"
"${PYTHON}" -m tfgnn.tigergraph.export
"${PYTHON}" -m tfgnn.tigergraph.assemble

echo
echo "[8/8] three arms: raw, raw+aggregates, raw+graph"
"${PYTHON}" -m baseline.train_xgboost --variant all

required=(
  "data/stage1/matrix/_SUCCESS"
  "data/stage1/matrix/manifest.json"
  "artifacts/stage1/stage1_comparison.json"
)
for variant in raw raw_plus_aggregates raw_plus_graph; do
  required+=(
    "artifacts/stage1/xgboost_${variant}.json"
    "artifacts/stage1/metrics_${variant}.json"
    "artifacts/stage1/test_predictions_${variant}.parquet"
  )
done
for output in "${required[@]}"; do
  [[ -f "${output}" ]] || { echo "ERROR: expected output missing: ${output}"; exit 3; }
done

echo
echo "============================================================"
echo "Stage 1 completed: $(date)"
echo
echo "Comparison (read the lifts, not the arms):"
echo "  artifacts/stage1/stage1_comparison.json"
echo
echo "  raw -> raw_plus_aggregates  one-hop group-bys. NOT graph lift."
echo "  raw_plus_aggregates -> raw_plus_graph  THE GRAPH LIFT."
echo
echo "Per-arm metrics, models and predictions:"
echo "  artifacts/stage1/metrics_<variant>.json"
echo "  artifacts/stage1/xgboost_<variant>.json"
echo "  artifacts/stage1/test_predictions_<variant>.parquet"
echo
echo "Feature build audit trail, including every gate result:"
echo "  artifacts/stage1/feature_pipeline_manifest.json"
echo
echo "Log:"
echo "  ${LOG}"
echo "============================================================"
