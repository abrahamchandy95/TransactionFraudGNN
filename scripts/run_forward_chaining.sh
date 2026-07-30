#!/usr/bin/env bash
# Forward-chaining training snapshots. THE overfitting fix.
#
# ONE change from the previous run: stage1_pipeline.train_folds 1 -> 5. Geography
# and te_merchant_id are already in place, so the result is attributable.
#
# Compare against artifacts/stage1/geo-te-merchant-20260729-193643/:
#   arm            ROC train  ROC test   gap      test AUCPR
#   raw              0.9157    0.9047   +0.0111     0.2080
#   aggregates       0.9758    0.8719   +0.1039     0.2176
#   graph            0.9839    0.9349   +0.0490     0.2074
#
# PREDICTION: train ROC falls toward val, the aggregates arm's +0.1039 gap
# collapses, and test AUCPR improves because the model finally trains on
# features shaped like the ones it sees at serving time. If test AUCPR does NOT
# move, the gap was benign and that is the finding.
#
# COST: 6 builds instead of 3 (4 training folds + val + test), so the build
# phase roughly doubles. The 27M-row fact table is REUSED.
set -u -o pipefail

cd "$(dirname "$0")/.." || exit 1
export PYTHONPATH=src
export PYTHONUNBUFFERED=1

mkdir -p logs/stage1
LOG="logs/stage1/forward-chaining-$(date +%Y%m%d-%H%M%S).log"

{
    echo "=== forward chaining ==="
    date
    .venv/bin/python -c "
import yaml
c = yaml.safe_load(open('config.yaml'))
print('train_folds       =', c['stage1_pipeline']['train_folds'])
print('entity_rank_bins  =', c['assemble']['entity_rank_bins'])
print('target_encode     =', c['features']['target_encode']['columns'])
"
    echo
    echo "--- [1/3] feature build: 4 training folds + val + test ---"
    .venv/bin/python -m tfgnn.tigergraph.pipeline || exit 1
    echo
    echo "--- [2/3] assemble; fact REUSED, warm-up fold withheld ---"
    .venv/bin/python -m tfgnn.tigergraph.assemble || exit 1
    echo
    echo "--- [3/3] three arms ---"
    .venv/bin/python -m baseline.train_xgboost --variant all || exit 1
    echo
    echo "=== complete ==="
    date
} >"$LOG" 2>&1

STATUS=$?
echo "exit=${STATUS} log=${LOG}"
tail -30 "$LOG"
exit "$STATUS"
