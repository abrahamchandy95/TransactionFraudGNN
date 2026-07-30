#!/usr/bin/env bash
# Geography + merchant target encoding, measured against the rank+bin run.
#
# REUSES data/stage1/export/fact/ -- the 27M-row fact table is unchanged, and
# re-exporting it is the 45-minute part of a full run. What DID change is the two
# dimension export queries (they now emit coordinates), so both builds must run
# again to re-export their dimension tables.
#
# Compare against artifacts/stage1/rankbin32-20260729-171931/:
#   raw        test AUCPR 0.2001   ROC gap +0.0086
#   aggregates            0.2205             +0.1036   lift +0.0204 [+0.0075, +0.0291]
#   graph                 0.1919             +0.1587   lift -0.0286 vs aggregates
#
# Two changes land together and that is deliberate: te_merchant_id lands in the
# AGGREGATES arm (it is a fact-table encoding) and pair_home_distance_km lands
# in the GRAPH arm (it needs a traversal). So the two arms move for two
# different reasons and stay separately attributable.
set -u -o pipefail

cd "$(dirname "$0")/.." || exit 1
export PYTHONPATH=src
export PYTHONUNBUFFERED=1

mkdir -p logs/stage1
LOG="logs/stage1/geography-$(date +%Y%m%d-%H%M%S).log"

{
    echo "=== geography + te_merchant_id ==="
    date
    echo
    echo "--- [0/4] static + smoke ---"
    .venv/bin/python scripts/validate_stage1_static.py || exit 1
    .venv/bin/python scripts/smoke_stage1_offline.py 2>&1 | tail -4 || exit 1
    echo
    echo "--- [1/4] reinstall the two changed export queries + geography query ---"
    .venv/bin/python -m tfgnn.tigergraph.install_gsql \
        export_card_and_merchant_features card_home_distance || exit 1
    echo
    echo "--- [2/4] feature build, both snapshots (re-exports dimensions) ---"
    .venv/bin/python -m tfgnn.tigergraph.pipeline || exit 1
    echo
    echo "--- [3/4] assemble; fact table REUSED, dimensions fresh ---"
    .venv/bin/python -m tfgnn.tigergraph.assemble || exit 1
    echo
    echo "--- [4/4] three arms ---"
    .venv/bin/python -m baseline.train_xgboost --variant all || exit 1
    echo
    echo "=== complete ==="
    date
} >"$LOG" 2>&1

STATUS=$?
echo "exit=${STATUS} log=${LOG}"
tail -30 "$LOG"
exit "$STATUS"
