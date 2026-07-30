#!/usr/bin/env bash
# Resume the forward-chaining run after the stale-build failure.
# The 3h20m feature build COMPLETED (157 calls, 6 builds exported); only
# assemble failed, on a leftover b_train directory that has now been pruned.
# So this picks up at step 2 and reuses both the fact table and the builds.
set -u -o pipefail
cd "$(dirname "$0")/.." || exit 1
export PYTHONPATH=src PYTHONUNBUFFERED=1
LOG="logs/stage1/forward-chaining-resume-$(date +%Y%m%d-%H%M%S).log"
{
    echo "=== resume: assemble + three arms ==="; date; echo
    .venv/bin/python -m tfgnn.tigergraph.assemble || exit 1
    echo; .venv/bin/python -m baseline.train_xgboost --variant all || exit 1
    echo; echo "=== complete ==="; date
} >"$LOG" 2>&1
echo "exit=$? log=$LOG"; tail -20 "$LOG"
