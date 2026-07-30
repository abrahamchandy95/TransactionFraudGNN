#!/usr/bin/env bash
#
# EVERYTHING, one command: install queries -> entity resolution -> communities
# -> features -> export -> Stage 1 (XGBoost) -> Stage 2 (R-GCN + XGBoost).
#
#   scripts/run_all.sh                    full run
#   scripts/run_all.sh --stage1-only      stop after Stage 1
#   scripts/run_all.sh --stage2-only      reuse Stage 1's build, skip to the GNN
#   scripts/run_all.sh --pair-graph       Stage 2 on the 382k-edge graph, not 81M
#   scripts/run_all.sh --from-export      reuse the feature build AND fact export
#   scripts/run_all.sh --dry-run          validate and print the plan, touch nothing
#
# ASSUMES: the TF_GNN schema exists and the data is loaded. It does NOT create
# the schema -- the REST++ secret is minted per graph in Savanna, so a graph that
# does not exist cannot be reached with these credentials. See
# `tf-gnn-load schema-path` in the loader repo.
#
# ---------------------------------------------------------------------------
# WHAT ORDER, AND WHY IT IS NOT NEGOTIABLE
# ---------------------------------------------------------------------------
# The feature build's order is encoded in src/tfgnn/tigergraph/pipeline.py, not
# here, and it prints a reason next to every call. Three constraints that have
# actually broken runs:
#
#   * card_merchant_degree_stats is the ONLY query that sets Card.seen /
#     Merchant.seen, and 14 queries filter on it. It must follow
#     build_interaction_edges immediately.
#   * stamp_same_as_provenance must sit BETWEEN match_parties and unify_parties,
#     or every Same_As edge is silently discarded.
#   * projection_density_check must run AFTER build_interaction_edges -- it reads
#     the edge that query creates. Run earlier it reports 0 for everything,
#     including the saturation hint that can cancel the community stage.
#
# ---------------------------------------------------------------------------
# STAGE 2 AND THE "DON'T DOWNLOAD THE WHOLE GRAPH" QUESTION
# ---------------------------------------------------------------------------
# cuGraph is GPU-RESIDENT: uniform_neighbor_sample walks a graph already in
# device memory, so the edges must transfer once. There is no cuGraph design
# where batches arrive per-request. What this script does is make it once EVER --
# the export is cached to parquet and every later run skips TigerGraph.
#
# --pair-graph transfers 382k edges instead of 81M (Has_Interaction_With_Merchant
# + ownership + category). That is a complete, valid graph and it is the right
# way to prove the pipeline before paying for the transaction path.
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1

STAGE1_ONLY=0; STAGE2_ONLY=0; PAIR_GRAPH=0; FROM_EXPORT=0; DRY_RUN=0
for argument in "$@"; do
  case "${argument}" in
    --stage1-only) STAGE1_ONLY=1 ;;
    --stage2-only) STAGE2_ONLY=1 ;;
    --pair-graph)  PAIR_GRAPH=1 ;;
    --from-export) FROM_EXPORT=1 ;;
    --dry-run)     DRY_RUN=1 ;;
    *) echo "unknown option: ${argument}" >&2; exit 2 ;;
  esac
done

mkdir -p logs artifacts/stage1 artifacts/stage2 data/stage1 data/stage2
STAMP="$(date +%Y%m%d-%H%M%S)"
LOG="${ROOT}/logs/run_all-${STAMP}.log"
exec > >(tee -a "${LOG}") 2>&1

PYTHON="${ROOT}/.venv/bin/python"
step() { echo; echo "=============== $* ==============="; date '+%H:%M:%S'; }
fail() { echo; echo "FAILED at: $*"; echo "Log: ${LOG}"; exit 1; }
trap 'fail "line ${LINENO}"' ERR

echo "=================================================================="
echo "TF_GNN full run"
echo "started ${STAMP}   log ${LOG}"
echo "=================================================================="

[[ -f .env ]]        || fail ".env missing (HOST, GRAPHNAME, SECRET)"
[[ -f config.yaml ]] || fail "config.yaml missing"
if [[ ! -x "${PYTHON}" ]]; then
  step "creating .venv"
  python3 -m venv .venv
fi

step "0/8  dependencies"
"${PYTHON}" -m pip install --quiet --upgrade pip
"${PYTHON}" -m pip install --quiet -r requirements.txt
# Stage 2 needs torch; cugraph/cudf are Linux+CUDA and are NOT installed here.
# The backend raises an actionable error if they are missing, so a Mac run still
# gets through Stage 1 and the torch half of Stage 2.
if [[ "${STAGE1_ONLY}" -eq 0 ]]; then
  "${PYTHON}" -m pip install --quiet torch torch-geometric || \
    echo "  NOTE torch install failed; Stage 2 will not run"
fi

step "1/8  static validation (no TigerGraph)"
"${PYTHON}" scripts/validate_stage1_static.py

step "2/8  offline end-to-end smoke test (no TigerGraph)"
"${PYTHON}" scripts/smoke_stage1_offline.py | tail -12

# STRICT, not --report-only. This is the only entry point anyone uses, and the
# next phase runs reset_build, which DESTROYS the previous build's derived state.
# A schema mismatch found after that costs a rebuild; found here it costs
# nothing. Warnings still only warn -- preflight fails on `problems`, and the
# expected Merchant.distinct_location_count note is a warning.
step "3/8  auth / schema / installed-query preflight"
"${PYTHON}" -m tfgnn.tigergraph.preflight

if [[ "${DRY_RUN}" -eq 1 ]]; then
  # CONNECTED --list, not --list --offline. Preflight just proved the connection,
  # and offline mode prints config TOKENS rather than resolved ranks: it cannot
  # expand train_folds into its 6 builds, and it cannot surface a fold_source
  # disagreement. Those are exactly what a dry run before a 40-minute build is
  # for -- on regenerated data `fold_source: auto` may find real causal_folds
  # and refuse a count that disagrees with train_folds, and this is where that
  # should be discovered.
  step "plan (read-only, resolved against the live graph)"
  "${PYTHON}" -m tfgnn.tigergraph.pipeline --list
  echo; echo "--dry-run: nothing was written to the graph."; exit 0
fi

if [[ "${STAGE2_ONLY}" -eq 0 ]]; then
  if [[ "${FROM_EXPORT}" -eq 0 ]]; then
    step "4/8  CREATE + INSTALL all queries (core, optional, stage2 exporters)"
    # ALWAYS, AND THIS IS THE ONLY PLACE IT NEEDS TO HAPPEN. There is no
    # separate install command to remember: a normal run reinstalls every query
    # from the files on disk before it builds anything.
    #
    # It has to be unconditional rather than "only when something changed",
    # because TIGERGRAPH SILENTLY IGNORES UNKNOWN QUERY PARAMETERS. A query
    # whose signature grew -- card_home_distance gained cutoff_event_seq when
    # cardholder relocation landed -- would keep serving its OLD compiled body,
    # accept the new argument, discard it, and compute the old answer. No error
    # anywhere. Reinstalling costs minutes; that failure costs a run and looks
    # like a result.
    #
    # CREATE is not INSTALL: a created query has no REST endpoint until it
    # compiles. install_gsql does all the CREATEs then one batched INSTALL.
    "${PYTHON}" -m tfgnn.tigergraph.install_gsql --include-optional --include-stage2

    step "5/8  feature build: identity -> communities -> features -> dimensions"
    # This is the whole startup chain in its required order:
    #   reset -> measure_pii_degrees -> match_parties ->
    #   stamp_same_as_provenance -> unify_parties -> assert_resolved_entity ->
    #   resolved_entity_stats -> stamp_resolved_entity_keys ->
    #   build_interaction_edges -> card_merchant_degree_stats ->
    #   card_home_distance -> density_check -> projections -> wcc/louvain ->
    #   community_stats -> pagerank -> aggregates -> dimension export
    # repeated once per build (train_folds=5 -> 6 builds).
    "${PYTHON}" -m tfgnn.tigergraph.pipeline

    step "6/8  fact table export"
    "${PYTHON}" -m tfgnn.tigergraph.export
  else
    step "4-6/8  skipped (--from-export): reusing the build and fact table"
    echo "  NOTE this also skips the INSTALL. Only safe when no .gsql file has"
    echo "  changed since the build being reused: a query whose signature grew"
    echo "  would silently serve its old body, because TigerGraph ignores"
    echo "  unknown parameters. Drop --from-export if in any doubt."
  fi

  step "7/8  assemble the matrix"
  "${PYTHON}" -m tfgnn.tigergraph.assemble

  step "8/8  Stage 1: three XGBoost arms"
  "${PYTHON}" -m baseline.train_xgboost --variant all

  echo; echo "Stage 1 complete. Comparison:"
  "${PYTHON}" - <<'PY'
import json
c = json.load(open("artifacts/stage1/stage1_comparison.json"))
for lift in c["lifts"]:
    interval = lift["paired_interval"]
    print(
        f"  {lift['baseline']:>20s} -> {lift['candidate']:<20s} "
        f"{lift['absolute']:+.4f} "
        f"[{interval['lower']:+.4f}, {interval['upper']:+.4f}] "
        f"P={lift['probability_candidate_better']:.3f}"
    )
PY
fi

if [[ "${STAGE1_ONLY}" -eq 1 ]]; then
  echo; echo "--stage1-only: stopping here."; exit 0
fi

step "STAGE 2  export the graph for cuGraph (cached after the first run)"
RELATIONS_FLAG=""
if [[ "${PAIR_GRAPH}" -eq 1 ]]; then
  RELATIONS_FLAG="--relations pair"
  echo "  --pair-graph: 382k edges instead of 81M"
fi
# shellcheck disable=SC2086
"${PYTHON}" -m tfgnn.stage2.run --export-only --graph-dir data/stage2/graph ${RELATIONS_FLAG}

step "STAGE 2  train the R-GCN and export embeddings"
# shellcheck disable=SC2086
"${PYTHON}" -m tfgnn.stage2.run \
    --graph-dir data/stage2/graph \
    --out-dir artifacts/stage2 \
    --epochs 3 ${RELATIONS_FLAG}

step "STAGE 2  fourth arm: XGBoost on Stage 1 features + GNN embeddings"
"${PYTHON}" -m baseline.train_xgboost --variant raw_plus_embeddings || \
  echo "  NOTE the embedding arm needs the Stage 2 run to have produced tables"

echo
echo "=================================================================="
echo "run complete   $(date '+%H:%M:%S')"
echo "log ${LOG}"
echo "=================================================================="
