# TF_GNN — transaction fraud detection over TigerGraph.
#
# ======================================================================
# THREE TARGETS. THAT IS THE WHOLE INTERFACE.
# ======================================================================
#
#     make            everything, end to end
#     make check      validate and print the plan. Writes NO data.
#     make report     redraw the charts from artifacts already on disk.
#
# `make` assumes the schema exists and the data is loaded. Neither this file
# nor run_all.sh creates the schema or loads rows -- the REST++ secret is
# minted per graph in Savanna, so a graph that does not exist cannot be reached
# with these credentials, and there is no loading job here. Both live in
# tf_gnn_loader_v2.
#
# ======================================================================
# WHAT `make` ACTUALLY RUNS
# ======================================================================
# One pipeline in two halves, and the second one is measured against the first:
#
#   GRAPH FEATURES + BOOSTING
#     entity resolution -> communities -> centrality -> aggregates, once per
#     forward-chaining snapshot; export the fact table; assemble the matrix;
#     then three XGBoost arms (raw, + aggregates, + graph).
#
#   GNN EMBEDDINGS + BOOSTING
#     materialise the link-prediction target, export the graph, train the
#     R-GCN, then a FOURTH XGBoost arm on its embeddings.
#
# So both halves end in XGBoost. That is the point: the R-GCN's value is a
# PAIRED BOOTSTRAP of the fourth arm against the third, not a number the GNN
# reports about itself.
#
# Installing every query is step 4 of the run and is unconditional on purpose:
# TigerGraph silently ignores unknown query parameters, so a query whose
# signature changed would otherwise keep serving its old compiled body and
# quietly return the old answer. There is no separate install command.
#
# ======================================================================
# NARROWER RUNS: ARGS=, NOT MORE TARGETS
# ======================================================================
#     make ARGS=--no-gnn        stop after the XGBoost arms
#     make ARGS=--gnn-only      reuse the feature build, skip to the R-GCN
#     make ARGS=--lift-only     four arms + charts, read from disk only
#     make ARGS=--from-export   reuse the feature build AND the fact export
#     make ARGS=--pair-graph    small-graph export smoke; CANNOT train
#
# --pair-graph excludes Card_Merchant_Transaction, and the training seeds ARE
# that relation's edges, so it proves the export path and stops there.
#
# ======================================================================
# TWO MACHINES: features where there is no GPU, the R-GCN where there is
# ======================================================================
# The Stage 2 graph is GPU-resident -- the sampler walks CSRs already in device
# memory -- while the feature build needs only TigerGraph, pandas and XGBoost.
# Splitting them is the intended topology, not a workaround. Three steps,
# because the lift needs the matrix AND the embeddings in one place:
#
#   1. CPU box   make ARGS=--no-gnn
#   2.           copy data/stage1/export/dimensions/  -> GPU box   (small)
#      GPU box   make ARGS=--gnn-only
#   3.           copy artifacts/stage2/embeddings/    -> CPU box   (~4 MB)
#      CPU box   make ARGS=--lift-only
#
# Move the megabytes, not the gigabytes: embeddings are ~15k x 64 float32; the
# matrix is 22M rows. Both machines talk to the SAME TigerGraph, so the GPU box
# needs .env and network reach.
#
# The sampler backend is `torch`, NOT cuGraph. It is GPU-resident too and its
# temporal guarantee is STRONGER -- per-seed exact rather than per-fold.
# `--backend cugraph` is refused with an explanation; see
# src/tfgnn/stage2/cugraph_backend.py for the three things left to finish.
#
# ======================================================================
# RERUNNING ONE STEP
# ======================================================================
# These were once a dozen Make targets in a separate include. They are one-line
# module invocations, so they did not earn targets -- and the include's
# whole-pipeline target was a WEAKER duplicate of `make`, with a non-blocking
# preflight and an install set that omitted the graph exporters.
#
# PYTHONPATH=src IS REQUIRED AND WAS MISSING HERE UNTIL 2026-08-02. Nothing
# pip-installs this project -- run_all.sh:52 exports PYTHONPATH and that is the
# only reason the pipeline can import `tfgnn` at all. Every line below used to
# omit it, so all eight failed with ModuleNotFoundError when run as documented.
#
#     PYTHONPATH=src .venv/bin/python -m tfgnn.tigergraph.preflight
#     PYTHONPATH=src .venv/bin/python -m tfgnn.tigergraph.pipeline
#     PYTHONPATH=src .venv/bin/python -m tfgnn.tigergraph.pipeline --list
#     PYTHONPATH=src .venv/bin/python -m tfgnn.tigergraph.export
#     PYTHONPATH=src .venv/bin/python -m tfgnn.tigergraph.temporal
#     PYTHONPATH=src .venv/bin/python -m tfgnn.tigergraph.assemble
#     PYTHONPATH=src .venv/bin/python -m tfgnn.tigergraph.target_edges
#     PYTHONPATH=src .venv/bin/python -m baseline.train_xgboost --variant all
#
# Installing queries has a wrapper that already sets it, so prefer:
#
#     bash scripts/install_all_gsql.sh          CREATE + INSTALL, core set
#     bash scripts/install_all_gsql.sh --list   show what would run
#
# The feature build is resumable: `pipeline --from-index N` picks up where a
# failed run stopped, which matters because it is the expensive step.

PYTHON ?= .venv/bin/python
ARGS ?=

.DEFAULT_GOAL := all
.PHONY: all check report

# Everything. The only command needed once the loader has finished.
all:
	bash scripts/run_all.sh $(ARGS)

# Offline checks, then a CONNECTED plan: it resolves the real cutoffs off
# derive_build_plan and prints the whole call list, so the fold expansion and
# any fold_source disagreement surface here rather than 40 minutes into a
# build. It INSTALLS query definitions -- which is not data -- because the plan
# is resolved by calling a query, and an uninstalled query has no endpoint.
check:
	bash scripts/run_all.sh --dry-run $(ARGS)

# Test AUC-PR per arm with bootstrap intervals, every lift on an axis centred
# on zero, F1 at the operating threshold, and the R-GCN loss curve. Reads
# artifacts only, never TigerGraph, so it is safe to re-run any time. Writes
# artifacts/report.png via matplotlib on the Agg backend, so it works headless.
report:
	$(PYTHON) -m tfgnn.report
