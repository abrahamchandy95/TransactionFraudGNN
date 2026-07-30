# TF_GNN — top-level entry point.
#
# ONE COMMAND FOR EVERYTHING:
#
#     make
#
# THIS IS THE ONLY COMMAND YOU NEED once the loader has finished. It creates
# .venv if missing, installs dependencies, runs the offline checks, preflights
# the instance, CREATEs and INSTALLs every query, then runs Stage 1 AND Stage 2:
# entity resolution, communities, features, export, assemble, the three XGBoost
# arms, the graph export, the R-GCN and the fourth (embedding) arm.
#
# There is NO separate install step to remember -- installing is step 4/8 of the
# run itself, and it is unconditional on purpose. TigerGraph silently ignores
# unknown query parameters, so a query whose signature changed would otherwise
# keep serving its old compiled body and quietly return the old answer.
#
# It delegates to scripts/run_all.sh, which owns the order and prints a reason
# next to every step -- this file adds no logic, so the two cannot disagree.
#
# ASSUMES THE SCHEMA EXISTS AND THE DATA IS LOADED. Neither this repo nor
# run_all.sh creates the schema or loads rows: the REST++ secret is minted per
# graph in Savanna, so a graph that does not exist cannot be reached with these
# credentials, and there is no loading job here. Both live in tf_gnn_loader_v2.
#
# Narrower entry points, all of which take the same flags:
#
#     make dry-run        validate and print the plan; touch nothing
#     make stage1         stop after the Stage 1 arms      <-- no GPU needed
#     make stage2         reuse Stage 1's build, skip to the GNN  <-- needs CUDA
#     make gnn-lift       the fourth arm + THE GNN LIFT (alias: fourth-arm)
#     make pair-graph     Stage 2 export smoke on the small graph (cannot train)
#     make report         re-draw the charts from existing artifacts
#     make offline        the two checks that need no TigerGraph at all
#
# Running Stage 1 and Stage 2 on DIFFERENT machines is supported and is the
# intended topology. See the two-machine block further down for the three steps
# and what to copy between them.
#
# Per-stage targets are in Makefile.stage1.inc and are still available:
#
#     make -f Makefile.stage1.inc stage1-features
#
# ARGS= passes anything straight through to run_all.sh:
#
#     make ARGS="--from-export --pair-graph"

PYTHON ?= .venv/bin/python
ARGS ?=

.DEFAULT_GOAL := all

.PHONY: all dry-run stage1 stage2 gnn-lift fourth-arm pair-graph offline report help

# Everything, Stage 1 and Stage 2, in one command.
all:
	bash scripts/run_all.sh $(ARGS)

# Stops before anything is written to the graph, but AFTER connecting: it
# resolves the real cutoffs off derive_build_plan and prints the whole call list,
# so train_folds is expanded and a fold_source disagreement surfaces here rather
# than 40 minutes into a build. Worth running first on a fresh load.
dry-run:
	bash scripts/run_all.sh --dry-run $(ARGS)

# ----------------------------------------------------------------------
# TWO MACHINES: Stage 1 where there is no GPU, Stage 2 where there is.
# ----------------------------------------------------------------------
# The Stage 2 graph is GPU-RESIDENT: the sampler walks CSRs already in device
# memory, so Stage 2 wants the NVIDIA box while Stage 1 needs only TigerGraph,
# pandas and XGBoost. Splitting them is the intended topology, not a workaround.
#
# The backend is `torch` (tfgnn.stage2.sampler), NOT cuGraph. It is GPU-resident
# too and its temporal guarantee is STRONGER -- per-seed exact rather than
# per-fold, so it avoids the ~10-month within-fold coarsening cuGraph would
# cost. `--backend cugraph` is refused with an explanation; see
# stage2/cugraph_backend.py for the three things left to finish there.
#
# It is THREE steps, because the fourth arm is where Stage 2's value is actually
# measured and it needs the matrix AND the embeddings in one place:
#
#   1. mac      make stage1
#   2.          copy data/stage1/export/dimensions/ -> NVIDIA   (small)
#      NVIDIA   make stage2          (the fourth arm SKIPS here: no matrix)
#   3.          copy artifacts/stage2/embeddings/ -> mac        (~4 MB)
#      mac      make gnn-lift
#
# The direction is deliberate: embeddings are ~15k rows x 64 float32; the matrix
# is 22M rows. Move the megabytes, not the gigabytes.
#
# Both machines talk to the SAME TigerGraph, so the NVIDIA box needs .env and
# network reach. It does NOT need Stage 1's fact export or matrix to build the
# graph -- `stage2.run --export-only` pulls the edges from TigerGraph itself.
# It DOES need dimensions/, which is where it reads the build ids and the node
# features (see stage2/load.py and run.py:_build_ids).
#
# --stage2-only skips the INSTALL, which is fine only because machine 1 already
# installed every query including the Stage 2 exporter against the shared
# instance. If you have not run `make stage1` first, run `make` there once or
# install explicitly.
stage1:
	bash scripts/run_all.sh --stage1-only $(ARGS)

stage2:
	bash scripts/run_all.sh --stage2-only $(ARGS)

# THE GNN LIFT: run this on the machine holding the matrix, once the Stage 2
# embeddings have been copied back. Produces the one number that says whether
# the R-GCN was worth it.
#
# IT IS `--variant all`, NOT `--variant raw_plus_embeddings`, AND THAT MATTERS.
# The single-variant path trains and saves that arm and computes NO lift --
# `run_variant` returns, and only `run_all` builds the comparison. The GNN lift
# is a PAIRED bootstrap of raw_plus_graph against raw_plus_embeddings, so both
# arms' predictions must exist in one process on identical rows. That is why all
# four are retrained rather than reloaded: pairing against a prediction column
# saved by an earlier run could silently pair different rows.
#
# If artifacts/stage2/embeddings/ is absent the embedding arm is SKIPPED with a
# NOTE and you get the three Stage 1 arms again -- check the output actually
# names raw_plus_embeddings.
gnn-lift:
	$(PYTHON) -m baseline.train_xgboost --variant all

# Kept as an alias, because "the fourth arm" is what the docs call it.
fourth-arm: gnn-lift

pair-graph:
	bash scripts/run_all.sh --pair-graph $(ARGS)

# Charts for whatever artifacts exist: test AUC-PR per arm with bootstrap
# intervals, every lift on an axis centred on zero, F1 at the operating
# threshold, and the R-GCN loss curve. Reads artifacts only -- never touches
# TigerGraph, so it is safe to re-run any time.
# Writes artifacts/report.png. matplotlib on the Agg backend, selected before
# pyplot is imported, so it renders headless on the GPU box.
report:
	$(PYTHON) -m tfgnn.report

# No TigerGraph needed. The static checker plus the synthetic end-to-end run.
offline:
	$(PYTHON) scripts/validate_stage1_static.py
	$(PYTHON) scripts/smoke_stage1_offline.py

help:
	@sed -n '1,40p' Makefile

include Makefile.stage1.inc
