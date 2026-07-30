PYTHON ?= .venv/bin/python
export PYTHONPATH := $(CURDIR)/src:$(PYTHONPATH)

# Stage 1 in order. Every target is safe to run on its own; the ordering
# constraints that matter are enforced inside the pipeline, not here.
#
#   stage1-validate    offline. No TigerGraph needed.
#   stage1-smoke       offline end-to-end against a synthetic graph.
#   stage1-preflight   auth + r3 schema + installed-query check.
#   stage1-install     CREATE then INSTALL. CREATE alone gives no endpoint.
#                      Installs what the CONFIG calls, not a fixed group list.
#   stage1-plan        print the build plan and the call list. Read-only.
#   stage1-features    the build itself, one snapshot per split. Exports each
#                      build's dimension tables before the next reset_build.
#   stage1-export      the fact table. Independent of any build.
#   stage1-assemble    join the star schema into the training matrix.
#   stage1-train       three arms, paired bootstrap on every difference.

.PHONY: \
	stage1-validate \
	stage1-smoke \
	stage1-preflight \
	stage1-install \
	stage1-install-optional \
	stage1-list-scripts \
	stage1-plan \
	stage1-cardinality \
	stage1-features \
	stage1-export \
	stage1-assemble \
	stage1-train \
	stage1-all \
	stage1-clean

stage1-validate:
	$(PYTHON) scripts/validate_stage1_static.py

stage1-smoke:
	$(PYTHON) scripts/smoke_stage1_offline.py

stage1-preflight:
	$(PYTHON) -m tfgnn.tigergraph.preflight

# Uses pyTigerGraph's HTTP GSQL API. No Java JAR, no fetched certificate.
#
# Installs CORE plus whatever the config's optional families actually call --
# derived from pipeline.build_calls, so this cannot install a set that the run
# it precedes will outgrow. With optional.louvain on, that includes
# louvain_card and louvain_merchant, and the installer says so.
stage1-install:
	$(PYTHON) -m tfgnn.tigergraph.install_gsql

# Every OPTIONAL script, including the three no config flag reaches: both
# hierarchical WCC sweeps and permutation_control. Costs extra INSTALL time,
# which is minutes per query, so it is not the default.
stage1-install-optional:
	$(PYTHON) -m tfgnn.tigergraph.install_gsql --include-optional

stage1-list-scripts:
	$(PYTHON) -m tfgnn.tigergraph.install_gsql --list --include-optional

# Read-only: resolves the cutoffs from derive_build_plan and prints the calls.
stage1-plan:
	$(PYTHON) -m tfgnn.tigergraph.pipeline --list

# The load gate. Any failing invariant stops everything downstream.
stage1-cardinality:
	$(PYTHON) -m tfgnn.tigergraph.run_query assert_cardinality

stage1-features:
	$(PYTHON) -m tfgnn.tigergraph.pipeline

stage1-export:
	$(PYTHON) -m tfgnn.tigergraph.export

stage1-assemble:
	$(PYTHON) -m tfgnn.tigergraph.assemble

stage1-train:
	$(PYTHON) -m baseline.train_xgboost --variant all

# EVERYTHING UP TO STAGE 2, IN ONE COMMAND. Delegates rather than re-chaining
# the targets, because the chain was a WEAKER run wearing the same name: it
# skipped the offline smoke test, never printed the resolved build plan, and did
# not assert that the expected outputs exist afterwards, so a silently truncated
# run looked like a pass. One behaviour, two spellings, nothing to drift.
#
# Pass through the script's flags:
#   make -f Makefile.stage1.inc stage1-all ARGS=--dry-run
#   make -f Makefile.stage1.inc stage1-all ARGS=--skip-install
#   make -f Makefile.stage1.inc stage1-all ARGS=--from-export
ARGS ?=
stage1-all:
	bash scripts/run_stage1.sh $(ARGS)

# Generated data only. Never touches TigerGraph.
stage1-clean:
	rm -rf data/stage1/export data/stage1/matrix
	rm -f artifacts/stage1/xgboost_*.json artifacts/stage1/metrics_*.json
	rm -f artifacts/stage1/feature_manifest_*.json
	rm -f artifacts/stage1/test_predictions_*.parquet
	rm -f artifacts/stage1/stage1_comparison.json
