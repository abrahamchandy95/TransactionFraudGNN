# TF_GNN -- streaming TGN + R-GCN fraud detection over TigerGraph.
#
# ======================================================================
# THE ONE COMMAND
# ======================================================================
#
#     make                trains the fused model on data/snapshot and prints
#                         test AUC-PR against the null baselines
#
# That is the whole interface for training. It reads the exported Parquet
# snapshot only -- no TigerGraph connection, no .env, no network. On a machine
# with a GPU it picks CUDA automatically (`--device auto`).
#
# Everything else is either a shortcut (`make smoke`) or a step you only need
# once per machine (`make env`, `make export`).
#
#     make help           list every target with its one-line purpose
#     make check          offline preflight: interpreter, deps, snapshot
#     make smoke          30k-row run on data/pilot, ~1 min, proves the wiring
#     make train          the real run (this is the default target)
#     make control        the leak control: same run with `amount` removed
#     make results        print the metrics JSON a run just wrote
#
# ======================================================================
# CHANGING THE RUN: VARIABLES, NOT MORE TARGETS
# ======================================================================
#
#     make ARM=raw_relational        one ablation arm
#     make SEEDS=0,1,2               three seeds instead of two
#     make DEVICE=cuda               force CUDA (auto already finds it)
#     make SNAPSHOT=data/pilot       a different export
#     make OUT=artifacts/mine        write somewhere else
#     make EPOCHS=50 PATIENCE=5      a longer budget
#     make ARGS="--hops 2 --layers 2 --fanout2 8"   anything else
#
# ARGS is appended last, so it overrides any flag this file sets. Every flag
# lives in src/tfgnn/train/stream_run.py -- `make train ARGS=--help` lists them.
#
# The published result -- test AUC-PR 0.8532 +/- 0.0054 over 2 seeds, and the
# `amount`-removed control at 0.3686 that shows the score is a real signature
# and not a leak -- is exactly `make` and `make control` at these defaults.
#
# ======================================================================
# ON A FRESH MACHINE (the NVIDIA box)
# ======================================================================
# data/ and artifacts/ are gitignored, so a clone has code but no snapshot:
#
#     make env                       venv + requirements  (see docs/CUDA.md
#                                    for the CUDA torch/PyG pins first)
#     make install-queries           CREATE + INSTALL the GSQL set   (needs .env)
#     make export                    page the snapshot out to Parquet (needs .env)
#     make                           train
#
# `make export` is the only long, stateful step: it walks the stream in pages
# and reconciles a pre/post manifest, so writes to the graph must be paused for
# its duration. Its window is pinned by the *_SEQ variables below; those are the
# exact values behind the published 2M-event snapshot.

PYTHON   ?= .venv/bin/python
SNAPSHOT ?= data/snapshot
ARM      ?= fused
SEEDS    ?= 0,1
DEVICE   ?= auto
EPOCHS   ?= 20
PATIENCE ?= 4
OUT      ?= artifacts/train
ARGS     ?=

# The export window behind the published snapshot (docs/INSTALL_AND_EXPORT.md).
CUTOFF_SEQ         ?= 38779423
START_AFTER_SEQ    ?= 36779423
STOP_AFTER_SEQ     ?= 38779423
LABELS_AS_OF_SEQ   ?= 43798919
LABELS_AS_OF_TS_MS ?= 1735689593000
PAGE_SIZE          ?= 10000

# Nothing pip-installs this project, so every invocation needs PYTHONPATH=src.
RUN := PYTHONPATH=src $(PYTHON) -m

TRAIN_FLAGS = --source cached --snapshot $(SNAPSHOT) --arm $(ARM) --seeds $(SEEDS) \
              --device $(DEVICE) --max-epochs $(EPOCHS) --patience $(PATIENCE) \
              --out $(OUT)

.DEFAULT_GOAL := train
.PHONY: train smoke control check results env install-queries probe export help

# ----------------------------------------------------------------------
# TRAINING
# ----------------------------------------------------------------------

# The default. Writes $(OUT)/metrics_$(ARM)_h1l1.json and one checkpoint per
# seed. The printed line to read is the test AUC-PR and its delta against the
# strongest non-degenerate null -- an AUC-PR alone is not interpretable at
# 0.135% prevalence.
train:
	@test -d "$(SNAPSHOT)" || { \
	  echo "no snapshot at $(SNAPSHOT)/"; \
	  echo "run 'make export' (needs .env and a reachable instance),"; \
	  echo "or point at another one: make SNAPSHOT=data/pilot"; exit 1; }
	$(RUN) tfgnn.train.stream_run $(TRAIN_FLAGS) $(ARGS)

# 30,001 rows, one seed, two epochs. Proves the encoder, the sampler, the
# memory pass and the metrics all run end to end before committing an hour to
# the real snapshot. The number it prints is not a result.
smoke:
	$(MAKE) train SNAPSHOT=data/pilot SEEDS=0 EPOCHS=2 PATIENCE=2 \
	  OUT=artifacts/smoke ARGS="$(ARGS)"

# The validity control, and the reason the headline number is believable: drop
# the `amount` column and the score must COLLAPSE. It does -- 0.8532 -> 0.3686.
# A control that stays high means something else is carrying the signal and it
# has to be found before the headline means anything.
control:
	$(MAKE) train SEEDS=0 OUT=artifacts/control-amount \
	  ARGS="--drop-columns amount $(ARGS)"

# ----------------------------------------------------------------------
# INSPECTION
# ----------------------------------------------------------------------

# Offline preflight. Never touches the network; safe before a long run.
check:
	@test -x "$(PYTHON)" || { echo "no interpreter at $(PYTHON) -- run 'make env'"; exit 1; }
	@$(PYTHON) -c "import sys; print('python     ', sys.version.split()[0])"
	@$(PYTHON) -c "import torch; print('torch      ', torch.__version__, '| cuda', torch.cuda.is_available())" \
	  || { echo "torch missing -- run 'make env'"; exit 1; }
	@$(PYTHON) -c "import torch_geometric as g; print('pyg        ', g.__version__)"
	@PYTHONPATH=src $(PYTHON) -c "from tfgnn.accel.device import describe_device, pick_device; print('device     ', describe_device(pick_device('$(DEVICE)')))"
	@test -d "$(SNAPSHOT)" \
	  && $(PYTHON) -c "import glob,pyarrow.parquet as pq; f=sorted(glob.glob('$(SNAPSHOT)/transactions/*.parquet')); print('snapshot    $(SNAPSHOT):', sum(pq.ParquetFile(x).metadata.num_rows for x in f), 'rows in', len(f), 'file(s)')" \
	  || echo "snapshot    $(SNAPSHOT): MISSING -- run 'make export'"

# Summarise whatever metrics JSON the last run left in $(OUT).
results:
	@PYTHONPATH=src $(PYTHON) -c "$$RESULTS_PY" "$(OUT)"

define RESULTS_PY
import glob, json, sys
paths = sorted(glob.glob(sys.argv[1] + "/metrics_*.json"))
if not paths:
    raise SystemExit("no metrics_*.json under " + sys.argv[1] + " -- nothing has run yet")
for p in paths:
    d = json.load(open(p))
    mean, sd = d.get("test_aucpr_mean"), d.get("test_aucpr_sd")
    spread = " +/- %.4f" % sd if sd else "   (single seed, no variance estimate)"
    print("\n%s\n  arm %s   seeds %s" % (p, d.get("arm"), d.get("seeds")))
    print("  TEST AUC-PR %.4f%s" % (mean, spread))
    for r in d.get("runs", []):
        t, cfg = r.get("test", {}), r.get("config", {})
        rec = t.get("recall_at_fpr", {}).get("0.1%")
        print("    seed %s  aucpr %.4f  rec@0.1%%FPR %s  best epoch %s of %s"
              % (r.get("seed"), t.get("aucpr", float("nan")),
                 "%.3f" % rec if isinstance(rec, float) else "?",
                 cfg.get("best_epoch"), cfg.get("epochs_run")))
        degenerate = set(r.get("degenerate_baselines", []))
        for name, b in sorted(r.get("baselines", {}).items()):
            if isinstance(b, dict) and isinstance(b.get("aucpr"), float):
                mark = "  (degenerate, not a competitor)" if name in degenerate else ""
                print("      null  %-20s %.4f%s" % (name, b["aucpr"], mark))
        delta = r.get("delta_vs_best_nondegenerate_null") or {}
        if "lower" in delta:
            print("      paired delta vs %s: [%.4f, %.4f] at %s"
                  % (delta.get("baseline"), delta["lower"], delta["upper"],
                     delta.get("level")))
        if "WARNING" in delta:
            print("      WARNING: " + delta["WARNING"])
endef
export RESULTS_PY

# ----------------------------------------------------------------------
# ONE-TIME SETUP (needs the network; export and install also need .env)
# ----------------------------------------------------------------------

# CPU/macOS wheels. On the CUDA box install torch, PyG and pyg_lib from the
# pinned index FIRST (docs/CUDA.md §1), then run this -- pip will keep them.
env:
	python3 -m venv .venv
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt

# CREATE then INSTALL, in the dependency order held in install.QUERY_FILES.
# Never runs gsql/schema/ -- that file is a drop-and-recreate and would destroy
# a populated corpus. ARGS="--check" reports what is installed without calling.
install-queries:
	$(RUN) tfgnn.tigergraph.install $(ARGS)

probe:
	$(RUN) tfgnn.tigergraph.probe

# Pages the snapshot out to Parquet under $(SNAPSHOT). Pause writes to the graph
# for the duration -- the pre/post manifest reconciliation is the only evidence
# the graph did not move underneath the page walk.
export:
	$(RUN) tfgnn.export.run \
	  --cutoff-seq $(CUTOFF_SEQ) \
	  --start-after-seq $(START_AFTER_SEQ) \
	  --stop-after-seq $(STOP_AFTER_SEQ) \
	  --labels-as-of-seq $(LABELS_AS_OF_SEQ) \
	  --labels-as-of-ts-ms $(LABELS_AS_OF_TS_MS) \
	  --page-size $(PAGE_SIZE) \
	  --out $(SNAPSHOT) $(ARGS)

help:
	@echo "make            train the fused model on $(SNAPSHOT)   (default)"
	@echo "make smoke      30k-row wiring check on data/pilot, ~1 min"
	@echo "make control    same run with 'amount' dropped -- must collapse"
	@echo "make check      offline preflight: interpreter, deps, snapshot"
	@echo "make results    summarise the metrics JSON in $(OUT)"
	@echo "make env        create .venv and install requirements"
	@echo "make export     page a snapshot out of TigerGraph (needs .env)"
	@echo "make install-queries   CREATE + INSTALL the GSQL set (needs .env)"
	@echo "make probe      re-measure the live corpus (needs .env)"
	@echo
	@echo "variables: ARM SEEDS DEVICE EPOCHS PATIENCE SNAPSHOT OUT ARGS"
	@echo "e.g. make ARM=raw_relational SEEDS=0,1,2 DEVICE=cuda"
