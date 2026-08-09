# TF_GNN -- streaming TGN + R-GCN fraud detection over TigerGraph.
#
# ======================================================================
# THE ONE COMMAND
# ======================================================================
#
#     make                streams the selected window directly from TigerGraph
#                         and prints test AUC-PR against the null baselines
#
# That is the whole interface for training. It needs `.env` and a reachable
# instance, but writes no dataset or cache locally. On a machine with a GPU it
# picks CUDA automatically (`--device auto`).
#
# Everything else is either a shortcut (`make smoke`) or explicit setup/debugging
# (`make env`, `make install-queries`, optional `make export`).
#
#     make help           list every target with its one-line purpose
#     make check          interpreter, deps, credentials, live connection
#     make smoke          30k-row live-stream run that proves the wiring
#     make train          the real run (this is the default target)
#     make control        a different ablation control (CONTROLS=...)
#     make results        print the metrics JSON a run just wrote
#
# ======================================================================
# CHANGING THE RUN: VARIABLES, NOT MORE TARGETS
# ======================================================================
#
#     make ARM=raw_relational        one ablation arm
#     make SEEDS=0,1,2               three seeds instead of two
#     make DEVICE=cuda               force CUDA (auto already finds it)
#     make START_AFTER_SEQ=... STOP_AFTER_SEQ=...   a different live window
#     make OUT=artifacts/mine        write somewhere else
#     make EPOCHS=50 PATIENCE=5      a longer budget
#     make ARGS="--hops 2 --layers 2 --fanout2 8"   anything else
#
# ARGS is appended last, so it overrides any flag this file sets. Every flag
# lives in src/tfgnn/train/stream_run.py -- `make train ARGS=--help` lists them.
#
# Remote-first training changes the execution path and also enforces the training
# label-as-of clock. Historical cached-path numbers must be rerun before reuse.
#
# ======================================================================
# ON A FRESH MACHINE (the NVIDIA box)
# ======================================================================
#
#     make env                       venv + requirements
#     $EDITOR .env                   TigerGraph host + secret
#     make install-queries           CREATE + INSTALL the GSQL set
#     make check                     verify Python, CUDA, and TigerGraph auth
#     make                           stream and train; no local dataset
#
# `make export` remains an explicit archival/debugging tool. Training does not
# call it and does not require `data/snapshot/`.

PYTHON   ?= .venv/bin/python
SNAPSHOT ?= data/snapshot
# 'remote' streams from TigerGraph and holds the window in RAM -- which means
# paging TWICE (bootstrap to fit the encoder, then the replay fill) and losing
# everything if the connection drops.
#
# 'cached' reads a snapshot `make export` already wrote to disk. Export pages
# ONCE, resumes after an interruption, and survives a crash, so for any window
# large enough to need causal supervision it is both faster and safer:
#     make export START_AFTER_SEQ=...      # once, resumable, ~8h for 12M rows
#     make SOURCE=cached                   # training only, no network at all
SOURCE   ?= remote
ARM      ?= fused
# Five, not two. Two seeds give one degree of freedom, so the +/- printed
# beside the mean is not a variance estimate and cannot support a claim.
SEEDS    ?= 0,1,2,3,4
# 1 = the untouched sequential seed loop. N>1 forks N workers that share the
# warmed replay copy-on-write; results are byte-identical to sequential (each
# seed reseeds its RNGs from a constant), so the ~15h seed block becomes the
# slowest single seed. REHEARSE once on a short window before a long run:
# same window, sequential then PARALLEL_SEEDS=2, diff the metrics JSONs.
PARALLEL_SEEDS ?= 1
DEVICE   ?= auto
# A CEILING, not the stopping rule -- PATIENCE is. These must agree with the
# argparse defaults in stream_run.py, because TRAIN_FLAGS passes them
# explicitly and the Makefile therefore wins silently when they drift.
# Raised from 20/4: runs were reaching 20 with the patience rule never having
# fired, which means they were cut off while still improving, and a bound
# ceiling makes the reported number a function of the budget rather than of
# the model.
EPOCHS   ?= 60
PATIENCE ?= 8
# Cosine LR horizon in EPOCHS. 0 means "follow EPOCHS", which at EPOCHS=60 and
# PATIENCE=8 means most runs early-stop long before the rate has decayed --
# i.e. effectively the flat 1e-3 this project has always used. That is the
# conservative default on purpose: a horizon SHORTER than the run anneals the
# rate away before convergence, which is the failure that actually costs you.
# Set it to roughly the epoch count you expect (e.g. 30) to turn decay on.
LR_DECAY_EPOCHS ?= 0
OUT      ?= artifacts/train
# Ablation controls, run on the SAME stream -- they cost one extra pass over
# RAM, not another bootstrap, so the headline never ships without its control.
CONTROLS ?= amount
# 'causal' admits a training row only once its full outcome horizon has elapsed
# by the end of training -- what a live system at that cutoff would have had.
# It REFUSES to run when the window is too short to support it, which is the
# point. 'as-of-corpus' is the short-window smoke setting and is not deployable
# evidence.
SUPERVISION ?= causal
ARGS     ?=

# The export window behind the published snapshot (docs/INSTALL_AND_EXPORT.md).
CUTOFF_SEQ         ?= 38779423
# 397 days of history ending at the maturity boundary: 17.4M rows. Sized so
# the TRAINING window (~239 days) exceeds the 120-day outcome horizon, which is
# what makes causal supervision possible at all, and so the TEST window (~77
# days) exceeds the 30-day fraud-confirmation delay, which is what stops the
# label-based nulls from degenerating. The old value, 36779423, gave a 27.5-day
# training window: -92.5 supervised days, i.e. no causal run at any quality.
START_AFTER_SEQ    ?= 21379423
STOP_AFTER_SEQ     ?= 38779423
LABELS_AS_OF_SEQ   ?= 43798919
LABELS_AS_OF_TS_MS ?= 1735689593000
PAGE_SIZE          ?= 10000
# REST readers for the fill pass. 1 is the serial path every measurement in
# docs/ was taken on, and it is the default on purpose. Raising it splits the
# window into contiguous disjoint event_seq ranges read by N threads and
# delivered in one verified stream order -- sound only because event_seq is
# measured dense and gap-free, and checked on every page rather than assumed.
#
# RISK, and why this is not defaulted to 4: each of the three page queries is a
# full scan of Payment_Transaction, so N readers means N concurrent scans on an
# instance that holds ~40 GB of graph in 64 GB and has already OOMed once under
# a SINGLE heavy query. A server OOM kills whatever else is running against it.
# Rehearse on a short window (make smoke READERS=2) before a long run depends
# on it, and run `python -m tfgnn.stream.verify_parallel_reader` first -- it
# proves the ordering offline, against no server at all.
READERS            ?= 1
# Rows the replay source may hold in RAM. MUST exceed the window or every epoch
# re-pages the whole thing over REST -- at the measured 367 rows/s that turns a
# 20-minute epoch into a 10-hour one, silently. ~172 B/row, so 20M ~ 3.5 GB.
MAX_REPLAY_ROWS    ?= 20000000
# The bootstrap pre-pass learns the entity index, the split cuts and the
# encoder -- a few MB -- by reading the whole window once. That is ~8 hours on
# a 17M-row window, and it used to live only in the process's heap, so a crash
# discarded it. It is now written to BOOTSTRAP_CACHE after a successful pass.
#
# REUSE_BOOTSTRAP=1 loads it instead of re-reading the window. Refused unless
# the cached window parameters match exactly -- an index built over a different
# window maps entities to different dense ids and would corrupt every memory
# lookup without raising. The event stream itself is still never cached.
BOOTSTRAP_CACHE    ?= artifacts/bootstrap_cache.json
REUSE_BOOTSTRAP    ?=
# FAST_BOOTSTRAP=1 computes the bootstrap's three products IN TigerGraph --
# ~56 node pages, 5 point lookups and one aggregate query -- instead of
# walking every row of the window over REST. Minutes instead of ~10 hours.
#
# GATE IT FIRST: `make install-queries && make verify-bootstrap` runs both
# implementations over a small window and diffs every product. Nothing here
# has ever executed on a live instance, so an unverified --fast-bootstrap is
# a hypothesis, not a speedup.
#
# NOT interchangeable with the slow path's cache: the two assign different
# dense ids to the same entity, which is why the cache's window key records
# which one wrote it and refuses the other.
FAST_BOOTSTRAP     ?=

# --- `make verify-bootstrap` ------------------------------------------------
# The server-side bootstrap replaces that ~8-hour pre-pass with a handful of
# aggregate queries. Its GSQL was written against an instance nobody could
# reach, so nothing about it is proven until this target says so.
#
# The window defaults to the 30k-row smoke slice, NOT to the training window:
# it costs ~2 minutes instead of ~21 hours, and agreement on it is necessary
# rather than sufficient. `make verify-bootstrap-full` runs the real window,
# and REFERENCE_CACHE lets the slow side be paid once instead of once per
# verification (refused unless its window key matches this run exactly).
#
# EXPECT TWO FINDINGS ON THE FIRST RUN, and decide about them rather than
# flagging them away:
#   index.<type>.dense_ids   the fast index comes from the node pages, so it is
#                            a SUPERSET and every dense id shifts. Harmless
#                            inside one run, corrupting across a checkpoint or
#                            a --reuse-bootstrap cache written by the other
#                            path. ALLOW_INDEX_PERMUTATION=1 accepts it.
#   encoder.ple_edges        the fast path computes exact population quantiles
#                            where the reference samples a seeded 250k
#                            reservoir. Better, and different.
#                            PLE_MODE=tolerant accepts a grid that agrees in
#                            RANK on the sampled rows and says so in the
#                            verdict.
# Both flags are off by default because each one changes what "AGREE" means.
VERIFY_START_AFTER_SEQ  ?= 38749422
VERIFY_STOP_AFTER_SEQ   ?= 38779423
VERIFY_OUT              ?= artifacts/verify_bootstrap.json
VERIFY_SAMPLE_ROWS      ?= 64
PLE_MODE                ?= strict
ALLOW_INDEX_PERMUTATION ?=
REFERENCE_CACHE         ?=
# EMPTY, and not $(CONTROLS), on purpose: the ablation control fits a DIFFERENT
# encoder, so it is a separate verification --
#     make verify-bootstrap VERIFY_DROP_COLUMNS=amount
# Verifying the control by default would leave the encoder the headline run
# actually uses unverified.
VERIFY_DROP_COLUMNS     ?=

VERIFY_FLAGS = --cutoff-seq $(CUTOFF_SEQ) \
               --start-after-seq $(VERIFY_START_AFTER_SEQ) \
               --stop-after-seq $(VERIFY_STOP_AFTER_SEQ) \
               --labels-as-of-seq $(LABELS_AS_OF_SEQ) \
               --labels-as-of-ts-ms $(LABELS_AS_OF_TS_MS) \
               --page-size $(PAGE_SIZE) --sample-rows $(VERIFY_SAMPLE_ROWS) \
               --ple-mode $(PLE_MODE) --json $(VERIFY_OUT) \
               $(if $(ALLOW_INDEX_PERMUTATION),--allow-index-permutation,) \
               $(if $(REFERENCE_CACHE),--reference-cache $(REFERENCE_CACHE) --save-reference,) \
               $(if $(VERIFY_DROP_COLUMNS),--drop-columns "$(VERIFY_DROP_COLUMNS)",)

# Nothing pip-installs this project, so every invocation needs PYTHONPATH=src.
RUN := PYTHONPATH=src $(PYTHON) -m

TRAIN_FLAGS = --source $(SOURCE) --snapshot $(SNAPSHOT) \
              --arm $(ARM) --seeds $(SEEDS) --parallel-seeds $(PARALLEL_SEEDS) \
              --device $(DEVICE) --max-epochs $(EPOCHS) --patience $(PATIENCE) \
              --lr-decay-epochs $(LR_DECAY_EPOCHS) \
              --page-size $(PAGE_SIZE) --readers $(READERS) \
              --cutoff-seq $(CUTOFF_SEQ) \
              --start-after-seq $(START_AFTER_SEQ) --stop-after-seq $(STOP_AFTER_SEQ) \
              --labels-as-of-seq $(LABELS_AS_OF_SEQ) \
              --labels-as-of-ts-ms $(LABELS_AS_OF_TS_MS) --out $(OUT) \
              --max-replay-rows $(MAX_REPLAY_ROWS) --supervision $(SUPERVISION) \
              --bootstrap-cache $(BOOTSTRAP_CACHE) \
              $(if $(REUSE_BOOTSTRAP),--reuse-bootstrap,) \
              $(if $(FAST_BOOTSTRAP),--fast-bootstrap,) \
              --controls "$(CONTROLS)"

# `set -o pipefail`, so a training failure is not masked by `tee` succeeding.
# dash (Ubuntu's /bin/sh) has no pipefail, so the shell is named explicitly.
SHELL := /bin/bash

.DEFAULT_GOAL := all
.PHONY: all train smoke control verify-bootstrap verify-bootstrap-full verify-readers verify-batcher check results report client digest serve-latency ping env install-queries probe export help

# ----------------------------------------------------------------------
# TRAINING
# ----------------------------------------------------------------------

# THE DEFAULT. Train, then summarize, then chart -- one command, every
# artifact, nothing left in a scrollback buffer.
#
# `train` alone leaves the console output nowhere: endpoint coverage, the
# UNCONVERGED notice, the control's attribution line and the null-refusal
# diagnosis are all printed and only some of them reach the JSON. run.log keeps
# the lot, which matters when the run is hours long over SSH.
all:
	@mkdir -p $(OUT)
	@# PYTHONUNBUFFERED because stdout is a PIPE here, not a tty, so Python
	@# block-buffers it. The paging ticker and the epoch line flush explicitly,
	@# so the log never goes truly silent -- but everything between them would
	@# sit in an 8 KB buffer, and `tail -f run.log` should show the split plan
	@# and the endpoint coverage when they happen, not when the buffer fills.
	@set -o pipefail; PYTHONUNBUFFERED=1 $(RUN) tfgnn.train.stream_run \
	  $(TRAIN_FLAGS) $(ARGS) 2>&1 | tee $(OUT)/run.log
	@echo ""
	@$(MAKE) --no-print-directory results OUT=$(OUT)
	@$(MAKE) --no-print-directory report OUT=$(OUT)
	@echo ""
	@echo "artifacts in $(OUT)/:"
	@ls -1 $(OUT) | sed 's/^/  /'

# Training only, no summary and no chart. Use when you are scripting around it
# or re-running just the model; `make` is what you want otherwise.
train:
	$(RUN) tfgnn.train.stream_run $(TRAIN_FLAGS) $(ARGS)

# 30,001 live rows, one seed, two epochs. Proves the connection, encoder,
# sampler, memory pass and metrics before the full selected window.
# SUPERVISION=as-of-corpus because 30k rows span hours, not the 120 days a
# causal fit clock needs. A smoke test proves the wiring, never the science.
smoke:
	$(MAKE) train START_AFTER_SEQ=38749422 STOP_AFTER_SEQ=38779423 \
	  SEEDS=0 EPOCHS=2 PATIENCE=2 SUPERVISION=as-of-corpus \
	  OUT=artifacts/smoke ARGS="$(ARGS)"

# The validity control is now part of `make` -- CONTROLS defaults to `amount`,
# and it runs on the stream already in RAM. This target only exists for running
# a DIFFERENT control, e.g. `make control CONTROLS=entry_mode`.
#
# Why it matters: drop the column and the score must COLLAPSE. If it holds up,
# something else is carrying the signal and has to be found before the headline
# means anything. See docs/RESULTS.md before quoting any number.
control:
	$(MAKE) train CONTROLS=$(CONTROLS)

# ----------------------------------------------------------------------
# VERIFICATION
# ----------------------------------------------------------------------

# THE GATE ON THE FAST BOOTSTRAP. Runs bootstrap_remote AND fast_bootstrap
# against the same live window and diffs all three products they produce --
# the entity index, the split plan, and the encoder -- field by field.
#
# The encoder check ends in the only test that settles the question: both
# encoders transform the SAME sampled rows and the two feature matrices are
# compared column by column. Equal means and equal vocabularies with the
# columns in a different order would pass every statistical check and hand the
# model a silently permuted input; that comparison is what catches it.
#
# Exit codes are the interface, so this is usable in a script:
#     0  AGREE       nothing that reaches a model differs
#     1  DIFFER      a listed field would change the model's input
#     2  UNVERIFIED  the comparison did not run (GSQL not installed, no
#                    connection, an implementation raised). NOT a pass.
#
# ~2 minutes on the default smoke window. Run `make verify-bootstrap-full`
# before any number produced with --fast-bootstrap is quoted.
verify-bootstrap:
	@mkdir -p $(dir $(VERIFY_OUT))
	$(RUN) tfgnn.stream.verify_bootstrap $(VERIFY_FLAGS) $(ARGS)

# The gate on READERS > 1, and it needs NO connection: an in-memory fake serves
# the three export queries' keyset contract with shuffled rows and randomized
# latency, and the parallel reader's delivered stream is compared row by row --
# sequences, timestamps, features, labels, endpoints and page boundaries --
# against the serial path's. It also proves that an injected gap, a duplicated
# event_seq and a failing reader all RAISE rather than quietly shortening the
# stream. An ordering bug does not announce itself: it trains, it converges, it
# prints a metric. This is what catches it. ~10 seconds.
verify-readers:
	$(RUN) tfgnn.stream.verify_parallel_reader

# THE GATE ON THE VECTORIZED BATCHER. The dict/set numbering that
# StreamBatcher.build replaced lives on verbatim inside this verifier, and
# every produced Batch is compared tensor by tensor -- duplicated-seed stress
# included, at hops=1 and 2. Offline; touches no server and no artifacts.
verify-batcher:
	$(RUN) tfgnn.stream.verify_batcher

# The real 397-day window. The reference side is a ~10-hour walk, so it is
# cached: the first run pays it, later runs reuse it via REFERENCE_CACHE and
# only re-run the fast side. Log it -- this one is long enough that the
# scrollback will not survive.
verify-bootstrap-full:
	@mkdir -p $(dir $(VERIFY_OUT))
	@set -o pipefail; PYTHONUNBUFFERED=1 $(MAKE) --no-print-directory \
	  verify-bootstrap \
	  VERIFY_START_AFTER_SEQ=$(START_AFTER_SEQ) \
	  VERIFY_STOP_AFTER_SEQ=$(STOP_AFTER_SEQ) \
	  REFERENCE_CACHE=$(if $(REFERENCE_CACHE),$(REFERENCE_CACHE),$(BOOTSTRAP_CACHE)) \
	  VERIFY_OUT=artifacts/verify_bootstrap_full.json \
	  ARGS="$(ARGS)" 2>&1 | tee artifacts/verify_bootstrap_full.log

# ----------------------------------------------------------------------
# INSPECTION
# ----------------------------------------------------------------------

# Live preflight. Authenticates but does not page the event stream.
check:
	@test -x "$(PYTHON)" || { echo "no interpreter at $(PYTHON) -- run 'make env'"; exit 1; }
	@$(PYTHON) -c "import sys; print('python     ', sys.version.split()[0])"
	@$(PYTHON) -c "import torch; print('torch      ', torch.__version__, '| cuda', torch.cuda.is_available())" \
	  || { echo "torch missing -- run 'make env'"; exit 1; }
	@$(PYTHON) -c "import torch_geometric as g; print('pyg        ', g.__version__)"
	@PYTHONPATH=src $(PYTHON) -c "from tfgnn.accel.device import describe_device, pick_device; print('device     ', describe_device(pick_device('$(DEVICE)')))"
	@PYTHONPATH=src $(PYTHON) -m tfgnn.tigergraph.catalog_check
	@PYTHONPATH=src $(PYTHON) -c "from tfgnn.tigergraph.client import Client; c=Client(); print('TigerGraph ', c.settings.host, '/', c.graphname)"

# Charts from the metrics a run wrote: model vs nulls with its bootstrap
# interval, the learning curve with the selected checkpoint circled, recall at
# fixed FPR, and precision at k. Reads artifacts only, never TigerGraph, and
# renders headless (Agg), so it is safe over SSH and safe to re-run.
report:
	$(RUN) tfgnn.report $(OUT)

# The external-audience chart. Compares against the reference model instead of
# the null baselines, shows both arms at every operating point, and carries the
# two caveats a model-risk reviewer will ask about.
#
# The nulls come OUT rather than being relabelled, and the reason is not
# cosmetic: they are a validity control on the WINDOW, not on the model. On a
# test window shorter than the corpus's label-confirmation delay they are
# uninformative by construction, so a reader who has not been walked through
# why reads flat bars as a weakness of the model. The claim was never resting
# on them -- it rests on delta_vs_hgb_raw, which is on the chart.
client:
	$(RUN) tfgnn.report $(OUT) --client

# A compact, paste-able summary of a finished run: did the protocol hold, did
# it scale, did it converge, did it win, and did the null baselines wake up.
# `make results` is the full listing; this is the subset worth sending someone.
digest:
	@$(RUN) tfgnn.digest $(OUT)

# Time the SERVING path against the live graph: the single-seed point query
# that fetches one transaction's neighbourhood at decision time.
#
# This is the graph-database access pattern and the one worth demoing --
# training is a bulk read and says nothing about it. Read-only, but it competes
# with a paging training job for the same instance, so run it when nothing else
# is. `make serve-latency ARGS=--samples=200` for a tighter tail.
serve-latency:
	$(RUN) tfgnn.serve.latency --json $(OUT)/serve_latency.json $(ARGS)

# Is the instance alive? Issues NO installed query -- echo and getVer are REST
# endpoints that never touch the graph -- so this is safe to run in a second
# shell while a training job is paging, which is exactly when you want it.
#   make ping              one probe
#   make ping ARGS=--watch=15   every 15 s until interrupted
ping:
	$(RUN) tfgnn.tigergraph.ping $(ARGS)

# Summarize whatever metrics JSON the last run left in $(OUT).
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
        if cfg.get("ceiling_bound"):
            print("      UNCONVERGED: hit the --max-epochs ceiling; patience never fired")
        for name, ref in sorted(r.get("reference_models", {}).items()):
            print("      REFERENCE %-16s %.4f  (no graph, no memory, same columns)"
                  % (name, ref.get("aucpr", float("nan"))))
        hgb = r.get("delta_vs_hgb_raw") or {}
        if "lower" in hgb:
            print("      paired delta vs hgb_raw: [%.4f, %.4f]" % (hgb["lower"], hgb["upper"]))
        excluded = r.get("uninformative_baselines", {})
        for name, b in sorted(r.get("baselines", {}).items()):
            if isinstance(b, dict) and isinstance(b.get("aucpr"), float):
                mark = "  (%s -- not a competitor)" % excluded[name] if name in excluded else ""
                print("      null  %-20s %.4f%s" % (name, b["aucpr"], mark))
        nc = r.get("null_comparison") or {}
        if nc.get("status") == "NO_INFORMATIVE_NULL":
            print("      NO INFORMATIVE NULL: every null scored at or below prevalence")
            print("      (%.1f-day test window vs %s-day median confirmation delay)"
                  % (nc.get("test_window_days", float("nan")),
                     "%.1f" % nc["median_confirmation_delay_days"]
                     if nc.get("median_confirmation_delay_days") else "?"))
            print("      -> the model AUC-PR above is UNCOMPARED, not a margin")
        delta = r.get("delta_vs_best_nondegenerate_null") or {}
        if "lower" in delta:
            print("      paired delta vs %s: [%.4f, %.4f] at %s"
                  % (delta.get("baseline"), delta["lower"], delta["upper"],
                     delta.get("level")))
            nvc = delta.get("null_vs_constant") or {}
            if "lower" in nvc:
                print("        (that null clears the constant scorer by [%.5f, %.5f])"
                      % (nvc["lower"], nvc["upper"]))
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
	@echo "make            DEFAULT. Train + summarize + chart, everything into $(OUT)/:"
	@echo "                  run.log                        full console output"
	@echo "                  metrics_<arm>_h1l1.json        headline run"
	@echo "                  metrics_<arm>_h1l1_no_*.json   the ablation control"
	@echo "                  report.png + report_*.png      one chart per run"
	@echo "                  <arm>_h1l1.s<seed>.pt          checkpoints"
	@echo "make train      training only -- no summary, no charts"
	@echo "make smoke      30k-row live-stream wiring check"
	@echo "make control    same run with 'amount' dropped -- must collapse"
	@echo "make verify-bootstrap       diff fast_bootstrap against bootstrap_remote"
	@echo "                            on the 30k smoke window (~2 min). Exits 1 on"
	@echo "                            any difference that reaches the model, 2 if"
	@echo "                            the comparison could not be made at all"
	@echo "make verify-bootstrap-full  the same diff on the real 397-day window,"
	@echo "                            reusing $(BOOTSTRAP_CACHE) for the slow side"
	@echo "make verify-readers         prove READERS>1 delivers the SAME stream as"
	@echo "                            READERS=1, offline against no server (~10 s)."
	@echo "                            Required before pointing READERS at the instance"
	@echo "make check      interpreter, deps, CUDA and TigerGraph auth"
	@echo "make results    re-summarize the metrics JSON already in $(OUT)"
	@echo "make report     re-chart the metrics JSON already in $(OUT)"
	@echo "make client     external-audience chart: vs the reference model, no nulls"
	@echo "make digest     compact paste-able summary of the run in $(OUT)"
	@echo "make serve-latency  time the live decision-time graph query (read-only)"
	@echo "make env        create .venv and install requirements"
	@echo "make export     OPTIONAL archival/debug Parquet export"
	@echo "make install-queries   CREATE + INSTALL the GSQL set (needs .env)"
	@echo "make probe      re-measure the live corpus (needs .env)"
	@echo
	@echo "variables: ARM SEEDS DEVICE EPOCHS PATIENCE LR_DECAY_EPOCHS"
	@echo "           START_AFTER_SEQ STOP_AFTER_SEQ OUT CONTROLS ARGS"
	@echo "e.g. make ARM=raw_relational SEEDS=0,1,2 DEVICE=cuda"
