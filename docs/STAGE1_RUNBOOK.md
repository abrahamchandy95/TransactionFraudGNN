# Stage 1 runbook

XGBoost over TigerGraph features. What runs, in what order, and which printed
numbers you have to read before setting the next parameter.

The instance already holds schema r3 and the data, so nothing here loads or
alters the schema. `install_gsql --with-schema` exists for a fresh instance and
is not part of this run.

**What gets installed is derived, not listed.** `install_gsql` installs the CORE
group plus whatever scripts create the queries `pipeline.build_calls` emits for
the config on disk — so with `optional.louvain: true` it installs
`louvain_card` and `louvain_merchant` too, and prints that it did. The install
set therefore cannot be narrower than the run that follows it, which is a
failure this used to have: the default install skipped louvain while the plan
called it, and the build died on a missing REST endpoint partway in, after
`reset_build` had already destroyed the previous one. `stage1-install-optional`
adds the three scripts no config flag reaches — both hierarchical WCC sweeps and
`permutation_control`. `stage1-validate` asserts the property.

## The whole thing

**Everything up to Stage 2, one command.** Nothing else needs running first — it
creates `.venv` if it is missing, installs the Python dependencies, and stops on
the first failure:

```bash
make ARGS=--no-gnn
```

That is: static validation → offline smoke test → preflight → CREATE and INSTALL
the query set → resolve and print the build plan → the feature build (one
snapshot per split, dimension tables exported inside each) → fact export →
assembly → all three XGBoost arms → an assertion that every expected output file
exists. It tees a timestamped log to `logs/stage1/`, and on failure it prints the
`--from-index` needed to resume, because the feature build is the expensive part
and it is resumable.

`make ARGS=--no-gnn` is the same run — the target delegates
to this script rather than re-chaining the steps, so the two cannot drift.

Flags, and the same names work as `ARGS=` on the make target:

```bash
make check                           # stop before anything is written to the graph

make ARGS=--from-export              # reuse the existing feature build
```

For Stage 2 as well, use `scripts/run_all.sh` — it wraps the same ground and then
exports the graph and trains the R-GCN. `scripts/run_all.sh --stage1-only` stops
where this script does.

### Two machines: Stage 1 without a GPU, Stage 2 with one

cuGraph is GPU-resident, so Stage 2 needs CUDA while Stage 1 needs only
TigerGraph, pandas and XGBoost. Splitting them across machines is the intended
topology. Three steps, because the fourth arm needs the matrix and the
embeddings together:

```bash
# 1. the no-GPU machine
make stage1
#    copy data/stage1/export/dimensions/  ->  the GPU machine   (small)

# 2. the GPU machine — the fourth arm skips here, no matrix present
make stage2
#    copy artifacts/stage2/embeddings/  ->  back                (~4 MB)

# 3. the no-GPU machine, where the matrix already is
make gnn-lift
```

Step 3 is `--variant all`, not `--variant raw_plus_embeddings`. The GNN lift is a
PAIRED bootstrap of `raw_plus_graph` against `raw_plus_embeddings`, so both arms'
predictions have to exist in one process on identical rows — the single-variant
path trains and saves the arm but computes no lift at all. That is why all four
arms are retrained rather than reloaded from the saved prediction parquets.

Embeddings are ~15k rows × 64 float32; the matrix is 22M rows. Move the
megabytes, not the gigabytes.

Both machines point at the SAME TigerGraph, so the GPU box needs `.env` and
network reach — but not Stage 1's fact export or matrix, because
`stage2.run --export-only` pulls the edges from TigerGraph itself. It does need
`dimensions/`: that is where it reads the build ids and the node features.

`--stage2-only` skips the query install, which is safe only because step 1
already installed everything including the Stage 2 exporter against the shared
instance. On the GPU box's first ever run, use `make pair-graph` — 382k edges
instead of 81M, a complete and valid graph, and the right way to prove the
pipeline before paying for the transaction path.

Or a stage at a time:

```bash
.venv/bin/python scripts/validate_stage1_static.py   # offline. No TigerGraph.
.venv/bin/python scripts/smoke_stage1_offline.py     # offline end-to-end, synthetic graph.
.venv/bin/python -m tfgnn.tigergraph.preflight       # auth, schema, installed queries.
.venv/bin/python -m tfgnn.tigergraph.install_gsql    # CREATE then INSTALL.
.venv/bin/python -m tfgnn.tigergraph.pipeline --list # resolve cutoffs, print the calls.
.venv/bin/python -m tfgnn.tigergraph.pipeline        # the build. The expensive one.
.venv/bin/python -m tfgnn.tigergraph.export          # fact table.
.venv/bin/python -m tfgnn.tigergraph.assemble        # join into the training matrix.
.venv/bin/python -m baseline.train_xgboost --variant all   # the arms.
```

## Order of operations

`assert_cardinality` runs once against the load. `derive_build_plan` is
read-only and is where every `cutoff_event_seq` comes from. Everything after
that runs once per build.

| # | Query | Why it sits here |
|---|-------|------------------|
| 0 | `assert_cardinality` | Gate on the load. `community_stats` and `merchant_category_stats` both drop the kit's per-transaction dedupe map on the grounds that each transaction has exactly one Card and one Merchant. Until this passes, that is an assumption. |
| 0 | `derive_build_plan` | Read-only. Prints `split_first_event_seq`, which is every cutoff below. |
| 1 | `reset_build` | Clears all 26 + 24 + 7 build-scoped attributes and deletes the Community vertices. |
| 1 | `reset_identity` ×2 | Deletes commit at end of query, so it cannot verify itself. The second call with `dry_run=TRUE` must return all zeros; the pipeline enforces that. |
| 2 | `measure_pii_degrees` | Read-only. Sets the two degree caps. |
| 2 | `match_parties` | Writes `Same_As`. |
| 2 | `stamp_same_as_provenance` | **Must** run between match and unify. Skip it and `unify_parties` silently returns all singletons. |
| 2 | `unify_parties` | Collapses `Same_As` groups into `Resolved_Entity`. |
| 2 | `assert_resolved_entity` | Abort gate. **Must** precede the stats query, which meets a collapsed component as an OOM rather than a diagnosis. |
| 2 | `resolved_entity_stats` | Fills the five identity features. |
| 2 | `stamp_resolved_entity_keys` | Writes `Card.re_id` / `Merchant.re_id`. The only reason the identity chain can reach a model. |
| 3 | `build_interaction_edges` | The cutoff guard. Both projections derive from this edge, so filtering once here makes both cutoff-correct by construction. |
| 3 | `card_merchant_degree_stats` | **Immediately after.** The only query that sets `seen`, which fourteen queries filter on. |
| 3 | `projection_density_check` | Read-only, and it can cancel the community stage. Sets the degree caps. |
| 4 | `card_card_with_weights`, `merchant_merchant_with_weights` | The projections. |
| 5 | `wcc_card`, `wcc_merchant` | Create the Community vertices. |
| 5 | `community_stats` | **After both.** Vertices inserted inside a query are not reliably visible to a later SELECT in the same query. |
| 6 | `pagerank_card`, `pagerank_merchant` | Centrality. |
| 6 | `card_transaction_stats`, `merchant_transaction_stats`, `merchant_category_stats` | One-hop group-bys. Not graph features. |
| 7 | five `export_*_features` | **Inside the build.** The next build's `reset_build` destroys them. |

`export_transaction_rows` is separate: `Payment_Transaction` is read-only after
load, so the fact table has no build dependency and is exported once.

## Builds and cutoffs

Two snapshots serve three splits, and `config.yaml` spells out why. Each split
reads features fitted strictly below its own first `event_seq`:

| build | cutoff | serves | features fitted from |
|-------|--------|--------|----------------------|
| `b_train` | `val_boundary` | split 0 | train only |
| `b_val` | `val_boundary` | split 1 | train only |
| `b_test` | `test_boundary` | split 2 | train + val |

`b_train` and `b_val` land on the same rank, so `merge_identical_cutoffs`
collapses them into one pass and says so in the log. That is not an
approximation: with a single training snapshot rather than forward-chaining
causal folds, "the end of the training window" and "the start of validation"
are the same `event_seq`.

For genuine forward chaining, point `b_train` at `fold:0`, `fold:1`, … using
the `fold_first_event_seq` map `derive_build_plan` prints, and add one build per
fold.

`end_of_data` is available and is not a default. It fits features over the test
rows themselves, which is leak rule 1 — silent, and it improves the metric.

## Four parameters you must set from output, not from the defaults

The defaults are the kit's and were never calibrated to this data. All four
change the graph, so record whatever you use.

1. **`identity.pii_low_connections_limit` / `pii_high_connections_limit`** —
   from `measure_pii_degrees`. Read `degree_one_per_relation` first: a relation
   that is almost all degree 1 can never produce a match, so its weight does
   nothing no matter what you set it to. Then read
   `full_vs_cutoff_disagreements_per_relation`: large numbers mean
   `match_parties`' `outdegree()` filter should become a cutoff-aware degree
   accumulator.

2. **`identity.threshold`** — from `match_parties`' `score_histogram_tenths`,
   not by adding up the weights. Two parties sharing two distinct values of the
   same exact PII type contribute that weight twice.

3. **`projection.max_merchant_degree` / `max_card_degree`** — from
   `projection_density_check`'s `top_merchants_by_degree` and
   `top_cards_by_degree`, which the pipeline prints immediately before the
   projections. Cost is the sum over merchants of (degree choose 2), so one hub
   serving 100k cards contributes about five billion candidate pairs on its own.
   Batching bounds accumulators; it does not bound a hub.

4. **`structure.min_weight`** — one value, shared by `wcc_*`, `pagerank_*`,
   `louvain_*` and `kcore_*`. Different values would mean `c_size` and
   `pagerank` describe different graphs with no way for a reader to tell, which
   is why it is a single config key. It must be an integer while `louvain` or
   `kcore` is enabled, because those two declare it `INT` and the other two
   declare it `FLOAT`.

   Pick it from `projection_weight_histogram`, which the pipeline runs after
   both projections and which receives the configured value as `probe_e` — so
   `card_card_surviving_edges_by_threshold` and `cards_with_degree_by_threshold`
   always have a row for the threshold actually in force. Read those two
   together: a threshold that isolates most cards leaves them exporting `c_size`
   as NaN, which is not an improvement over a constant.

5. **`stage1_pipeline.fold_source`** — which authority places the
   forward-chaining fold boundaries. `auto` prefers the loader's `causal_fold`
   stamps and falls back to `event_seq` when there are fewer than two of them,
   which is every run so far. Set it to `event_seq` to reproduce an archived run
   against data that now carries real folds: same `train_folds` with different
   boundaries is a different experiment. The matrix manifest's `cutoff_source`
   records which was used.

   A loader that stamps a different NUMBER of folds than `train_folds` asks for
   raises rather than picking one, and names both numbers.

## Graph-feature substrate, and the projection A/B

`graph_features.source` picks what the structural columns (`pagerank`,
`c_id`/`c_size`/`cc_degree`, `louvain_*`) are computed on:

- **`bipartite`** (default) — `wcc_bipartite`, `pagerank_bipartite` and
  `louvain_bipartite` run directly on `Has_Interaction_With_Merchant`,
  thresholded on `e.txn_count >= structure.min_txn_count`. Cost is linear in
  interaction edges; there are no degree caps and nothing is materialized.
  Cutoff-correctness is inherited: the interaction edge is THE CUTOFF GUARD.
  Pick `min_txn_count` from `interaction_strength_histogram` exactly the way
  `min_weight` was picked from the weight histogram — surviving edges and
  attachment, read together — and record the measurement in
  `tuning_provenance.py` in the same commit. Note that at `min_txn_count = 1`
  a card's `cc_degree` equals `distinct_merchant_count` (duplicate column);
  2 restores it as a distinct strong-tie degree.
- **`projection`** — the materialized `Card_Card` / `Merchant_Merchant` path.
  Cost is Σ over hubs of degree², which the regenerated load (one merchant
  reaching ~51% of ~97k cards) puts in the billions of candidate pairs. It
  exists ONLY as the A arm of the comparison below and is deleted once that
  comparison passes.

**The A/B protocol.** Two full Stage-1 runs on the same load, sequential
(one build lives in the graph at a time), identical in every config key
except `graph_features.source`, the projection caps and the two thresholds:

1. Arm A (projection): tighten `projection.max_merchant_degree` from
   `projection_density_check`'s `top_merchants_by_degree` — largest cap that
   keeps cumulative Σ deg·(deg−1)/2 under ~5×10⁸ — and re-pick
   `structure.min_weight` from the weight histogram ON THIS LOAD. If no
   feasible cap leaves a non-degenerate projection, that is itself the A-arm
   result; record it and fall back to the absolute criterion below.
   Two cost guards while doing this: (a) `projection.num_of_source_batches`
   must be ≥ ~20 on the regenerated load (it changes transaction boundaries,
   never the produced graph — but never change it between a crash and its
   `--from-index` resume; a changed N means re-running the whole projection
   phase); (b) `top_merchants_by_degree` prints only `density_top_k` entries,
   so if the smallest printed degree is still above the cap being considered,
   raise `projection.density_top_k` until it is not — otherwise the excluded
   Σ deg·(deg−1)/2 is under-counted and the criterion reads as an upper bound
   only.
2. Point `tigergraph_export.output_dir`, `assemble.*_dir`, **`data.matrix_dir`**,
   `stage1.output_dir` and `--manifest` at per-arm paths (`*_proj` / `*_bip`).
   `data.matrix_dir` is the one the TRAINER reads (`assemble.matrix_dir` is
   where the matrix is WRITTEN; they alias only by both defaulting to
   `data/stage1/matrix`) — flip `assemble.*` without it and both arms train on
   whichever matrix was assembled last, and the comparison passes vacuously.
   `--manifest` must be exactly `<stage1.output_dir>/feature_pipeline_manifest.json`
   per arm: `compare_stage1_ab.py` looks up that literal filename and silently
   downgrades to row-only checks when absent. Export the fact
   table ONCE and copy it into both export dirs — identical rows by
   construction.
3. Re-run `install_gsql` after EVERY config flip: the install set derives
   from `build_calls` with the config on disk, and a stale endpoint dies
   after `reset_build` has already destroyed the previous build.
4. Per arm: validate → pipeline → assemble → `train_xgboost --variant all`.
   Then:

       python scripts/compare_stage1_ab.py artifacts/stage1_proj artifacts/stage1_bip

   which asserts the two runs scored identical rows and reports the PAIRED
   bootstrap of B−A on `raw_plus_graph` test AUCPR.

**Acceptance** (all): identical split rows/frauds in both manifests; all
gates pass; the paired CI does not show B significantly worse; B's graph
lift ≥ A's or their CIs overlap; B's `pagerank`/`cc_degree` carry spread.
Arm A's features on this load are cap-distorted by construction, so "no
degradation" means "≥ the best feasible configuration of the old path".
Fallback if A is infeasible: B's graph lift over raw is positive (CI
excludes 0). XGBoost is not bit-deterministic — the CI is the instrument,
never point equality.

In bipartite mode the new enforced gate is
`mode_mixture_communities_MUST_BE_ZERO` (bipartite-family and single-family
communities coexisting = a stale-Community leak through a broken reset), and
`component_size_histogram_MUST_HAVE_NO_KEY_1` carries over with a stronger
invariant (minimum component = 1 card + 1 merchant). The advisory analog of
`card_card_saturation_hint` is `max_merchant_reach_share > 0.3` on
`projection_density_check`, which still runs in both modes because its hub
stats feed the Stage-2 fan-out drift check.

## Numbers to read, in order

The pipeline prints these as `gate` lines (enforced, and a failure stops the
run) and `ADVISORY` lines (surfaced, and yours to judge). Everything is also in
`artifacts/stage1/feature_pipeline_manifest.json`.

**Gates.** Derived from the output key names, so a new gate enforces itself:
any `*_MUST_BE_ZERO`, `min_event_seq_MUST_BE_1`,
`max_event_seq_MUST_EQUAL_transaction_count`,
`component_size_histogram_MUST_HAVE_NO_KEY_1`,
`transactions_under_cutoff_MUST_BE_BELOW_TOTAL`, and any `ABORT_*`.

**Advisories worth acting on:**

- `parties_with_at_least_one_match` **= 0** → every Party becomes a singleton
  and every identity feature is a constant. An answer, not a failure: it says
  the identity branch does not earn its keep on this data.
- `cards_unseen` **= 0** on a non-final cutoff → the cutoff did not bind. This
  is the failure direction, not the success one.
- `card_card_saturation_hint` **> 0.3** → the projection may be near-complete,
  `c_size` becomes a constant, and the community family degenerates into a
  global mean on every row. A constant feature is not a weak feature; it is a
  column of noise that absorbs regularisation budget.
- `largest_component_size` ≈ `cards_in_components` → same conclusion. Raise
  `structure.min_weight` or `projection.min_interaction_txn_count`, or enable
  `louvain`, which still partitions a dense graph.
- `iterations_run` = `iteration_limit` → PageRank did not converge, and a
  non-converged PageRank is not comparable across builds.
- `cards_with_conflicting_re_id` large → you are assigning that many cards to a
  coin-flip entity. Set `identity.drop_conflicts: true` so they export as NaN.
- `merchants_with_multiple_categories` **> 0** → `Merchant_Assigned` silently
  picks one and every metapath through it is wrong for the rest.
- `parties_with_multiple_{email,name,phone}` **> 0** → `SumAccum<STRING>`
  concatenates, so those parties' fuzzy scores are meaningless. Switch to
  `MaxAccum<STRING>` and recalibrate.

## Sentinels become NaN, and that is the design

Every build-scoped numeric defaults to -1, meaning "this build did not compute
it". The assembler maps that to NaN and XGBoost learns a default direction per
split. Do not zero-fill: absence correlates with appearing later in time, so a
zero is a calendar proxy the model will learn.

Two conversion rules, because they are not equally safe. Counts, degrees,
PageRank and match scores are tested against -1 directly, since -1 is outside
their domain. Amounts are not — a total of -1.00 is a legal single refund — so
each amount block is gated on the count its producing query writes in the same
`IF count > 0` branch.

With `louvain`, `kcore` and `card_interval_max` off, four card columns and two
merchant columns come back NaN on every row. That is correct: the columns stay
in the contract because a feature matrix whose column set shifts between builds
is worse than a column of NaN. `data/stage1/matrix/manifest.json` lists them
under `all_null_columns`, and both the assembler and the loader print them.

## Is the evaluation actually inductive

`manifest.json` also carries `inductive_reach`: per split, the share of rows
whose card is unseen in training, whose merchant is unseen, and whose **card or
merchant** is unseen, plus the entity-level counts. `DECISIONS_LEAK_CONTROL` D3d
fixes the target setting as inductive, and this is the number that says whether
the data ever tested it.

It is measured over the MATRIX, not the fact table, which matters under forward
chaining: the warm-up fold is dropped during assembly, so a card appearing only
in warm-up is one the model never saw a labelled example of.

**All zeros is not a failure, but this load is not all zeros.** On the 2026-07-30
load every evaluated card and merchant was also trained on, so the inductive
requirement was satisfied in the code and never exercised by the data. **That is no
longer the current state:** on the load of record, `inductive_reach` reports 5,287
of 12,868 test cards and 50 of 462 merchants unseen, affecting 36.4% of test rows.
Cold-start generalisation is measured on this matrix. Say that next to any inductive claim
rather than implying the setting was tested. Entity churn in a regenerated load
is what turns the claim into a result. Nothing here gates on it.

## Reading the result

Three arms, and the middle one is the point:

```
raw                   fact-table attributes only
raw_plus_aggregates   + one-hop entity group-bys
raw_plus_graph        + centrality, community and identity structure
```

`raw_plus_graph − raw_plus_aggregates` is **the graph lift**.
`raw_plus_aggregates − raw` is not: a card's transaction count is a
`GROUP BY card_number` that happens to be computed in GSQL, and reporting it
inside the graph arm attributes a SQL aggregation to the graph. `raw → raw_plus_graph`
is reported for completeness and is explicitly labelled as not the graph's
contribution.

Every difference carries a **paired** bootstrap interval: both arms are
resampled with the same row weights on each draw. Two overlapping one-arm
intervals are entirely compatible with a difference that is positive on every
resample, so the interval on the difference is the one to read. An interval that
includes zero is flagged in the output.

At ~0.1% positives, do not report a point difference without the interval.

## Resuming

The feature build is the expensive stage and it is resumable. Every call
appends to `artifacts/stage1/feature_pipeline_manifest.json` with its index,
parameters, gate results and full output.

```bash
python -m tfgnn.tigergraph.pipeline --list                 # numbered call list
python -m tfgnn.tigergraph.pipeline --from-index 24        # resume
python -m tfgnn.tigergraph.pipeline --builds b_test        # one build only
python -m tfgnn.tigergraph.pipeline --no-export            # skip dimension export
make ARGS=--from-export                                   # reuse the build
```

Resuming mid-build is safe: the previous calls' state is in the graph. Resuming
across a build boundary is not, unless that build's dimension tables were
already exported — the next `reset_build` destroys them.

## What is deliberately not in this stage

- `fastrp_*` and `neighborhood_aggregates_*`. A 1-hop mean is one GNN layer
  with weights fixed at 1/degree and FastRP is a graph embedding. Either in the
  baseline and Stage 2's lift stops meaning "the GNN helped". They install under
  `--include-stage2`.
- `permutation_control`. The D7 leak detector: a degree-stratified reshuffle
  that preserves degree-conditional marginals and destroys card-specific
  structure. If AUCPR holds up under it, the graph features were
  activity-volume proxies the tabular arm already had. Worth running once the
  baseline exists; installs under `--include-optional`. Its own header warns it
  reads donor accumulators off a bare `VERTEX` variable, which may not be
  legal, and a broken control arm produces a reassuring null result — so check
  it works before trusting a null.
- `card_interval_max`. Two columns, and the only query that materialises the
  whole transaction history in vertex-attached accumulators. Its own header
  recommends computing them in pandas with a groupby + rolling instead. If you
  do, filter `event_seq < cutoff_event_seq` exactly as the GSQL does, or the
  stages stop being comparable.
- `Merchant.distinct_location_count`. Schema r3 never declared it, and three
  queries wrote or projected it, so none of the three installed — including the
  only query that sets `Card.seen`. The attribute is gone from all three;
  `card_merchant_degree_stats` still counts locations and prints
  `max_locations_per_merchant`, which is the number that answers schema Q1.
  Restoring the column means editing the schema, `reset_build`,
  `card_merchant_degree_stats` and `export_merchant_features` together.

## A caveat that outlives this stage

This is not TabFormer, so NVIDIA's 0.79 and 0.90 are not the reference numbers
and the pre-2018 / 2018 / post-2018 boundaries have no remaining justification.
Decide what Stage 1's number is being compared against before generating it:
"Stage 2 beat Stage 1" on a self-generated dataset with generated fraud labels
is a much weaker claim than matching a published benchmark.
