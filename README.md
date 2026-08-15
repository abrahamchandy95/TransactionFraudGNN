# TransactionFraud_GNN — stopping a payment before it completes

One supervised graph neural network reads a payment authorization and returns a
fraud logit. It fuses a **TGN memory** over the per-entity event stream with a
typed **R-GCN** over each transaction's temporal neighborhood, and it is trained
on the fraud label directly. The scoring moment is the authorization *request* —
before the response exists — so the model can decline it.

The data is real and already resident: **43,798,919 transactions over three
calendar years** in a live TigerGraph 4.2 instance under graph
`TransactionFraud_GNN`. This repository holds the GSQL boundary, the export
client, the dataset build, the model, and the training loop.

---

## Read this first

**[`docs/SCALING.md`](docs/SCALING.md)** — what happens at 1e8–1e9 entities:
the sharding design, the merchant-contention options costed out, the transport
wall, and what is beyond published work. Read it before any conversation about
scale. **[`docs/STREAMING.md`](docs/STREAMING.md)** — how the pipeline scales
today: batched API paging, bounded state, node identity, and why the
neighborhood needs no per-batch sampling call. **[`docs/INSTALL_AND_EXPORT.md`](docs/INSTALL_AND_EXPORT.md)** — the live
install and the measured cost of the instance.

**[`docs/CORPUS_PROFILE.md`](docs/CORPUS_PROFILE.md)** — every number measured off
the live instance. It is the input to every design decision below, and three of
its findings change what a correct pipeline looks like:

1. **`fraud_label` is populated on 5,014,402 rows whose label is not yet known.**
   The schema's `-1` "unknown" default was never used by the loader, so
   `fraud_label` alone asserts "legitimate" on 11.4% of the corpus using evidence
   that does not exist yet. `label_known` is the only correct filter.
2. **Label latency is a perfect label proxy.** Every legitimate row is
   adjudicated at *exactly* 120.0 days; every fraudulent row strictly before 90.
   `label_available_*` therefore separates the classes with certainty and is
   refused as a feature in `src/tfgnn/contract.py`.
3. **Party-level shared-identity rings carry no signal** (0.99×–1.14× the base
   rate). The relational signal lives in the **event** relations: 27 merchants
   are the common point of purchase for over 100 distinct compromised cards each,
   one for 1,809. That is a merchant-breach pattern, and it is the only genuinely
   two-hop signal in the data.

---

## The model in one page

```
for each batch of transactions, in non-decreasing event order:

  1. READ   memory for the batch's Card / Merchant / Device endpoints,
            with each entity's PENDING message applied  (this is the gradient path)
  2. SAMPLE each seed's typed neighborhood, every edge STRICTLY earlier
  3. R-GCN  HeteroConv over those neighbors — whose node features ARE their memory
  4. HEAD   logit = MLP([row features, memory slots + masks, relational slots])
  5. COMMIT flush pending messages into state, store this batch's messages
```

**Memory nodes are `Card`, `Merchant`, `Device`** — chosen from measurement, not
analogy. 93.7% of compromised cards carry two or more frauds and 93.2% complete
their entire run inside seven days; merchants and devices concentrate fraud at
>10× base rate. `IP_Address` is excluded: 850,306 IPs would be 75% of the memory
table to buy the weakest measured channel.

**One conv layer, not two.** The two-hop path `card → merchant → other
compromised cards` is traversed in one hop, because the merchant's *memory*
already aggregates every card that transacted there. The second hop happened in
event time rather than in message-passing depth — which is TGN's own finding that
memory substitutes for depth.

**The fusion point is step 3:** the R-GCN's node input is the memory vector.
Setting `relational_reads_memory=False` swaps it for a per-type embedding, which
isolates structure from state and is one of the ablation cells.

### Ablations are configuration, not code paths

`use_event_features`, `use_memory`, `use_relational` are floats in `{0.0, 1.0}` multiplied
into the head input. Every arm runs the identical forward pass, so no arm can
differ from another by an accidental code difference.

### The baselines that matter

`src/tfgnn/train/baselines.py` implements a decayed recency counter, TGB's
moving-average persistence, EdgeBank memorization and a label-free device
fan-out counter, all strictly causal under the label-availability clock.

**A null only counts as a competitor if it carries ranking information.** A
constant scorer's average precision is exactly the prevalence, so a null scoring
at or below prevalence makes `model − null` an identity rather than a
comparison. `baselines.is_uninformative` enforces that, and when no null clears
the bar the runner prints a refusal and emits no delta at all. This is not
hypothetical: on a test window shorter than the corpus's 30-day confirmation
delay, every label-based null degenerates, and a run has already been observed
where all five landed at or below prevalence.

### The reference model

Because the nulls above *can* all degenerate, they are not sufficient on their
own. `src/tfgnn/train/tabular.py` fits a `HistGradientBoostingClassifier` on the
same encoder columns, the same causal split and the same label clock, reported
as `reference_models.hgb_event_features`.

**This supersedes an earlier claim in this file that a tabular baseline was
deliberately absent because the nulls were "harder to beat".** That premise was
measured and found wrong — see the header of `baselines.py`. The tree is not an
arm, never receives a GNN embedding, and never competes for the checkpoint; it
exists to answer the one question the nulls cannot: how much do the temporal
memory and the R-GCN add over the same columns with no graph and no sequence?

**If the fused model does not clear the tree on AUC-PR with a paired interval
excluding zero, the graph added nothing.** Given that 93.2% of card fraud
completes within seven days, and given TGB's finding that a moving average beats
TGN by 15–35 NDCG points on node-level tasks, that is the outcome the literature
predicts. The pipeline is built to detect it rather than to avoid it.

---

## Correctness, and where it lives

Temporal correctness is **structural** here, not a predicate someone can forget:

| guarantee | what enforces it |
|---|---|
| a transaction cannot enter the state that scores it | `EventMemory` stores a message at commit and consumes it at the *next* batch touching that node |
| no future edge enters a neighborhood | `TemporalNeighborStore.sample` compares each slot's own stored `ts_ms` — a strict `<` (`TimedCSR.sample_last` does the same on the materializing path) |
| batches never run out of order | `StreamGuard.check` raises on batch *N* starting before batch *N−1* ended. Note the manifest's `stream_seam_violations: 0` is a *consequence* of the run completing, not an independent check — the enforcement is the exception |
| an equal-millisecond group is never split across batches | `splits.batch_boundaries` extends each batch to the end of its group |
| immature labels never reach the loss | the mask in `stream_run._step`, plus the `supervised_rows == 0` raise. `splits.supervised_mask` is the shared definition, used by `train/tabular.py` so the reference model and the GNN cannot disagree about which labels were knowable. **On a windowed export the per-row as-of cutoff is disabled** (`labels_pre_filtered`) and only the server-side clock applies — every run records `causal_train_supervision` so this is visible in the artifact rather than only here |
| refused columns never reach a tensor | `contract.assert_no_forbidden`, called by every tensor-building path |

Two of these fix defects that were live in the previous pipeline and produced
good-looking numbers rather than errors: ordering was asserted only *within* a
batch, and warm-up rows were silently dropped and simultaneously miscounted.

### PyG is not used for memory or temporal sampling, on evidence

- `TGNMemory._compute_msg` feeds an **unclamped** `t - last_update` into
  `Linear(1,d)` then `.cos()`, which *wraps* rather than saturating. Reproduced:
  it accepts `-90.0`.
- `LastAggregator` **fabricates messages for nodes that have none**
  (`scatter_argmax` over an empty group returns a valid index), and the result is
  written back unconditionally, clobbering quiet entities.
- It is **O(num_nodes) per step** regardless of batch size, with a
  `num_nodes`-entry Python dict indexed via `.tolist()`. Measured 11.9× slower on
  MPS than CPU.
- `NeighborLoader(time_attr=...)`'s cutoff is **`<=`, inclusive** — the seed's own
  authorization would enter its own neighborhood. It also requires `pyg_lib`,
  which is absent here.

`src/tfgnn/model/memory.py` and `src/tfgnn/data/build.py` are the same
mathematics without those four. PyG is still used for `HeteroConv` and
`TransformerConv`, which are sound.

---
## Running it

Training is one command. It streams the selected window straight from
TigerGraph — so it needs `.env` and a reachable instance — and writes no local
dataset. It picks CUDA automatically on a machine that has it:

```bash
make
```

That is the `fused` arm over the selected window, its ablation control, the
text summary and the charts — one command, and everything lands in
`artifacts/train/`:

| file | what it is |
|---|---|
| `run.log` | the full console output, including the lines that never reach the JSON |
| `metrics_fused_h1l1.json` | the headline run, both seeds |
| `metrics_fused_h1l1_no_amount.json` | the ablation control |
| `report.png`, `report_*.png` | one chart per run — headline **and** control |
| `fused_h1l1.s*.pt` | one checkpoint per seed |

**On which number it produces, read [`docs/RESULTS.md`](docs/RESULTS.md)
first** — start with "Amendments", which records what later runs changed about
how to read the rest of that file. The comparison that bounds the claim is
`test AUC-PR vs hgb_event_features`, not the margin over a null. The rest:

```bash
make help
```

`make smoke` is a 30,001-row live-stream wiring check; `make check` verifies
the interpreter, CUDA and TigerGraph auth without paging; `make train` is
training with no summary or charts; `make results` and `make report` re-read
artifacts that already exist. Anything else goes through variables rather than
new targets — `make ARM=event_relational SEEDS=0,1,2`,
`make ARGS="--hops 2 --layers 2"`.

The steps below are the ones `make` does *not* do, because they need `.env` and
a reachable instance. Nothing pip-installs this project; entry points need
`PYTHONPATH=src`.

`.env` names `GRAPHNAME=TransactionFraud_GNN`. `Settings` refuses to start on
the old `TF_GNN` name, with that message.

Report what is and is not installed:

```bash
PYTHONPATH=src .venv/bin/python -m tfgnn.tigergraph.install --check
```

Create and install the query set (the first live compile):

```bash
PYTHONPATH=src .venv/bin/python -m tfgnn.tigergraph.install
```

Re-measure the corpus:

```bash
PYTHONPATH=src .venv/bin/python -m tfgnn.tigergraph.probe
```

Export one consistent snapshot (pause writes first):

```bash
PYTHONPATH=src .venv/bin/python -m tfgnn.export.run --cutoff-seq 38779423 --labels-as-of-seq 43798919 --labels-as-of-ts-ms 1735689593000 --out data/snapshot
```

---

## Status

| | |
|---|---|
| GSQL schema | applied; 12 vertex types, 16 forward + 16 reverse edges, 43.8M transactions loaded |
| GSQL queries | **33 of 33 installed and compiled**, instance in sync with the repo registry — [`docs/CORPUS_PROFILE.md`](docs/CORPUS_PROFILE.md), "Query-surface status" |
| corpus profile | **measured** — [`docs/CORPUS_PROFILE.md`](docs/CORPUS_PROFILE.md) |
| hard gates | run: 43 gates, **3 violated**, all understood — [`docs/INSTALL_AND_EXPORT.md`](docs/INSTALL_AND_EXPORT.md), "Hard gates: three real failures" |
| export client | **run against the instance**; a 30,001-event pilot exported and reconciled |
| dataset build | **run on real exported data** |
| model | **trains end to end on real data**; all six ablation arms execute |
| training run | pilot only. **No result in this repository is a real measurement of this model yet** — the pilot's test window holds 56 fraud, which is noise. |

Remaining blockers, in order:

1. **A full export is ~48 hours.** Measured: ~668 transactions/s and ~294/s for
   event relations, with a ~3.2 s full-scan cost per page because `event_seq`
   has no index. Three fixes are identified (index, range-parallel, export less)
   and none is done. See [`docs/INSTALL_AND_EXPORT.md`](docs/INSTALL_AND_EXPORT.md),
   "Export throughput".
2. **`tfgnn_validate_point_in_time_topology` OOMs the instance** at 43.8M
   transactions (`System Memory in Critical state`). It needs to page. It is a
   validation query, not an export dependency.
3. **2,174 of 3,692 merchants have no operating Party**, so
   `tfgnn_validate_graph`'s operator gate fails as loaded. Inert for this model —
   that relation is ablation-only — but it blocks any future use of it.
