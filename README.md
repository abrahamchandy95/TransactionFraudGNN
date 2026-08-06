# TF_GNN — stopping a payment before it completes

One supervised graph neural network reads a payment authorization and returns a
fraud logit. It fuses a **TGN memory** over the per-entity event stream with a
typed **R-GCN** over each transaction's temporal neighbourhood, and it is trained
on the fraud label directly. The scoring moment is the authorization *request* —
before the response exists — so the model can decline it.

The data is real and already resident: **43,798,919 transactions over three
calendar years** in a live TigerGraph 4.2 instance under graph
`TransactionFraud_GNN`. This repository holds the GSQL boundary, the export
client, the dataset build, the model, and the training loop.

---

## Read this first

**[`docs/STREAMING.md`](docs/STREAMING.md)** — how the pipeline scales: batched
API paging, bounded state, and why the neighbourhood needs no per-batch sampling
call. **[`docs/INSTALL_AND_EXPORT.md`](docs/INSTALL_AND_EXPORT.md)** — the live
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
  2. SAMPLE each seed's typed neighbourhood, every edge STRICTLY earlier
  3. R-GCN  HeteroConv over those neighbours — whose node features ARE their memory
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

`use_raw`, `use_memory`, `use_relational` are floats in `{0.0, 1.0}` multiplied
into the head input. Every arm runs the identical forward pass, so no arm can
differ from another by an accidental code difference.

### The baselines that matter

There is no XGBoost in this repository and no tabular baseline — a deliberate
project decision. What replaces it is harder to beat and needs no training:
`src/tfgnn/train/baselines.py` implements a decayed recency counter, TGB's
moving-average persistence, and EdgeBank memorisation, all strictly causal under
the label-availability clock.

**If the fused model does not clear all three on AUC-PR with a non-overlapping
paired interval *and* on recall@0.1%FPR, the graph added nothing.** Given that
93.2% of card fraud completes within seven days, and given TGB's finding that a
moving average beats TGN by 15–35 NDCG points on node-level tasks, that is the
outcome the literature predicts. The pipeline is built to detect it rather than
to avoid it.

---

## Correctness, and where it lives

Temporal correctness is **structural** here, not a predicate someone can forget:

| guarantee | what enforces it |
|---|---|
| a transaction cannot enter the state that scores it | `EventMemory` stores a message at commit and consumes it at the *next* batch touching that node |
| no future edge enters a neighbourhood | `TimedCSR.sample_last` uses `searchsorted(..., side="left")` — a strict `<` |
| batches never run out of order | `StreamGuard.check` compares batch *N* to batch *N−1*, not just within the batch |
| an equal-millisecond group is never split across batches | `splits.batch_boundaries` extends each batch to the end of its group |
| immature labels never reach the loss | `splits.supervised_mask` requires `label_known` **and** availability by the as-of clock |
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
  authorization would enter its own neighbourhood. It also requires `pyg_lib`,
  which is absent here.

`src/tfgnn/model/memory.py` and `src/tfgnn/data/build.py` are the same
mathematics without those four. PyG is still used for `HeteroConv` and
`TransformerConv`, which are sound.

---

## Layout

```
src/tfgnn/
  contract.py            every column, relation and refusal — one edit per schema change
  settings.py            .env-backed connection config, pinned to the one graph
  config.py              project paths, YAML loading
  tigergraph/
    client.py            tokens, timeouts, detached polling, GSQL
    queries.py           the 29 installed queries: names, params, roles, cursors
    install.py           create + install the query set; --check reports drift
    gatecheck.py         enforces the *_MUST_BE_ZERO naming convention structurally
    probe.py             the corpus profiler that produced CORPUS_PROFILE.md
  export/
    pager.py             keyset pagination -> Parquet, resumable, monotonicity-checked
    run.py               the documented export workflow, gates and manifests included
  data/
    ids.py               per-batch global<->local id mapping, as tensors
    splits.py            calendar windows, label maturity, equal-ms batch boundaries
    load.py              Parquet -> stream; encoders fitted on the train window only
    build.py             materialising path: whole-window CSR (fixtures, small runs)
  stream/                THE SCALABLE PATH -- see docs/STREAMING.md
    source.py            lockstep API paging; O(page_size) resident, never a download
    neighbors.py         bounded per-entity ring buffer with PER-SLOT timestamps
    batching.py          EventPage -> Batch, no global materialisation
  model/
    time_encoder.py      one shared, bounded, log-compressed time encoding
    memory.py            EventMemory — TGN memory without PyG's four defects
    relational.py        HeteroConv/TransformerConv, root_weight=False
    fused.py             the one model, with gated ablations
  train/
    loop.py              ordered pass, seam tripwire, run manifest
    stream_run.py        entry point for the streaming path (remote or cached)
    run.py               entry point for the materialising path
    metrics.py           AUC-PR with bootstrap CI, paired delta, recall@FPR, precision@k
    baselines.py         recency / persistence / EdgeBank null baselines
```

The eight-arm XGBoost era is preserved at [`docs/legacy/`](docs/legacy/). Its
results are real and are **not** results for the model described here.

---

## Running it

Training is one command. It reads the exported Parquet snapshot only — no
TigerGraph connection, no `.env`, no network — and picks CUDA automatically on
a machine that has it:

```bash
make
```

That is `--source cached --snapshot data/snapshot --arm fused --seeds 0,1`,
which is exactly the run behind the published 0.8532 ± 0.0054. The rest:

```bash
make help
```

`make smoke` is a 30,001-row wiring check on `data/pilot` that finishes in
seconds; `make check` is an offline preflight; `make control` re-runs with
`amount` dropped, which must collapse the score; `make results` summarises the
metrics JSON. Anything else goes through variables rather than new targets —
`make ARM=raw_relational SEEDS=0,1,2`, `make ARGS="--hops 2 --layers 2"`.

The steps below are the ones `make` does *not* do, because they need `.env` and
a reachable instance. Nothing pip-installs this project; entry points need
`PYTHONPATH=src`.

**`.env` currently names the deleted graph `TF_GNN` and must be changed to
`TransactionFraud_GNN`.** `Settings` refuses to start otherwise, with that
message.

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
| GSQL queries | **29 of 29 installed and compiled**, after three GSQL fixes — [`docs/INSTALL_AND_EXPORT.md`](docs/INSTALL_AND_EXPORT.md) §1 |
| corpus profile | **measured** — [`docs/CORPUS_PROFILE.md`](docs/CORPUS_PROFILE.md) |
| hard gates | run: 43 gates, **3 violated**, all understood — §2 of the same doc |
| export client | **run against the instance**; a 30,001-event pilot exported and reconciled |
| dataset build | **run on real exported data** |
| model | **trains end to end on real data**; all six ablation arms execute |
| training run | pilot only. **No result in this repository is a real measurement of this model yet** — the pilot's test window holds 56 fraud, which is noise. |

Remaining blockers, in order:

1. **A full export is ~48 hours.** Measured: ~668 transactions/s and ~294/s for
   event relations, with a ~3.2 s full-scan cost per page because `event_seq`
   has no index. Three fixes are identified (index, range-parallel, export less)
   and none is done. See §3.
2. **`tfgnn_validate_point_in_time_topology` OOMs the instance** at 43.8M
   transactions (`System Memory in Critical state`). It needs to page. It is a
   validation query, not an export dependency.
3. **2,174 of 3,692 merchants have no operating Party**, so
   `tfgnn_validate_graph`'s operator gate fails as loaded. Inert for this model —
   that relation is ablation-only — but it blocks any future use of it.
