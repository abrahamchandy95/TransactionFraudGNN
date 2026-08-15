# Scaling to a tier-1 payment network

What this system does at 1e8–1e9 entities, what has to change, and what is
beyond published work. Every number is labelled **measured**, **derived**, or
**projected**, because the difference is the whole value of the document.

---

## 0. The one question that determines the architecture

> **How many distinct cards, merchants and devices, and how many events per
> entity?**

Not "how many vertices." Ask this on the first call; it is a five-minute query
and it selects which of the three designs below applies. Everything else is
downstream of the answer.

The reason it matters, **measured** on the current corpus:

| | count | share of vertices |
|---|---:|---:|
| `Payment_Transaction` | 43,798,919 | **96.66%** |
| all other entities | 1,512,755 | 3.34% |
| **memory-bearing** (Card + Merchant + Device) | **275,774** | **0.609%** |

Vertices here are overwhelmingly *events*, and an event carries no memory row
— message passing routes around the transaction vertex down to direct
entity-to-entity edges. So this corpus is **event-dominated**, and 1e9 vertices
of the same shape would be only ~6.1M memory rows (**derived**: 159 events per
memory row).

A tier-1 network is likely **entity-dominated** instead, and that inverts the
arithmetic. Do not carry the favourable ratio into a room where it may not hold.

---

## 1. Resident cost, per entity

**Measured** against the code (`memory.py` registers seven per-entity buffers;
`neighbors.py` allocates four arrays per store), not against the docstrings,
which were wrong until 2026-08-06:

```
EventMemory        638 B/entity   (dim 128, event 25)
2 neighbor stores  544 B/entity   (16 slots; 16*size + 16 per store)
                 1,182 B/entity
```

**Projected** totals:

| shape | entities | resident |
|---|---:|---:|
| current corpus | 275,774 | 0.31 GiB |
| mid-size issuer | 92,000,000 | 0.10 TiB |
| large issuer | 275,000,000 | **0.30 TiB** |
| global card network | 5,500,000,000 | **5.91 TiB** |

Sharded, with 80 GiB per GPU as the residency test:

| | 8 shards | 64 shards | 256 shards |
|---|---:|---:|---:|
| 275M entities | 37.8 GiB ✅ | 4.7 GiB ✅ | 1.2 GiB ✅ |
| 5.5B entities | 756.8 GiB ❌ | 94.6 GiB ❌ | **23.7 GiB ✅** |

So 275M entities is an 8-GPU problem and 5.5B is a 256-shard problem. Neither is
impossible; both are different systems from the one in this repository.

---

## 2. Why sharding works here: the dependency is per-entity

This is the load-bearing insight and it is worth stating first.

**A TGN's memory dependency is per-entity, not global.** Card A's memory at
event *n* depends only on Card A's earlier events. Card B is irrelevant to it.
The strictly-ordered single stream in this repository is an implementation
choice, not a property of the model — what must be ordered is each entity's own
history.

That makes the system shard cleanly on `hash(card_id)`:

```
  authorization stream (Kafka)                TigerGraph
      5k–50k TPS sustained               graph of record: relational
             │                          context, PII/device topology
             ▼                                     │
   ┌─── hash(card_id) % N ───┐                      │
   ▼          ▼          ▼   ▼                      ▼
 shard0     shard1     ...  shardN  ◄──── static relations, batch-refreshed
 Card + Device memory: disjoint, zero cross-shard coordination
 own ring buffers, own GRU replica
             │
             ▼
    Merchant memory ── the ONE piece of contended state (see below)
```

Device shards with the card because a device is overwhelmingly associated with a
small set of cards; a device spanning shards costs a duplicated row, not a
correctness problem, because its ring buffer is per-shard history.

**Consequence for ingest:** at tier-1 volume you do not batch-export. See
"Transport is the binding constraint, not the GPU".

---

## 3. Transport is the binding constraint, not the GPU

**Measured** (`data/snapshot/export_summary.json`): 2,000,001 rows in 5,106.6 s
end-to-end across the three lockstep queries = **392 txn/s**. Component fits
(`docs/INSTALL_AND_EXPORT.md`, "Export throughput"): ~668 transaction rows/s, ~294 txn/s for event
relations, with a **~3.2 s fixed full scan per page** because `event_seq` has no
index.

**Projected**, one full pass:

| | 1 reader | 256 readers |
|---|---:|---:|
| 1e9-vertex graph (967M events) | 29 days | 0.1 days |
| 160B events (one year, global-network order) | 4,728 days | **18.5 days** |

18.5 days per pass with 256 readers is not a pipeline. Two conclusions:

1. **Backfill** is a parallelized project, not a batch job. It is feasible
   because `event_seq` is **measured** dense and gap-free (1 … 43,798,919), so N
   workers walk disjoint `[lo, hi]` ranges with no coordination. The cursor is
   already `(event_seq, transaction_id)`; only the caller changes. What needs
   care is the pre/post manifest reconciliation in `export/run.py`, which
   currently assumes a single walk.
2. **Steady state is streaming.** TigerGraph stops being the event transport and
   becomes the graph of record. Incremental daily volume is tractable; a full
   re-read is not.

Two fixes, both identified in this repo and neither speculative: an index on
`event_seq` (removes the ~21% fixed-scan share, **not implemented** -- it is a
schema change on a live instance), and range-parallel readers, **implemented**
in `src/tfgnn/stream/parallel_source.py` behind `--readers N` / `make READERS=N`,
default 1. **Risk, unchanged:** the instance has already OOMed once under a
single heavy query, each of the three page queries is a full scan, and N readers
means N concurrent scans; the default is the serial path for that reason and the
flag warns above N=4.

### 3.1 What range-parallel delivery actually costs

Parallel fetch is easy. Parallel fetch that still delivers ONE stream order is
the whole problem, and the obvious design does not survive contact with it.

Give each of N workers a contiguous 1/N of the window and delivery still has to
begin with worker 0's first page: nothing worker 3 fetched can be emitted until
workers 0-2 are drained. With a per-worker buffer of *d* pages the pass takes
`(P - (N-1)d) / r`, so at P = 1,740 pages, N = 4, d = 8 the speedup is **1.4%**.
Getting the full N-fold requires holding `(N-1)/N` of the window in the reorder
buffer -- ~3 GB of `EventPage` on this window. **Ordered delivery, bounded
memory, parallel fetch: pick two.**

The implemented design escapes it by splitting the window into one range per
page rather than one range per worker, and having workers claim ranges in
ascending order with a bounded number outstanding. The claimed-but-undelivered
set is then always a small window sitting at the delivery frontier:

| | serial | `--readers 4` |
|---|---:|---:|
| reorder buffer | 1 page | <= 8 pages, ~26 MB (`2 x readers`) |
| undecoded JSON in flight | 1 page, ~50 MB | 4 pages, ~200 MB |
| REST calls per pass | `3P` | `3P + 1` (one `page_size=1` alignment probe) |
| concurrent server scans | 1 | 4 |

The buffer bound is independent of window size: 17.4M rows and 17.4B rows cost
the same to reorder.

**The check is the deliverable.** Every delivered page asserts its first
`event_seq` is the previous page's last plus one, and that every step inside it
is exactly one. That is two scalar comparisons and one vectorized diff against a
27.6 s page, and it catches every reordering, gap, overlap and duplicate the
design can produce -- including the one that would otherwise truncate a range
silently if `event_seq` ever stopped being unique. `make verify-readers` proves
the equivalence offline, against an in-memory fake that shuffles rows and
jitters latency, with no server involved.

**Still unrehearsed:** nothing here has been executed against the live instance.
`make verify-readers` settles correctness; it does not settle whether this
instance survives N concurrent full scans. Run `make smoke READERS=2` first.

---

## 4. Merchant contention: the real engineering risk

Cards and devices shard perfectly. Merchants do not — they are the hub, they are
power-law distributed (**measured**: one merchant carries 10.5% of all fraud),
and the merchant channel is where the relational signal lives.

Worse, **the merchant channel is already degraded at current scale**: batch 4096
over 3,692 merchants is **1.109 events per merchant per batch**, against the
1.040 of the configuration TGL (VLDB '22) measured as failing to learn. That is
why `StreamBatcher.reschedule` exists. It is a mitigation, not a solution.

Three options, **projected** at batch 4096 and 10k batches/epoch:

| option | per batch | per epoch | what it costs |
|---|---|---|---|
| **(a) replicate hot set, sync cold tail** | gather 2.6 MB | 26.1 GB | staleness bounded by sync period |
| **(b) parameter server** | 2.6 MB + 1 RTT | +5 s pure latency at 0.5 ms RTT | one owner per merchant; a hop on every batch |
| **(c) static merchant memory** | 0 | 0 | merchant dynamics lost entirely |

Whether (a) is available depends entirely on merchant cardinality:

```
      3,692 merchants =  0.00 GiB   replicable per shard
  5,000,000 merchants =  2.97 GiB   replicable per shard
100,000,000 merchants = 59.42 GiB   too big to replicate
```

**Recommendation:** (a) with a hot/cold split. Replicate the head of the
distribution to every shard and parameter-serve the tail — the power law that
makes merchants contended is the same property that makes the hot set small.
DistTGL's static-node-memory idea is (c) and is the fallback if latency budget
forbids the rest.

---

## 5. Where this leaves published work

Be precise here; it is checkable in the room.

- **No published system has trained a memory-based temporal GNN above ~122M
  vertices.** TGL's MAG is the ceiling. DistTGL's largest graph is **16,682
  vertices**. Any 1e9 statement is a projection and must be labelled one.
- **"TGL scales to a billion" means a billion *edges* on 4 GPUs.** Repeating it
  as vertex scale is the most damaging thing that could be said.
- **DistTGL *replicates* the memory table** (k ≥ p copies). It scales throughput
  by multiplying memory, not dividing it — so citing it as the path to a sharded
  5.9 TiB table is backwards. Its traceable speedups vs TGL are 1.24× / 1.91× /
  2.93× on 2 / 4 / 8 GPUs.

So the sharding tier in "Why sharding works here" is **engineering to be
funded**, with a named research risk in "Merchant contention" — not a solved
problem being resold.

---

## 6. What must be measured on the client instance first

1. **Entity cardinality and events-per-entity** (see "The one question that
   determines the architecture"). Selects the design.
2. **Export throughput on their hardware.** Ours is 392 txn/s; theirs sets every
   timeline in "Transport is the binding constraint, not the GPU".
3. **Whether `event_seq` or an equivalent is dense.** Range-parallel backfill
   depends on it.
4. **Label latency distribution.** Ask this early; it constrains the evaluation
   design more than anything else on this list. Ours is **measured** at exactly
   30.0 days for fraud and exactly 120.0 for legitimate — two constants, not
   distributions — and those two numbers set three separate floors:

   | floor | why | ours |
   |---|---|---|
   | training window > 120 days | else a causal fit clock selects **zero** rows | needs ≥ 200-day export |
   | test window > 30 days | else every label-based null degenerates to prevalence and no margin is reportable | 8.9 days failed; 65 needed |
   | evaluation clock ≥ test end + 120 days | else the test set is partially unadjudicated | enforced in `SplitPlan.validate` |

   The middle floor has a trap worth stating: a fit clock that admits *any*
   adjudicated label rather than requiring the **full** horizon lets in every
   fraud (30 days) and no legitimate row (120 days), producing a 100%-positive
   supervised set and a model that predicts fraud everywhere while the loss
   curve looks healthy. `splits.supervised_mask` is the single definition that
   both the model and the reference tree call, precisely so they cannot drift.

   A network with same-day chargebacks has a different problem and a different
   evaluation design — and, notably, none of these three floors.
5. **Authorization latency budget.** See below.

---

## 7. What this system cannot answer today

State these before being asked.

- **Model-side inference latency is measured; end-to-end serving latency is
  not.** The distinction matters and both halves should be quoted together.

  **Measured**, `FusedFraudModel.forward` with the entity state already in hand,
  no gradient, one CPU (4 threads), fanout 16 per relation:

  | batch | median | p99 | throughput |
  |---:|---:|---:|---:|
  | 1 | **0.86 ms** | 1.04 ms | 1,163/s |
  | 32 | 3.16 ms | 3.78 ms | 10,122/s |
  | 4096 | 163 ms | 168 ms | 25,074/s |

  Against a 100 ms authorization budget the scoring step is not the risk.

  **Unmeasured, and this is the risk:** fetching that state. `gsql/serve/
  temporal_context.gsql` compiles and has **zero Python callers**. Its cost is
  O(anchor degree) against an unindexed `event_seq` with a power-law merchant
  distribution. A production path would not use it — it would read a resident
  memory table — but that service does not exist either (next bullet). Quote
  the 0.86 ms only alongside the sentence that it excludes state retrieval.
- **Serving has no memory-maintenance service.** The checkpoint now carries both
  the memory table and the neighbor ring buffers (`StreamBatcher.state_dict`),
  so warm start is *possible*; nothing operates it. That is the central serving
  work item.
- **The corpus is synthetic.** No absolute detection rate here transfers; the
  transferable claim is the margin over a reference model on identical inputs,
  not the AUC-PR.

  The earlier and stronger version of this bullet — "its strongest signal is a
  generator artifact, a zero-parameter device fan-out counter reaching 100%
  precision (96/96) at threshold ≥ 5" — was true of the corpus at prevalence
  **0.12566%** and has since been **fixed at the source**: the corpus was
  regenerated so device fan-out no longer predicts fraud. **Measured** on the
  regenerated corpus (prevalence **0.10433%**, 313 fraud in 300,001 test rows):

  | | AUC-PR | ROC-AUC | verdict |
  |---|---:|---:|---|
  | device fan-out, old corpus | 0.3083 | 0.608 | near-deterministic signature |
  | device fan-out, regenerated | **0.00096** | **0.414** | below prevalence — dead |

  Identify the two corpora by **prevalence**, never by the `--start-after-seq` /
  `--stop-after-seq` bounds: both were exported with the same flags.

  Every other null is dead on that window too (all five at or below prevalence),
  which is why `train/tabular.py` exists — see "The comparison that replaced
  the null baselines".

- **Absolute numbers are dominated by one column.** The `amount`-drop control
  takes the model from 0.5685 to 0.0763 (13% retained) and the reference tree
  from 0.1771 to 0.0020 (1%). Both collapse, so this is a property of the data
  rather than of the architecture — but it means the AUC-PR would not survive
  transplanting to a corpus without that structure. Note the *ratio* between
  model and tree widens from 3.2x to 38x without `amount`, which is the part
  that argues for the architecture.
- **The whole-graph point-in-time verifier OOMs** at 43.8M vertices, and exports
  currently run `--skip-gates`. The leak evidence that exists is code-execution
  audit plus a positive control on a 300k-row window — real, but not a
  whole-graph proof.
- **Which number to quote:** read [`RESULTS.md`](RESULTS.md), "Amendments",
  first — it records what later runs changed about how to read the rest of that file. The
  quotable claim is no longer an AUC-PR on its own but the **paired margin over
  the reference model**, because on a test window shorter than the 30-day
  confirmation delay every null baseline degenerates and a bare AUC-PR is
  uncompared. See "The comparison that replaced the null baselines".

---

## 7.1 The comparison that replaced the null baselines

**Measured** on the regenerated corpus, 2 seeds, test window 8.9 days:

| | AUC-PR | recall @ 0.1% FPR | precision @ 1k |
|---|---:|---:|---:|
| `fused` (memory + R-GCN) | **0.5685** ± 0.0158 | 0.735 | 23.8% |
| `hgb_event_features` (gradient-boosted trees, same 33 columns) | 0.1771 | 0.232 | 9.1% |
| every null baseline | ≤ 0.00104 | — | — |

Paired bootstrap on identical test rows: `[+0.3228, +0.4392]` and
`[+0.3392, +0.4721]`. Both exclude zero.

Two caveats that travel with those numbers and must not be dropped:

1. **Two seeds is one degree of freedom.** The ± is not a variance estimate.
2. **`causal_train_supervision` was false.** Training labels were taken as-of
   the corpus end rather than as-of the end of the training window, because the
   27.5-day training window is shorter than the 120-day outcome horizon — so no
   row qualified under a causal clock. No test-period label reached training, so
   the score is not contaminated, but no live system could have fitted this
   model at that cutoff.

Both are addressed by the 397-day re-run (5 seeds, `--supervision causal`,
~119 supervised training days, ~65-day test window). **Expect the margin to
narrow**: the stricter label clock roughly halves the labelled data available
to both arms. Replace this table when that run lands; do not quote both.
