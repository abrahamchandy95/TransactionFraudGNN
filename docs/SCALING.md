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
EventMemory        638 B/entity   (dim 128, raw 25)
2 neighbor stores  544 B/entity   (16 slots; 16*size + 16 per store)
                 1,182 B/entity
```

**Projected** totals:

| shape | entities | resident |
|---|---:|---:|
| current corpus | 275,774 | 0.31 GiB |
| mid-size issuer | 92,000,000 | 0.10 TiB |
| JPMC-scale issuer | 275,000,000 | **0.30 TiB** |
| Mastercard-scale | 5,500,000,000 | **5.91 TiB** |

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
    Merchant memory ── the ONE piece of contended state (§4)
```

Device shards with the card because a device is overwhelmingly associated with a
small set of cards; a device spanning shards costs a duplicated row, not a
correctness problem, because its ring buffer is per-shard history.

**Consequence for ingest:** at tier-1 volume you do not batch-export. See §3.

---

## 3. Transport is the binding constraint, not the GPU

**Measured** (`data/snapshot/export_summary.json`): 2,000,001 rows in 5,106.6 s
end-to-end across the three lockstep queries = **392 txn/s**. Component fits
(`docs/INSTALL_AND_EXPORT.md` §3): ~668 transaction rows/s, ~294 txn/s for event
relations, with a **~3.2 s fixed full scan per page** because `event_seq` has no
index.

**Projected**, one full pass:

| | 1 reader | 256 readers |
|---|---:|---:|
| 1e9-vertex graph (967M events) | 29 days | 0.1 days |
| 160B events (one year, Mastercard order) | 4,728 days | **18.5 days** |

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

Two unimplemented fixes, both identified in this repo and neither speculative:
an index on `event_seq` (removes the ~21% fixed-scan share), and range-parallel
readers. **Risk:** the instance has already OOMed once under a single heavy
query, so parallel workers need per-query memory limits and a rehearsal at the
intended N before anyone demos it.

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

So the sharding tier in §2 is **engineering to be funded**, with a named
research risk in §4 — not a solved problem being resold.

---

## 6. What must be measured on the client instance first

1. **Entity cardinality and events-per-entity** (§0). Selects the design.
2. **Export throughput on their hardware.** Ours is 392 txn/s; theirs sets every
   timeline in §3.
3. **Whether `event_seq` or an equivalent is dense.** Range-parallel backfill
   depends on it.
4. **Label latency distribution.** Ours is **measured** at exactly 30.0 days for
   fraud and exactly 120.0 for legitimate, which is what makes the honest causal
   bracket `[0.127, 0.655]` and makes a 7.4-day test protocol undeployable by
   this project's own admission. A network with same-day chargebacks has a
   different problem and a different evaluation design.
5. **Authorization latency budget.** See below.

---

## 7. What this system cannot answer today

State these before being asked.

- **Inference latency is unmeasured.** `gsql/serve/temporal_context.gsql`
  compiles and has **zero Python callers**. It has never been benchmarked, and
  its cost is O(anchor degree) against an unindexed `event_seq` with a
  power-law merchant distribution. Against a 100 ms budget this is scoped work
  with a named risk, not delivered work.
- **Serving has no memory-maintenance service.** The checkpoint now carries both
  the memory table and the neighbor ring buffers (`StreamBatcher.state_dict`),
  so warm start is *possible*; nothing operates it. That is the central serving
  work item.
- **The corpus is synthetic**, and its strongest signal is a generator artifact
  — a zero-parameter device fan-out counter reaches 100% precision (96/96) at
  threshold ≥ 5. No detection rate here transfers.
- **The whole-graph point-in-time verifier OOMs** at 43.8M vertices, and exports
  currently run `--skip-gates`. The leak evidence that exists is code-execution
  audit plus a positive control on a 300k-row window — real, but not a
  whole-graph proof.
- **Which number to quote:** see the box at the top of
  [`RESULTS.md`](RESULTS.md). 0.4279 is audited; 0.8532 is not.
