# Streaming, scale, and induction

The pipeline does not download the graph. It pages the event stream over the API
and holds bounded state. This document says exactly what is bounded, what is
not, and why one part of the reference pattern is deliberately *not* copied.

---

## 1. What is resident, and what it costs

| | at 275,774 entities | grows with |
|---|---:|---|
| memory table (`memory_dim=128`) | 162 MB | entities |
| neighbour buffers (2 stores × 16 slots) | 150 MB | entities |
| one page of events | ~10k rows | page size |
| **total** | **~320 MB** | **not the stream** |

A 2M-event stream and a 2-billion-event stream cost the same to iterate. The
previous design materialised the corpus to Parquet and built a `TimedCSR` over
every edge — O(events) before the first batch could run.

**What is not bounded is time.** A TGN's memory at event *n* depends on event
*n−1*, so every event must be visited in order and an epoch is linear in stream
length. That is a property of the model, not the transport, and no sampling
architecture removes it. Separating "visited in order" from "downloaded first"
is the fix; pretending the first constraint goes away would not be.

---

## 2. Lockstep paging — no new GSQL required

The export surface is normalised on purpose: `tfgnn_export_transactions_page`
carries row features, `tfgnn_export_event_relations_page` carries endpoints,
`tfgnn_export_labels_page` carries supervision. All three take the **same**
`(after_event_seq, after_transaction_id)` cursor, order by the same keys, and
advance by *transaction*.

So page *k* of one covers exactly the transactions of page *k* of the others,
and the join is **positional** rather than a hash join over the corpus. Three
REST calls per page, no new query, no join table, no global id map.

`RemoteStreamSource` does this. `CachedStreamSource` replays Parquet written by a
previous pass, for epochs 2..N. **The cache is an optimisation, not the
architecture** — and at serving time there is no cache at all: one authorization
is one `tfgnn_get_temporal_context` call.

---

## 3. The neighbourhood needs no sampling call

This is the part that differs from `MulePatternLearner`, and it is worth stating
plainly because it removes a whole tier.

That project's `TigerGraphHeteroSampler` calls `sample_khop_neighborhood` once
per mini-batch. That is exactly right *when the graph structure is independent of
the event being scored* — shared devices across parties, entity-resolution rings,
account ownership.

Our message-passing relations are `card↔merchant` and `card↔device`, and **those
edges are the events**. A payment is simultaneously the thing being scored, the
thing that updates memory, and the edge joining a card to a merchant. Fetching
them per batch would re-download over REST the edges the stream just delivered.

Measured cost of doing it the other way: ~10,700 batches/epoch × ~30 s per
sampling call ≈ **89 hours per epoch of pure network time**. That is the same
wall this project already hit once — `tgn_window_neighbors` measured ~28.4M edge
visits per batch, 21–72 days per epoch — and retired.

Instead `TemporalNeighborStore` accumulates neighbours from the stream as it
flows: one O(1) insert per event, bounded ring buffer per entity.

The remote-sampling path stays available for the static PII relations, where it
genuinely is the right tool. Those measure 0.99×–1.14× lift
(`CORPUS_PROFILE.md` §3.4), so they are off by default.

---

## 4. What `LastNeighborLoader` gets wrong

PyG holds exactly two tensors, `neighbors` and `e_id`, both `[num_nodes, size]`,
and evicts by `e_id.topk`. **There is no per-slot timestamp.** It can answer
"the last `size` inserted" but not "neighbours strictly before *t*".

Every slot here carries its own `ts_ms`. Verified: with slots at t ∈ {10,20,30,
40,50} and a cutoff of 35, `sample` returns 20 and 30 and excludes 40 and 50.
The strict `<` is a comparison on stored data rather than an assumption about
insertion order.

The same applies to `NeighborLoader(time_attr=...)`, whose cutoff is **`<=`,
inclusive** (verified against 2.8.0) — it would admit the seed's own
authorization into its own neighbourhood, which is fatal for a model whose job is
to decide that authorization before it completes. It also requires `pyg_lib`,
absent here.

---

## 5. Induction

Three properties, each structural rather than a convention:

1. **No per-node learnable embeddings.** `type_embedding` is per *type*, not per
   node. A card unseen in training has no parameter to be missing.
2. **Entities are dense-indexed, events are not.** The one materialised table is
   external-id → dense index, O(entities) = 275,774 rows, fetched once from the
   node pages. Nothing is O(events).
3. **A never-seen entity is valid and empty, not stale.** Verified: sampling an
   entity that has never appeared returns zero edges; it works immediately on
   first appearance with no re-indexing and no table growth.

The `allow_val` / `allow_test` gating in the reference project has a direct
analogue here, but it is enforced by *time* rather than by a flag: the strict `<`
cutoff means a seed can never see an event later than itself, so a validation
seed cannot reach test-period structure. `gsql/README.md` is explicit that no
split flag is stored on a vertex.

---

## 6. Two defects this found

Both were caught by running, and both would have silently corrupted a result.

**Pages arrive shuffled.** `gsql/README.md` warns: *"Accumulator merge order and
parallel file output are not guaranteed. Callers must sort every page by its
documented stable keys."* The pager did not, so the exported Parquet was **not in
stream order** — verified directly on the file. A TGN consuming that is training
on a shuffled stream. The seam tripwire caught it (`batch 10 starts at event_seq
38749423, but the previous batch ended at 38759420`), which is precisely what it
exists for. `Query.sort_keys` now declares the keys per query and `sort_page`
applies them before anything is buffered, written, or yielded.

**The null baselines were accidentally omniscient.** The streaming path fed them
`event_time + 1 ms` as the label-availability clock instead of the real one, so a
recency counter learned a card was bad one millisecond after its fraud rather
than 31–90 days later. It scored **AUC-PR 0.7355** against a true **0.0125**.
That direction of error is the dangerous one: it makes the *baseline* look strong
and the model look worthless, so it would have been read as a negative result
rather than as a bug. `Batch` now carries `label_available_ts_ms`, and the
streaming and materialising paths agree to three decimals (0.0125 / 0.0124).

---

## 7. Running it

Stream straight from the instance, caching as it goes:

```bash
PYTHONPATH=src .venv/bin/python -m tfgnn.train.stream_run --source remote --cutoff-seq 38779423 --start-after-seq 36779423 --stop-after-seq 38779423 --labels-as-of-seq 43798919 --labels-as-of-ts-ms 1735689593000 --cache data/cache --epochs 3
```

Replay a cache (epochs 2..N, and for iterating offline):

```bash
PYTHONPATH=src .venv/bin/python -m tfgnn.train.stream_run --source cached --snapshot data/snapshot --arm fused --epochs 3
```

Both go through the identical `StreamSource` interface, so the training code
cannot tell them apart and a cached run is a faithful rehearsal of a remote one.
