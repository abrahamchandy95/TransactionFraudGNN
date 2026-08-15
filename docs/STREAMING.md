# Streaming, scale, and induction

The pipeline does not download the graph. It pages the event stream over the API
and holds bounded state. This document says exactly what is bounded, what is
not, and why one part of the reference pattern is deliberately *not* copied.

---

## 1. What is resident, and what it costs

| | at 275,774 entities | grows with |
|---|---:|---|
| memory table (`memory_dim=128`) | 162 MB | entities |
| neighbor buffers (2 stores × 16 slots) | 150 MB | entities |
| one page of events | ~10k rows | page size |
| **total** | **~320 MB** | **not the stream** |

A 2M-event stream and a 2-billion-event stream cost the same to iterate. The
previous design materialized the corpus to Parquet and built a `TimedCSR` over
every edge — O(events) before the first batch could run.

**What is not bounded is time.** A TGN's memory at event *n* depends on event
*n−1*, so every event must be visited in order and an epoch is linear in stream
length. That is a property of the model, not the transport, and no sampling
architecture removes it. Separating "visited in order" from "downloaded first"
is the fix; pretending the first constraint goes away would not be.

---

## 2. Lockstep paging — no new GSQL required

The export surface is normalized on purpose: `tfgnn_export_transactions_page`
carries row features, `tfgnn_export_event_relations_page` carries endpoints,
`tfgnn_export_labels_page` carries supervision. All three take the **same**
`(after_event_seq, after_transaction_id)` cursor, order by the same keys, and
advance by *transaction*.

So page *k* of one covers exactly the transactions of page *k* of the others,
and the join is **positional** rather than a hash join over the corpus. Three
REST calls per page, no new query, no join table, no global id map.

`RemoteStreamSource` does this. `CachedStreamSource` replays Parquet written by a
previous pass, for epochs 2..N. **The cache is an optimization, not the
architecture** — and at serving time there is no cache at all: one authorization
is one `tfgnn_get_temporal_context` call.

---

## 3. The neighborhood needs no sampling call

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

Instead `TemporalNeighborStore` accumulates neighbors from the stream as it
flows: one O(1) insert per event, bounded ring buffer per entity.

The remote-sampling path stays available for the static PII relations, where it
genuinely is the right tool. Those measure 0.99×–1.14× lift
(`CORPUS_PROFILE.md`, "Party-level shared-identity rings carry essentially
nothing"), so they are off by default.

---

## 4. What `LastNeighborLoader` gets wrong

PyG holds exactly two tensors, `neighbors` and `e_id`, both `[num_nodes, size]`,
and evicts by `e_id.topk`. **There is no per-slot timestamp.** It can answer
"the last `size` inserted" but not "neighbors strictly before *t*".

Every slot here carries its own `ts_ms`. Verified: with slots at t ∈ {10,20,30,
40,50} and a cutoff of 35, `sample` returns 20 and 30 and excludes 40 and 50.
The strict `<` is a comparison on stored data rather than an assumption about
insertion order.

The same applies to `NeighborLoader(time_attr=...)`, whose cutoff is **`<=`,
inclusive** (verified against 2.8.0) — it would admit the seed's own
authorization into its own neighborhood, which is fatal for a model whose job is
to decide that authorization before it completes. It also requires `pyg_lib`,
absent here.

---

## 5. Induction

Three properties, each structural rather than a convention:

1. **No per-node learnable embeddings.** `type_embedding` is per *type*, not per
   node. A card unseen in training has no parameter to be missing.
2. **Entities are dense-indexed, events are not.** The one materialized table is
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

## 6. Node identity: the ID map, and why flushing it every batch is safe

The backend this pipeline builds for node identity is two id spaces, and keeping
them distinct is the whole design. Confusing them is the failure
`src/tfgnn/data/ids.py` exists to prevent.

**Global — one number per entity, for the whole run.** `StableIndex`
(`src/tfgnn/data/build.py:52`) maps TigerGraph's own primary id to a dense
integer: `card_id` → `int`, one table per node type, minted once from the node
export pages. It is derived from a **sort** of the exported ids rather than from
first-seen order (`from_export`, `:64`), and that choice is load-bearing. Pages
arrive in whatever order the database produced them, so first-seen order would
mint a different numbering on every export and a checkpointed memory table would
silently refer to different entities. Sorting makes the numbering a pure function
of the id set: the same `card_id` gets the same integer on every run, every
process, and every machine. `MemoryLayout.build`
(`src/tfgnn/model/memory.py:94`) then lays each type's block end to end, so a
global id is `type offset + dense index` and one flat table serves the shared GRU
with a single scatter.

**Local — a row within one batch's sampled subgraph, and nothing more.** PyG's
`edge_index` must be contiguous and zero-based over the nodes actually present,
which the global space is not: a batch of 4,096 events touches a few thousand
entities scattered across 275,774 rows. `BatchIdMap.register`
(`src/tfgnn/data/ids.py:56`) does the whole job in one kernel —
`torch.unique(..., sorted=True, return_inverse=True)` returns the sorted distinct
globals, which *is* the local→global table indexed by local id, and the inverse,
which is the local id of every input position. No Python dict, no host round
trip. (PyG's `TGNMemory` takes the other route, `msg_store[i] for i in
n_id.tolist()`, and that one line is why it measures 11.9× slower on MPS.)

### The flush, and why identity survives it

`BatchIdMap.reset()` (`ids.py:135`) drops every table between batches, so id
memory stays proportional to the **batch** rather than to the graph. It clears
the dict rather than calling `empty_cache()` on purpose: the caching allocator
reuses those blocks for the next batch, which needs the same size again.

Flushing loses nothing because **a local id is never the identity.** The identity
is the global id, and the global id is a pure function of the TigerGraph primary
id through `StableIndex`. Every batch re-derives its locals from the globals it
was handed; nothing is carried across the boundary. So the same card that is
local `17` in one batch may be local `4002` in the next — while being the same
global id in both, and therefore the same memory row, the same checkpoint row,
and the same TigerGraph vertex. Correspondence with the database is
**re-derived** from the primary id every batch rather than remembered, which is
exactly why it cannot drift: there is no accumulated state to go stale.

Three guardrails make a violation an exception rather than a plausible number:

| guardrail | what it refuses | why a silent version is worse |
|---|---|---|
| `register` on an already-registered type (`ids.py:66`) | extending a type mid-batch | extending renumbers local ids that this batch's `edge_index` already references |
| `to_local` on an unregistered global (`ids.py:97`) | returning `-1` | a sentinel indexes the feature tensor at a wrong row and yields a confident embedding for the wrong node |
| `StableIndex.map` on an unknown id (`build.py:80`) | quietly dropping the row | it means the node and relation pages were taken at different cutoffs — a snapshot that is not a snapshot |

The second is what catches a local id leaked across a batch boundary, which is
the failure this design is built around: caching a local id produces
plausible-looking garbage rather than an error in any implementation that does
not check.

It is also what makes the induction claim hold. A never-seen entity needs no new
parameter and no re-indexing — it already owns a global id from the node export,
its memory row is the zero vector, and sampling it returns zero edges. Valid and
empty, rather than missing.

---

## 7. Running it

Stream straight from the instance, caching as it goes:

```bash
PYTHONPATH=src .venv/bin/python -m tfgnn.train.stream_run --source remote --cutoff-seq 38779423 --start-after-seq 36779423 --stop-after-seq 38779423 --labels-as-of-seq 43798919 --labels-as-of-ts-ms 1735689593000 --epochs 3
```

Replay a cache (epochs 2..N, and for iterating offline):

```bash
PYTHONPATH=src .venv/bin/python -m tfgnn.train.stream_run --source cached --snapshot data/snapshot --arm fused --epochs 3
```

Both go through the identical `StreamSource` interface, so the training code
cannot tell them apart and a cached run is a faithful rehearsal of a remote one.
