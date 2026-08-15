# Architecture

**A supervised GNN scores each payment event and emits one fraud logit.** 

Three things reach the model at evaluation: the payment's attributes, the
state its card, merchant and device carry from every earlier payment, and the
neighborhood. 
A TGN memory table holds that per-entity state and advances it along the event stream
while a typed R-GCN reads the neighborhood, whose node features are that same memory. 
One head consumes the TGN table, R-GCN relations, and features, and these are
trained on the fraud label.
Importantly, every number the model reads must come from strictly before the payment 
being scored.
(`REFERENCES.md` holds the upstream TGN/TGAT provenance, `CUDA.md` the GPU
setup):

| document | owns |
|---|---|
| [`CORPUS_PROFILE.md`](CORPUS_PROFILE.md) | the data: every number measured off the live instance |
| [`DECISIONS.md`](DECISIONS.md) | what was decided, and on what evidence |
| [`DECISIONS_LEAK_CONTROL.md`](DECISIONS_LEAK_CONTROL.md) | every tripwire, and which ones do not exist yet |
| [`INSTALL_AND_EXPORT.md`](INSTALL_AND_EXPORT.md) | the GSQL boundary and what the install cost |
| [`STREAMING.md`](STREAMING.md) | what is resident during a run, and what is not |
| [`FILL_OPTIMIZATION.md`](FILL_OPTIMIZATION.md) | where the transport time goes, and what moved server-side |
| [`SCALING.md`](SCALING.md) | what breaks between here and 1e9 entities |
| [`RESULTS.md`](RESULTS.md) | what has actually been measured |

---

## 1. Preprocessing

**Preprocessing turns one payment into numbers the model can read.**

A transaction leaves TigerGraph as an ordinary record: some text ids, a decimal
amount, a category code, a timestamp. None of it can be fed to a neural network
as it stands. Three things have to be built first, and **none of the three
exists in the database**:

1. **A feature vector for the payment itself.** Its own fields, encoded into a
   fixed-width row of float32. Built by `Encoder.transform`.
2. **A row number for each entity it touches.** The card, merchant and device
   arrive as text ids, while the memory table is a plain tensor, so every id has
   to become an integer index into that tensor. Built once, up front.
3. **A slice of its neighborhood.** The earlier payments the model is allowed to
   look at, which for a leak-free model means *strictly* earlier ones. Built
   from the stream as it flows, never queried.

Doing that for every payment in the selected window, in time order, is what this
section covers, including how much of the work evaluation has to repeat.

Two properties shape how it is done:

- **Nothing is written to disk.** Pages arrive over the API, become arrays, and
  are consumed. There is no intermediate file at any stage.
- **The window is read twice by default.** The first read exists only to fit the
  encoder, and fitting it cannot happen in the same pass that uses it. One
  opt-in path collapses the two, and it is covered below.

**To *page* a window is to read it in fixed-size chunks**, each request carrying
a cursor that says where the previous one stopped, until a response comes back
empty. No response ever holds the whole window. The vocabulary is the code's
own: `page_size`, `EventPage`, `StreamSource.pages()`.

The window is an `event_seq` range chosen at invocation, and nothing below
depends on its size. Every quantity a run needs (row count, split cuts, encoder
width, resident cost, transport rate) is **measured during the run and recorded
in its artifacts**, never assumed from a previous corpus. That is what lets the
same procedure repeat across corpus versions and window choices. Numbers
measured off a particular instance belong in
[`CORPUS_PROFILE.md`](CORPUS_PROFILE.md); numbers a particular run produced
belong in its metrics JSON; neither belongs here.

Top to bottom, each stage below names what the payment *is* at that point. The
last box is where preprocessing stops and "The model" takes over.

```
TigerGraph · the graph of record
│  transactions resident; loaded outside this repository, and entity
│  resolution ran there too. A run selects a contiguous event_seq window.
│
│  ONE PAGE = page_size transactions, three payloads, one shared cursor
▼
   transaction rows   the declared feature columns, event_seq, event_ts_ms
   endpoint rows      transaction → Card / Merchant / Device external ids
   label rows         MATURE labels only, filtered server-side
│
│  JOIN POSITIONALLY · RESOLVE IDS · ENCODE   (numpy, ms per page)
▼
EventPage                                       page-local; kept or replayed
   event_features  [page, event_dim]  float32   Encoder.transform, TRAIN-fitted
   ts_ms           [page]             int64
   event_seq       [page]             int64
   endpoints       {type: [page]}     int64     dense row, or -1 for absent
   label           [page]             bool
   label_available_ts_ms              int64     0 where not yet adjudicated
│
│  CUT ON event_ts_ms, never inside a tied millisecond within a page
▼
Batch                                       batch_size events
   the page's arrays, sliced [lo:hi], plus
   n_id         the sampled subgraph per type, SEEDS FIRST
   edge_index   four typed relations, read out of two ring buffers
   edge_attr_ms every sampled edge strictly EARLIER than its seed
│
▼
model.fused · FusedFraudModel
   READ memory → SAMPLE neighbors → R-GCN → HEAD → COMMIT
   Card · Merchant · Device memory, four typed relations, one logit
   warm-up → train → val → test, memory never reset between
```

`event_features` is named for where the numbers come from, this event's own
row, rather than for any state they are in: it is the most processed tensor in
the pipeline, not the least. `event_dim` is its width, measured at runtime and
never a fixed constant, because it depends on the vocabularies and the dead
columns the encoder finds on the train window; every run records the value it
got under `encoder_features` in its metrics payload. `page_size` and
`batch_size` are flags with Makefile defaults.

### 1.1 Pass one: fitting the encoder, before anything is encoded

`stream.source.bootstrap_remote` walks the window with **two REST calls per
page** and never asks for the label query at all. It learns exactly three
things:

| product | what it is | how it is derived |
|---|---|---|
| the dense entity index | external id → row, minted once | sorted union of the Card/Merchant/Device ids seen on the endpoint pages, so it covers entities *active in the window* |
| the split cuts | row quantiles 15 / 55 / 15 / 15 | the `event_ts_ms` observed at those row positions, learned rather than computed from the sequence bounds |
| the `Encoder` | means, vocabularies, dead-column detection, `amount` quantile edges | `EncoderFitter`, fitted on the TRAIN window only |

**It retains no rows.** The fitter holds running moments, exact category sets,
and a bounded quantile reservoir for `amount` whose size is a flag, so its
footprint is a function of the schema rather than of the window length. The
summary is cached to `artifacts/bootstrap_cache.json`, keyed by the window
*and* by which implementation produced it, because the two mint different dense
ids for the same entity.

**Why this cannot be folded into the training pass.** The encoder must be fitted
on train rows only, or a mean computed over the test period silently encodes the
future into every training row. The train window is a row quantile, so the cuts
have to exist before the first column statistic is fitted, and the cuts are not
known until the window has been counted. The separate pass is what buys that
ordering.

The walk also asserts, row by row, that `event_seq` is dense and gap-free, and
raises otherwise. That single measured fact is what later lets the fill pass
split the window by arithmetic instead of by a shared cursor.

`--fast-bootstrap` computes the same three products without shipping the rows:
the node pages (which are O(entities), not O(events)), a few `page_size=1`
point lookups for the cut timestamps (possible only because the sequence is
dense), and one server-side aggregate query for the encoder statistics. The two
data passes then collapse into one. It is opt-in, and
`python -m tfgnn.stream.verify_bootstrap` runs both implementations over a
short window and diffs every product; until that prints agreement on a given
instance, the fast path is a hypothesis rather than a speedup.

### 1.2 Pass two: one ordered walk, and the cheapest contract installed

The fill source is three layers, each adding one thing:

```
RemoteStreamSource          pages the instance; O(page_size) resident
  → ParallelRemoteStreamSource   probes the catalog, fetches N ranges, delivers ONE order
    → ReplayStreamSource         retains the ENCODED pages; epochs 2..N make no REST calls
```

The catalog probe picks the cheapest installed page contract: **fused** (one
call per page, indexed, joins on `event_seq`), then **range** (three calls,
indexed), then **keyset** (three calls, no index). The delivered stream is
identical in all three, and `verify_parallel_reader` proves it offline for each
mode. `--readers` defaults to 1, which is one connection and therefore no
concurrency and no extra load on the instance; it still goes through the ordered
reader, because that is the only path that probes the catalog.

Parallel *fetch* is fine and parallel *delivery* is not, so `_verify_dense` runs
unconditionally on every page: the first row must be the previous page's last
row plus one, and every step inside a page must be exactly one. A reordering, a
gap, an overlap, and a duplicated row each violate one of those two, and there
is no fourth failure mode this design can produce.

**What the client does to a page, once it arrives.** Four things, all of them
milliseconds against a page that took seconds to transport:

1. **Join the three payloads positionally.** All three queries take the same
   cursor and advance by transaction, so page *k* of one covers exactly the
   transactions of page *k* of the others. Under the fused contract the join key
   is `event_seq` instead. The label payload is legitimately shorter, since it
   is filtered to mature rows server-side, and its cursor is realigned to the
   transaction cursor every page so the three walks stay over one window.
2. **Resolve external ids to dense rows** through the bootstrap index. An id
   absent from that index raises: it means the graph changed between passes.
   A transaction with no endpoint of some type gets `-1`, which the batcher
   later parks at that type's own block offset with a presence mask zeroing its
   contribution, rather than letting it index another type's rows.
3. **Encode**, with the train-fitted encoder, into `[rows, event_dim]` float32.
   This is the only place feature preprocessing happens, and it happens
   identically for every split.
4. **Assert the contract on the encoded column names**, both
   `assert_no_forbidden` and `assert_no_raw_clocks`, on every page the model
   will see. The fused and split assembly paths share this tail deliberately, so
   the two cannot drift.

### 1.3 Why the encoded window is held in RAM

A run is up to `seeds × (max_epochs + 1)` ordered passes over the same window;
re-reading it that many times over REST is a workload no database should serve.
The first pass pays the transport; `ReplayStreamSource` retains the encoded
pages (`transaction_id` dropped, the rest float32 and int64 apart from the bool
label), and every later pass reads memory instead of REST. The resident cost is
`rows × a per-row constant` fixed by the encoder width, and the run **prints
the exact figure** the moment retention completes, alongside a projected
worst-case transport time for the branch not taken. **The `--max-replay-rows`
ceiling must exceed the window's row count**; the Makefile default is sized to
cover the default window. If it does not, the retained copy is dropped
mid-pass and every epoch re-pages, printed loudly; that also disables
`--parallel-seeds`, since forked seeds would otherwise re-page concurrently.

**No copy of the corpus is written to disk** at any point in this path. Remote
training creates no Parquet cache and no snapshot. It writes its own outputs
(checkpoints, metrics, the bootstrap cache, `run.log`) into `artifacts/train/`,
but nothing that duplicates the stream. That is what makes the export optional,
and it is a different claim from "nothing is resident":
[`STREAMING.md`](STREAMING.md) holds the resident budget.

### 1.4 What training reads, once per epoch

An epoch is one ordered pass over all four windows, warm-up through test, and a
`Batch` reaches the model in the same order the database produced it. **A TGN's
memory at event *n* depends on event *n−1***, so every event must be *visited*
in order, which is a streaming requirement rather than a download requirement.
Ordering is enforced, not assumed: see "Time".

Three things happen around each pass rather than inside the model:

- **The memory table and both ring buffers reset together at epoch start.**
  Resetting one without the other yields warm per-entity state with empty
  neighborhoods, which raises nothing and scores plausibly.
- **The batch boundaries are re-cut each epoch** by a per-epoch offset derived
  from `(seed, epoch)`, TGL's Algorithm 2, so a given pair of events does not
  share a batch in every epoch. The evaluation pass uses the fixed grid instead,
  so a reported number is never a function of which boundaries were drawn.
- **Split membership is derived, never stored.** No `split_id` column exists on
  either side; the trainer labels each batch from its first row's timestamp.

The write is strictly after the score: `model.commit` then `batcher.commit`, so
an event cannot enter the memory or the neighborhood that scored it.

### 1.5 What evaluation has to repeat, and it is nearly all of it

The eval pass is not a cheap tail on training. It reloads the best-validation
checkpoint, **resets the memory table and the neighbor buffers, and replays the
entire window from the first warm-up row**, under `no_grad` and on the fixed
batch grid. It scores only the validation and test windows, and it streams,
samples, and commits **every row in the window** to produce those scores.

That is not overhead, it is the definition of the quantity being measured. The
memory a test event reads is the product of every earlier event in the window,
and the neighbor slots that supply its subgraph are filled by the same walk.
Scoring the test window against a table left warm from the training pass would
score it against state a live system could not have held at that instant, and
scoring it from cold memory would depress the metric instead. Replaying is the
only thing that reconstructs the state the model would actually have had.

So the per-seed budget is `max_epochs + 1` ordered passes, and the run prints it
that way before the first epoch.

**What evaluation does not repeat.** The encoder is never refitted; it stays the
train-only fit from the bootstrap, and under replay the val and test rows were
already encoded during epoch 1, so the eval pass pays no encoding cost at all.
No new query is issued and no snapshot is read.

**What evaluation adds, and only evaluation.** It is the one pass that collects
the context arrays (Card and Device ids with their presence masks, timestamps,
labels, and label-availability stamps) for the **whole window in stream order**.
Three products need them, and each needs more than the test rows:

- the **label-based nulls**, which need the full chronological history before the
  test mask is applied;
- **`endpoint_coverage`**, the share of window and test rows whose Card and
  Device endpoints resolved at all;
- the **cold-start measurement**, where "unseen" means unseen across everything
  before test, so it is a vectorized pass over the window's own arrays rather
  than a query.

Because that pass runs on the fixed grid, everything derived from the context
alone is bit-identical across seeds and is computed once per configuration.
A fingerprint over the context is asserted per seed, so "identical across seeds"
is a checked invariant rather than an argument.

Separately, the **tree reference model does its own full pass** over the same
encoded pages before any seed starts, reusing the replay's page blocks as
no-copy views rather than materializing the full window-by-width feature
matrix. `--no-tabular` removes that pass; `--controls <column>` adds one per
control, since the reference is refitted on the same ablated columns.

### 1.6 The offline branch, and what the corpus cannot tell you

There is an offline branch, and it is a convenience rather than a stage:
`python -m tfgnn.export.run` writes a gated, manifest-reconciled Parquet
snapshot to `data/snapshot/`, which `--source cached` can train from. The
Makefile says it plainly: *training does not call it and does not require
`data/snapshot/`*, and the flag's own help calls the cached path "retained only
for explicit compatibility runs". No `data/` directory exists in a fresh
checkout; both `data/` and `artifacts/` are created on demand.

The corpus carries **no mechanism labels**: fraud is labeled, but *why* a row is
fraud is not, so mechanism-stratified recall is unavailable and every reported
number is an aggregate. See [`CORPUS_PROFILE.md`](CORPUS_PROFILE.md).

---

## 2. The model

`memory_dim = 128`, `time_dim = 64`, `hidden_dim = 128`, `layers = 1`,
`heads = 2`. The authority is `ModelConfig` (`src/tfgnn/model/fused.py:42`) and
every number here is its default. The cross-relation reduction is *not* a
`ModelConfig` field — it is fixed inside `RelationalEncoder` (see "The four
relation keys").

**Memory-bearing types are `Card`, `Merchant`, `Device`** — three, not two — and
the forward pass loops over `cfg.memory_node_types` rather than branching on a
two-way predicate.

```python
# ---- 1. READ memory, strictly before any write ----
for node_type in cfg.memory_node_types:              # Card, Merchant, Device
    state, age, seen = memory.read(endpoints[node_type], batch.t_ms)
    # each type contributes its state plus three scalars: scaled age, the
    # `seen` bit, and `present`. A zero state is ambiguous without them.
    mem_slots.append(cat([state * present,
                          (age / LOG_MAX_AGE) * present,   # scaled to [0,1]
                          seen * present,
                          present]))

# ---- 2-3. the typed R-GCN, over memory vectors ----
x_dict = {t: memory.updated_state(n_id[t])[0]              # the fusion point
          for t in cfg.memory_node_types}
conv = HeteroConv({rel: TransformerConv(memory_dim, hidden_dim // heads,
                                        heads=heads, edge_dim=cfg.time_dim,
                                        root_weight=False, bias=False)
                   for rel in cfg.relation_keys}, aggr="mean")     # ONE layer
h = norm(ELU(root(x) + conv(...)))            # per layer, per node type

# ---- 4. the head ----
logit = MLP([event_features * use_event_features,
             memory_block   * use_memory,
             rel_out        * use_relational])

# ---- 5. WRITE: only now do these events exist ----
memory.commit(...)          # t is INT64 EPOCH MILLISECONDS, not seconds
neighbors.insert(...)
```

**One layer, not two.** Depth above 1 is only useful when the sampler supplies
hop-2 edges — `ModelConfig.layers` and `StreamBatcher(hops=2)` travel together,
and the runner refuses `--layers >= 2` without `--hops 2`. The two-hop path
`card → merchant → other compromised cards` is traversed in *one* hop anyway,
because the merchant's memory already aggregates every card that transacted
there; the second hop happened in event time rather than in message-passing
depth, which is TGN's own finding that memory substitutes for depth.

**The ablation gates are configuration, not code paths.** `use_event_features`,
`use_memory` and `use_relational` are floats in `{0.0, 1.0}` multiplied into the
head input, so every configuration runs the identical forward pass and none can
differ from another by an accidental code difference. `use_event_features` gates the memory
path as well as the head (`fused.py:295-301`); without that, a
"without row features" configuration would still be feeding `amount` to the GRU.

### 2.1 The fusion point

**The R-GCN's node input *is* the TGN memory vector**, and nothing is
concatenated onto it. Precisely: for each type, `x_dict` is a **gather of that
type's rows** out of one flat memory table — `memory.updated_state(n_id)[0]`
(`fused.py:250`) over the sampled neighborhood in flat global-id coordinates,
not a partition of the whole table. It is the *differentiable* read, the same one
the seeds go through, so the gradient path runs through memory. It is gated by
`relational_reads_memory: bool = True` (`fused.py:60`), on by default;
`use_memory` and `use_relational` only zero blocks at the head input
(`fused.py:280`) and leave `x_dict` alone.

This is the whole architecture in one sentence, and it has a consequence that
decides several other things: concatenating static node features would move each
conv's `in_channels` off `memory_dim`, which `EventMemory`'s `GRUCell`
(`src/tfgnn/model/memory.py:121`) couples end to end — input
`2 * memory_dim + time + event`, output `memory_dim`. So there is no place for
a static node feature to enter, and per-event facts reach the model through the
single `event_features` tensor instead (see "What reaches the model per
event").

**There is no per-*node* id embedding** — `D3d` forbids it, and it could not
generalize to a card unseen in training anyway. A per-*type* embedding does
exist, `self.type_embedding`, one `Parameter(randn(memory_dim) * 0.02)` per
memory node type (`fused.py:155`), and it is what `x_dict` falls back to when
`relational_reads_memory=False` (`fused.py:252`) — the setting that isolates
*structure* from *state*. It costs `3 × memory_dim` parameters and never runs in
the default configuration.

### 2.2 Why Card, Merchant and Device are node types, and nothing else

`MEMORY_NODE_TYPES = ("Card", "Merchant", "Device")` (`src/tfgnn/contract.py:66`,
mirrored as the `ModelConfig` default at `fused.py:71`). Device is in on
measurement, not analogy: 2,361 devices run at >10× the base fraud rate and 829
bridge two or more compromised cards (`CORPUS_PROFILE.md`, "Device rings"). Three types are
**275,774** entities.

A memory row needs events to update it. `commit` walks the ordered endpoint pairs
`[("Card","Merchant"), ("Card","Device")]` (`fused.py:310`) — the payment itself,
and the same event observed through its device — so every one of the three types
is written by real events. A `Party` has none: its memory row would be the reset
vector forever, a per-type constant that is either dead weight or the per-node id
embedding `D3d` forbids.

Combined with the fusion point, that settles it: **a type with no memory row
cannot be an R-GCN node type either.**

> **Invariant, true by construction rather than by review:**
> R-GCN node types == memory-bearing types == `MEMORY_NODE_TYPES`.
> Type identity enters the *memory table* exactly once, as block offsets in
> `MemoryLayout` (`model/memory.py:70-99`) over one flat global index — not as a
> predicate on a card count. A fourth type costs a block there and nothing else,
> but it is not free elsewhere: `commit`'s endpoint pairs (`fused.py:310`),
> `STORE_EDGES` (`stream/batching.py:74-77`) and `RELATION_ROUTING`
> (`stream/batching.py:66-71`) are hardcoded and would each need the new type.

`IP_Address` stays out on the same measurement rule that let `Device` in: 850,306
IPs would be **75% of the memory table** to buy a 1.03× lift — indistinguishable
from the base rate, and the weakest return of any type ever considered for a
memory row.

This is not a simplification for convenience. Routing a ring through `Party`
costs three hops to reach another card's real state
(`device → party → party → card`), and at that depth it delivers a
permanently-zero vector with `last_update == 0` — structure with no recency.
Giving `Device` its own memory row is what makes the device channel load-bearing
instead of decorative: a sibling card's **real memory** arrives one hop away,
through keys 3 and 4.

### 2.3 The four relation keys

**Default — `contract.RELATION_KEYS` (`contract.py:108`), all four always on:**

| # | key | direction | source | `edge_dim` |
|---|---|---|---|---|
| 1 | `("Card", "transacted_at", "Merchant")` | Card → Merchant | `card_merchant` store, filled from the event stream in-process | `time_dim` |
| 2 | `("Merchant", "rev_transacted_at", "Card")` | Merchant → Card | same `card_merchant` store, read from the other end | `time_dim` |
| 3 | `("Card", "used_device", "Device")` | Card → Device | `card_device` store, filled from the same events | `time_dim` |
| 4 | `("Device", "rev_used_device", "Card")` | Device → Card | same `card_device` store, read from the other end | `time_dim` |

**Optional — `contract.OPTIONAL_RELATION_KEYS` (`contract.py:122`), off by
default and with no builder anywhere in the training path:** four Card→Card keys,
`same_account`, `same_party`, `shares_device_owner` and `shares_document`,
sourced from the static Party/Account export and opt-in via `--static-relations`.

They are declared so the measurement stays testable, and left off because the
corpus says they are decoration: transactions whose owning Party shares an
identity attribute with another Party run at **0.99×–1.14×** the base fraud rate
(`CORPUS_PROFILE.md`, "Party-level shared-identity rings carry essentially
nothing"). They also cost nothing until asked for — the static
relation pages are skipped unless the export is run with `--static-relations`
(`export/run.py:128-134`), and even with that export present no module builds
edge tensors for them: `StreamBatcher` iterates the hardcoded `RELATION_ROUTING`
(`stream/batching.py:66-71`), which holds only the four default keys. Adding an
optional key to `ModelConfig.relation_keys` alone therefore builds a
`TransformerConv` that never receives an edge — the ablation needs a builder as
well as a config change. Nothing in `gsql/schema/schema.gsql` materializes a
Card-to-Card edge either; keys 5–8 are derived, not DDL edge types.

**`edge_dim` is one scalar shared by every key, not a per-key width.**
`FusedFraudModel` passes `edge_dim=config.time_dim` once into `RelationalEncoder`
(`model/fused.py:165`), which hands that same value to every per-relation
`TransformerConv`. And every key's `edge_attr` is the shared time encoding and
nothing else — `self.time_encoder(*_edge_age(...))` (`model/fused.py:263-265`),
width `time_dim`. **There is no per-key evidence vector**: no holder card count,
no bottleneck score, no PII multi-hot. `TransformerConv` does route `edge_attr`
through `lin_edge` into both the attention key and the value
(`model/relational.py:12-16`), so "a shared device outweighs a shared IP" remains
buildable as an attention weighting — it is simply not built.

**Three details of the relational half are bug fixes, not style**
(`model/relational.py:18-31`):

- `aggr="mean"` across relations, not `"sum"` (`relational.py:95`), so a node's
  representation does not scale with how many relations happened to fire in a
  given batch.
- `root_weight=False, bias=False` on every sub-conv, for the same reason at the
  level of one relation: with N relations delivering edges and N varying per
  batch, each sub-conv would otherwise add its own self-transform and bias.
- The root transform is applied **once**, outside the `HeteroConv`:
  `norm(ELU(root(x) + messages))` per layer and per node type, with zeros
  substituted for any node type that received no messages
  (`relational.py:106-121,129-144`). The head therefore consumes LayerNorm'd
  output, which is the premise of the age scaling at `fused.py:226-231`.

All four keys are split **in-process from two `TemporalNeighborStore` buffers**,
not in the DDL: `insert` writes both orientations into a single flat,
globally-indexed store (`stream/neighbors.py:111-119`), so `RELATION_ROUTING`
reads `card_merchant` from the merchant end for key 1 and the card end for key 2,
and `card_device` likewise for keys 3 and 4 (`stream/batching.py:66-77`). Type
identity comes from `MemoryLayout`'s block offsets (`model/memory.py:70-99`), the
only place type enters the flat index. There is no export column to forget and no
reverse name to mis-key.

### 2.4 What reaches the model per event

**There is ONE row tensor, and it goes to both destinations unchanged.**
`Batch.event_features` is `[B, event_dim]` (`src/tfgnn/model/fused.py:95`) and it is the only
row-feature tensor in the model. It reaches the head at `fused.py:279` and the
GRU message at `fused.py:309` → `:321` → `memory.py:258` (`pend_raw`) →
`memory.py:191`. Same content, same scaling, same gate. A single scalar `event_dim`
sizes both consumers — `msg_dim = 2 * memory_dim + time_encoder.dim + event_dim`
(`memory.py:120`) and
`head_in = event_dim + n_slots * (memory_dim + 3) + n_slots * hidden_dim`
(`fused.py:172-177`) — so there is one width, and one width cannot express two
column lists.

The GRU message is `[own state, counterpart state, time encoding, event
features]`, so `event_features` is the only per-event information reaching
memory and the only channel with no learnable transform in front of it.

**What the row tensor contains.** The chain is
`contract.model_feature_columns()` (`contract.py:235`), minus the columns
`Encoder.fit` drops as dead on the train window (`load.py:294,317,322`), encoded
by `Encoder.output_columns()` (`load.py:368`).

Nine columns are declared. **Three are dead constants corpus-wide** —
`device_risk_score ≡ −1`, `ip_risk_score ≡ −1`, `currency ≡ ""` — which
`CONSTANT_COLUMNS` did not catch and `Encoder.fit` drops on measurement
([`RESULTS.md`](RESULTS.md), "Bugs found and fixed"). The live feature set is **six**, and the encoded
tensor is:

```
amount · amount_log · amount_ple0..N          N ≤ 12, see below
has_event_location · event_latitude · event_longitude
entry_mode=<unk>|chip|ecommerce|magstripe
merchant_category_code=<unk>|...
```

Naming follows `output_columns` exactly: a numeric derivation is `col_log` /
`col_ple{t}`, a presence bit is `col_present`, and a one-hot is `col=value` — two
different separators, which a naive prefix match gets wrong. The PLE bin count is
`len(np.unique(np.quantile(values, PLE_QUANTILES)))` (`load.py:333-336`), so 13
is a **ceiling** rather than the value: duplicate quantile edges collapse. The
sentinel-presence machinery (`SENTINEL_NUMERIC`, `load.py:38`) covers only the
two risk-score columns, which is why it leaves no trace here — they are the ones
that dropped.

**`event_dim` is measured at runtime** (`stream_run.py:496`), never a fixed
formula, because it depends on the vocabularies the encoder fits on the train
window. On the shipped configuration it is **33** (`tabular.py:115-118` sizes the
reference model's block as 17.4M × 33 float32), and every run records the exact
value in its metrics payload under `encoder_features`.

### 2.5 The pair-state gap

**TGN's memory is per-NODE, not per-PAIR.** It tracks when this card last
transacted and when this merchant was last active. It has no slot for *"when did
this card last use THIS merchant"* — and nothing in the shipped model fills that
slot. The head's input is exactly `[event_features, memory, relational]`
(`model/fused.py:277-285`), and `event_features` holds no pair quantity. That same tensor is
everything memory gets, and the pending store keeps exactly **one** message per
node (`model/memory.py:134-137,239-258`), so a card carries whichever merchant
came last rather than a slot per merchant.

The nearest thing that ships is implicit and unnamed: a sampled edge's time
encoding is `dst_reference - edge_ts_ms` (`model/fused.py:332-347`) over ring
slots that each carry their own `ts_ms` (`stream/neighbors.py:80-81`), so when a
seed's own counterpart is still in the 16-slot ring, its edge age *is* the
card↔merchant gap — arriving as one neighbor among sixteen, never identified as
the counterpart and never separable from any other neighbor's age.

Whether the streamed card↔merchant `edge_attr` should be widened to carry
per-event pair features explicitly is the open question `D-O4`. A per-event side
table is ~20 GB resident at 43.8M × 112 × 4 B, against a ring buffer whose live
rows are only `num_nodes × slots`. Note the mechanical trap either way: `insert`
writes each edge at `(node, (cursor[node] + within) % size)` in **both**
directions, two slots per event, and `reset()` zeroes every cursor at epoch
start. A slot index is therefore a per-epoch ring position, not a transaction id,
and any per-event edge tensor not written by `insert` itself makes every edge
read another edge's amount.

---

## 3. Time

Two clocks, and they never do each other's job.

| quantity | job | never |
|---|---|---|
| `event_seq` | **orders** the stream: the export cursor's page key and `ORDER BY`, `StreamGuard`'s within-batch and across-seam check, the parallel reader's density test, and the tie-break that picks a node's last pending message inside one `EventMemory.commit` | a feature; an input to the time encoder; a batch cut |
| `event_ts_ms` | **cuts** the batches and **drives the time encoder** as a delta in milliseconds, clamped to `[0, MAX_AGE_MS]`; assigns splits; tests label maturity; populates `EventMemory.last_update` | a feature in absolute form |

`event_seq` is a dense tie-free rank over `(event_ts_ms, transaction_id)` from 1
(`contract.MEASURED` pins `event_seq_min = 1`, `event_seq_max = 43,798,919`).
What bars it from becoming a feature is `contract.CONTROL_COLUMNS`, and only
that. `assert_no_raw_clocks` is the blanket rule for every *other* clock-suffixed
column, and it **exempts** `event_seq` by name — `CLOCK_EXEMPT` holds
`event_seq`, `event_ts_ms`, `label_available_seq` and `label_available_ts_ms`
(`contract.py:263-286`). Auditing the wrong one of those two guards is an easy
mistake: the assertion that looks like it catches the event clocks is precisely
the one that waves them through.

**What enforces the order is Python, in three places.** `StreamGuard`
(`src/tfgnn/train/loop.py:46`) carries `last_seq` and `last_ts_ms` *across*
batches and raises `OrderingViolation` when a batch starts before the previous
one ended — a per-batch assertion alone would let `random.shuffle(batches)` or
concatenating val before train pass every check while destroying the guarantee.
The parallel reader aborts on an order or density violation
(`stream/parallel_source.py:184-237`), and `CachedStreamSource.pages` re-sorts an
out-of-order cache by `(event_ts_ms, transaction_id)`.

Read the manifest carefully, though. Every branch in `check` increments
`violations` and then immediately raises, so a run that completes *necessarily*
reports `stream_seam_violations: 0` — the field is a tautology, not a passed
test. The enforcement is the exception being fatal, which is strictly stronger
than a counter; the manifest therefore also reports
`ordering_enforcement: "raise"` so a reader auditing for evidence does not find a
green light that was wired to always be green. The complete tripwire set,
including which members do not exist yet, is in
[`DECISIONS_LEAK_CONTROL.md`](DECISIONS_LEAK_CONTROL.md).

### 3.1 The time encoder

`MAX_AGE_MS` is 400 days — `34,560,000,000` milliseconds — and
`LOG_MAX_AGE = log1p(MAX_AGE_MS) = 24.2659` is the full span the encoder is
expressed against (`model/time_encoder.py:42,47`).

`bounded_age` (`time_encoder.py:65-69`) computes
`delta = (now_ms - last_update_ms).clamp(min=0, max=MAX_AGE_MS)` in **int64**,
then substitutes for unseen entities and takes the log:

```python
age = torch.where(seen, delta, full_like(delta, MAX_AGE_MS))
return log1p(age.float()), seen.float()
```

**The substitution is a `torch.where`, not a multiply, and the difference is the
whole point.** An unseen entity reads `LOG_MAX_AGE = 24.2659` — maximally
*stale*. Multiplying by `seen` instead would yield `0.0`, which is maximally
*fresh*: the exact opposite, and a novel card is not a card that just acted.

The subtraction must stay in int64. A ~1.7e12 ms stamp lands in `[2**40, 2**41)`,
where consecutive float32 values are `2**17 = 131,072` ms apart — **roughly two
minutes** — so float32 would collapse every delta shorter than that, taking the
whole card-testing burst window with it, not merely the sub-second ones. float64
is unavailable on Apple MPS, so int64 is the only correct choice.

`TimeEncoder` is one `nn.Linear(2, dim)` followed by `cos`, and its
initialization is not the default. `reset_parameters` (`time_encoder.py:93-151`)
replaces Kaiming-uniform with a **geometric quadrature ladder**: `(dim+1)//2`
cycle counts logspaced from 2.0 down to 0.125 across `LOG_MAX_AGE`,
`omega = 2π · cycles / LOG_MAX_AGE` in column 0, zero in column 1, and a bias
alternating `[0, -π/2]` so each frequency ships as a sine/cosine pair. A random
init would place most frequencies where no data lives.

One shared encoder serves everything — the memory messages and all four relation
keys — so their data pools into one encoder instead of training several from
unequal samples. The one time path that does *not* call `bounded_age` is
`_edge_age` (`fused.py:332-347`), which hardcodes `seen = 1` because every
sampled edge is strictly older than its destination's cutoff by construction.

**PyG's `TGNMemory` is not subclassed, and its time path is why.**
`_compute_msg` computes `t_rel = t - last_update[src]` and hands it straight to
`Linear(1, d)` followed by `.cos()`. There is no clamp and no `log1p` anywhere on
that path, so for any node whose `last_update` is still 0 — every node's first
appearance — `t_rel` equals the raw `t`, and because the encoder ends in `.cos()`
the value does not *saturate* to a bound; it **wraps**, producing an essentially
arbitrary output that changes discontinuously with `t`. `EventMemory` and the
shared `TimeEncoder` replace it outright.

Three consequences, all of which ship:

- **`event_ts_ms` is int64 end to end.** `last_update`, `pend_t` and `pend_other`
  are int64 buffers (`model/memory.py:126-137`), so a narrower source fails at
  the index-put rather than silently quantizing.
- **The `seen` bool buffer exists** (`model/memory.py:130`). `last_update == 0`
  is ambiguous with a legitimate stamp and indistinguishable from a genuinely
  quiet card, and encoding novelty as a continuous extreme would be a calendar
  proxy, because novelty correlates with lateness in a calendar-split stream. The
  bit rides into the head beside each memory slot (see "The model").
- **`last_update` is never initialized from a `first_seen` stamp.** It looks
  safe, and it breaks the moment static Card↔Card relations enter the
  neighborhood: a ring-mate card that has never transacted becomes a sampled
  neighbor, its `last_update` holds a *future* `first_seen`, `now - last_update`
  goes negative, and `.clamp(min=0)` converts a future read into "just active" —
  the freshest possible value. Clamping at `MAX_AGE_MS` is correct: a
  never-active neighbor reads maximally stale, which is true.

---

## 4. The stream and the splits

One pass per epoch, in non-decreasing time order, over four contiguous half-open
`[start_ts_ms, end_ts_ms)` windows (`data/splits.py:54`, exclusive end,
contiguity enforced by `validate()`).

```
   ├─ warm-up ─┼──────────────── train ────────────────┼─── val ───┼── test ──┤
        15%                      55%                       15%         15%
   update memory      update memory + gradient           no grad     no grad
   NO loss            loss                               early stop  read ONCE
```

**Those are row quantiles, not calendar dates.** The trainer fits the plan to
whatever slice was actually exported, cutting at fractions
`(0.15, 0.55, 0.15, 0.15)` of the window's rows (`stream/source.py:241`,
`splits.py:220`) — "cut by ROW POSITION, not by elapsed time" (`splits.py:246`).
It prints the result as `WINDOWED split plan`, in days, which says how the
pipeline ran and never how the model ages. `splits.default_plan` is a
full-stream calendar shape whose only caller is the older snapshot trainer; the
streaming path never builds it.

There is **no `split_id` column** on either side — no split flag is stored on a
vertex. The streaming trainer derives membership per batch in `_split_of`
(`stream_run.py:161`), from the batch's first row.

- **Memory resets at epoch start only, never at a split boundary.** Resetting at
  the val boundary would score val from cold memory and *depress* the metric — a
  train/serve mismatch rather than leakage, but wrong either way.
- **A batch never cuts an equal-millisecond group *within a page*.**
  `batch_boundaries` extends each batch to the end of the timestamp group it
  lands in (`splits.py:333-373`), so two events sharing a millisecond are scored
  against the same pre-batch memory. The extension is guarded by `if end < n`,
  so the last batch of a page is not extended and a timestamp group spanning a
  *page* boundary is still split across two batches — bounded, and worth knowing
  before reading a tie-sensitive number.
- **A batch belongs to exactly one split.** `_split_of` labels the whole batch by
  its first row, so a batch straddling a seam is handled as the earlier split:
  bounded by one batch per seam, and recorded — not hidden — as
  `split_seam_straddles` in the metrics JSON.
- **Warm-up is sound for exactly one reason**, and it must be stated as such:
  warm-up rows update memory and are never scored, and the only thing that keeps
  their labels out of training is that **memory carries no label information at
  all**. What protects that is `contract.FORBIDDEN` and its reader
  `assert_no_forbidden` (`contract.py:215,289`), called on every page the model
  sees (`stream/source.py:728,952`) and on the snapshot path
  (`data/build.py:171`).
- **Train's gradient is narrower than train's rows.** Under the default
  `--supervision causal` a training row is supervised only once its *whole*
  120-day maturity horizon has elapsed by the fit clock —
  `label_available_ts_ms > 0` **and**
  `event_ts_ms + MATURITY_MS <= training_labels_as_of_ts_ms` — so the trailing
  120 days of the training window stream and update memory but carry no
  gradient. The weaker `label_available_ts_ms <= cutoff` test is the trap: fraud
  is adjudicated at 30 days and legitimate at 120, so on any window between them
  it admits every fraud and no legitimate row, giving an all-positive supervised
  set under a healthy-looking loss curve. `--supervision as-of-corpus` drops the
  client-side clock entirely and is recorded as `causal_train_supervision:
  false` — a smoke setting, not deployable evidence.

**Causal supervision refuses rather than degrades.** A projected pre-flight
raises `REFUSING TO PAGE N ROWS` before any download when the supervised window
would be non-positive, and a second authoritative check against the real plan
exits with `CAUSAL SUPERVISION IS IMPOSSIBLE ON THIS WINDOW` after the bootstrap
(`stream_run.py:1338-1351,1555-1588`). A window too short to supervise causally
is a window that produces no evidence, and the runner says so instead of
producing a number.

### 4.1 One ordered pass, and what a seed sweep buys

Uncertainty comes from **seeds, not from resampling the split**. Five seeds by
default (`SEEDS ?= 0,1,2,3,4`), reported as mean ± sd with `ddof=1`; a run that
produced only one seed prints
`SINGLE SEED -- no variance estimate; treat as provisional`. Seed variance for a
neural model is usually *larger* than a row-bootstrap interval, so a bootstrap
alone understates total uncertainty.

The split itself is never resampled, because on a temporal stream it cannot be:
any scheme that scores a model on rows preceding rows it was fitted on is a leak,
which rules out shuffled cross-validation outright. The split is cut once, in
time order, and every seed runs the same one.

**Test is read once, and "once" needs defining precisely, because the seed sweep
appears to contradict it.** It does not:

> The hazard is **selecting** on test, not *passing over* test. Running *n* seeds
> of a **frozen** configuration and reporting mean ± sd is one estimate with its
> variance, not *n* selection opportunities. Running one seed and then changing
> an architecture because of what test said is a violation even at a single pass.

Every selection decision is made on **val**: the checkpoint is the
best-validation epoch chosen by a trailing mean of val AUC-PR over
`--select-window` epochs (default 3; setting it to 1 restores strict argmax,
which selects the luckiest epoch rather than the best one), and a run that hit
the `--max-epochs` ceiling with patience never firing is flagged UNCONVERGED.
Defaults are 60 epochs and patience 8.

**Cold start is measured, not asserted.** Each run records, for Card and Device,
the share of test rows landing on an entity never seen before the test window and
the count of distinct unseen entities (`stream_run.py:984-1013`), written to the
metrics JSON under the top-level `cold_start` key. It is a property of the
window, so it is computed per run rather than quoted as a constant. Nothing is scored separately on it yet.

---

## 5. The TigerGraph boundary

TigerGraph is the **graph of record and a paging boundary**, not a feature store.
[`gsql/README.md`](../gsql/README.md) holds the per-query contract; the summary is
**twelve `.gsql` scripts in five groups**, of which the installer runs ten —
`gsql/schema/` is deliberately never run by `tfgnn.tigergraph.install`.

| group | files | what it does |
|---|---|---|
| `schema/` | 2 | the DDL, plus the `event_seq` index the page walk needs |
| `validate/` | 3 | the census and hard integrity gates, the point-in-time topology gate, the snapshot and supervision manifests, and the bootstrap statistics the encoder is fitted from |
| `export/` | 5 | the label-free event pages and as-of label pages; the per-vertex-type stable-ID exports; the **range** pair (`tfgnn_export_transactions_range`, `tfgnn_export_memory_relations_range`); and the **fused** single-call page `tfgnn_export_fill_page_range` |
| `serve/` | 1 | single-seed temporal context, cutoff features, the leakage audit and the explanation path |
| `install/` | 1 | compile and install every query above |

The surface is **33 registered queries across three least-privilege roles** —
TOPOLOGY (label-free bulk export and profiling), SUPERVISION (reads labels), and
ONLINE (single-seed serving and debugging). One query does not run at full scale:
`tfgnn_validate_point_in_time_topology` OOMs the instance at 43.8M transactions
and needs to page. It is a validation query, not an export dependency.

**The fused page query is the primary read path when it is installed.** The
client probes the catalog and takes the cheapest contract available — one call
per page instead of three, joined on `event_seq` rather than `transaction_id`.
That is why `export/` carries five scripts rather than the three the label-free
description implies.

**The serve group is installed but barely wired.** Only
`tfgnn_get_temporal_context` has a Python caller (`serve/latency.py:44`);
`tfgnn_get_cutoff_features`, `tfgnn_audit_temporal_context` and
`tfgnn_party_link_explanation` have none, and the registry's declared parameters
for all four disagree with the shipped GSQL signatures, so none is callable
through `queries.get(...).bind(...)` as written. That is a real gap between the
serving design and the serving code, and it is the first thing to fix before any
end-to-end latency claim.

**Entity resolution is not in this repository.** It ran once against the corpus
before the corpus was loaded. Entity membership therefore reaches the model as a
**relation**, never as an id column: there is no `re_id` anywhere, and
reintroducing one would be a 25,000-way identity feature (`D-R6`). Note that the
`Identity_Document` vertex and its edges are tokenized-PII schema, not entity
resolution.

**Per-batch GSQL sampling is not viable, and that is measured rather than
assumed:** a live per-batch neighbor query costs ~28.4M edge visits per batch,
which is 21–72 days per epoch. That is the standing justification for holding the
neighborhood in-process and sampling it there, and it is why a
live-remote-backend sampling pattern does not transfer here.

Whether 43.8M events need to be resident in TigerGraph at all is a live question:
a full sequential scan read exactly once is the access pattern a graph database
is worst at. The vertex stays, because the export queries page off it and nothing
has been named to replace them. Serving is the opposite shape — one seed, one
neighborhood, one forward pass — and that *is* the access pattern a graph
database exists for.

---

## 6. The capacity limit in the sampler

**The merchant channel is the corpus's one strong two-hop signal, and it is
measured rather than assumed:** 1,688 of 3,692 merchants carry fraud, 27 of them
over 100 distinct compromised cards, one at **1,809**, and a single merchant
accounts for 5,486 fraudulent transactions — **10.5% of all fraud in the corpus**
([`CORPUS_PROFILE.md`](CORPUS_PROFILE.md), "Merchant breach cohorts"). The
path is exactly two hops, so
two layers suffice *structurally*, under `--hops 2 --layers 2`:

```
layer 1:  cohort card c2  ──(transacted)──▶   M     # c2 shopped at M before t
layer 2:  M               ──(rev_transacted)──▶ c   # c shopped at M before t
head:     h_c, which now carries M, which now carries c2's memory
```

The problem is not the layer count and not a merchant-level aggregate — that is
`fraud_proximity`, permanently refused. It is **capacity**. The buffer keeps
`--slots` neighbors per entity, **16 by default** (`stream/batching.py:84`),
evicted by recency; hop-1 reads at most `--fanout`, also 16; and the hop-2
expansion reads only the `--fanout2` most recent of those, **8 by default**
(`batching.py:89`). `__post_init__` refuses `fanout > slots` outright
(`batching.py:109-115`) and `fanout2 > slots` whenever `hops == 2`
(`batching.py:116-120`); at the shipped `fanout == slots == 16` the `--fanout`
knob **caps nothing** — a sweep over `--fanout` alone measures the same
configuration every time.

The corpus averages 11,864 transactions per merchant over three calendar years
(~11/day), so 16 slots is roughly a day and a half at the *average* merchant and
far less at a hub — and the hubs are the whole point. A cohort card that shopped
at the breached merchant even a few days earlier is evicted long before it can be
sampled.

**At the shipped `hops = 1` the cohort path is not sampled at all**
(`batching.py:88`); at `--hops 2` it is sampled, bounded by `--fanout2` out of
those 16 slots, and it is only *used* if `--layers 2` is set too. The refusal is
one-directional: `--hops 2 --layers 1` is accepted, samples the path, and then
discards it.

**The store is built for this; the eviction policy is not.**
`stream/neighbors.py`'s `TemporalNeighborStore` stamps every slot with its own
`ts_ms`, so the strict `<` cutoff is a comparison on stored data rather than an
assumption about insert order; `reset()` clears the buffers at epoch start
alongside the memory reset; and `bytes_held()` states the budget — **272 B/entity
at 16 slots, constant in the length of the stream.** PyG's `LastNeighborLoader`
is deliberately not used anywhere in `src/`: it carries no per-slot timestamp, so
it can only answer "the last `size` inserted" rather than "neighbors strictly
before *t*".

What did **not** ship is the eviction *policy* the fan-in actually needs.
Eviction is pure recency — the ring overwrites in place and `sample` returns the
most recent valid slots — so `D-O1`'s leaning (a reservoir over a trailing window
on the merchant side) is unbuilt, and with it the only thing that would put a
2–30-day-old cohort in a hub merchant's buffer. `D-O2`'s card-side dedup by
merchant is unbuilt too: `insert` writes every edge, so a weekly grocery run
still evicts a single visit to the breached merchant.

**Gate it before training, not after, and gate it without a label.** A run
already reports `endpoint_coverage` — the share of window and test rows whose
Card and Device endpoints were resolvable (`stream_run.py:922-930`). What is
*not* reported is the neighbor-store side: `StreamBatcher.coverage()` exists and
has no caller — it is the only consumer of `TemporalNeighborStore.coverage()` —
and the *time span* those 16 slots cover is derivable from the stored `ts_ms`
and is not measured at all. A
hub merchant whose 16 slots span less than the 2–30 day breach horizon is the
ceiling on what any layer count can achieve, and it can be stated without ever
touching `fraud_label`. `tfgnn_profile_temporal_fanout` is the shipped standalone
query for hub degree over a lookback window. Reach must never become a hook
inside the sampler: a sampler that preferentially kept the breach cohort would be
a sampler reading the label.

---

## 7. What this architecture supports claiming

**A paired margin on identical inputs.** Unless `--no-tabular` is passed, every
run also fits a reference model —
scikit-learn's `HistGradientBoostingClassifier` — on the *same* encoder columns,
the same causal split and the same label clock, and reports the difference as
`delta_vs_hgb_raw` with a paired bootstrap interval. That comparison is what
bounds the claim: if the model does not clear the reference with an interval
excluding zero, the memory and the R-GCN added nothing over the same columns with
no graph and no sequence. The transferable result is that **margin**, not an
absolute AUC-PR — the corpus is synthetic, so no absolute detection rate
transfers, while a margin measured on identical inputs does.

**A per-column ablation control on the same stream.** `--controls <column>`
re-runs the model with one encoder column masked out
(`stream_run.py:1982-1996`), reusing the window already in RAM rather than
re-paging it: column statistics are fitted independently, so masking the encoded
matrix is bit-identical to refitting without that column. The reference model is
**re-fitted per configuration** on the same ablated columns, so a control
compares an ablated model against an equally ablated tree. The strongest form of
the result is threshold-free: the *ablated* model beating the reference that
still **has** the column cannot be explained by that column at all.

**A null floor, when the evaluation window is long enough to have one.** The
nulls in `train/baselines.py` are label-based, and on a test window shorter than
the 30-day fraud-confirmation delay not one test fraud is ever confirmed inside
it, so every null returns a constant, its AUC-PR equals prevalence to seven
digits, and "model beats null" reduces algebraically to `model − prevalence`.
`is_degenerate` and `is_uninformative` exist so a caller can refuse to report
one, and the runner has a `NO_INFORMATIVE_NULL` branch. **A margin over a
degenerate null is not a result**, and the correct outcome on a short window is
to report no null margin at all rather than a flattering one.

**What this architecture does NOT support claiming, and the omission is the
point.** Per-mechanism recall: an aggregate AUC-PR cannot distinguish *"caught
the merchant-breach pattern"* from *"caught card-testing twice as well and
breaches not at all"*. The corpus carries no mechanism labels, so that resolution
is unavailable and an aggregate number is all there is. Anyone reading the result
should know which question it cannot answer.

**And one gap is larger than the rest.** There is no label-free *structural*
null — no degree-preserving rewire, no permutation control that would answer
*"is the memory carrying structure, or activity volume?"*. The R-GCN's node input
is memory, and memory is shaped by gradients on `fraud_label`, so every input to
every layer is label-derived by construction and no artifact can be audited by
inspection. The only evidence that a reported lift is not pipeline leakage would
be the same pipeline producing no lift on a null-structure control. Until one is
built, that evidence is absent. See
[`DECISIONS_LEAK_CONTROL.md`](DECISIONS_LEAK_CONTROL.md) D7.1.
