# Decisions

What this project decided, and why.

Readable from zero: you do not need to have seen the pre-pivot project. Where a
decision only makes sense against something that was tried and cost something,
the measurement is quoted inline with where it came from.

**Numbering.** This file owns the `D-P` (pivot), `D-M` (model), `D-T` (time),
`D-C` (corpus), `D-R` (retired) and `D-O` (open) series.
`docs/DECISIONS_LEAK_CONTROL.md` owns `D0`–`D10`, `D-L1`, `D5-R1`/`D5-R2` and
the `D-N` series. Leak decisions are **cross-referenced, never restated** here —
two copies of a leak rule is how the copies diverge and the weaker one gets
enforced.

The authority order, when two documents disagree:
[`CORPUS_PROFILE.md`](CORPUS_PROFILE.md) for anything about the data, then this
file, then the GSQL and Python headers. **Source paths under `src/tfgnn/stage2/`,
`src/tfgnn/stage4/`, `src/baseline/` and `features_meta.py`, and GSQL paths under
`gsql/identity/`, `gsql/aggregates/`, `gsql/lifecycle/`, `gsql/prepare/`,
`gsql/projection/` and `gsql/topology/`, belong to the pre-pivot tree and no
longer resolve**; they are kept as the record of what
was measured and where, not as navigation.

---

## 1. The pivot

### D-P1. One supervised graph neural network scores one payment transaction and emits a logit

No baseline arms, and no comparison harness. The project was previously a
multi-arm harness that fed graph embeddings to a tabular model and asked "how
much does the graph add on top of what the tree already has?" That framing is
retired — see D-R4.

Three reasons for the pivot, in order of weight.

**1. The graph was structurally degenerate, so no graph model could have won.**
1,027 merchants served 68,618 cards and **one merchant reached 51% of all
cards**. `Card_Card` came out ~92% dense with weights that measured coincidence;
WCC produced 629 components of which 628 were isolated pairs; 16 of the community
columns were constant. The negative result was a fact about that corpus's
topology, not about graph learning. This is the heaviest reason because it means
the experiment never tested what it was built to test.

**2. The comparison design capped what any GNN could contribute.** Handing 128
dense dimensions to a tree that thresholds one dimension at a time is the worst
available consumer for an embedding, and every arm was scored *after* the tree
already held the strongest hand-built features. The nine row-temporal features
were worth **+0.3482**, roughly **35×** the entire 37-defined/16-surviving graph
block (**+0.0098**); `row_pair_gap_seconds` alone was **16.6% of total gain**
(first visits 7.97% of rows, P(fraud | first visit) 0.801% against
P(fraud | repeat) 0.071% = 11.3× enrichment, and 99.2% of first visits were
legitimate). An embedding entering last, into a tree, against that, has nothing
left to explain.

**3. The goal changed.** The target became scoring a payment transaction as it
arrives, not generating features for a downstream tabular model. A scoring model
has no arm table.

### D-P2. Reason 1 has an expiry date, and that changes what goes on the record

Degeneracy was a property of a corpus with 1,027 merchants. The resident corpus
has **3,692**, and the fan-out is no longer degenerate: 27 merchants are the
common point of purchase for over 100 distinct compromised cards each, one for
1,809 ([`CORPUS_PROFILE.md`](CORPUS_PROFILE.md)). So every retirement justified by
"the structure was degenerate" must be re-justified on a ground that survives
that, or it will be correctly re-proposed.

The worked example is `Card_Card` / `Merchant_Merchant`: the reason on record is
**leakage, not utility** (D-R3). `src/tfgnn/stage2/schema_spec.py` is explicit
that the utility argument expires if merchant churn is fixed upstream, so the
utility argument must not be the one recorded.

### D-P3. What replaces the arm table as evidence

There is one model, so there is no lift to report. Two instruments replace the
comparison, and both are pre-committed rather than chosen after the fact:

- **The tabular reference model** (`src/tfgnn/train/tabular.py`): a
  `HistGradientBoostingClassifier` on the same encoder columns, the same causal
  split and the same label clock, reported as `reference_models.hgb_raw`. It is
  not an arm — it never receives an embedding and never competes for the
  checkpoint. It answers the one question the null baselines cannot: how much do
  the temporal memory and the R-GCN add over the same columns with no graph and
  no sequence. If the fused model does not clear it on AUC-PR with a paired
  interval excluding zero, the graph added nothing.
- **The paired null-structure run** (`D7.1`, promoted from a listed item to a
  gate). A run without a paired null-structure regenerate reports nothing.

Both are read on **val** for any architecture choice. Test is read once
(`D-N9`).

**Per-mechanism recall is not one of them, and cannot be.** The pre-pivot plan
was to join a diagnostics table and report recall on the contagion mechanism
separately, because an aggregate AUC-PR cannot distinguish "caught contagion"
from "caught card-testing twice as well and contagion not at all".
The resident corpus was loaded outside this repository and carries no mechanism
labels, so that instrument does not exist. This is a real loss of resolution and
is recorded as such rather than quietly dropped.

---

## 2. The model

The forward pass, in full:

```
s, last_update = memory(n_id)                     # READ before any update
x_dict = {"card": s[is_card], "merchant": s[~is_card]}
h = HeteroConv({rel: TransformerConv(memory_dim, out_dim // 2, heads=2,
                                     edge_dim=<per-key>)}, aggr="sum")  x2 layers
logit = MLP([h_c, h_m, h_c * h_m, s_c, s_m, phi(age_c), phi(age_m), x])
memory.update_state(...); neighbors.insert(...)   # WRITE after
```

### D-M1. The fusion point: the R-GCN's node input IS the TGN memory vector

`x_dict` is a **partition of the memory table**. Nothing is concatenated onto it.
`memory_dim = 100`.

The reason is not elegance, it is that concatenating static node features moves
each conv's `in_channels` off `memory_dim`, and `ChunkedTGNMemory`'s `GRUCell`
couples that dimension end to end. Merchant category and account age reach the
model through the head's `x` and through `raw_msg` instead.

Three consequences, all load-bearing:

1. **There are no featureless node types and no `Embedding(1, hidden)`
   adapters.** Every R-GCN node input is a real per-entity state vector.
2. **R-GCN node types == memory-bearing types == {Card, Merchant}**, an
   invariant true by construction rather than by review. `NodeSpace`
   (`src/tfgnn/stage4/model.py:124`) is `n_cards + n_merchants` and gains a type
   predicate (`index < n_cards` is a Card). There is no third offset.
3. **`Card` and `Merchant` keep almost no attributes.** Neither vertex has a
   feature role left, so the ~26-attribute build-output block on each is deleted.
   This will feel wrong to the next reader; it is not wrong. Memory is the
   component whose job is per-entity state.

### D-M2. Two message-passing layers

The compromised-merchant contagion path is exactly two hops:

```
layer 1:  cohort card c2  --(transacted)-->      M      # c2 shopped at M before t
layer 2:  M               --(rev_transacted)-->  c      # c shopped at M before t
head:     h_c, which now carries M, which now carries c2's memory
```

A third hop (`c → M → c2 → M''`) tells you where the cohort went next, which is
diffuse, and re-opens the neighborhood explosion Stage 2 had to cap. The ring
path is shorter still: `c --(shares_pii | same_entity | same_holder)--> c2` is
**one hop** to a sibling card's real memory and two to that sibling's merchants.

2 versus 3 is open (`D-O3`) and must be settled per mechanism, not on an
aggregate delta. Note what the layer count is **not**: it is not the binding
constraint on contagion. The merchant-side fan-in is (`D-O1`).

### D-M3. The four PII kinds collapse to ONE relation key with a multi-hot edge feature

`(card, shares_pii, card)` is one relation key carrying
`pii_kind ∈ {0 device, 1 ip, 2 phone, 3 street_address}` as a 4-dim multi-hot,
not four relation keys.

**The conjunction argument, which is representationally decisive.** The ring
mechanism is "k parties share phone AND device AND address" — a conjunction. As
four keys, a ring pair appears as three parallel edges in three relations and
`HeteroConv`'s `aggr="sum"` adds three messages of identical form: three times
the magnitude with **no representation of the conjunction**. As one key with a
multi-hot, "a shared device outweighs a shared IP" is learnable as an attention
weighting, because `TransformerConv` routes `edge_attr` into the attention logits
through `lin_edge`.

**The measured rare-relation precedent.** In the old load, **7 `Same_As` edges
over 7,918 parties** left that relation inert. Four keys over two layers is
~700k weights fitted on four disjoint and unequal samples; pooling them into one
weight matrix is the fix, and it is the same parameter-sharing argument that
gives all five relations one shared time encoder (`D-T3`).

**Per-kind attribution does not need separate relation keys.** A TigerGraph
`DISCRIMINATOR(endpoint_kind)` would be invisible to `HeteroConv` anyway; the
collapse is an edge **feature**, not a discriminator.

The export is **long, one row per (pair, endpoint kind)**, so the multi-hot and
the minimum endpoint degree are aggregated **per seed** over admitted rows rather
than baked into the export. That is what killed `shared_endpoint_count`: a
whole-corpus count on a time-gated edge is the
`Has_Interaction_With_Merchant.txn_count` trap landing on the ring channel, where
the count is exactly the quantity that grows as the ring assembles.

`Party_Has_Std_City` / `_Postcode` / `_State` are **excluded**, not down-weighted:
`gsql/schema/schema.gsql` forbids them in the identity edge set because ~8,000
parties over a few dozen cities is ~100 parties per city, and at 200,000 parties
it is 25× worse. Geography's useful form is per-pair and already ships:
`pair_home_distance_km`.

### D-M4. The three identity relations are DERIVED AT EXPORT, not DDL edge types

`same_holder`, `same_entity` and `shares_pii` are **export products**, derived by
`gsql/export/exports_relations.gsql`. No `Card_Same_Holder`,
`Card_Same_Entity_Card` or `Card_Shares_{Device,IP,Phone}_Card`
vertex-to-vertex edge is declared.

The repo's own precedent settles it. `gsql/export/export_graph_edges.gsql:79`
says of `Party_Shares_Device` / `Party_Shares_IP` that they are "NOT database
edge types. Each is derived HERE, per page" — the schema is untouched.

Three further reasons, each independently sufficient:

- A physical UNDIRECTED edge with no DISCRIMINATOR sits on the `(FROM, TO)`
  upsert key this repo already paid for on `Has_Interaction_With_Merchant`, so a
  per-edge `build_id` cannot detect a stale row — it is silently overwritten.
- Each new edge type would need its own reset path in a lifecycle layer r4
  deletes (`D-R2`).
- At r4 scale the materialized card-to-card projection is arithmetically
  impossible. The top merchant alone reaches ~25,000 cards, so one merchant
  contributes `C(25009, 2) ≈ 3.1e8` pairs.

The three relations share one admission shape — `onset_event_seq <
seed.event_seq`, strict — rather than a per-relation invented name. That is
`D8.1`'s argument carried over intact: one identically-named field on every
filterable element, so the filter expression is byte-identical for warm-up,
train, val and test, and a bug fails loudly on training data instead of quietly
on test data.

`same_entity` is kept **separate** from `same_holder` rather than merged.
Same-holder is an exact issuance fact; ER is a probabilistic match carrying a
score and a provenance stamp. They have different leak surfaces and must be
independently ablatable — one shared weight matrix makes it impossible to ablate
the ER channel without also ablating the certain one. The gate that keeps them
from being one signal under two names:
`|same_entity \ same_holder| / |same_entity| > 0.9`.

The ring path runs **pairwise over `Same_As`**, never through the
`Resolved_Entity` hub. A scalar visibility stamp on a star hub cannot express
pairwise co-resolvability: in component `{A,B,C,D}` with `Same_As` `A-B@100`,
`C-D@100`, `B-C@9000`, every member's minimal evidence chain maxes at 100, so all
four admit at rank 100 and a seed at rank 200 reaches `A → entity → D`, a link
that exists only because of rank-9000 evidence. `resolved_at_*` on the derived
pair is therefore the **bottleneck**: `MIN over paths of (MAX along path)`,
chain length capped at 3 hops.

### D-M5. Identity fan-in is NOT last-N; card↔merchant must be

Recorded as `D-N3` in `docs/DECISIONS_LEAK_CONTROL.md`; stated here because it is
a model-capacity decision and the two records must not diverge.

The static relations are taken **in full up to a hard cap**, with truncations
counted and reported, never gated to zero. Last-N or a fan-out cap makes the
sampled degree `min(true_degree, cap)`, so with rings at 12–150 members and a cap
of 10 the model sees 10 for every large ring and the signal saturates exactly
where it matters most. Ring size is the signal.

Card↔merchant is the opposite case and **needs** last-N, because one merchant
reaches ~10% of cards. The identity relations are O(200k) edges in total and need
no cap for cost reasons at all.

This is a **utility** finding, not a leakage one, and must not be settled on
test.

### D-M6. No node type other than Card and Merchant

`Party`, `Resolved_Entity`, `Device`, `IP`, `Phone`, `Street_Address` and the
other PII value vertices are **not** PyG node types. They survive as export-side
sources for the three derived Card↔Card relations and as the inspection surface
for the identity gates.

`TGNMemory.update_state(src, dst, t, msg)` takes exactly one src and one dst per
event, and a payment is a `(card, merchant)` event. A `Party` has no payment
events, so a Party memory row would be `gru(0, 0)` forever: a per-type constant,
which is either dead weight or the learnable per-node ID embedding `D3d` forbids.
Because the fusion point is that the R-GCN's node input **is** the memory vector
(`D-M1`), a type with no memory row cannot be an R-GCN node type either.

Stage 2 had already half-argued this for Device/IP
(`src/tfgnn/stage2/schema_spec.py:265-277`: with featureless endpoints and mean
aggregation, a bipartite `Party→Device` edge can only ever deliver a constant
"has a device" bit). r4 pushes it one hop further, to Card↔Card, so the sibling
card's **real memory** arrives in layer 1.

The measured shape of getting this wrong: every ring hop through a Party or a
`Resolved_Entity` would pass a permanently-zero vector with `last_update == 0`,
reproducing the "structure but no recency" defect that scored attention **0.3824**
against memory-only **0.3964**. Routing through Party is also longer:
`d → q → p → c` is three hops to reach another card's real state, and two layers
deliver only a constant party vector plus a degree count.

### D-M7. `raw_msg` and the head's `x` are two different tensors

`src/tfgnn/stage4/model.py:382` passes `raw` to `self.head(...)` and
`:385` passes the same tensor to `self.memory.update_state(...)`. **Split them.**

This coupling is exactly how the 2026-08-03 head-fairness widening
(`MESSAGE_COLUMNS = FACT_MESSAGE_COLUMNS + GRAPH_FEATURES + TEMPORAL_FEATURES`)
pushed 37 build-scoped graph columns into memory, of which 21 were dead, so ~44
of 96 input slots carried nothing and the run scored **0.1888** against
memory-only's **0.3964**.

The two widths are contract constants, restated here because
`IdentityMessage.out_channels` (`raw_dim + 2*memory_dim + time_dim`) and
`FraudHead`'s first `Linear` both derive from them:

```
raw_dim = 8 + K_chip + K_err + K_mcc
x_dim   = 26 + K_chip + K_err + K_mcc
```

The division rule: everything **per-card and running** — the 1h/24h counts, the
24h amount, the gap ratio, tenure, the decline count — goes in `x` and **not** in
`raw_msg`, because memory is the component whose job is running per-entity state.
Handing it a precomputed summary duplicates what it is being asked to learn.
`row_amount_z` is deliberately in **both**: the head reads the instantaneous
value, memory integrates the *sequence* of z-scores into persistent "this card
has been running hot" state, and a GRU is poor at variance estimation, so this
bootstraps rather than short-circuits.

`raw_msg` is the only channel by which per-event information reaches memory and,
under `IdentityMessage`, the only channel with no learnable transform in front of
it, so every field arrives pre-scaled and pre-encoded. Its column list is
hash-locked (`D5-R2`).

### D-M8. v1 carries no per-event edge features on the card↔merchant keys

`edge_attr` for keys 1–2 is the time encoding alone, dim `time_dim`. Per-event
facts reach the model through `raw_msg` and the head's `x`, which is where the
fusion point puts them.

A 112-dim per-event edge tensor was proposed and does not close. The sizing was
never done: a side table aligned to `LastNeighborLoader`'s per-epoch `e_id`
counter is `36e6 × 112 × 4 B ≈ 16 GB` resident, for a buffer whose live rows are
only `num_nodes × N`, in a repo that sizes everything per node (168 B/node at
N=10; the 11,406 B/node measurement that produced `ChunkedTGNMemory`). The slot
map also pinned `has_error` at 108 and pair depth at 111, which requires exactly
5 `use_chip` modes while the same proposal asked what that cardinality is.

Mechanical warning that must survive into the code comments regardless:
`LastNeighborLoader.insert` computes
`e_id = arange(cur_e_id, cur_e_id + n).repeat(2)` and `reset_state()` sets
`cur_e_id = 0`, so `e_id` is a **per-epoch counter, not a transaction id**. Any
future per-event edge tensor must be aligned to `insert()` order or every edge
silently reads another edge's amount. Widening is `D-O4`.

---

## 3. Time

### D-T1. `event_seq` orders; `unix_time` drives the encoder, in seconds

| quantity | job | never |
|---|---|---|
| `event_seq` | sort key in `stream.load_stream`, batch boundaries, `assert_ordered`, every GSQL cutoff, the admission filter on the three static relations | a feature; a time-encoder input |
| `unix_time` | drives the **time encoder** as a delta in seconds; populates `TGNMemory.last_update` | a feature in absolute form |

`event_seq` is a **dense tie-free rank over `(unix_time, id)` from 1**, and the
`id` is derived **from** the rank (`id = 't%09d' % event_seq`), so the rank is
reproducible from the two columns by construction and `assert_ordered` still
holds. Ties in `unix_time` are harmless: `last_update == t` gives age 0, which
the clamp handles.

Three call sites change:

1. **`src/tfgnn/stage4/model.py:212`** computes
   `age = (t - last_update[edge_index[0]]).clamp(min=0)` in `event_seq` **rank**
   units and `log1p`s it. Replace with a seconds delta. The defect is that rank
   measures **stream position**, not elapsed time, so the encoding is distorted
   by the diurnal and seasonal volume multiplier while the docstring claims
   elapsed time. (Do not repeat the supporting figure some drafts carry:
   `last_update` holds a **global** `event_seq`, so an idle week is ~4.6e5 ranks
   at 0.76 events/s, not ~2,700. The encoding is wrong in kind, not by 170×.)
2. **`src/tfgnn/stage4/model.py:335-341`** — the `TypeError` guard is right that a
   float raises inside `update_state` and wrong in its remedy: it instructs the
   caller to pass `event_seq`, which is what put `last_update` in rank units.
   Rewrite it to require an **integer seconds** tensor and add a companion
   assertion that the stream is sorted by `event_seq`.
3. **The stream exports `unix_time` as int64.** `TGNMemory` keeps `last_update`
   as a **Long** buffer and index-puts into it, so an int32 source raises "Index
   put requires the source and destination dtypes match" from inside PyG — and
   the existing guard rejects only *floating* dtypes, so int32 passes the
   tripwire and fails deeper, in the confusing place the guard exists to avoid.

### D-T2. `ChunkedTGNMemory` must override `_compute_msg`

The seconds correction is **not** mechanical. PyG's `TGNMemory._compute_msg`
computes `t_rel = t - self.last_update[src]` and hands it straight to
`self.time_enc`, which is `TimeEncoder = Linear(1, d)` followed by `.cos()`.
There is **no `log1p` and no clamp anywhere on that path** — this repo's clamp
lives only in its own `GraphAttentionEmbedding.forward`.

The consequence is worse than saturation. `.cos()` **wraps**, so a ~1.8e9-second
stamp does not saturate to a bound; it produces an essentially arbitrary value
that changes discontinuously with `t`. The affected population is not marginal:
every node's first appearance has `last_update == 0`, and so does every node with
an empty message store after the train→eval flush (`D-T7`), so `t_rel` equals
the raw absolute `t` — an absolute calendar stamp entering a learned encoder,
monotone in calendar time, on precisely the population a temporal split makes a
proxy (41.1% of test cards never appeared in training).

Override `_compute_msg` to apply the same clamp-and-flag treatment as `D-T4`.

### D-T3. One shared, 2-dimensional time encoder

Hoisted **out** of `GraphAttentionEmbedding`.
`src/tfgnn/stage4/model.py:164` instantiates `nn.Linear(1, time_dim)` *inside*
the module, so a `HeteroConv` version would create one encoder per relation key —
five encoders trained on five unequal samples.

Every delta is now in the same unit (seconds), so sharing pools all five
relations' data into one encoder. This is the same parameter-sharing argument
that collapses the four PII kinds (`D-M3`).

The encoder input is the 2-dim pair
`[log1p(clamp(age, 0, MAX_AGE_SECONDS)) * seen, seen]`.

### D-T4. `MAX_AGE_SECONDS`, and the `memory_seen` buffer

A node never updated has `last_update == 0`, which in seconds is 1970, so
`t - 0 ≈ 1.8e9` and `log1p ≈ 21` against ~14.7 for a real 30-day gap. **Encoding
node novelty as a continuous extreme is a calendar proxy**, because novelty
correlates with lateness in a calendar-split stream. Two mandatory pieces:

- **A `memory_seen` bool buffer** per node, set on first `update_state`. It does
  not exist today — `grep` over `src/` finds no such thing, despite `D3d`'s
  defense appealing to it as though it does. `last_update == 0` is ambiguous with
  a legitimate stamp and indistinguishable from a genuinely quiet card. This is
  the cheapest item in the design.
- **`MAX_AGE_SECONDS = 2_592_000` (30 days), provisionally.** Settled by the
  quantiles of `row_card_gap_seconds` and `row_pair_gap_seconds` over the
  training months (`D-O7`): set the cap at the 99.5th percentile of the card gap
  and confirm under 0.5% of rows saturate. **If a large share of PAIR gaps exceed
  it, the cap is erasing the long-dormant-relationship signal the contagion
  mechanism depends on** and must be raised or made per-relation.

### D-T5. Do NOT initialize `last_update` from `Card.first_seen_unix_time`

It looks safe — for a node's own first event `first_seen == t`, so the age reads
0 — and it breaks the moment the static Card↔Card relations enter the
neighborhood. A ring-mate card that has never transacted becomes a sampled
neighbor, its `last_update` holds a **future** `first_seen`, `now - last_update`
goes negative, and the existing `.clamp(min=0)` converts a future read into "just
active": the freshest possible value, on the neighbor that has never acted.

Clamp-at-`MAX_AGE` is the right answer. A never-active neighbor reads maximally
stale, which is true.

### D-T6. Memory resets at EPOCH start only, never at a split boundary

One stream, streamed in calendar order through warm-up → train → val → test.
Resetting at the val boundary scores val from cold memory and **depresses** the
metric — train/serve mismatch, not leakage — and the honest cost of *not*
resetting is that memory is state, so the memory in the model at the end of
training was built by the last epoch's weights rather than the selected ones.
That is what `rebuild_memory` (`src/tfgnn/stage4/train.py:246-261`) exists for,
and `D-N10` is the gate set that makes its use provable.

Warm-up (`split_id 3`) updates memory and contributes **no loss**. It runs in
`train()` mode under `torch.no_grad()` so that no mode switch happens mid-stream:
verified in the installed PyG, `train(mode=False)` flushes via
`_update_memory(arange(num_nodes))` then `_reset_message_store()`, and PyG's
`scatter(reduce="max")` uses `include_self=False`, so **any node with an empty
message store gets `last_update = 0`**. Today an epoch-start `reset()` masks
that; under this decision it would not. Val and test run as separate passes at
the end, and the fraction of nodes with `last_update == 0` is instrumented
immediately after each mode switch.

### D-T7. Ordering is a gate set, not a review item

Owned by `D-N8` in `docs/DECISIONS_LEAK_CONTROL.md`. The one fact worth stating
twice, because it invalidates the guarantee people believe the repo already has:
`assert_ordered` (`src/tfgnn/stage4/model.py:434`) is called **only per batch**,
on `item.event_time`, at `src/tfgnn/stage4/train.py:160`, `:232` and `:405`.
**Nothing compares batch N to batch N−1.** A `random.shuffle(batches)`, a
`DataLoader` with `shuffle=True` over the batch list, or concatenating val before
train passes every existing check and destroys the whole temporal guarantee
silently.

---

## 4. The corpus

**[`CORPUS_PROFILE.md`](CORPUS_PROFILE.md) is the description of the data and the
authority for every number.** The corpus is real, resident, and was loaded
outside this repository: 43,798,919 transactions over three calendar years,
3,692 merchants, fraud prevalence 0.1198%.

**D-C1 through D-C5 are RETIRED.** They specified an in-repo seeded generator —
200,000 parties, 25,000 merchants, 36M transactions over 18 months, six planted
fraud mechanisms with a diagnostics table, a top-merchant reach gate — for a
corpus that was never built. The spec is deleted; git history holds it. Nothing
in it matches what is loaded, and the two consequences that matter downstream are:

- **There are no mechanism labels.** Mechanism-stratified recall is not
  available, so the instrument D-P3 originally leaned on does not exist. See
  D-P3 for what replaced it.
- **There are no generator gates.** Contagion oracle strength, benign co-use
  rate, label-independent covariates and the reach band were all things a
  generator was to be *held to*. On a real corpus they become things to
  *measure*, and where they have been measured the answer is in the profile.

Two decisions from that section survive on their own merits, because they
constrain how this corpus is used rather than how a corpus was to be made.

### D-C6. Per-attachment identity stamps — the single premise the static relations rest on

Every `_at_onset` column assumes `Party_Has_Card` and `Party_Has_Device` / `_IP`
carry a **per-attachment** stamp: the moment that party was first observed
holding that value, so a device acquired in month 14 stamps month 14.

Under the pre-pivot stamping they did not. `Party_Has_Card` carried the party's
first-transaction rank — an observability lower bound, deliberately not the
destination's rank — and `Party_Has_Std_*` carried the party's first-seen rank,
identical on every tenure. Under that stamping, `MAX`-of-two-attachments is a
**rename**, `holder_card_count_at_onset` equals the party's **final** card count,
and `endpoint_party_degree_at_onset` reads the party's final PII set.

**Whether the resident corpus carries per-attachment stamps is unmeasured**, and
it is not something this document can assert on the corpus's behalf. The gate is
`D-N1`: for every party with ≥2 edges of a given `Party_Has_*` type, the count of
**distinct** stamps must exceed 1 for at least 60% of such parties, and the
corpus-wide fraction of parties whose stamps are all identical is reported. It is
measured on the loaded data, never inferred from a provenance label. **A corpus
that fails it is a lower-bound corpus and no `_at_onset` column may be built on
it.** Until the gate has run, every `_at_onset` column is provisional.

### D-C7. Splits are calendar time, read once

One stream, four UTC boundaries, no forward chaining and no k-fold. The measured
boundaries are in [`CORPUS_PROFILE.md`](CORPUS_PROFILE.md), "Splits implied
by the measurements", and implemented in
`src/tfgnn/data/splits.py`; warm-up updates memory and takes no loss, train takes
the loss, val owns every selection decision, and test is read **once** (`D-N9`).

Three rules bind regardless of where the boundaries land:

1. **The per-split row histogram is checked for exact equality against the
   manifest.** The dangerous direction is real training rows mislabeled as
   warm-up, which silently shrinks the training set and reads as a modeling
   result rather than an error.
2. **Row counts are not proportional to days**, so a proportionality check is not
   a substitute for the histogram.
3. **The evaluation windows must be fully mature.** This corpus adjudicates every
   legitimate row at exactly 120.0 days, so a window that is not mature carries
   rows whose label is asserted from evidence that does not exist yet — and
   `label_known` is the only correct filter. This is the constraint that makes
   the usable stream 120 days shorter than the corpus.

A fourth rule was inherited from the generator era and **no longer holds as
stated**: seasonality was to be *shaped* so that fraud prevalence stayed flat
month to month and `split_id` could not become a partial label proxy. On a real
corpus, prevalence is whatever it is. If it drifts across the split boundaries,
that is a measured hazard to report, not a generator parameter to retune.

---

## 5. Retired, with what replaced each

### D-R1. The six forward-chaining builds

```
b_train_f1  cutoff  4,898,618   serves split 0
b_train_f2  cutoff  9,797,235   serves split 0
b_train_f3  cutoff 14,695,853   serves split 0
b_train_f4  cutoff 19,594,470   serves split 0
b_val       cutoff 24,493,087   serves split 1
b_test      cutoff 25,885,128   serves split 2
```

**Retired.** Replaced by one calendar-split stream (`D-C7`).

The builds existed so that every row read features fitted strictly below its own
cutoff. r4 has no fitted per-entity quantity to scope: its features are either
**per-row**, anchored at the row's own timestamp and taking no cutoff at all (the
row-temporal block), or **per-node state advanced by the stream itself** (memory).
With no cutoff to recompute anything under, a per-entity aggregate's only
obtainable value is the whole-corpus one, which is why `D-M1`'s attribute
deletion is total rather than partial.

What goes with them: `Payment_Transaction.causal_fold`,
`FOLD_SOURCE_CAUSAL` (`src/tfgnn/tigergraph/plan.py:267`), the fold `MapAccum`s
in `gsql/prepare/derive_build_plan.gsql`, the `causal_fold` entry in
`FACT_ORDERING`, and `assert_cardinality.gsql`'s three-clause cross-consistency
check. That last one was doing real work by redundancy, and it is replaced
explicitly: split boundaries are asserted as four pairwise-disjoint,
calendar-ordered `[min(unix_time), max(unix_time)]` intervals rather than by
trusting the integers to sort.

### D-R2. `gsql/lifecycle/reset_build.gsql`

**Retired**, and with it `schema.gsql`'s maintenance rule that every
build-scoped attribute must be added to `reset_build` in the same commit.

Replaced by **nothing**, and that is only safe because the deletion of
build-scoped attributes is **total**: 26 attributes on `Card`, 25 on `Merchant`
(a near-identical block, one attribute shorter — `Card` carries
`max_amount_in_interval` and `max_txn_count_in_interval` where `Merchant` carries
only `distinct_location_count`), and all six on `Resolved_Entity`. A *partial*
deletion would
leave columns frozen at whatever the last build wrote with nothing left to clear
them, and a `DEFAULT -1` column with no writer is worse than an absent one —
`-1` correlates with "appears later in time", so a future query that fills it
corpus-wide creates a calendar proxy in one commit. That is why the spec's
attribute list is exhaustive rather than illustrative.

### D-R3. The projections: `Card_Card` and `Merchant_Merchant`

`gsql/projection/02_card_card_with_weights.gsql`,
`03_merchant_merchant_with_weights.gsql` and both edge types are **retired**.

**The reason on record is LEAKAGE, not utility.** Their `weight` is a per-BUILD
count with no per-event time, so **no** sampler filter can make them
cutoff-correct: filtering on a last event deletes the pair's legitimate past,
filtering on a first event admits the pair while leaving the count window-wide.
The relation is `NOT_TIME_FILTERABLE`, full stop.

The utility argument (~92% dense, 628 of 629 components isolated pairs) is
**deliberately not** the reason, per `D-P2`: `src/tfgnn/stage2/schema_spec.py`
says it expires if merchant churn is fixed upstream, and 1,027 → 25,000 merchants
is that fix.

Replaced by the three derived Card↔Card relations (`D-M4`), which carry
per-attachment onsets and are therefore admissible per seed.

`Has_Interaction_With_Merchant` goes with them: its stated job was to be the
cutoff guard for the two projections. Its one useful column,
`home_distance_km`, was to move to a per-pair side file joined into the stream on
`(card_number, merchant_id)` as `pair_home_distance_km`. **That file was a
generator product and does not exist**, so the pair-distance feature is currently
unavailable rather than relocated. Also retired with the graph block:
`Community` / `Has_Community` (nothing wrote them; `cid` depended on `getvid` and
was never stable across reloads), `Merchant_Category` / `Merchant_Assigned`
(their six aggregates were near-global constants at 10 categories and worse at
24; category becomes a node property one-hot), `Card_Merchant_Transaction`
(deleted outright rather than kept-declared-and-unloaded: it carries duplicate
`split_id`, `is_online`, `use_chip` and `error`, so keeping it declared ships two
inconsistent representations of one fact), and `fastrp`, which ran on the
degenerate `Card_Card`.

### D-R4. The arm table

**Retired**, along with the `src/baseline/` tree that implemented it. Replaced by
one logit from one model (`D-P1`), and by `D-P3`'s instruments as evidence. The
ID is kept because `D-A1` and [`RESULTS.md`](RESULTS.md) both define the current
tabular reference model by contrast with it.

### D-R5. The paired-bootstrap lift machinery

`paired_bootstrap` and `bootstrap_aucpr` are **retired** with the baseline tree:
a paired bootstrap on the difference between two arms needs two arms, and there
is one model.

Replaced by the null-structure control (`D7.1`) and the tabular reference model
(`D-A1`) on val.

Reporting consequence, stated so it is not quietly lost: the null-structure
control **is** a paired comparison — the same pipeline on two corpora — so a
difference still needs an interval before it is interpretable at 0.13%
prevalence. Only the *arm table* is retired, not the requirement that a reported
difference carry uncertainty. This is a reporting requirement inferred from
`D7`'s own caveat, not a figure the spec supplies.

### D-R6. Target encoding

`TargetEncodingPlan` and `_target_encode` are **retired** with the baseline tree
— and would be refused on their own merits, so they must not come back as "a
merchant embedding".

Target/label encoding of `merchant_id`, category, `use_chip` or `error` is
`Merchant.fraud_proximity` in tabular clothing, and a 25,000-way identity is
entity fingerprinting. The measured price of fingerprinting in this repo:
`entity_scale.py` measured `avg_txn_amount` alone acting as a primary key for
14,363 cards, with train ROC-AUC rising 0.904 → 0.983 while test **fell** 0.896 →
0.829. The pre-pivot era also measured the model routing around a missing feature
by memorizing merchant identity, so this is a known attractor, not a
hypothetical. The sanctioned substitute is the **category one-hot**, on the
merchant **node** (never on the card↔merchant edge, where it is constant per
merchant and hands attention a low-cardinality merchant-identity proxy).

Also refused, for completeness, so nobody proposes them as the neural
equivalent: `nn.Embedding(num_cards, d)` or any learnable per-node ID embedding,
including "just for cards with enough history". 41.1% of test cards never appear
in training, so a lookup table has **no row** for them — the architecture does
not merely leak, it does not function.

### D-R7. `gsql/topology/tgn_window_neighbors.gsql`

**Retired.** Its reason for existing was the six forward-chaining cutoffs, and
there are none.

**Its cost measurement moves here, because deleting a file records nothing.**
Costed 2026-08-03: the obvious design — pass a batch of seeds, get their
neighborhoods — is **~28.4M edge visits per batch**, i.e. 1.05 full passes of
the relation to emit ~50k rows; at 4,784 batches per epoch that is **21–72 days
per epoch**. Dead. That is this repo's **only** measurement of per-batch GSQL
sampling, and it remains the standing justification for exporting the three
static relations **once** and sampling them in-process.

The query's other recorded property is worth keeping in mind for whatever
replaces `LastNeighborLoader` (`D-O1`): because everything it returned was
strictly earlier than everything the stream then inserted, last-N of the merge
**was** true last-N — per-seed exact, zero coarsening.

### D-R8. `LinkHead`, `objective == "link"`, `entity_embeddings()`, `replay_with_snapshots`

**Removed, not merely unused.** `src/tfgnn/stage4/model.py:297`, `:373`, `:390`
and `src/tfgnn/stage4/train.py:301`, `:354`.

Leaving `objective="link"` as a live switch means the model can silently optimize
something other than the task. And the export path must not exist at all, per
`D5-R1`: a supervised TGN's memory for an entity **is** a learned per-entity risk
score persisted across the stream — `Merchant.fraud_proximity`, learned. It is
legitimate **inside** the forward pass, because it is updated only from strictly
past events, never includes the seed's own contribution, and takes the label only
through the weights. It stops being legitimate the moment it is written out and
joined back onto rows: at that point it is a label-derived entity aggregate whose
cutoff nobody can state. **No artifact of this model — memory vector, node
embedding, logit — may be exported, written to a TigerGraph vertex attribute, or
joined onto a transaction row.**

### D-R9. D5

**Retired**, not reframed as a legitimate declared override.
`src/tfgnn/stage4/model.py`'s `*** 4a DELIBERATELY BREAKS D5 ***` framing only
made sense while a D5-compliant sibling arm existed to be compared against, and
the pivot deletes that sibling.

Bullet by bullet: bullet 1 (the fraud label never enters the GNN) is void, the
new model is supervised by design; bullets 3 and 4 (negative-collision check,
negative regime as a reported hyperparameter) die with the negatives; bullet 5
was a cost note. **Bullet 2 does not die, it changes shape**: the r4 "target" is
the transaction being scored, and its equivalents are the stream side-effects
`memory.update_state` and `neighbors.insert`, so the `(type, reverse_type)`
machinery is replaced by score-then-update sequencing (`D3b`, satisfied
structurally) plus the batch-seam check.

**Record the cost loudly.** Retiring D5 removes the project's only
**non-temporal** leak test. Under D5, any quantity could be audited by asking "is
it label-free". In r4 the R-GCN's node input is the TGN memory and that memory is
shaped by BCE gradients on `is_fraud`, so every input to every layer is
label-derived by construction and that question now always answers "no". **Every
leak question collapses into a TIME question** — which is why the ordering
tripwires must be exhaustive (`D-T7`, `D-N8`) and why `D7.1` becomes a gate.
D5's two silent jobs get explicit replacements in
`docs/DECISIONS_LEAK_CONTROL.md`: `D5-R1` (the no-feedback rule, above) and
`D5-R2` (the `raw_msg` allowlist hash).

Retired alongside, all in the leak-control file with their reasons: `D3c` (target
and reverse-edge exclusion — no target relation, no `REVERSE_EDGE` on any
message-passing key, no edge masks), `D8.1`
(`Payment_Transaction.visible_from_event_seq`, specified and never implemented —
its *argument* is carried over intact to the static relations' shared admission
field), `D8.2`–`D8.6` (`Ctl_Feature_Snapshot`, replaced by `run_manifest.json`
plus assertions that **raise**), `D8.7` (edge-level
`train_mask`/`val_mask`/`test_mask`), and `D-L1` (the dormant label block,
deleted from the DDL: as specified, a positive adjudication stamp **was** the
label bit for bit).

---

## 6. Open

The spec's ablation list, items 1-15, in the same order. Each carries the evidence that would
settle it and who pays for that evidence. Nothing here may be settled by
argument, and nothing here may be settled on test.

### D-O1. The merchant-side fan-in, and the sampler that replaces `LastNeighborLoader`

**The largest unbudgeted item in r4 and the binding constraint on the whole
contagion claim.** A top merchant at ~10% of 260k cards carries millions of
transactions, so `LastNeighborLoader`'s last-10 buffer spans **seconds** of its
stream and the breach cohort from 2–30 days earlier is long evicted. The path
exists in the data and is absent from every sampled batch.

`LastNeighborLoader` **cannot be tuned into the fix.** The installed buffer holds
exactly two tensors, `neighbors` and `e_id`, both `[num_nodes, size]`, and evicts
by `e_id.topk` — **there is no per-slot timestamp**. "Reservoir over a trailing
45-day window" is a *replacement component*, not a parameter.

- *Leaning*: reservoir-sample `K = 32` cards **uniformly over a trailing 45-day
  window** on the merchant side; card side last-`N` at `N = 32`.
- *Evidence*: `contagion_path_reach` over the regenerated corpus for the grid
  `N_card ∈ {10, 32, 64} × K_merchant ∈ {10, 32, 128} × {recency,
  trailing-window reservoir}` — for each contagion fraud row at `(c, M', t)`, is
  the breached `M` still inside `c`'s sampled merchant fan-in at `t`, **and** is
  any breach-window cohort card still inside `M`'s sampled card fan-in at `t`?
  That fraction is the **ceiling on what any layer count can achieve**. Gate the
  run on it, the way `card_merchant_degree_stats` gates a build.
- *Who pays*: engineering, not a sweep. A new buffer that stores a time per slot,
  resets per epoch alongside memory, carries its own memory budget and its own
  leak surface (any eviction rule reading anything but time is a sampler decision
  that needs its own argument). Plus the generator's
  `diagnostics/card_exposure` file, without which reach is not computable, and a
  **standalone** query over it — never a hook inside the sampler, because a
  sampler that preferentially kept the breach cohort would be a sampler reading
  the label.

### D-O2. Card-side dedup by merchant

A card averaging ~138 transactions over 18 months has `N = 32` nominally
spanning ~4 months, but cards revisit merchants, so 32 *edges* may be 6 distinct
merchants and a single visit to the breached merchant is evicted by a weekly
grocery run. The ring buffer has no dedup and this cannot be fixed by tuning `N`.

- *Evidence*: measure distinct-merchant coverage at `N = 32` on the new corpus.
  If it is below ~12, replace the card-side buffer with
  last-`N`-events UNION last-8-distinct-merchants and re-run the `D-O1` reach
  gate.
- *Who pays*: one instrumented pass for the measurement; a second buffer
  structure if it fails.

### D-O3. Two versus three layers

Decision is 2 (`D-M2`).

- *Evidence*: an ablation with fan-in held constant, reported **per mechanism**
  via the diagnostics join. An aggregate delta cannot distinguish "layer 3 helped
  rings" from "layer 3 hurt contagion".
- *Who pays*: two training runs, read on **val** (`D-N9`). Blocked on `D-O1`:
  ablating layers while the two-hop path is absent from the batches measures
  nothing.

### D-O4. Whether the streamed card↔merchant `edge_attr` is widened beyond the time encoding

- *Evidence*: (a) the byte sizing of a per-event side table (~16 GB at
  36M × 112 × 4 B) against the ring-buffer-aligned alternative
  (`[num_nodes, size]`, a materially different design that must be chosen
  deliberately), then (b) an A/B once the reach gate passes.
- *Who pays*: blocked on the declared `use_chip` / `error` / category
  cardinalities, which fix `edge_dim` and `raw_dim` as contract constants rather
  than run-time discoveries. That declaration is a generator-manifest
  deliverable and costs nothing but a decision.

### D-O5. `endpoint_party_degree_at_onset` versus as-of-seed-`t`

At-onset is static, cheap and one export column. As-of-`t` is strictly stronger —
an endpoint accumulating parties *between* onset and `t` is precisely a growing
ring.

- *Evidence*: build both for **Device only** (cheapest and strongest kind) and
  compare ring-mechanism recall.
- *Who pays*: a time-indexed degree series per endpoint plus a per-seed lookup,
  which moves the attribute from static to per-batch. That is the real cost, and
  it is why the comparison is scoped to one kind.

### D-O6. Whether the merchant fan-in may be stratified on FEATURES of the candidate card

E.g. prefer recent high `amount_z`. It would raise reach for a given `K` and it
reads no label — and it is one step from a sampler that does, and a stratified
sample changes the aggregation's implied distribution in a way the attention
weights cannot see.

- *Evidence*: if uniform-over-window reservoir at `K = 32` clears the `D-O1`
  reach gate, **refuse stratification and do not revisit**.
- *Who pays*: if it does not clear, stratification needs its own leak argument
  and its own null-structure run — a second full `D7.1` pair.

### D-O7. `MAX_AGE_SECONDS`

- *Evidence*: quantiles of `row_card_gap_seconds` and `row_pair_gap_seconds` over
  the training months. Cap at the 99.5th percentile of the card gap; confirm
  under 0.5% of rows saturate; check what share of **pair** gaps exceed it
  (`D-T4`).
- *Who pays*: one pass over the stream parquet. Cheapest open item here.

### D-O8. `IdentityMessage` versus a learnable message module

The case FOR is specific to this code and stronger than "add capacity":
`TGNMemory` **deep-copies** the message module into `msg_s_module` and
`msg_d_module`, and because `src` is always the card and `dst` always the
merchant, `msg_s_store` is keyed by cards only and `msg_d_store` by merchants
only — so a learnable module yields a card-specific and a merchant-specific
message function for free, which the shared `GRUCell` over a shared index space
cannot express. It also shrinks the GRU input from
`raw_dim + 2*memory_dim + time_dim` to ~128. The case AGAINST: with a shared
module a single `Linear` is nearly redundant with the GRU's own input projection,
and the paper's TGN uses identity, so the swap is an **architecture change** and
must be reported as one rather than absorbed.

- *Evidence*: a paired run at fixed seed with only the message module swapped.
- *Who pays*: one paired run. `raw_msg`'s normalization is not optional either
  way — no `Linear` repairs a 4.7e7-magnitude input.

### D-O9. `LastAggregator` versus `MeanAggregator`

`LastAggregator` picks the max-`t` message per node via `scatter_argmax`, so once
`t` is seconds two same-second events on one card **tie and the pick is
arbitrary**; and it already discards ALL but one pending message per node per
batch regardless of ties.

- *Evidence*: the fraction of `(node, batch)` pairs holding more than one pending
  event at batch size 4096. If it exceeds a few percent, `Last` is throwing away
  real events — and a burst of small probes followed by one large hit is
  precisely the card-testing mechanism, so the discarded events are the
  informative ones.
- *Who pays*: one instrumented pass.

### D-O10. `phi(age_c)` / `phi(age_m)` in the head

In TRAIN mode `last_update` lags by one appearance, so `phi(age_c)` is a noisy,
mode-dependent version of `row_card_gap_seconds`, which the same row carries
exactly. That is a train/serve mismatch, not a leak: it depresses the score and
scrambles attribution.

- *Evidence*: ablate them with the exact gaps present.
- *Who pays*: one paired run. They stay in the **attention** module regardless —
  there, per-neighbor `last_update` is the only recency available.

### D-O11. Whether the 36M events need to be in TigerGraph at all

The vertex stays for r4, because deleting it silently orphans
`gsql/aggregates/card_row_temporal.gsql` — the producer of the +0.3482 block that
is the project's only positive result — plus `card_interval_max.gsql`,
`card_home_distance.gsql`, `export_transaction_rows.gsql`,
`assert_cardinality.gsql` and `assert_edge_stamp.gsql`. `assert_edge_stamp`
matters most: it exists **solely** to prove
`edge_event_seq == Payment_Transaction.event_seq`, and remove the vertex and the
only verifier of that premise is gone, silently. But the underlying question is
live: a full sequential scan read exactly once is the access pattern a graph
database is worst at.

- *Evidence*: enumerate every GSQL query that survives the pivot and check
  whether any needs a transaction resident. If the answer is only the
  static-relation export plus `assert_cardinality` and `assert_edge_stamp`, and
  if the row-temporal block moves to the generator with a sampled GSQL
  reconciliation, the load is pure cost.
- *Who pays*: a timed **1M-row load on the target instance**, extrapolated
  linearly, plus a disk estimate. **There is no surviving calibration point in
  this repo** — the 27.4M-row load ran in a different instance and its wall time
  is recorded nowhere.

### D-O12. `Payment_Transaction.transaction_time`

Deleted as vestigial: a `DATETIME` rendering of `unix_time`, read by nothing,
144–288 MB at 36M rows. Format at report time.

- *Evidence*: name a surviving consumer that needs a `DATETIME`.
- *Who pays*: nobody. Absent a named consumer the deletion stands with its
  reason.

### D-O13. Whether 24 categories buy anything over 12

With the category aggregates deleted, the only consumers are the one-hot width
and the amount/repeat parameter table.

- *Evidence*: whether a 12-level grouping produces the same amount histogram and
  the same `P(fraud | category)` spread. If so, 24 is cosmetic.
- *Who pays*: a generator config change. 12 halves three one-hot widths
  (`K_mcc` in `raw_dim`, in `x_dim`, and the manifest enum).

### D-O14. The account-takeover arm's measurability

Device and IP hang off `Party`, so the only per-row resolution available is the
`Party_Has_Device` stamp plus a confinement window.

- *Evidence*:
  `P(fraud | this party acquired a new Device strictly within 14 days before this
  transaction) / P(fraud)` over warm-up + train. If the lift is under **2×**, the
  arm is unmeasurable and the choice is between per-transaction device columns
  (refused — 36M more edge objects, ~24% on the whole graph, for a 10%
  mechanism) and reallocating that 10% to contagion.
- *Who pays*: **one query.** Do not decide this by argument.

### D-O15. `Card.opened_unix_time` coverage

100% coverage is both the honest issuer and the dishonest simulation; a
missingness rate with a `-1` sentinel is the reverse. The column earns its place
because it is the only covariate that **predates** the first transaction —
`first_seen_*` *is* the first transaction, so its age is 0 at exactly the moment
cold start needs a signal, and `row_card_tenure_seconds` cannot see "issued, then
sat unused", which is the bust-out shape. It is consumed **only** as
`log1p(min(t - opened_unix_time, 365 days))` plus a `defined` bit, never
absolutely and never in `raw_msg`, because with a static subtrahend `t - const`
is `t` up to a shift and an uncapped age would be monotone in calendar time.

- *Evidence*: the feature's gain. Under ~2% of gain the coverage question is
  moot and 100% stands. Separately, on the **null-structure** regenerate: if
  capped card age carries more than ~5% of gain there, the column is reading the
  plan and is deleted.
- *Who pays*: one ablation, plus the `D7.1` run that is required anyway.

---

## Amendments after the streaming era's first full runs

### D-A1. `hgb_raw`: a tabular reference model, and why it is not `D-R4` returning

`D-R4` retired the tabular model as an **arm**: a competitor in a comparison
harness, scored after it, and used as a consumer of GNN embeddings. That
retirement stands. Nothing here reinstates an arm table, an embedding consumer,
or target encoding (`D-R6`).

What is added is narrower and answers a question `D-R4` never had to face,
because it only became live once the null baselines were measured rather than
argued about:

> **`baselines.is_uninformative` can reject every null at once.**

A constant scorer's average precision is exactly the prevalence. On a test
window shorter than the corpus's 30-day confirmation delay, the label-based
nulls degenerate to constants, and a run has been observed in which all five
nulls — including the label-free fan-out counter — landed at or below
prevalence. The runner now correctly refuses to report a margin in that case.
But refusing leaves the model's AUC-PR compared against *nothing at all*, which
is a worse reporting position than the circular margin it replaced.

`src/tfgnn/train/tabular.py` fits a `HistGradientBoostingClassifier` on the same
encoder columns, the same causal split, and the same label clock — sharing
`splits.supervised_mask` with `_step` so the two cannot drift. It is recorded
under `reference_models`, never in `ARMS`.

Constraints that keep this from becoming `D-R4` again:

- **Never an arm.** It does not appear in `ARMS`, is never checkpoint-selected
  against, and never enters the ablation grid.
- **Never fed an embedding.** Raw encoder columns only. That is the whole point:
  it is the no-graph, no-memory, no-sequence lower bound.
- **No new dependency.** `scikit-learn` was already pinned for
  `verify_against_sklearn` and `roc_auc_score`.
- **Fitted per config, not globally.** An ablation control compares an ablated
  GNN against an equally ablated tree. A single global fit would score every
  control against a full-column reference, which strengthens the comparator
  exactly where the control is trying to detect a weakening.
- **No target encoding.** `D-R6` is untouched; the tree sees the same 33 columns
  the model's head sees.

- *Evidence*: `delta_vs_hgb_raw`, a paired bootstrap on the same test rows. If
  its interval includes zero, the memory and the R-GCN did not pay for
  themselves on that window, and that is the finding.
- *Who pays*: one extra pass over the stream, free when `--max-replay-rows`
  covers the window. `--no-tabular` opts out.

### D-A2. Ablation controls are read against the tree, not in isolation

A control that drops a column and watches the score collapse cannot, on its own,
distinguish "this column is where the signal is **in this corpus**" from "the
model learned **nothing but** this column". Those call for opposite responses
and the same number is reported for both.

Running the identical ablation on `hgb_raw` separates them, because the tree has
no memory or graph to fall back on:

| GNN | tree | reading |
|---|---|---|
| collapses | collapses | a property of the **data** |
| collapses | holds | **model defect** — signal was available and the GNN did not use it |
| holds | collapses | the relational path is contributing beyond the row |
| holds | holds | the column was not load-bearing |

The runner prints this attribution automatically. It is the actionable case in
row two that justifies the extra fit.
