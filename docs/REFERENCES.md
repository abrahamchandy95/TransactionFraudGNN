# Upstream references

A catalog of the external sources this project draws on — what each one is, its
link, and what we take from it versus what we changed. **Reference only.** The
decisions themselves live in [`docs/DECISIONS_LEAK_CONTROL.md`](DECISIONS_LEAK_CONTROL.md)
and the DDL of record is `gsql/schema/schema.gsql`.

**TGN is the primary architectural reference**; R-GCN supplies the typed relation
layer inside the one model; SpotTarget is kept because the *retirement* of D3c is
checkable against it.

Source paths cited below under `src/tfgnn/stage2/`, `src/tfgnn/stage4/`,
`features_meta.py` and `gsql/aggregates/` belong to the pre-pivot tree and no
longer resolve. They are kept as the record of where
a claim was verified, not as navigation.

---

## The architecture

### TGN — Rossi et al., "Temporal Graph Networks for Deep Learning on Dynamic Graphs" (2020) — primary reference

https://arxiv.org/abs/2006.10637

The architecture of record. The citation is PyG's own, verified in the installed
package at `torch_geometric/nn/models/tgn.py:16-18`, whose `TGNMemory` is the
class this project builds on.

What we take from the paper unchanged:

| Taken | Where it lands |
|---|---|
| memory module: per-node state, GRU-updated from messages of strictly past events | `TGNMemory` / `ChunkedTGNMemory`, `src/tfgnn/stage4/model.py` |
| embedding module = graph attention over temporal neighbors with a time encoding per edge | `GraphAttentionEmbedding`, `src/tfgnn/stage4/model.py:164` onward |
| the identity message function | PyG's `IdentityMessage` (`tgn.py:191-198`): `cat([z_src, z_dst, raw_msg, t_enc])` |
| last-neighbor sampling of the temporal neighborhood | `LastNeighborLoader` (`tgn.py:228`) |
| score the event from memory as it stood **before** the event, then update | `TemporalFraudModel.step`, `src/tfgnn/stage4/model.py:382/385` |

What we change. Each is a reported departure, not an implementation detail:

1. **A typed `HeteroConv` in place of the paper's single homogeneous attention
   layer.** Five relation keys, one `TransformerConv` per key with a per-key
   `edge_dim`, `aggr="sum"`, 2 layers. The paper's dynamic graph is one edge type;
   ours carries three static Card↔Card identity relations alongside the two
   card↔merchant orientations, and those have different leak surfaces and must be
   independently ablatable.
2. **A supervised fraud head in place of the link-prediction objective.** The
   paper's benchmark task is future-link prediction; ours is a BCE logit on
   `is_fraud`. This is the largest departure and it is what retires D5: memory is
   shaped by label gradients, so no input to any layer is label-free by
   construction and **every leak question collapses into a time question**.
   `LinkHead`, `objective == "link"` and `entity_embeddings()` are *removed*, not
   left as switches.
3. **A seconds-based time delta.** r3 fed `event_seq` **rank** units into the time
   encoder (`src/tfgnn/stage4/model.py:212`), which measures stream position while
   the docstring claims elapsed time. r4 feeds integer seconds.

The fusion point is ours, not the paper's, and is easy to mis-read as
concatenation: **the R-GCN's node input IS the TGN memory vector.** `x_dict` is a
partition of the memory table into `card` / `merchant` rows and nothing is
concatenated to it, because concatenating would move each conv's `in_channels` off
`memory_dim`.

**Three mechanical facts about the reference implementation that our code must
override**, all verified in the installed PyG. They are properties of the upstream
code rather than of the paper, and a reader who trusts the paper's description
will not expect them:

- `TGNMemory._compute_msg` (`tgn.py:174-175`) computes
  `t_rel = t - self.last_update[src]` and passes it straight to `TimeEncoder`,
  which is `Linear(1, d)` then `.cos()` (`TimeEncoder`, `tgn.py:215-225` — the
  `Linear(1, out_channels)` at `:219` and the `forward` that returns
  `self.lin(t.view(-1, 1)).cos()` at `:224-225`). There is **no clamp
  and no `log1p` anywhere on that path** — the repo's clamp lives only in its own
  `GraphAttentionEmbedding.forward`. The consequence is worse than saturation:
  `.cos()` **wraps**, so a ~1.8e9-second stamp does not saturate to a bound, it
  produces an essentially arbitrary value that changes discontinuously with `t`.
  Every node's first appearance hits exactly this, because `last_update` is still
  0. `ChunkedTGNMemory` must override `_compute_msg`.
- `LastAggregator` (`tgn.py:201-208`) picks one pending message per node via
  `scatter_argmax(t, index, ...)`, so with `t` in seconds two same-second events
  on one node **tie and the pick is arbitrary**. Card testing is a burst of small
  probes then one large hit, often inside the same second, so the discarded events
  are the informative ones. `Last` versus `Mean` is an open item.
- `TGNMemory.train(mode=False)` (`tgn.py:181-189`) flushes with
  `_update_memory(arange(num_nodes))` then `_reset_message_store()`, and PyG's
  `scatter(reduce="max")` uses `include_self=False`, so **any node with an empty
  message store comes back with `last_update = 0`**.

**Swapping `IdentityMessage` for a learnable module is an ARCHITECTURE CHANGE to
be reported, not absorbed.** The case for it is specific to this code:
`TGNMemory` deep-copies the message module into `msg_s_module` and
`msg_d_module`, and because `src` is always a card and `dst` always a merchant, a
learnable module yields a card-specific and a merchant-specific message function
for free — which a shared `GRUCell` over a shared index space cannot express. The
case against is that the paper's TGN uses identity and a single shared `Linear` is
nearly redundant with the GRU's own input projection. Settled by a paired run at
fixed seed with only the message module swapped; either way the swap is named in
the report, because it moves us off the cited architecture.

### R-GCN — Schlichtkrull et al., "Modeling Relational Data with Graph Convolutional Networks" (2018)

https://arxiv.org/abs/1703.06103

The source of the typed part; verified as PyG's own citation for `RGCNConv` at
`torch_geometric/nn/conv/rgcn_conv.py:30-32`. What we take is the paper's core
construction — **one weight matrix per relation type, messages summed over
relations at each destination node** — expressed as `HeteroConv` with one conv per
relation key and `aggr="sum"` rather than as a homogeneous graph plus an
`edge_type` vector. `src/tfgnn/stage2/model.py:1-6` already records that
equivalence, and it is the one part of Stage 2 that survives the pivot.

We do **not** use `RGCNConv` itself: each relation's operator is a
`TransformerConv`, so the per-relation weight matrix is the R-GCN inheritance and
the attention plus `edge_dim` is not. Basis and block decomposition are unused —
at five relation keys there is nothing to decompose.

**The parameter-count consequence is a live design driver, not a footnote.** A
typed layer spends a full weight matrix per relation key, fitted on that
relation's own sample alone, so relation keys are the scarcest thing in the model.
That is what collapses the four PII kinds (device, IP, phone, street address) into
**one** `shares_pii` key carrying a 4-dim multi-hot instead of four keys:

- Four keys over two layers is ~700k weights fitted on four disjoint and
  **unequal** samples. Rare-relation undertraining is measured precedent here, not
  a worry: 7 `Same_As` edges over 7,918 parties left that relation inert.
- The ring mechanism is a **conjunction** — k parties sharing phone AND device AND
  address. As four keys a ring pair arrives as three parallel edges in three
  relations and `aggr="sum"` adds three messages of identical form: three times
  the magnitude with no representation of the conjunction. As one key with a
  multi-hot, "a shared device outweighs a shared IP" is learnable as an attention
  weighting.
- Per-mechanism attribution — the thing four keys were wanted for — comes from the
  diagnostics join, not from relation topology.

`same_holder` and `same_entity` stay **separate** keys for the opposite reason:
same-holder is an exact issuance fact and ER is a probabilistic match carrying a
score and a provenance stamp, and sharing one matrix would make it impossible to
ablate the ER channel without also ablating the certain one.

### PyG `TransformerConv` — the per-relation operator actually instantiated

https://arxiv.org/abs/2009.03509 — "Masked Label Prediction: Unified Message
Passing Model for Semi-Supervised Classification", cited at
`torch_geometric/nn/conv/transformer_conv.py:26-29`.

Recorded because one decision depends on a specific line of it: `lin_edge`
(`transformer_conv.py:135`, applied at `:267-269`) projects `edge_attr` into the
attention logits. That is the mechanism by which a per-kind multi-hot on one
`shares_pii` key does the work four relation keys were proposed for. A TigerGraph
`DISCRIMINATOR` cannot do this job — it is invisible to `HeteroConv` — which is
why the collapse is an **edge feature**, not a discriminator.

### The TGN evaluation protocol

https://github.com/pyg-team/pytorch_geometric/blob/master/examples/tgn.py — the
reference implementation PyG's `TGNMemory` docstring points at.

Three protocol elements are taken directly, and each is a leak control in r4
rather than a convention:

| Element | r4 form |
|---|---|
| chronological split; no shuffling, no forward chaining, no k-fold | one stream split by calendar time: warm-up 92d / train 304d / val 61d / test 92d |
| memory reset at epoch start, `reset_state()` | reset at **epoch** start only, never at a split boundary — resetting at the val boundary scores val from cold memory and *depresses* the metric, which is train/serve mismatch, not leakage |
| score before `update_state`, in that order | `TemporalFraudModel.step`; D3b is satisfied structurally rather than by a filter |

Where we depart from the reference loop we depart deliberately:

- **A fourth split.** Warm-up (`split_id 3`) updates memory and contributes **no
  loss**. The reference example has no such window, and the only reason warm-up
  labels cannot leak into training is that memory carries no label information at
  all (D5-R2).
- **Ordering is checked across batches, not only within one.** `assert_ordered` is
  called per batch on `item.event_time` only, at `src/tfgnn/stage4/train.py:160`,
  `:232` and `:405` — nothing compares batch *N* to batch *N-1*, so shuffling the
  batch list passes every existing check and destroys the guarantee silently. r4
  adds a `stream_seam_violations` tripwire: one `Long` buffer, one comparison per
  batch.
- **Memory provenance is asserted before the test pass.** Restoring the best
  weights is not enough — memory is state built by the *last* epoch's weights, so
  a test pass from it "trains, scores and exports without any error". Assert
  `memory.last_update.max() < first_test_unix_time`.
- **Test is read once.** Six rolling-origin sub-windows and every
  mechanism-stratified number are read on **val**; the test sub-windows are
  reported once, together, after selection is closed.

---

## The leak surface we still depend on

### SpotTarget — target edges as message-passing edges

**Kept even though D3c is retired, because the reason it is retired has to be
checkable.** The prescription, **recorded in this repo without a citation**, is:
exclude all target edges from the message-passing graph at test time and, at
training time, exclude at least those target edges incident to a low-degree node,
since excluding all training targets degrades performance substantially. Its
disposition is the section
"[D3c. Target and reverse edge exclusion — RETIRED](DECISIONS_LEAK_CONTROL.md)" of
`docs/DECISIONS_LEAK_CONTROL.md`. It is restated in full here so it survives
independently of that file. **No authors, year, venue or URL for it are recorded
anywhere in this repo, and none are supplied here from memory.** Whoever needs the
primary source should locate it and add it in the same commit that quotes it.

r4 status: **retired, with its reason.** There is no target relation, no
`REVERSE_EDGE` on any message-passing key (both card↔merchant orientations are
split in-process from `NodeSpace`, not in the DDL), and no edge masks — so
`TARGET_RELATION`, `TARGET_EQUIVALENCE_GROUP` and `exclusion_pairs()` go with it.
The r4 analogue of "the target edge must not be in the message-passing graph" is
score-then-update sequencing plus the ordering tripwires above: the target is the
transaction being scored and its equivalents are the two stream side effects,
`memory.update_state` and `neighbors.insert`. A reader who cannot see the original
prescription cannot audit that substitution, which is the whole reason the entry
stays.

### PyG temporal sampling: untimestamped relations are sampled without temporal constraints

Also recorded in [`docs/DECISIONS_LEAK_CONTROL.md`](DECISIONS_LEAK_CONTROL.md)
(D3a) as documented framework behavior rather than a bug: node and edge types
that lack timestamps are sampled with no temporal constraint applied.

r4 keeps D3a and **inverts its membership set.** In r3 the load-bearing set was
the relations that reconstruct the link-prediction target. In r4 it is **every
relation not advanced by the stream** — the three static Card↔Card relations,
exactly the complement of the r3 set. `assert_time_filtered` is kept (it reads the
sampler's own record of what it filtered, never a hand-written list) and asserts
`untimed_sampled_relation_count == 0`. Keeping r3's set would assert the filter on
the relations that no longer need it and omit it on the ones that do.

---

## The schema ancestor

### TigerGraph Transaction Fraud solution kit

https://github.com/tigergraph/solution_kits/tree/main/financial_crime/transaction_fraud

Graph-powered credit-card fraud detection on TigerGraph 3.x/4.x: a GSQL schema,
GSQL feature-engineering queries (co-occurrence edges, WCC, PageRank,
per-transaction features), a downstream classical model in `./model`, and Insights
dashboards.

**The r4 vertex/edge model is descended from it and now diverges further.** r3
already kept the vertex/edge shape while deleting the kit's 25 wide
`Payment_Transaction` feature columns, and `gsql/schema/schema.gsql:403-404`
records that *no kit query runs unmodified*. r4 deletes the kit's remaining
conceptual contributions outright:

| Deleted in r4 | Reason |
|---|---|
| `Card_Card`, `Merchant_Merchant` — the bipartite projections | the reason on record is **leakage, not utility**: their `weight` is a per-build count with no per-event time, so no sampler filter can make them cutoff-correct. The utility argument (92% dense; 629 components of which 628 were isolated pairs) expires once merchant churn is fixed upstream, and 1,027 → 25,000 merchants *is* that fix, so it must not be the argument on record. Independently the projection is arithmetically impossible at r4 scale: one top merchant reaching ~25,009 cards contributes `C(25009,2) ≈ 3.13e8` pairs by itself |
| `Community`, `Has_Community`, and the whole community family | nothing writes them; `cid` depended on `getvid` and was never stable across reloads; 16 community columns measured constant |
| `Merchant_Category` the vertex and `Merchant_Assigned` the edge | as a relation, category is a ~24-node hub with a featureless destination that puts every merchant two hops from every other merchant — the worst structure available, burning half the hop budget the contagion path needs. Category becomes a node-property one-hot instead: `Merchant.mercat_code` |
| `pagerank`, `fastrp`, `core_number`, the six `nbr_*` means, the per-entity amount aggregates on `Card` and `Merchant` | `gsql/schema/schema.gsql:242` concedes that a 1-hop mean *is* one GNN layer with weights fixed at 1/degree, so feeding it as a node input double-counts layer 1; and with the forward-chaining builds gone there is no cutoff left to scope any aggregate, so its only obtainable value is the whole-corpus one |

What ships is this project's own: 57 GSQL scripts under `gsql/` (entity
resolution, export, validation, `gsql/aggregates/card_row_temporal.gsql`), of
which r4 deletes a further set along with the builds. The schema-to-column
contract is `gsql/schema/schema.gsql` plus `src/tfgnn/features_meta.py`.

---

## Evaluated, not used

### TigerGraph tg-gnn

https://github.com/tigergraph/tg-gnn

**Nothing in `src/` imports tg-gnn**, `requirements.txt` does not list it, and
there is no `torchrun` or distributed init anywhere in the repo. The reason is
unchanged: this project exports from TigerGraph with its own code and trains
single-process on PyG, so tg-gnn's CUDA ≥ 12.8 / conda requirement is **not** a
setup prerequisite here.

For reference, tg-gnn is a bridge that uses TigerGraph as the graph store and
trains GNNs multi-GPU via RAPIDS `cuGraph` + `cuGraph-PyG`, driven by a Python
`metadata` dict declaring vertex/edge types, per-attribute feature lists, label,
split and an optional `time_attr`.

**The cuGraph incompatibility, recorded so it is not re-litigated.**
`cugraph`/`cudf` are Linux + CUDA only and are deliberately absent from
`requirements.txt`. The pre-pivot tree carried a deferred `cugraph` backend that
**refused** `--backend cugraph` outright, with three named gaps: a signature
mismatch on `sample()`, isolated seeds absent from the id map, and one fold graph
built at `max(cutoffs)` for all seeds — a **silent** D3a/D3c leak. `"cugraph":
true` in those metrics files meant *available*, not *used*: median step time was
~69 ms both with it absent and with it installed-but-unused. That path is
deleted; this is kept because "we tried cuGraph" would otherwise read as a
performance claim. For what CUDA actually buys today, see [`CUDA.md`](CUDA.md).

---

## Fraud-mechanism literature — and where there is none

The mechanisms this model is meant to catch are **real, industry-recognized
patterns**, but the resident corpus carries no mechanism labels, so none of them
can be measured separately here. What follows is explicit about citation status.
**No authors, titles, years or URLs are supplied from memory anywhere in this
section.**

| Mechanism | Pattern | Citation status |
|---|---|---|
| compromised-merchant contagion | a merchant's POS or e-commerce channel is breached over a window; cards that transacted there inside the window go bad days later **at other merchants**, predominantly card-not-present | industry-recognized pattern; no specific paper recorded here. This is the one mechanism the measured corpus corroborates — 27 merchants are the common point of purchase for over 100 distinct compromised cards each ([`CORPUS_PROFILE.md`](CORPUS_PROFILE.md)) |
| ring / mule | several parties, one operator: shared identity documents or shared infrastructure, coordinated bursts | industry-recognized pattern; no specific paper recorded here. Measured party-level shared-identity rings carry **0.99×–1.14×** the base rate in this corpus, so the pattern is real in the literature and absent from this data |
| card testing | small probes to confirm a stolen card is live, often several inside one second, then a large hit | industry-recognized pattern; no specific paper recorded here. Its causal fingerprint in the feature set is a prior-decline count, which reads prior rows' `error` and **never** their label |
| bust-out | an account is opened or reissued, behaves normally or sits unused, then is drained | industry-recognized pattern; no specific paper recorded here. This is the shape `Card.opened_unix_time` exists to expose — a tenure feature cannot see "issued, then sat unused" |
| account takeover via shared device / IP | a takeover shows up as new infrastructure attached to an existing party shortly before the fraud | industry-recognized pattern; no specific paper recorded here — **and its measurability in this schema is unresolved**, because Device and IP hang off Party, not off the transaction |

**Mechanism-stratified recall is not available.** An aggregate AUC-PR cannot
distinguish "caught contagion" from "caught card testing twice as well and
contagion not at all", and there is no diagnostics join in this corpus that would
separate them. The instruments that do exist are the tabular reference model and
the null-structure control (`D7.1`) — see [`DECISIONS.md`](DECISIONS.md) D-P3.

### Prior work named in this repo without a full citation

These were recorded in a 2026-08-01 research sweep on bipartite projections. They
are reproduced exactly as recorded; nothing is filled in:

- a two-step bipartite walk *is* the walk on the degree-normalised projection —
  recorded as "Zhou et al., PRE 2007".
- network-based credit-card fraud features, hub down-weighting as pro-signal —
  recorded as "APATE, DSS 2015". Note that what the repo records from it is a
  hub-weighting finding, **not** a mechanism prevalence.
- BiRank-on-bipartite over PageRank-on-projection for fraud — recorded only as
  "arXiv:2209.01945", with no title and no authors.
- metapath composition must be preserved (~2pp AUC) — recorded as
  "TravelFraudBench".
- production systems that do not materialise the projection — recorded as
  "PinSage, xFraud VLDB'22, NVIDIA, AWS".

Every one of these informed a decision the pivot has since deleted — the
projections are gone. They are kept so the deletion is auditable, not because
they support a current decision.

---

## Reference only — Makefile ergonomics

### AWS sample-financial-fraud-detection-with-nvidia, `feature/neptune-graph-backend` branch

https://github.com/aws-samples/sample-financial-fraud-detection-with-nvidia/tree/feature/neptune-graph-backend

We do **not** use this repo's code, stack, dataset or architecture. The only thing
we look at is its root **Makefile**, as a precedent for one-command ergonomics.
Our targets are our own.

One substantive thing it is cited *against*: its R-GCN is trained and tested
transductively, with a learned embedding for each featureless node. D3d forbids
that outright, and the price is measured rather than argued — **41.1% of
test cards (5,287 of 12,868) never appeared in training, and 36.4% of test rows
carried an unseen card or merchant**, so a lookup table has no row for them. The
architecture would not merely leak; it would not function.

## Out of scope

We do not use, and are not coupled to, any AWS-specific service: CDK, SageMaker,
Triton, NGC, ECR, S3, Neptune, EC2/EKS. They appear in the AWS sample because that
is what *it* uses. A cloud deploy would be an additive layer, not a project
constraint.

---

## How the references relate

- **TGN** is the architecture. Memory + graph attention, identity messages and
  score-before-update are the paper's; the typed `HeteroConv`, the supervised head,
  the seconds delta and the memory-as-node-input fusion point are ours, and each
  is named as a departure rather than absorbed.
- **R-GCN** supplies one idea — a weight matrix per relation type, summed at the
  destination — and one constraint: relation keys are expensive. That constraint is
  why four PII kinds became one key with a multi-hot, and why `same_holder` and
  `same_entity` nonetheless stay apart.
- **`TransformerConv`** is the operator that makes the multi-hot work, because
  `lin_edge` routes `edge_attr` into the attention logits.
- **The TGN evaluation protocol** supplies the chronological split, the
  epoch-start memory reset and the score-then-update order. Here those are leak
  controls with tripwires, plus a warm-up split the reference loop does not have.
- **SpotTarget** and **PyG's untimestamped-relation behavior** are the two leak
  references we still depend on. D3c is retired and D3a survives with an inverted
  membership set; both entries stay so a reader can check the retirement and the
  inversion instead of taking them on trust.
- **The TigerGraph solution kit** is the schema ancestor and nothing more: the
  projections, the community family and `Merchant_Category` are all deleted, the
  first for leakage rather than utility.
- **tg-gnn** is evaluated and not used; the cuGraph path was probed, refused and
  never ran.
- **The AWS sample** contributes Makefile ergonomics and one cited anti-pattern.
- **The fraud-mechanism patterns** are industry-recognized and mostly uncited here
  by choice, because a fabricated reference is worse than a stated gap.

The current system and its engineering choices are in [`README.md`](../README.md);
the measured data is in [`CORPUS_PROFILE.md`](CORPUS_PROFILE.md); the decisions are
in [`DECISIONS.md`](DECISIONS.md) and
[`DECISIONS_LEAK_CONTROL.md`](DECISIONS_LEAK_CONTROL.md).
