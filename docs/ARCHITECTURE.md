# Architecture

**One supervised graph neural network scores one payment transaction and emits a
logit.** There are no arms, no baseline, no XGBoost, and nothing to compare
against. That is the whole design, and everything below is how it is achieved
without reading the future.

The previous architecture — four stages of GNN-embeddings-feeding-XGBoost, keyed
to NVIDIA's TabFormer numbers — is scrapped. It is preserved unedited at
[`legacy/ARCHITECTURE.md`](legacy/ARCHITECTURE.md), and
[`legacy/README.md`](legacy/README.md) records what it measured and why it was
abandoned. Nothing in this file descends from it except the TigerGraph schema and
the entity-resolution chain.

Companion documents, each owning one thing:

| document | owns |
|---|---|
| [`SCHEMA_R4.md`](SCHEMA_R4.md) | every vertex, every edge, every attribute, and the refusals |
| [`DECISIONS.md`](DECISIONS.md) | what was decided and why; what was retired and what replaced it |
| [`DECISIONS_LEAK_CONTROL.md`](DECISIONS_LEAK_CONTROL.md) | D0–D10 and D-N1–D-N10; every tripwire |
| [`GENERATOR.md`](GENERATOR.md) | the corpus: files, load order, distributions, planted mechanisms |
| [`_r4_schema_spec.md`](_r4_schema_spec.md) | the reconciled working spec these four were written from |

---

## 1. End-to-end flow

```
              in-repo seeded generator  (src/generate/)
                          │
        ┌─────────────────┴──────────────────┐
        ▼                                    ▼
  data/corpus/*.csv                   data/corpus/diagnostics/
  (loaded into TigerGraph)            (NEVER loaded, never in the DDL,
        │                              never read by the trainer)
        ▼                                    │
┌───────────────────────────────────┐        │  fraud_mechanism, breach
│  TigerGraph  TF_GNN  schema r4    │        │  episodes, card_exposure,
│  ─ 5 load phases, then the gates  │        │  rings, benign co-use,
│  ─ entity resolution, ONCE        │        │  label latency
│    (gsql/identity/, 6 queries)    │        │
└───────────────────────────────────┘        │
        │                                    │
        │ export, once — not per build       │
        ▼                                    │
  data/corpus/static_relations/              │
    same_holder · same_entity · shares_pii   │
  data/corpus/pairs/    (pair_home_distance) │
  data/corpus/stream/   (the trainer's input)│
        │                                    │
        ▼                                    ▼
┌────────────────────────────────────────────────────────────┐
│  ONE MODEL                                                 │
│    TGN memory  +  typed R-GCN  +  fraud head  →  logit     │
│    one time-ordered pass per epoch                         │
│    warm-up → train → val → test, memory never reset between│
└────────────────────────────────────────────────────────────┘
        │
        ▼
  artifacts/  metrics.json · run_manifest.json · report.png
  per-mechanism recall (joined on diagnostics, read on VAL)
```

Two things about this diagram are load-bearing.

**The diagnostics branch never rejoins.** `data/corpus/diagnostics/` is written by
a different function than the stream, is not named by any loading job, is not in
the DDL, and the stream loader asserts *exact* set equality on its column list so
an unexpected column raises rather than being silently consumed. Three
independent layers, none of them discipline. `fraud_mechanism` is the most
attractive and most destructive column in the corpus, and it is also what makes
the eventual report meaningful — see §7.

**There is exactly one export and it takes no cutoff.** The six forward-chaining
builds are gone. `reset_build`, `resident_build_id`, `derive_build_plan`, the
per-build PageRank/WCC/Louvain/k-core, the `Card_Card` and `Merchant_Merchant`
projections, and the 268-column assembled matrix are all deleted. Temporal
correctness is no longer a cutoff predicate someone can forget to write; it is
the update order of a stream, plus one strict `<` admission filter on the three
static relations.

---

## 2. The model

`memory_dim = 100`, `time_dim = 100`, two `HeteroConv` layers, `aggr="sum"`.

```python
# ---- READ: memory as it stood strictly before these events ----
s, last_update = memory(n_id)                       # [N, 100], [N]
x_dict = {"card":     s[space.is_card(n_id)],
          "merchant": s[~space.is_card(n_id)]}

# ---- the typed R-GCN, over memory vectors ----
h = HeteroConv({rel: TransformerConv(100, out//2, heads=2, edge_dim=d_rel)
                for rel in RELATIONS}, aggr="sum")
h = conv2(elu(conv1(x_dict, edge_index_dict, edge_attr_dict)), ...)

# ---- the head ----
logit = MLP([h_c, h_m, h_c * h_m, s_c, s_m, phi(age_c), phi(age_m), x])

# ---- WRITE: only now do these events exist ----
memory.update_state(src, dst, t_seconds, raw_msg)
neighbors.insert(src, dst)
```

### 2.1 The fusion point

**The R-GCN's node input *is* the TGN memory vector.** `x_dict` is a partition of
the memory table and nothing is concatenated onto it.

This is the whole architecture in one sentence, and it has a consequence that
decides several other things: concatenating static node features would move each
conv's `in_channels` off `memory_dim`, which `ChunkedTGNMemory`'s `GRUCell`
couples end to end. So there is no place for a static node feature to enter, and
category and tenure go to the head and to `raw_msg` instead. There are also no
featureless node types and no `Embedding(1, hidden)` adapters — which is why the
reference implementation's per-type embedding trick does not appear here.

### 2.2 Why only Card and Merchant are node types

> **SUPERSEDED — Device is a memory-bearing type too.** The reasoning below is
> intact; the *set* it concludes with is not. `src/tfgnn/contract.py:66` is the
> authority and reads `MEMORY_NODE_TYPES = ("Card", "Merchant", "Device")`.
> Device was added on measurement: 2,361 devices run at >10× base fraud rate and
> 829 bridge two or more compromised cards (`docs/CORPUS_PROFILE.md` §3.3).
> The counts follow: three types are **275,774** entities, not the 133,232 the
> two-type set implies. `IP_Address` remains excluded — 850,306 IPs would be 75%
> of the memory table for a measured 1.03× lift. The same stale invariant
> appears at `docs/DECISIONS.md:135`, `docs/SCHEMA_R4.md:346` and
> `docs/_r4_schema_spec.md:326`; those are r4-era records, and this is the only
> live document of the four.

`TGNMemory.update_state(src, dst, t, msg)` takes exactly one source and one
destination per event, and a payment is a `(card, merchant)` event. A `Party` has
no payment events, so a Party memory row would be the reset vector forever — a
per-type constant, which is either dead weight or the learnable per-node ID
embedding D3d forbids.

Combined with the fusion point, that settles it: **a type with no memory row
cannot be an R-GCN node type either.**

> **Invariant, true by construction rather than by review:**
> R-GCN node types == memory-bearing types == `{Card, Merchant}`.
> `NodeSpace` gains a type predicate (`index < n_cards` is a Card) and no third
> offset.

This is not a simplification for convenience. Routing a ring through `Party` costs
three hops to reach another card's real state (`device → party → party → card`),
and with two layers it delivers a permanently-zero vector with
`last_update == 0` — reproducing the measured "structure but no recency" defect
that put attention at 0.3824 against memory-only's 0.3964. Projecting the
identity relations down to Card↔Card is what makes them load-bearing instead of
decorative: a sibling card's **real memory** arrives in layer 1.

### 2.3 The five relation keys

| # | key | direction | source | `edge_dim` |
|---|---|---|---|---|
| 1 | `(card, transacted, merchant)` | Card → Merchant | event stream, in-process | `time_dim` |
| 2 | `(merchant, rev_transacted, card)` | Merchant → Card | same buffer, other orientation | `time_dim` |
| 3 | `(card, same_holder, card)` | undirected | derived from `Party_Has_Card` | `time_dim + 2` |
| 4 | `(card, same_entity, card)` | undirected | derived from `Same_As`, cross-party only | `time_dim + 3` |
| 5 | `(card, shares_pii, card)` | undirected | derived from `Party_Has_{Device,IP,Phone,Street_Address}` | `time_dim + 6` |

Keys 1 and 2 are split **in-process from `NodeSpace`**, not in the DDL:
`LastNeighborLoader.insert` already stores both orientations, and a returned edge
whose global index is `< n_cards` is a `Card → Merchant` edge. There is no export
column to forget and no reverse name to mis-key. Splitting it in the DDL would
double an edge nothing loads and recreate a measured Stage-2 failure, where
`load_edges` keyed on the relation name alone silently skipped every directed
reverse and only 11 of 16 triples reached the graph.

Keys 3–5 are **derived at export, not DDL edge types**, following the repo's own
precedent: `gsql/export/export_graph_edges.gsql:77-80` states that
`Party_Shares_Device` / `Party_Shares_IP` "are NOT database edge types. Each is
derived HERE, per page … The schema is untouched." Materializing them physically
would also put them on the `(FROM, TO)` upsert key this project already paid for
on `Has_Interaction_With_Merchant`, where a stale row is silently overwritten
rather than detected.

**The four PII kinds collapse into ONE relation key with a per-kind multi-hot
edge feature.** The ring mechanism is a *conjunction* — k parties sharing phone
AND device AND address — and as four separate keys a ring pair appears as three
parallel edges whose messages `aggr="sum"` simply adds: three times the magnitude
with no representation of the conjunction. `TransformerConv` routes `edge_attr`
into the attention logits via `lin_edge`, so "a shared device outweighs a shared
IP" is learnable as an attention weighting instead of as four separately-trained
weight matrices. Rare-relation undertraining is measured precedent here: 7
`Same_As` edges over 7,918 parties left that relation inert.

`same_holder` and `same_entity` stay **separate** keys, because same-holder is an
exact issuance fact while ER is a probabilistic match carrying a score and a
provenance stamp. They have different leak surfaces and must be independently
ablatable.

### 2.4 Message passing, concretely

**`raw_msg` — the only channel into memory.** Under `IdentityMessage` (zero
learnable parameters) the message *is*
`[src_memory, dst_memory, raw_msg, time_enc]`, so `raw_msg` is the only per-event
information that reaches memory and the only channel with no learnable transform
in front of it. Every field arrives pre-scaled.

```
raw_dim = 8 + K_chip + K_err + K_mcc
```
signed-log amount · clipped `row_amount_z` · `row_amount_z_valid` · `is_online` ·
`use_chip` one-hot · `error` one-hot · `has_error` · category one-hot ·
log `row_pair_gap_seconds` · `first_visit` bit · log `row_pair_txn_count`.

Everything **per-card and running** — the 1h/24h counts, the 24h amount, the gap
ratio, tenure, the decline count — goes to the head's `x` and **not** into
`raw_msg`. Memory is the component whose job is running per-entity state; handing
it a precomputed summary duplicates what it is being asked to learn.

`row_amount_z` is deliberately in **both**: the head reads the instantaneous
value, while memory integrates the *sequence* of z-scores into persistent "this
card has been running hot" state, which is what bust-out and card-testing look
like across several events. That bootstraps rather than short-circuits — to build
it itself, memory would have to carry a running mean *and* a running second
moment through a GRU and then form a ratio, and a GRU is poor at variance
estimation.

> **Mandatory code change.** `model.py:382/385` passes the *same* `raw` tensor to
> `self.head(...)` and to `self.memory.update_state(...)`. Split it into `raw_msg`
> and `x`. This coupling is precisely how the 2026-08-03 head-fairness widening
> pushed 37 build-scoped graph columns into memory, of which 21 were dead, so ~44
> of 96 input slots carried nothing and the run scored 0.1888 against
> memory-only's 0.3964.

**`edge_attr` — the only channel into attention.** Keys 1–2 carry the time
encoding alone in v1. Keys 3–5 carry the time encoding plus their evidence
features: holder card count and card-open gap; bottleneck score, entity member
count and `Same_As` hop count; the PII multi-hot, its density, and the minimum
endpoint degree at onset.

**One shared time encoder,** hoisted out of `GraphAttentionEmbedding` —
`model.py:164` currently instantiates `nn.Linear(1, time_dim)` *inside* the
module, so a `HeteroConv` version would create one encoder per relation key.
Every delta is now in the same unit (seconds), so sharing pools five relations'
data into one encoder instead of training five from unequal samples. Its input is
the 2-dim pair `[log1p(clamp(age, 0, MAX_AGE)) * seen, seen]`.

### 2.5 The pair-state gap, which is why the row block stays

A synthetic check on 2026-08-03 built a stream where fraud concentrated on a
card's **first visit to a merchant** — the 11.3×-enriched pattern the previous era
measured — and a memory-only TGN learned nothing from it: **ROC-AUC 0.50**
(`src/tfgnn/stage4/stream.py:17`, two significant figures as recorded there; the
four-decimal `0.5000` in this repo belongs to a *different* artifact, the diverged
first attention run at `model.py:210`, and fusing the two would be the
wrong-artifact attribution this project names as its cardinal sin).

The reason is structural. **TGN's memory is per-NODE, not per-PAIR.** It tracks
when this card last transacted and when this merchant was last active. It has no
slot for *"when did this card last use THIS merchant"*, which is
`row_pair_gap_seconds` — the single strongest feature in the project's history at
16.6% of total gain.

So pair state enters through `raw_msg` and the head's `x`, explicitly, rather than
being hoped for. Whether the streamed card↔merchant `edge_attr` should also be
widened to carry per-event pair features is genuinely open
([`_r4_schema_spec.md`](_r4_schema_spec.md) §11.4): a per-event side table is
~16 GB resident at 36M × 112 × 4 B for a buffer whose live rows are only
`num_nodes × N`, and the ring-buffer-aligned alternative is a materially
different design. Note the mechanical trap either way —
`LastNeighborLoader.insert` computes `e_id` from a counter that `reset_state()`
zeroes, so **`e_id` is a per-epoch index, not a transaction id**, and any
per-event edge tensor misaligned with `insert()` order makes every edge read
another edge's amount.

---

## 3. Time

| quantity | stored on | job | never |
|---|---|---|---|
| `event_seq` | `Payment_Transaction.event_seq`, every `edge_event_seq`, every `first_seen_event_seq` | **orders** the stream: sort key, batch boundaries, `assert_ordered`, every GSQL cutoff, the static-relation admission filter | a feature; a time-encoder input |
| `unix_time` | `Payment_Transaction.unix_time`, every `edge_unix_time` | drives the **time encoder** as a delta in **seconds**; populates `TGNMemory.last_update` | a feature in absolute form |

`event_seq` is a dense tie-free rank over `(unix_time, id)` from 1, and the `id` is
derived *from* the rank, so the rank is reproducible from the two columns by
construction and `id == 't%09d' % event_seq` is an exact O(1)-per-row gate.

**This is a correction to the current code, not a restatement of it.**
`model.py:212` computes `age = t - last_update` in `event_seq` **rank** units and
`log1p`s it. Rank units measure *stream position*, not elapsed time, while the
docstring claims elapsed time — a busy hour and a quiet week produce comparable
deltas, distorted by the diurnal and seasonal volume multiplier. A 3-second gap
and a 3-day gap are the entire signal in card testing.

The switch is **not mechanical**, and this is the sharpest code-level finding in
the r4 design:

> PyG's `TGNMemory._compute_msg` computes `t_rel = t - self.last_update[src]` and
> hands it straight to `self.time_enc`, which is `Linear(1, d)` followed by
> `.cos()`. **There is no clamp and no `log1p` anywhere on that path** — the
> repo's clamp lives only in its own `GraphAttentionEmbedding.forward`. For any
> node whose `last_update` is still 0 — every node's first appearance, plus every
> node with an empty message store after a train→eval flush — `t_rel` equals the
> raw `t`. In seconds that is ~1.8e9, and because the encoder ends in `.cos()` the
> value does not *saturate* to a bound; it **wraps**, producing an essentially
> arbitrary output that changes discontinuously with `t`. `ChunkedTGNMemory` must
> override `_compute_msg`.

Three further consequences, all mandatory:

- **`unix_time` exports as int64.** `last_update` is a Long buffer and PyG
  index-puts into it, so an int32 source raises a dtype error from inside the
  library — and the existing guard at `model.py:335` rejects only *floating*
  dtypes, so int32 passes the tripwire and fails deeper, in exactly the confusing
  place the guard exists to avoid.
- **A `memory_seen` bool buffer, per node, set on first `update_state`.** It does
  not exist today. `last_update == 0` is ambiguous with a legitimate stamp and
  indistinguishable from a genuinely quiet card, and encoding node novelty as a
  continuous extreme is a calendar proxy, because novelty correlates with lateness
  in a calendar-split stream.
- **Do not initialize `last_update` from `Card.first_seen_unix_time`.** It looks
  safe, and it breaks the moment the static Card↔Card relations enter the
  neighborhood: a ring-mate card that has never transacted becomes a sampled
  neighbor, its `last_update` holds a *future* `first_seen`, `now - last_update`
  goes negative, and the existing `.clamp(min=0)` converts a future read into
  "just active" — the freshest possible value. Clamp-at-`MAX_AGE` is correct: a
  never-active neighbor reads maximally stale, which is true.

---

## 4. The stream, the splits, and what replaced the folds

One pass per epoch, in non-decreasing time order, four contiguous calendar
phases:

```
 Jul Y1         Oct Y1                      Aug Y2      Oct Y2      Dec Y2
   │─ warm-up ──│────────── train ──────────│─── val ───│─── test ───│
      92 days          304 days                61 days      92 days
      split_id 3       split_id 0              split_id 1   split_id 2
      update memory    update + gradient       no grad      no grad
      NO loss          loss                    early stop   read ONCE
```

- **Memory resets at epoch start only, never at a split boundary.** Resetting at
  the val boundary would score val from cold memory and *depress* the metric — a
  train/serve mismatch rather than leakage, but wrong either way.
- **Warm-up is sound for exactly one reason**, and it must be stated as such:
  warm-up rows update memory and are never scored, and the only thing that keeps
  their labels out of training is that **memory carries no label information at
  all**. That is what D5-R2's `raw_msg` allowlist hash protects.
- **Row counts are not proportional to days**, because the holiday multiplier puts
  Nov–Dec in both train (Y1) and test (Y2). The split geometry is deliberate and
  favorable: both the fitted and the scored window see one holiday season, while
  warm-up and val see none.
- **Fraud prevalence is held flat month to month** in the generator, so the
  seasonal multiplier raises volume and not rate, and `split_id` cannot become a
  partial label proxy.

### 4.1 No k-fold, and what stands in for forward chaining

Shuffled k-fold on a temporal stream is a leak, and the **six** forward-chaining
builds — four training folds plus val and test, from `train_folds: 5` where fold 0
is the warm-up and gets no build — existed to give the target encoder and the
graph builders multiple causal snapshots. There is no encoder and no snapshot.
Three cheap things replace them:

| replacement | what it answers | status |
|---|---|---|
| **six rolling-origin test sub-windows** (~2 weeks each) | does performance decay as the model ages? | decided |
| **3–5 seeds, mean ± sd** | seed variance for a neural model is usually *larger* than a row-bootstrap interval, which alone understates total uncertainty | decided; the seed count is a **choice**, not in the spec |
| **cold-start segment** | the operationally important case, and 41.1% of test cards never appeared in training | decided; the **30-day window is a choice with no gate yet** — set it from the corpus's own account-opening distribution |

**Test is read once, and "once" needs defining precisely, because the seed
requirement above appears to contradict it.** It does not, and the distinction is
the whole content of D-N9:

> The hazard is **selecting** on test, not *passing over* test. Running *n* seeds
> of a **frozen** configuration and reporting mean ± sd is one estimate with its
> variance, not *n* selection opportunities. Running one seed and then changing an
> architecture because of what test said is a violation even at
> `test_pass_count == 1`.

So the manifest records **`test_selection_events == 0`** — no architecture,
hyperparameter, threshold or feature choice was made from a test number — with
`test_passes == n_seeds` beside it. A single counter conflating the two is what
made the original phrasing self-contradictory. Mechanism-stratified and
sub-window numbers are read on **val** for every choice, and the test sub-windows
are reported once, together, after selection is closed.

### 4.2 Ordering is the guarantee, so the tripwires are the architecture

`assert_ordered` is called **only per batch**, at `train.py:160`, `:232` and
`:405`, on `item.event_time`. **Nothing compares batch *N* to batch *N−1*.** So
`random.shuffle(batches)`, a `DataLoader` with `shuffle=True` over the batch list,
or concatenating val before train **passes every existing check** and destroys the
whole guarantee silently — and `model.py`'s own header says there is no per-seed
filter to fall back on, unlike Stage 2's sampler.

The fix is one Long buffer and one comparison per batch — and it is **still
outstanding, not written**: `step()` should refuse
`event_time[0] < self._last_event_seq`, set it to `event_time[-1]` after the
write block, and clear it only in `reset()`. No `_last_event_seq` exists in
`src/tfgnn/stage4/` today, so `stream_seam_violations` remains an open defect
rather than a satisfied gate. The complete tripwire set, including
which members do not exist yet, is in
[`DECISIONS_LEAK_CONTROL.md`](DECISIONS_LEAK_CONTROL.md).

---

## 5. What TigerGraph does now

Much less, and on purpose. The queries that survive the pivot:

| survives | why |
|---|---|
| `gsql/identity/` (6 queries, `01`–`06`) | entity resolution — **the one place genuine relational signal was ever available.** Runs ONCE over the whole corpus, not per build. **`07_resolved_entity_stats.gsql` and `08_stamp_resolved_entity_keys.gsql` are DELETED:** D-N2 removes all six `Resolved_Entity` attributes and every `re_id`, and those two queries were their only writers. The chain is six queries now, and `06`'s header says so. |
| `gsql/aggregates/card_row_temporal.gsql` | the row-temporal block — **eleven** features now, not the nine that were worth +0.3482 in the previous era. Takes no `build_id` and no cutoff, so it is causal by construction. Two columns were added: `row_amount_z_valid`, the explicit validity bit that lets the model tell a real z-score from the sentinel instead of inferring it from a sibling column, and `row_card_decline_count_1h`, whose default 0 is a *knowable* zero because it reads prior rows' `error` and never their `is_fraud`. Both of the old block's bugs are fixed: the heap is now `HeapAccum<TxnPoint>(heap_capacity, ut ASC, eseq ASC)`, so scan order **is** stream order where before `ut ASC` alone left within-second order arbitrary across a corpus roughly half of whose rows sit in a tied second; and priors are now counted independently of the positive-gap count, so a same-second pair can no longer inflate the mean or drive the variance negative. The old sentinel defect touched a card's **first two** transactions — `gap_n` increments after the emit and only on a strictly positive gap, and the gate is `IF gap_n > 1` — of which only row 2 was unguarded by `row_card_gap_seconds == -1`. |
| `gsql/export/export_same_holder.gsql`, `export_same_entity.gsql`, `export_shares_pii.gsql` | the three static Card↔Card relations, one file each, derived per page, one export. They replace r3's single `export_graph_edges.gsql`, whose per-page derivation rule and stamp admission they carry forward and cite. |
| `assert_cardinality`, `assert_edge_stamp` | load gates. `assert_edge_stamp` is not skippable: three cutoff predicates rest on `edge_event_seq == event_seq` and nothing else verifies it. |

Deleted: all four projection queries, eleven per-build centrality/community
queries, five of the six aggregate queries, most exports, `reset_build`,
`resident_build_id`, `derive_build_plan`, `community_stats`, and
`tgn_window_neighbors`.

**The identity-chain rewrite is DONE** — this was the same failure class the doc
set caught for `permutation_control.gsql` (a query that writes an attribute the
schema no longer declares does not degrade, it fails to install), and the r3
files that carried it are gone:

| r3 query | what happened, and why |
|---|---|
| `07_resolved_entity_stats.gsql` | **deleted** — sole writer of all six `Resolved_Entity` attributes, which D-N2 removes |
| `08_stamp_resolved_entity_keys.gsql` | **deleted** — sole writer of `Card.re_id` |
| `01_reset_identity.gsql` | rewritten: the three `re_id` reset passes are gone; gains getvid-residue batching |
| `05_unify_parties.gsql` | rewritten: the `Party.re_id` write is gone; `Resolved_Entity` inserts are PRIMARY_ID-only |
| `06_assert_resolved_entity.gsql` | rewritten: counts members via `Party_Resolved_As` instead of reading `p.re_id`; gains two vacuous-pass guards |
| `02_measure_pii_degrees.gsql` | rewritten: gains `warmup_bound_event_seq` so the D-N4 thresholds can be set from warm-up-window degrees |
| `03_match_parties.gsql`, `04_stamp_same_as_provenance.gsql` | rewritten lightly — the scoring structure and both thresholds survive; these are the two that matter, because `Same_As` with its `resolved_at_event_seq` provenance is what the `same_entity` relation is derived from |

`re_id` is not replaced by a column anywhere: entity membership reaches the
model as a relation, not as an id (D-N2).

**`tgn_window_neighbors` deserved a note, because deleting a file records
nothing — and this paragraph is that record.** The file is now deleted. It had
been installed with zero callers, and its header held this repo's
only measurement of per-batch GSQL sampling: **~28.4M edge visits per batch, which
is 21–72 days per epoch.** That number is the standing justification for exporting
the static relations *once* and sampling them in-process, and it is why the
reference repo's live-remote-backend pattern does not transfer here. The
measurement moved here before the file went, which is the whole reason it can be
quoted above. The specific thing it lacked — a `getvid` → dense-index map, without
which nothing could have called it even had the cost been affordable — now exists
as `gsql/export/export_node_index.gsql`, gated on
`duplicate_dense_index_MUST_BE_ZERO`, `cards_ranked_MUST_EQUAL_cards_scanned` and
`card_index_outside_card_block_MUST_BE_ZERO`.

`permutation_control.gsql` **was rewritten, not deleted, and the rewrite is done.**
It used to overwrite every attribute r4 removes, so it could not have installed
against the new schema — that was why it needed rewriting rather than dropping,
since it is the repo's only structure-versus-activity-volume control and deleting
it would have left the pivot with no answer to *"is the memory carrying structure
or activity volume?"*, which is exactly the question the eight-arm result raised.
The r4 version emits a **degree-preserving rewire of the three static Card↔Card
relations, in the same column format the real exports use**, so one flag swaps the
relation files underneath an otherwise identical run. It is D7.2, read on VAL and
never on test. Its falsifiable gate is `degree_sequence_mismatch_MUST_BE_ZERO`,
recounted from the rewired output rather than assumed from the construction;
`cycle_walk_exhausted_MUST_BE_ZERO` guards the rewire's walk. Three gates that
were equal-by-construction were demoted to plain diagnostics, with a header
sentence saying why they cannot fail.

Whether 36M events need to be resident in TigerGraph at all is a live question: a
full sequential scan read exactly once is the access pattern a graph database is
worst at. The vertex stays for r4, because deleting it silently orphans
`card_row_temporal`, `assert_cardinality` and `assert_edge_stamp`, and nothing has
been named to replace them.

### 5.1 The inventory: what is actually in `gsql/`

Seventeen scripts, sixteen queries — `schema/schema.gsql` is the r4 DDL and not a
query. Forty-five r3 files were deleted, and `gsql_paths.py`'s registry was
rewritten to exactly this set, so a file that is not listed here does not exist.

| group | file | what it is |
|---|---|---|
| DDL | `schema/schema.gsql` | the r4 schema: every vertex, edge and attribute, and nothing D-N2 removed |
| gates | `validate/assert_cardinality.gsql` | the load gate — split-interval overlap, `min(amount) > 0`, `id == 't%09d' % event_seq`, unset label, unset `split_id` against `{0,1,2,3}`, non-empty warm-up, and a zero-`first_seen` check across **seventeen** vertex types |
| gates | `validate/assert_edge_stamp.gsql` | `edge_event_seq == event_seq`, plus the per-attachment PII stamp gate; not skippable, because three cutoff predicates rest on it and nothing else verifies it |
| gates | `validate/assert_day_bucket_order.gsql` | the day-bucket monotonicity gate — `day_bucket_inversions_MUST_BE_ZERO` and `empty_corpus_MUST_BE_ZERO`, neither of which had a gate before |
| identity | `identity/01_reset_identity.gsql` | idempotent reset of the chain's writes, batched over getvid residue |
| identity | `identity/02_measure_pii_degrees.gsql` | PII degree distribution, bounded at `warmup_bound_event_seq` so D-N4's thresholds come from warm-up-window degrees |
| identity | `identity/03_match_parties.gsql` | the scoring pass that proposes `Same_As` — with `04`, the two that matter, because `same_entity` is derived from `Same_As` |
| identity | `identity/04_stamp_same_as_provenance.gsql` | stamps `resolved_at_event_seq` on each match, which is what makes the derived relation admissible under a strict `<` filter |
| identity | `identity/05_unify_parties.gsql` | transitive closure into `Resolved_Entity`, PRIMARY_ID-only inserts |
| identity | `identity/06_assert_resolved_entity.gsql` | the chain's own gate: `parties_with_no_resolved_entity_MUST_BE_ZERO` and `parties_in_more_than_one_entity_MUST_BE_ZERO`, both written so a vacuous pass is impossible |
| row-temporal | `aggregates/card_row_temporal.gsql` | the eleven row-temporal features, per row, causal by construction; `cards_truncated_MUST_BE_ZERO` |
| exports | `export/export_transaction_rows.gsql` | the stream the trainer reads |
| exports | `export/export_node_index.gsql` | the `getvid` → dense-index map, cards first so `index < n_cards` is the Card predicate §2.2 depends on |
| exports | `export/export_same_holder.gsql` | relation key 3, with holder card count and card-open gap |
| exports | `export/export_same_entity.gsql` | relation key 4, cross-party only; `same_entity_overlaps_same_holder_MUST_BE_ZERO` is checked on the **emitted** pairs |
| exports | `export/export_shares_pii.gsql` | relation key 5, one relation with the per-kind multi-hot |
| control | `validate/permutation_control.gsql` | D7.2's degree-preserving rewire, in the exports' own column format |

About seventy-five distinct `_MUST_BE_ZERO` / `_MUST_EQUAL_` keys are printed
across the set, and `scripts/validate_stage1_static.py` passes over all of it: 17
scripts / 16 queries registered, six deliberately uncalled and no orphans, the
six-entry match surface byte-identical in all four files that carry it, and the
80-column contract reconciling as 18 aggregate + 37 graph + 11 temporal = 70
features.

**None of this has been installed on a live instance.** The layer is *statically*
validated only. A handful of constructs have never been compiled against
TigerGraph at all — CASE-expression locals inside `ACCUM`, and three counting
loops recorded as FIRST-INSTALL PROBE ITEMS in the headers of
`export_same_holder.gsql`, `export_shares_pii.gsql` and
`permutation_control.gsql`. The first `install_all_gsql.sh` run against a fresh
instance is the real test, and the corpus these queries would read does not exist
yet either.

---

## 6. The largest open risk

**The merchant-side fan-in, and it is the binding constraint on the entire
contagion claim.**

The compromised-merchant mechanism is 35% of planted fraud and the only genuinely
two-hop signal in the corpus. Its path is exactly two hops, so two layers suffice
*structurally*:

```
layer 1:  cohort card c2  ──(transacted)──▶   M     # c2 shopped at M before t
layer 2:  M               ──(rev_transacted)──▶ c   # c shopped at M before t
head:     h_c, which now carries M, which now carries c2's memory
```

The problem is not the layer count and not a merchant-level aggregate — that is
`fraud_proximity`, permanently refused. It is that a Zipf top merchant at ~10% of
260,000 cards carries millions of transactions, so `LastNeighborLoader`'s last-10
buffer spans **seconds** of that merchant's stream and a breach cohort from 2–30
days earlier is long evicted. **The path exists in the data and is absent from
every sampled batch.**

`LastNeighborLoader` cannot be tuned into the fix. It holds exactly two tensors,
`neighbors` and `e_id`, both `[num_nodes, size]`, and evicts by `e_id.topk` —
**there is no per-slot timestamp.** A trailing-window reservoir is a *replacement
component*, not a parameter: it must store a time per slot, reset per epoch
alongside memory, and carry its own memory budget and its own leak surface.

**Gate it before training, not after.** `contagion_path_reach`: for each
contagion-mechanism fraud row, is the breached merchant still inside the card's
sampled fan-in, and is any breach-window cohort card still inside the merchant's?
That fraction is the **ceiling on what any layer count can achieve**. It is
computed by a standalone query over the diagnostics table — never as a hook inside
the sampler, because a sampler that preferentially kept the breach cohort would be
a sampler reading the label.

---

## 7. What this architecture will let us claim

**Per-mechanism recall against the i.i.d. floor**, joined on the diagnostics
table. Contagion is 35% of planted fraud and the only two-hop signal; the i.i.d.
arm is 10% and is designed to be undetectable, so it is the irreducible-error
floor that caps achievable recall.

An aggregate AUC-PR cannot distinguish *"caught contagion"* from *"caught
card-testing twice as well and contagion not at all"* — and that is precisely how
the previous era's zero-GNN-information result could have been misread. The
mechanism split is the number that decides whether the graph earned anything.

And the claim is only worth making alongside its control. **D7.1 is promoted from
a listed item to a gate: a run without a paired null-structure run reports
nothing.** With D5 retired, the R-GCN's node input is memory and memory is shaped
by gradients on `is_fraud`, so every input to every layer is label-derived by
construction and no artifact can be audited by inspection. The only remaining
evidence that a reported lift is not pipeline leakage is that the same pipeline
produces no lift on a regenerate where fraud is independent of topology.
