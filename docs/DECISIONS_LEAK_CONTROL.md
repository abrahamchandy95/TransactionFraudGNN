# Leak control in schema r4

Supersedes the r3 version of this file in full. The D-numbering is preserved so
existing cross-references still resolve: every r3 decision D0–D10 appears below
with a verdict — SURVIVES, RETIRED, or SURVIVES WITH A CHANGED SCOPE — and the
reason. New r4 decisions are numbered D-N1…D-N10 and D-L1 so they cannot be
confused with the r3 set. Derived from `docs/_r4_schema_spec.md` §7.4, §7.5 and
§8, which is the authority where this file is ambiguous.

Status: adopted with the r4 pivot. Every path in this file is relative to the
project root.

---

## The thesis: retiring D5 removes the project's only non-temporal leak test

**Under D5, any quantity in the pipeline could be audited by asking one
question: is it label-free?** That question was answerable by inspection, it did
not need a run, and it was the only leak test in this project that did not
reduce to a statement about time.

In r4 it always answers "no". The R-GCN's node input **is** the TGN memory
vector (`docs/_r4_schema_spec.md` §6.1: `x_dict` is a partition of the memory
table, nothing concatenated), and that memory is shaped by BCE gradients on
`is_fraud`. So every input to every layer is label-derived by construction. The
audit question is now vacuous — not "hard to answer", *vacuous*, because the
answer is "yes, and deliberately so" for the whole model.

**Every leak question therefore collapses into a time question.** Three
consequences, and the rest of this document is them:

1. The ordering tripwires must be **exhaustive**, because ordering is now the
   entire guarantee. They are collected in one section below rather than
   scattered across D2/D3/D6, and they include three defects verified in the
   live repo that nothing in r3 recorded.
2. **D7.1 becomes a gate, not a listed item.** With no artifact auditable by
   inspection, the only evidence that a reported lift is not pipeline leakage is
   that the same pipeline produces no lift on a corpus where fraud is
   independent of topology. A run without a paired null-structure run reports
   nothing.
3. Anything that turns memory into a persisted, exportable, joinable quantity
   destroys the argument, because at that point it is a label-derived entity
   aggregate whose cutoff nobody can state. That is D5-R1.

---

## 1. r3 decisions that SURVIVE

### D0. "No leak from training into test" is still rejected, and it is now load-bearing

Unchanged, and it acquired a new job: **it is the answer to the chargeback-lag
claim** (see D-L1).

Training information flowing into later scoring is what production does. A test
transaction whose card carries memory built from that card's earlier, labelled
events is reading its own past. Forbidding it leaves test rows with no state and
the project with nothing to measure.

The real hazard under that phrasing is **model-selection coupling**:
hyperparameters are tuned on validation, so if validation-period labels also
feed test-time state, the test estimate is no longer independent of the tuning.
In r4 that hazard is enforced by D-N9 (test read once) and D-N10 (weights and
memory provenance before the test pass), not by pretending the information flow
does not exist.

### D1. All splits are resident in one instance. Separation is by cutoff, not by absence

Unchanged. `split_id` and `event_seq` distinguish them. Exclusion makes
leak-free features impossible rather than merely awkward, and it makes the
stream unimplementable: a transaction that is not present cannot be a seed.

What is lost is the same thing r3 recorded — residency converts a structural
guarantee into a discipline problem. D2, D3a and the tripwire set replace it.

### D2. The export is the enforcement boundary — SURVIVES, scope narrowed to three fitted quantities

The three-way distinction survives intact, and it is still the reason projects
leak while believing they are safe:

| | What it forbids | Enforced where | Failure mode |
|---|---|---|---|
| **Row** | val/test/warm-up rows in a training loss reduction | `split_id == 0` filter in the trainer | loud; row counts mismatch |
| **Fitting** | val/test rows contributing to any *fitted* quantity | see the carve-out below | **silent; better number** |
| **Traversal** | message-passing paths from a seed to a later element | per-seed `< seed.event_seq` admission on the static relations; score-before-update on the stream | **silent; better number** |

**The scope of "fitting" is now narrow and is carved out explicitly rather than
left to be discovered.** With the six forward-chaining builders gone, the
surviving fitted quantities are exactly three:

| Fitted quantity | Fitted on | Applied from |
|---|---|---|
| the stream feature scaler (centre/scale) | the train window | the train window's first event |
| `pos_weight` | every train batch's labels (`src/tfgnn/stage4/train.py:471-472`) | the whole train window |
| the ER run over `Same_As` | the whole corpus, once | per seed, by `resolved_at_event_seq` |

The first two are **train-window-internal dependence**, which this repo has
already reasoned about and accepted — `src/tfgnn/stage4/stream.py:131-133`
states the argument in place: "Fitting the scaler on the whole stream would read
val and test distributions, which is the same class of leak this project spends
its effort avoiding, so the centre/scale are passed in." A parameter-causality
clause of the form "no fitted parameter may read an event at or after the event
it is applied to" would fail **both** of them, on a design the repo defends.

So the clause is scoped: **it applies to per-node state and per-relation
admission, not to train-window-fitted scalars.** Every such scalar is named in
`run_manifest.json`. The third quantity, the ER run, is the residual declared in
D-N4 rather than carved out — it is not a scalar and it is not train-window
scoped.

### D3a. Untimestamped relations — SURVIVES with an INVERTED membership set

The mechanism is unchanged and it is a documented framework behaviour, not a
bug: node and edge types that lack a *declared* timestamp are sampled without
temporal constraints applied. A relation exported without a declared time
attribute is a time-blind bridge.

**What changes is which relations the assertion has to cover.** In r3 the
load-bearing set was `TARGET_EQUIVALENCE_GROUP` — the relations that could
reconstruct the link-prediction target. In r4 there is no such target. The
load-bearing set is **every relation not advanced by the stream**: the three
derived Card↔Card relations `same_holder`, `same_entity`, `shares_pii`. That is
the *complement* of the r3 set.

`assert_time_filtered` (`src/tfgnn/stage2/schema_spec.py:374`) is KEPT — it
takes the sampler's own record of what it filtered and never a hand-written
list, which is the property worth keeping. Only its membership set changes.
Assert `untimed_sampled_relation_count == 0`.

Redefining the group is not bookkeeping. Keeping r3's set would assert the
filter on the two relations that no longer need it (both card↔merchant
orientations are advanced by the stream and filtered by construction) and omit
it on the three that do.

### D3b. Read before write — SURVIVES, satisfied structurally

Memory and the neighbourhood are read **before** `update_state` and `insert`.
`src/tfgnn/stage4/model.py:382/385` has the sequence in the right order today:
the head is scored from `card_memory`/`merchant_memory`, and only then does
`self.memory.update_state(...)` followed by `self.neighbours.insert(...)` run.
The r4 change on those two lines is D5-R2's `raw`/`raw_msg` split, not the
ordering.

### D3d. Inductive by construction — SURVIVES, and gains an assertion

**No learnable per-node ID embeddings.** Every node's representation must be a
function of its event history and neighbourhood, so an unseen card is scored by
the same function as a long-lived one.

**New assertion, because the r4 model contains something that looks exactly like
the forbidden lookup table:** `memory.memory` must be a **buffer**, not an
`nn.Parameter`, and must not appear as a gradient leaf in
`optimizer.param_groups`. `TGNMemory`'s `num_nodes x memory_dim` table is not a
lookup table — its values are a deterministic function of the node's event
history through shared GRU weights, and an unseen card correctly reads the reset
vector plus `memory_seen == 0` — a buffer that is specified in 4.6 and **does not
exist yet**, so today the unseen card reads the reset vector and nothing
distinguishes it from a quiet one. The distinction is the gradient path, so the
gradient path is what gets asserted.

The measured inductive reach makes this concrete rather than theoretical:
**41.1% of test cards (5,287 of 12,868) never appeared in training, and 36.4% of
test rows carried an unseen card or merchant.** An `nn.Embedding(num_cards, d)`
has **no row** for 5,287 cards — the architecture does not merely leak, it does
not function. That is why the refusal is not negotiable "just for cards with
enough history".

### D4. The no-leakage rule — rules 1–5 survive verbatim

> **🚩 NO-LEAKAGE RULE — non-negotiable.** All splits are resident in one graph
> instance; separation is enforced by cutoff, not by absence.
>
> 1. **Rows.** Every stage trains on exactly the same training rows and
>    evaluates on exactly the same test rows. Proven by matching
>    `ordered_txn_id_hash`, not by row counts.
> 2. **Fitting.** No quantity fitted from data — projection edge, PageRank,
>    community, aggregate, encoding, normalisation constant — may read an event
>    at or after its snapshot's topology cutoff. Strict inequality.
> 3. **Traversal.** No message-passing path from any seed may reach an element
>    at or after that seed's snapshot cutoff. Enforced by export-time edge
>    masking, verified relation-by-relation, including reverse edges.
> 4. **Labels.** A label may enter a feature only once its availability
>    timestamp precedes the consuming event. Applies to fraud proximity, target
>    encodings and blocklist flags alike.
> 5. **Selection.** Hyperparameters are tuned on validation only. Arms differing
>    in label cutoff are reported separately and never averaged.
>
> Violations of 1 are loud. Violations of 2, 3 and 4 are silent and *improve*
> the reported metric. They are found by the detection protocol in D7, not by
> inspection.

Three readings that change in r4 without changing the text:

- Rule 1's "every stage" now means one model, so the hash is compared **across
  runs** — the null-structure run of D7.1, the ablations of §11, the
  message-module swap — rather than across arms.
- Rule 3's "export-time edge masking" is now the per-seed
  `onset_event_seq < seed.event_seq` / `resolved_at_event_seq < seed.event_seq`
  admission filter on the three static relations, plus score-before-update on
  the stream. The reverse-edge clause is inert: no message-passing key has a
  `REVERSE_EDGE` (both card↔merchant orientations are derived in-process from
  `NodeSpace`).
- **Rule 4 has no consumer, and its survival is not permission.** r4 declares no
  label-derived feature at all. It is kept because the pressure to add one
  (`Merchant.fraud_proximity`, a matured-fraud count, a device blocklist) is
  stronger in r4 than it was in r3, not weaker — see D-L1 and the refusal table
  in `docs/_r4_schema_spec.md` §10.

### D6. Temporal-model specifics — SURVIVES, all four bullets, plus a new finding

- **Memory is updated from prior events only.** Updating memory with an
  interaction before predicting that interaction is leakage. Satisfied by D3b's
  read-then-write ordering plus the raw message store.
- **Reset memory and the neighbour loader at epoch start.** In r4 this is
  sharpened: memory resets at **epoch start only, never at a split boundary**.
  Resetting at the val boundary would score val from cold memory, which
  *depresses* the metric — a train/serve mismatch, not leakage — and resetting
  nowhere lets state cross epochs.
- **Discard post-`t` memory updates at evaluation time.**
- **Batch size is a leakage-adjacent parameter.** Within a batch every event
  sees only prior-batch memory, so a large batch coarsens temporal resolution
  below what the sampler advertises. Conservative rather than leaky, but a fraud
  burst inside one batch is invisible to itself. Report batch size next to the
  metric.

New in r4: the **mid-epoch mode switch**, which the "reset at epoch start only"
rule un-masks. Its own section below.

### D7. Detection protocol — SURVIVES, and D7.1 is promoted to a gate

Static review cannot catch silent leakage, and in r4 it cannot catch anything
else either, because D5's inspection test is gone. Four checks; the first is now
a gate.

- **D7.1 null-structure dataset — GATE.** See the next subsection.
- **D7.2 rewired / permuted arm.** Degree-preserving reshuffle, identical
  marginals, destroyed structure. Catches activity-volume proxies that survive
  D7.1. Its only implementation is `gsql/validate/permutation_control.gsql`,
  which **has now been rewritten** for r4 — see below.
- **D7.3 ablate the temporal features.** A disproportionate collapse when they
  are removed is a known leakage signature. In r4 the row block is
  **pre-registered at 11 columns before the first training run**
  (`docs/_r4_schema_spec.md` §6.5), so this ablation is now a comparison against
  a frozen contract rather than against whatever the block happened to contain.
  Read it knowing the measured history: this family absorbed +0.3482 of +0.3920
  total test AUC-PR gain and left the graph block +0.0098.
- **D7.4 dev-versus-holdout gap.** A large gap between validation and a strictly
  later test window is a conventional leakage indicator, with roughly 5 points
  cited as a threshold. Treat that figure as a heuristic, not a test: at ~0.13%
  positives it is within bootstrap noise. **In r4 this check is read on val
  sub-windows**, not by taking extra test passes — D-N9 allows exactly one.

### D7.1. The null-structure run is a GATE: a run without one reports nothing

**Decision: a training run that is not paired with a null-structure run over a
regenerated corpus where `structure_correlated_fraud = FALSE` reports nothing.**
Not "is weaker evidence". Reports nothing.

**Mechanism:** regenerate the corpus with fraud drawn independently of graph
topology, run the identical pipeline at the identical seed, and compare. Any
graph lift there is pipeline leakage, because there is no structure for it to
have found.

**Reason:** it is the only *ground-truth* leak test available, and it exists
only because the dataset is generated. With D5 gone, no artifact in this model
can be audited by inspection — memory is label-shaped by design, the R-GCN's
node input is memory, and the head reads both. So the null-structure run is not
one check among four; it is the only thing standing between a reported number
and an unfalsifiable claim. This makes the generator's
`--structure-correlated-fraud` flag a **required deliverable**
(`docs/_r4_schema_spec.md` §9.5).

**D7.1 is STILL NOT RUNNABLE, and the r4 GSQL layer does not change that.** The
gate needs a *regenerated corpus*, and the generator does not exist: `data/corpus/`
is absent and nothing upstream of it runs. Re-verified against the tree, the
string `structure_correlated_fraud` now appears in exactly **one** place under
`src/` and `gsql/` — `gsql/validate/permutation_control.gsql`, in the header
paragraph that distinguishes D7.1 from D7.2 — and in **no executable code, no
query parameter and no generator flag**. That is a reference to the requirement,
not an implementation of it. D7.1 has been specified since r3, has never been
runnable, and remains the one gate whose satisfaction is owned entirely by an
unbuilt component.

**Note what D7.1 is NOT.** The corpus's 10% i.i.d. fraud arm is not D7.1. A 10%
i.i.d. subset inside a corpus whose other 90% is structure-correlated measures
recall on unstructured rows; it says nothing about whether the pipeline leaks.
Claiming D7's name for it would retire the actual control silently.

**`gsql/validate/permutation_control.gsql` HAS BEEN REWRITTEN, not deleted, and
the reason it could not be deleted is worth keeping.** The r3 file could not
install against r4 — it overwrote `Card` and `Merchant` attributes that §2 of the
spec removes (`pagerank`, `c_size`, `louvain_size`, `core_number` and
`repeated_merchant_count` / `repeated_card_count`, at r3's `:216-220` and
`:246-250`) and re-stamped `build_id` to `build_id_out`, and none of those columns
exist any more. Deleting it was the obvious move and it was wrong: it is the
repo's **only** structure-versus-activity-volume control, and its own header
states the question it answers — are the features carrying structure, or activity
volume the tabular baseline already had? That is precisely the question the
eight-arm result raised and could not answer (measured graph gain +0.0098, R-GCN
embeddings −0.0231).

**What the r4 version does**, since the quantity to permute changed with the
pivot. r4 has no per-entity graph feature columns left to reshuffle — D-N2 deleted
the whole block, and the R-GCN's node input **is** the memory vector, which is not
a column and is not in the database. So the r4 file attacks the **relation**
instead: for one of the three static Card↔Card relations it re-derives the real
row set from the graph, then emits a **degree-preserving rewire** — same node set,
same per-card degree exactly, same row count, same per-`pii_kind` row count, every
non-endpoint column including the onsets riding along on its own row — with the
**pairings destroyed**. The output carries the column format, order and names of
the three real exports, so one flag swaps the files in
`data/corpus/static_relations/` and the rest of the run is identical. It is
**read-only**: no attribute write, no insert, no delete, so it can be run against
the live graph at any time without a rebuild behind it. Degree is held fixed by
**stub matching under an exact bijection** — a four-round Feistel permutation with
cycle-walking over the stub index space — not by r3's eight power-of-two strata,
which is why it carries no `cards_untouched_small_stratum` dilution term: a card
appearing *d* times in the stub list appears *d* times after any permutation of
it, at degree 1 and at degree 400 alike.

**Its falsifiable gate is `degree_sequence_mismatch_MUST_BE_ZERO`**, recounted
per card from the **rewired** pair list — the stubs read back through the
permutation, the same values the emitted rows carry — and compared against the
census taken from the real rows, so a broken Feistel, an exhausted cycle-walk, an
odd stub list or a misaligned permutation all move it. It is joined by
`degree_histogram_mismatch_MUST_BE_ZERO`, `cycle_walk_exhausted_MUST_BE_ZERO`,
`pair_key_radix_overflow_MUST_BE_ZERO` and `unknown_relation_MUST_BE_ZERO`, the
last because TigerGraph silently ignores unknown query parameters and a
misspelled `relation` would otherwise emit zero rows and pass everything else.
**Three counters were deliberately demoted to plain diagnostics with a header
sentence saying why they cannot fail:** `rewired_edge_count`,
`rewired_stamp_sum` and `pii_kind_count_mismatch` each equal their real
counterpart **by construction**, because the rewire loop copies row *k*'s own
attribute tuple onto rewired pair *k*, and a gate on a structurally-always-zero
counter reads as a passing check — this repo's named failure class. `real_edge_count`
carries no suffix for a different reason: its comparand is the export manifest's
`rows_returned`, which no single query prints, so the comparison lives in Python.

**It is D7.2, it is read on VAL and never on test**, at the same seed and epochs
as the real arm. Its whole output is a claim about the model that would shape what
gets built next, so reading it on test is leak rule 5 directly, and D-N9 allows
exactly one test pass which is not this one. Three of its counting loops are
recorded in its own header as **FIRST-INSTALL PROBE ITEMS** — local-variable
reassignment inside `ACCUM` is unverified on this engine — so like every other
query in `gsql/`, it is statically validated and has never been compiled against
TigerGraph.

---

## 2. r3 decisions RETIRED, with their reasons

### D5. RETIRED

Not "a legitimate declared override". **RETIRED.**

`src/tfgnn/stage4/model.py:29` frames the current model as
`*** 4a DELIBERATELY BREAKS D5. ***`. That framing only made sense while a
D5-compliant sibling arm existed to be compared against — a self-supervised
link-prediction arm whose embeddings were structural summaries with the label
held out. The pivot deletes that sibling. An override with nothing to be
overridden against is not an override; it is the design. Recording D5 as
"broken deliberately" would leave a live rule that the only surviving model
violates on every forward pass, which is how a rule stops being read at all.

Bullet by bullet:

| D5 bullet | Verdict |
|---|---|
| 1. self-supervised, the label never enters the GNN | **VOID.** The model is supervised by design |
| 2. target and reverse exclusion as `(type, reverse_type)` pairs | **CHANGES SHAPE**, see below |
| 3. negative sampling needs a collision check | **DIES** with the negatives |
| 4. negative regime is a reported hyperparameter | **DIES** with the negatives |
| 5. `Card_Merchant_Transaction` cardinality cost note | moot; the relation is deleted from the DDL |

**Bullet 2 does not die, it changes shape.** The r4 "target" is the transaction
being scored, and its equivalents are the stream side-effects
`memory.update_state` and `neighbours.insert`. So the `(type, reverse_type)`
machinery is replaced by the score-then-update sequencing (D3b) plus
`stream_seam_violations` (below). There is no edge to exclude; there is an order
to enforce.

D5's *silent* jobs — the ones nobody wrote down because "label-free" covered
them — get two explicit replacements.

#### D5-R1. The no-feedback rule

**No artifact of this model — memory vector, node embedding, logit — may be
exported, written to a TigerGraph vertex attribute, or joined onto a transaction
row.**

**Mechanism:** `LinkHead`, `objective == "link"`, `entity_embeddings()` and
`replay_with_snapshots` are **removed, not merely unused.** Leaving
`objective="link"` as a live switch means the model can silently optimise
something else; `src/tfgnn/stage4/train.py` branches on it in six places
(`:145`, `:163`, `:234`, `:410`, `:467`, `:523`) and the branch at `:467` skips
`pos_weight` entirely.

**Reason:** a supervised TGN's memory for an entity **is** a learned per-entity
risk score persisted across the stream — `Merchant.fraud_proximity`, learned. It
is legitimate **inside** the forward pass, on three conditions that hold there
and only there: it is updated only from strictly past events, it never includes
the seed's own contribution, and it takes the label only through `theta`. The
moment it is written out and joined back onto rows, all three conditions become
unstatable: it is a label-derived entity aggregate whose cutoff nobody can name,
which is the exact object the refusal table refuses under six different names.
The distinction is not the value; it is whether the value can be read outside
the sequence that made it correct.

#### D5-R2. The `raw_msg` allowlist hash — STILL NOT IMPLEMENTED

**Hash the ordered message-column list at model construction and compare against
a frozen constant. Separately assert that its intersection with
`{is_fraud, event_seq, unix_time, split_id}` and with every diagnostics column
is empty.**

**Mechanism, and why it must be a new assertion rather than a bigger deny
list — re-verified against the current tree:** `features_meta.py`'s
`FORBIDDEN_AS_FEATURES` (line 567) **still** does not contain the label.
`LABEL = "is_fraud"` is still a separate constant at `features_meta.py:72`. And
`FORBIDDEN_AS_FEATURES` still has exactly one reader — `features_meta.py:771`'s
intersection with `ALL_FEATURE_COLUMNS` — which r4 deletes along with the
assembled matrix. So "grow `FORBIDDEN_AS_FEATURES`" is **inert on its own**: the
grown set needs a new reader, and it is never intersected with
`stream.MESSAGE_COLUMNS` at all. This assertion is that reader, and it does not
exist yet.

**Nothing in the r4 GSQL build satisfies this, and it must not be read as
satisfied by it.** The queries were rewritten, `features_meta.py` was edited for
the 11-column temporal block, and D5-R2 was untouched by both. It cannot be an
in-database gate at all: `raw_msg` is assembled in PyTorch from the stream
parquet, so the only place the assertion can live is the model constructor. It
stays outstanding, and it is the highest-consequence outstanding item in this
file, for the reason below.

**Reason:** adding `is_fraud` to `raw_msg` is the fastest way to destroy this
project and it would look like a triumph. `raw_msg` is written into `msg_store`
and replayed into memory, so one labelled event contaminates that card's and
that merchant's state for **every** subsequent event — a permanent leak, not a
per-event one, with an excellent loss curve.

It is also what makes the warm-up window sound. Warm-up rows (`split_id == 3`)
update memory and are never scored. The **only** reason their labels cannot leak
into training is that memory carries no label information at all. Break D5-R2
and the 92-day warm-up becomes 92 days of label injection with no loss term to
make it visible.

### D3c. Target and reverse edge exclusion — RETIRED

It existed for the link-prediction arm. There is no target relation, no
`REVERSE_EDGE` on any message-passing key, and no edge masks.
`TARGET_RELATION` (`src/tfgnn/stage2/schema_spec.py:295`),
`TARGET_EQUIVALENCE_GROUP` (`:305`) and `exclusion_pairs()` (`:337`) go with it.

**Dependency to handle in the same commit, and it is three sites, not two:**
`assert_time_filtered` interpolates `TARGET_RELATION` into its error message
(`schema_spec.py:389`), the module's own validation requires the constant to be a
member of the group (`:498`), and `_assert_contract` (`:496-497`) iterates
`TARGET_EQUIVALENCE_GROUP` calling `spec(name)` for each member — so deleting the
constant breaks import-time validation independently of the other two. D3a keeps
the function, so all three must be **reworded** in the commit that deletes the
constant, not after.

### D8.1. `Payment_Transaction.visible_from_event_seq` — RETIRED, never implemented

Verified: it appears in exactly one place in this repo — the r3 text of this
file, at its line 145 — and in no DDL and no query. Its purpose was to unify the
filter expression across forward-chaining folds, validation and test. Forward
chaining is gone, and the stream position replaces it for the transaction
itself.

**Its argument is the best thing in D8 and is carried over intact to the static
relations.** One identically-named admission field on every filterable element,
so the filter expression is **byte-identical** across warm-up, train, val and
test — and a bug then fails loudly on training data instead of quietly on test
data. That is why §4 of the spec gives all three derived relations the same
`onset_event_seq` / `resolved_at_event_seq` admission shape rather than a
per-relation invented name, and why the sampler's predicate is one expression
compared against `seed.event_seq`.

Recorded as retired rather than dropped because leaving a specified-but-absent
attribute in the record is how someone re-derives it as a requirement in six
months.

### D8.2–D8.6. The `Ctl_Feature_Snapshot` fields — RETIRED

`gnn_relation_allowlist`, `excluded_target_relation_pairs`,
`untimestamped_exported_relation_count`, `negative_sampling_regime`,
`negative_collision_checked`, `is_inductive_export`,
`learnable_id_embeddings_used`. Specified in r3, never implemented — they appear
only in docs.

**Reason for retiring rather than implementing:** most of these are
PyTorch-side invariants that must **crash the run**, and a value upserted to a
vertex after the run cannot gate what it was supposed to prevent. That is
exactly why `Ctl_Feature_Snapshot` was specified and never built. r4 puts every
gate in one of two places: a Python assertion that **raises**, or a line in
`run_manifest.json` written next to the artifacts. The individual tripwires
survive; the vertex does not. `Ctl_Model_Run` is refused on the same ground
(`docs/_r4_schema_spec.md` §5).

### D8.7. Edge-level `train_mask` / `val_mask` / `test_mask` — RETIRED with D3c

`Card_Merchant_Transaction.split_id` goes with it, and the relation goes with
that: a second copy of the split with its own default is the same hazard as the
deleted `is_train`/`is_val`/`is_test` triplet, and it shipped two inconsistent
representations of one fact.

### D8.8. The two Phase 2 validation additions — one survives, one dies

- "Every exported relation declares a time attribute" **survives**, as D3a's
  `untimed_sampled_relation_count == 0` over the inverted membership set.
- "For every excluded relation, its `REVERSE_EDGE` counterpart is also excluded"
  **dies** with D3c: nothing is excluded and no message-passing key has a
  reverse.

### D-L1. The dormant label block — RETIRED, and deleted from the DDL

`Payment_Transaction.label_resolution_status` and `label_available_unix_time`
are **deleted**, not activated. The proposal to activate them — add
`label_available_event_seq`, add a `split_id == 4` label-pending tail, derive a
"matured fraud count" merchant feature — is refused on three independent
grounds, each sufficient:

1. **D0 already answers it.** Chargeback lag is a train-time realism issue, not
   a leak. Training on `is_fraud` at `t` does not inflate the reported test
   metric, because test rows are strictly later and the model reads no label at
   inference.
2. **The cost is not marginal.** At a 90-day p50 the label-pending tail removes
   roughly 3 of 10 train months of loss from a corpus with ~46,800 positives
   total.
3. **As specified, the columns *are* the label.** `label_available_unix_time > 0`
   is `is_fraud` bit for bit, and `label_resolution_status = "confirmed_fraud"`
   names the label in a string. Activating them puts an exact label duplicate on
   the one object every consumer reads.

r3's protection was never discipline — it was that **nothing writes them**. That
is not a property to rely on twice. If right-censoring must be measurable, the
generator writes the lag distribution to `data/corpus/diagnostics/label_latency`,
where D-N5's three enforcement layers apply. There is **no `split_id == 4`**;
the domain is exactly `{0,1,2,3}`.

The `Merchant.fraud_proximity` pressure this was meant to relieve is refused
separately, and it has an extra nail: **contagion frauds land at OTHER
merchants**, so a count of matured frauds at `M` is near-zero precisely for a
breached `M`. The workaround does not merely leak, it points the wrong way.

### D9. r3's retirements stay retired

Open item C (fresh-instance enforcement), the "prep clean training-ready state"
sub-tasks with their zero-row verification query, and the `training_ready_v1`
snapshot/restore option. All retired in r3 and none of them return. The stories
they belonged to no longer exist.

### D10. r3's open items are closed or superseded

| r3 open item | Disposition |
|---|---|
| Fold width | **Moot.** No forward chaining and no folds. One stream, four calendar splits: warm-up 92d / train 304d / val 61d / test 92d |
| Option A versus B for the R-GCN target relation | **Moot.** No link-prediction target; D5 retired |
| Whether the kit-parity arm reports as finding or footnote | **Moot.** No arms |

r4's open items are `docs/_r4_schema_spec.md` §11. The two with a leak surface
are item 6 (whether the merchant fan-in may be stratified on features of the
candidate card — one step from a sampler that reads the label, and it needs its
own null-structure run if uniform reservoir sampling fails the reach gate) and
item 5 (`endpoint_party_degree_at_onset` versus as-of-seed-`t`).

---

## 3. NEW r4 decisions

### D-N1. The static-PII-relation question — RESOLVED

Device / IP / Phone / Street_Address co-use enters the model as **one** derived
Card↔Card relation key with a per-kind multi-hot edge feature, not as four keys
and not as a Party↔Party relation.

- Exported **long**, one row per `(pair, endpoint kind)`, so the multi-hot and
  the minimum endpoint degree are aggregated **per seed over admitted rows**
  rather than baked into the export. This is what kills
  `shared_endpoint_count`: a whole-corpus count on an edge admitted by its
  first-sharing timestamp is the `Has_Interaction_With_Merchant.txn_count` trap
  landing on the ring channel, where the count is exactly the quantity that
  grows as the ring assembles.
- Admitted strictly by `onset_event_seq < seed.event_seq`, with
  `onset = MAX` of the two `Party_Has_<kind>.edge_unix_time` stamps (sharing
  becomes observable when the **second** party attaches) and `MIN` over admitted
  endpoints taken in the sampler at seed time.
- Hub-capped at `outdegree < 1000` parties, kept even though the r4 generator
  caps endpoint degree far lower, because the cap is what makes a future
  generator change fail loudly instead of silently producing a 300k-edge
  relation.
- **Conditional on the generator emitting per-attachment stamps**, verified by
  the distinct-stamp gate in D-N1's premise below — which is now written and
  named there.
- `edge_time_basis` as a per-edge column is **REFUSED**: its own mandatory gate
  (`count(basis != 0) == 0`) cannot pass on any corpus this project can have,
  since a synthetic corpus's attachment times are generator plant times by
  definition — a gate that provably fails and therefore deletes the decided ring
  set. It is also a constant property of the *loader*, not of an edge.
- **Party↔Party co-use relations are retired.** Party is not an event endpoint,
  so its memory row is the reset vector forever. Every ring hop through a Party
  would pass a permanently-zero vector with `last_update == 0`, reproducing the
  measured "structure but no recency" defect (attention 0.3824 against
  memory-only 0.3964). Projecting to Card↔Card is what makes the ring relations
  load-bearing rather than decorative.

**The premise, and it is the single requirement the whole static-relation design
rests on.** Every `_at_onset` quantity assumes `Party_Has_Card` and
`Party_Has_Device`/`_IP` carry a **per-attachment** stamp. **In r3 they do
not**, and the r4 `assert_edge_stamp.gsql` carries the same record forward rather
than quietly dropping it: `:130` still describes `Party_Has_Card` as "the party's
first-transaction rank -- an observability lower bound", and `:127-129` still
describes `Party_Has_Std_*` as the party's FIRST-SEEN rank, identical on every
tenure, silently wrong for exactly that reason until 2026-07-30. The retired
`gsql/export/export_graph_edges.gsql` put `Party_Has_Device`/`_IP` in the same
tier; that file is one of the 45 deleted with the r4 pivot, so the stamping
question now lives entirely with the generator and the gate below.

Under that stamping every `_at_onset` cutoff is a **RENAME**: all of a party's
identity edges carry one value, so `MAX`-of-two is not a cutoff,
`holder_card_count_at_onset` equals the party's **final** card count — verbatim
the leak `gsql/schema/schema.gsql:859-862` names — and
`endpoint_party_degree_at_onset` reads the party's final PII set. Four fatal
consequences from one premise, and `assert_edge_stamp.gsql`'s own §B now states
all four in the same terms.

**The answer is that r4 regenerates the corpus and the generator owns the
stamps**, plus a mandatory in-database gate on the loaded data:

> For every party with `>= 2` edges of a given `Party_Has_*` type, the count of
> **distinct stamps must exceed 1** for at least 60% of such parties. The
> corpus-wide fraction of parties whose `Party_Has_*` stamps are all identical
> is **reported**. A corpus that fails this gate is an r3-style lower-bound
> corpus and **no `_at_onset` column may be built on it.**

The gate measures the data instead of trusting a label on it. That is the whole
reason it is a gate and `edge_time_basis` is refused.

**That gate now EXISTS, in `gsql/validate/assert_edge_stamp.gsql`, and it is four
keys, not one.** Naming them, because the second and fourth are the ones a reader
would not have specified:

| Key | What it enforces |
|---|---|
| `per_attachment_stamps_share_below_60pct_MUST_BE_ZERO` | the 60% threshold **corpus-wide**. The threshold is evaluated in the query and published as a zero-valued counter, because the gate runner enforces only `*_MUST_BE_ZERO`, `*_MUST_BE_1` and `*_MUST_EQUAL_*` and has no threshold vocabulary. The share itself prints beside it, unenforced — 0.61 and 0.99 are very different corpora. An **empty** multi-edge population fails: if no party holds two of anything the question is unanswerable, and the answer is not "yes" |
| `party_has_relations_below_60pct_MUST_BE_ZERO` | the same threshold **once per relation**. This is the one that matters: the corpus-wide share can pass on `Party_Has_Card` alone while `Party_Has_Device` is uniformly stamped, and `Party_Has_Device` is the relation `shares_pii` is built from. Relations with no multi-edge party are skipped — most PII kinds are one-per-party by construction, a party has one birthdate, and 0/0 is silence rather than failure |
| `party_has_relations_with_zero_edges_MUST_BE_ZERO` | the literal-name trap. The relation list is a hard-coded copy of fourteen type names and a name matching no installed type never fires, with no error and no match. A misspelled name contributes no edges, so its key is absent from the printed edge map and this counter goes non-zero |
| `party_has_stamp_zero_MUST_BE_ZERO` | edges left at the `UINT` default of 0, which is an attachment admitted at every cutoff rather than one missing a time |

The per-attachment PII stamp is checked a second time on the export side, by
`zero_stamped_pii_edges_under_bound_MUST_BE_ZERO` in
`gsql/identity/02_measure_pii_degrees.gsql`, so a zero stamp cannot reach the
`shares_pii` derivation even if the load gate were skipped.

**The requirement on the generator is unchanged.** A gate is not a fix: these
four keys can only *refuse* an r3-style lower-bound corpus, and the corpus that
passes them has to be produced by a generator that stamps each attachment at the
moment it happens. That generator does not exist yet (`docs/GENERATOR.md` is its
spec, `data/corpus/` is absent), so the gate has never run and D-N1's premise is
enforced-in-principle and unmeasured-in-fact.

### D-N2. The `connected_card_count` question — RESOLVED, and the refusal has a stated cost

`Resolved_Entity.connected_card_count` and its five siblings
(`connected_merchant_count`, `member_count`, `distinct_pii_count`,
`max_pair_score`, `build_id`) are **deleted and not replaced by a column
anywhere.** `gsql/schema/schema.gsql:926-929` calls `connected_card_count` "THE
FRAUD SIGNAL and the value that leaks hardest ... computed without a cutoff it
reads 'this person will later hold six cards'", and
`gsql/identity/07_resolved_entity_stats.gsql:12` repeats it in capitals. With no
builds the only obtainable value is the corpus-wide one.

Three candidate replacements were proposed; all three are refused:

| Replacement | Refused because |
|---|---|
| recompute once at the train/val boundary | **worse** than corpus-wide: its magnitude is bounded by `(boundary − corpus start)`, so the column encodes which side of the boundary the row sits on — `gsql/aggregates/card_row_temporal.gsql:18-25`'s exact objection |
| a per-seed `row_entity_card_count` on the fact table | cost (a 3-hop identity traversal per row at 36M rows is the shape costed at 21–72 days per epoch, and "the sampler already walks it" is false — the sampler is in-process PyG, not GSQL, and a capped sampler yields `min(true_degree, cap)` anyway) **and** a broken sentinel: its "0 never occurs, the minimum is 1, the seed's own card" claim fails on every card's first transaction under a strict `<` filter, so ~260,000 rows conflate 0 with the `-1` sentinel |
| the vertex-side build-cutoff form | the leak `schema.gsql:926-929` names |

**The quantity reaches the model as the sampled degree of `same_holder` and
`same_entity`, which is what the R-GCN sees natively**, plus
`holder_card_count_at_onset` and `entity_member_count_at_resolve` as edge
features.

**This refusal has a real cost and must be stated in the report rather than
quietly absorbed:** `cre_distinct_pii_count` was **28.1% of the graph arm's
entire gain**, and it was computed from the refused form.

### D-N3. Identity-relation fan-in is NOT last-N

The three static relations are taken **in full up to a hard cap**, with
truncations **counted and reported**, not gated to zero.

**Reason:** last-N or a fan-out cap makes the sampled degree
`min(true_degree, cap)`, so with rings at up to 12–150 members and a cap of 10,
the model sees 10 for every large ring and the signal saturates exactly where it
matters most. Card↔Merchant needs last-N because one merchant reaches ~10% of
cards; the identity relations are O(200k) edges in total and need no cap for
cost reasons at all.

**This is a utility finding, not a leakage one, and must not be settled on
test.** Recorded here because it sits next to D-N1 and will otherwise be read as
a leak control.

### D-N4. The ER cutoff residual — DECLARED, not hidden

**This is the largest declared residual in r4, and no lens raised it.** It is
recorded at length for that reason: an unnamed residual becomes an unexamined
assumption, and this one sits underneath the two relations the ring mechanism
depends on.

With the builds gone, `Same_As` is computed **once over the whole corpus** and
`resolved_at_event_seq` does the temporal work per seed. That follows the repo's
own precedent (`gsql/export/export_graph_edges.gsql`: "CUTOFF: NONE, AND
DELIBERATELY ... One export serves all of them") and it deliberately rejects the
per-split-rebuild alternative, which would reintroduce the forward-chaining
builds the pivot kills with no rule for which build is resident while a single
epoch streams warm-up → train → val → test.

**Two residual future-dependences follow, and neither is closed:**

- **(a) Admission is decided by corpus-final degree statistics.**
  `gsql/identity/03_match_parties.gsql`'s blocking predicate
  (`1 < outdegree(@@edge_type_set) < pii_low_connections_limit`, the limit
  declared at `:224` and used at `:292`) and `export_graph_edges.gsql`'s
  1000-party hub exclusion are both evaluated on the **final** graph. A pair
  admitted — or hub-excluded — by a degree it only reaches in month 14 is
  future-dependent admission at rank 100. The per-seed
  `resolved_at_event_seq < seed.event_seq` filter does not touch this: it gates
  *when* an admitted pair becomes visible, not *whether* the pair was admitted.
  **That predicate is only one of the two corpus-final degree thresholds the
  query declares.** `pii_high_connections_limit = 25000` sits beside it at
  `:225`, and the query's own header states the division verbatim (`:174-175`):
  `pii_low_connections_limit` decides which PII vertices may **propose** a pair
  (blocking), `pii_high_connections_limit` decides which may **score** it. The
  25,000 default was chosen against a ~8,000-party corpus, where it excluded
  nothing; r4 has **200,000 parties**, so the same literal changes meaning under
  precisely the scale change r4 makes — a threshold that was inert becomes a
  live scoring filter evaluated on final degrees.
- **(b) `resolved_at_event_seq` records when the EVIDENCE became available, not
  when the MATCH DECISION was computable.** A real ER system running at rank
  `k` would need the whole blocking-and-scoring pass to have been runnable at
  rank `k`. The stamp is a lower bound on that, in the same family as the r3
  `Party_Has_Card` stamp D-N1 rejects — the difference being that this one is
  declared rather than mistaken for a cutoff.

**Mitigation, which reduces the residual and does not eliminate it:**

1. Set **all three** thresholds — `pii_low_connections_limit`,
   `pii_high_connections_limit` and the 1000-party hub cap — from a
   **warm-up-window** degree measurement rather than from corpus-final degrees.
   The warm-up window is 92 days, updates memory, and produces no loss, so a
   threshold fitted on it is the earliest fitted quantity the design allows.
2. Record **all three thresholds and both degree distributions**
   (warm-up-window and corpus-final) in `run_manifest.json`, so the size of the
   residual is measurable after the fact rather than argued about. Recording
   `pii_low` alone would leave the scoring filter unaudited.
3. **Report the residual in the docs**, in these terms. Not as a footnote.

The reason this cannot simply be gated away: the honest alternative is an ER run
per split boundary, which is the retired build geometry, and the dishonest
alternative is to call `resolved_at_event_seq` a cutoff and stop reading. D-N4
is the third option — declare it, bound it, and let the null-structure run of
D7.1 carry the weight, since a corpus with topology-independent fraud has no ER
structure for a future-dependent admission to exploit.

### D-N5. Diagnostics are physically separated, and the gate is an ALLOWLIST

`fraud_mechanism`, `mechanism_group_id`, `contagion_source_merchant_id`,
`days_since_exposure`, breach windows, ring memberships and the relocated label
lag live in `data/corpus/diagnostics/`, keyed on `transaction_id` or an entity
id. Three enforcement layers, **none of them discipline**:

1. **They are not in the artifact the trainer opens.** `data/corpus/stream/` and
   `data/corpus/diagnostics/` are written by different functions, and the stream
   loader has no code path that reads the diagnostics directory.
2. **The stream loader asserts `set(parquet.columns) == STREAM_COLUMNS`
   exactly** and raises on any unexpected column. An allowlist is the only
   version that catches a column nobody anticipated; a deny list catches only
   the ones already regretted. `features_meta.py:552-558` is the maintainer
   conceding exactly this, having to keep listing `home_lat`/`home_lon` "so a
   future edit that reintroduces them cannot make them features by accident".
3. **They are not in the DDL**, so no GSQL query can read them and no export can
   project them. Adding one requires a schema change, which in this repo is
   drop-and-recreate.

A naming convention (`diag_*`) is a comment, not a layer. `fraud_mechanism` is
simultaneously the most destructive column in the corpus and **load-bearing for
the report**: per-mechanism recall on contagion (35% of frauds, the only two-hop
signal) against the i.i.d. arm (10%) is the number that decides whether the
graph earned anything, and an aggregate AUC-PR cannot distinguish "caught
contagion" from "caught card-testing twice as well and contagion not at all" —
which is precisely how the eight-arm zero-GNN-information result could have been
misread. Second-order hazard, and it is leak rule 5 directly: **reading
per-mechanism recall on TEST and then choosing an architecture from it is
selection contamination.** Mechanism-stratified numbers are read on **val** and
reported once on test (D-N9).

### D-N6. Benign co-use is a corpus requirement, not a nicety

**Gate: `P(ring member | shares a device) < 0.05`, and the same for each other
`pii_kind`.**

**Reason:** if the only parties sharing phone + device + address are planted ring
members, then the mere **existence** of a `shares_pii` edge is the ring label,
and no argument about onsets, degrees or multi-hots can rescue it. The relation
would be a label indicator with a timestamp on it.

`fraud_mechanism` labels only frauds, so it cannot produce a precision number
for the relation. The generator must therefore plant households, offices and
shared-landline noise at a **declared rate** and emit a
`benign_co_use_groups` diagnostic so the denominator exists.

### D-N7. `split_id` domain and the loss mask — GSQL SIDE BUILT, PYTHON SIDE NOT

Domain is `{0 train, 1 val, 2 test, 3 warm-up}`, `split_id INT DEFAULT -1`. The
value `3` for warm-up is decided; the objection that `3` sorts above `test` and
silently changes the meaning of every surviving `split_id > k` idiom is real, and
the mitigation is mandatory. **The five items below no longer share a status: 1
and 5 are written, 2, 3 and 4 are not**, and the boundary is the same one as in
§4 — the database side shipped with the r4 layer and the PyTorch side did not.

**BUILT (in-database):**

- **Item 1 — DONE.** `gsql/validate/assert_cardinality.gsql` no longer carries the
  `split_id < 0 OR split_id > 2` form. It prints three keys instead of one:
  `split_id_outside_0_1_2_3_MUST_BE_ZERO`, the **set-membership** test — not
  `> 3` — plus `transactions_at_unset_split_MUST_BE_ZERO` as the finer counter
  for `split_id < 0` specifically, because `-1` is a load defect while `7` is a
  corrupt column and the two want different diagnoses, and
  `warmup_split_empty_MUST_BE_ZERO`, which is item 4's second half moved to
  where it can be evaluated: an empty warm-up window means the memory-reset
  semantics were never exercised, and nothing else in the run would say so. The
  schema declares `split_id INT DEFAULT -1` at `gsql/schema/schema.gsql:533` and
  its header states the set-membership rule as a standing instruction.
- **Item 5 — DONE**, as `split_interval_overlaps_MUST_BE_ZERO` (see 4.7). Split
  boundaries are asserted as four pairwise-disjoint, calendar-ordered
  `[min(unix_time), max(unix_time)]` intervals — warm-up < train < val < test —
  rather than by trusting the integers to sort. The eight bounds print beside the
  key as diagnostics, `-1` meaning "split empty", and a comparison against an
  empty split is skipped rather than failed. This is the redundancy `causal_fold`
  used to provide before it was deleted.

**NOT BUILT (Python side), and re-verified as not built:**

**Item 2.** Every ordered comparison on `split_id` in surviving code becomes set
   membership. Known sites: `src/tfgnn/tigergraph/plan.py` (raises on ids
   outside `(0,1,2)` and iterates `(0,1,2)` twice),
   `src/tfgnn/tigergraph/preflight.py`, `src/baseline/split.py`,
   `src/tfgnn/stage4/stream.py` (filters `== 0/1/2`, which today would drop
   **every** warm-up row with **no error** — the count comes from the manifest's
   per-split histogram, not from 92/549, because warm-up carries no holiday peak
   and so its share sits below proportional), `features_meta.py`'s `SPLIT_IDS`
   (gains `"warmup": 3`).
   **Decided, because "admit 3" does not say where 3 lands, and the answer is a
   leak control.** `stream.py:229-231` builds exactly three partitions today
   (`split == 0`, `== 1`, `== 2`); warm-up becomes a **fourth partition**, not an
   addition to `train`. If warm-up joined `train`, `pos_weight`
   (`src/tfgnn/stage4/train.py:471-472`, computed over whatever the `train`
   partition holds) would silently absorb 92 days of labels the loss never sees —
   which contradicts the D2 carve-out table, where `pos_weight` is fitted on
   *train-window* labels. So `pos_weight` is computed over the **loss rows only**
   (`split_id == 0`). The call sites that change are `stream.py:229-231`,
   `train.py:471-472`, and the `Partitions` / `PARTS` structures in
   `src/baseline/types.py`, which are typed as a 3-tuple
   (`PARTS: tuple[Part, Part, Part] = ("train", "val", "test")`) and must widen.
   **None of that has happened.** `stream.py:206` and `:229-231` still filter
   `split == 0/1/2` and still build three partitions; `features_meta.py:87`'s
   `SPLIT_IDS` is still `{"train": 0, "val": 1, "test": 2}`;
   `src/baseline/types.py:42` is still the 3-tuple. **Every warm-up row would be
   dropped today, silently, with no error** — which is exactly the failure the
   GSQL gates above cannot see, because the rows are in the database and the loss
   is not.

**Item 3.** The trainer selects loss rows as `split_id == 0`, **never** as "not
val and not test". Not yet expressible: there is no fourth partition for it to be
a choice about.

**Item 4.** Python-side assertions, because that is where the failure lives: **no
   row with `split_id == 3` may appear in any loss reduction**, and
   `count(split_id == 3) > 0`. The second half now has an in-database twin in
   `warmup_split_empty_MUST_BE_ZERO`, and the first half does not and cannot:
   whether a row entered a loss reduction is a fact about the trainer.
   `pos_weight` is still computed over whatever the `train` partition holds
   (`src/tfgnn/stage4/train.py:471-472`), which is correct only for as long as
   warm-up is being dropped rather than merged.

There is **no `split_id == 4` label-pending tail** (D-L1).

`is_fraud` is retyped to `INT DEFAULT -1` for the same reason, and it is the same
failure class: r3 declared `is_fraud INT,` with no DEFAULT, so GSQL's implicit
default is `0` = NOT FRAUD and `assert_cardinality`'s `0 or 1` domain check
**passes a defaulted row**. Pre-pivot the label reached XGBoost through an
assembled matrix with its own row reconciliation; post-pivot it is the model's
only supervision at 0.13% prevalence, so a few thousand silently-defaulted rows
move the loss. **Both halves are DONE:** the retype is in the r4 DDL at
`gsql/schema/schema.gsql:536`, and the gate `count(is_fraud < 0) == 0` is
`transactions_at_unset_label_MUST_BE_ZERO`, printed beside
`is_fraud_outside_0_1_MUST_BE_ZERO` — `-1` is a load defect, `2` is a corrupt
column, and the two are kept as separate keys for the same reason as `split_id`'s
pair.

### D-N8. `stream_seam_violations` and the ordering gate set

Its own section, below. It is a decision and not a checklist item because with
D5 retired, ordering is the entire leak guarantee. §4 now carries a per-member
status; `stream_seam_violations` itself, the member this decision is named after,
is **still not built**.

### D-N9. Test is read once, and the six sub-windows are one report

The pivot buckets test into six rolling-origin sub-windows. **Six reported
numbers are six selection opportunities**, and a larger contamination surface
than the mechanism-stratified metrics — leak rule 5 applies directly.

- Record `test_pass_count == 1` in `run_manifest.json`.
- Read mechanism-stratified and sub-window numbers on **val** for any
  architecture choice.
- Report the test sub-windows **once, together, after selection is closed.**

### D-N10. Weights and memory provenance before the test pass

`rebuild_memory` exists (`src/tfgnn/stage4/train.py:248-261`) because restoring
the best **weights** is not enough: memory is state, and the memory sitting in
the model was built by the **last** epoch's weights, not the best ones. Its own
docstring records the failure mode — a test pass from that memory "trains,
scores and exports without any error."

Three assertions before the test pass, all cheap:

1. Hash the `state_dict` and compare against the best-val checkpoint.
2. Assert the replay covered exactly `[warm-up, train, val]` from a cold reset.
3. Assert `memory.last_update.max() < first_test_unix_time`.

Assertion 3 catches both a missing reset and the catastrophic case: **the replay
runs through test and test is scored from memory containing itself.**

Note the benign inverse for contrast, so nobody "fixes" it: resetting memory at
the val boundary scores val from cold memory and **depresses** the metric. That
is a train/serve mismatch, not leakage, and it is why memory resets at epoch
start only.

---

## 4. The ordering tripwire set

Seven entries, plus a closing subsection recording what is deliberately not one.
Ordering is now the whole guarantee, so this set is exhaustive by intent, and
three of the seven record defects that were live in the repo and unrecorded
anywhere before r4.

**The built/missing line runs exactly along the database boundary, and in this
file that is the only status distinction that matters.** Every in-database member
now EXISTS, shipped with the r4 GSQL layer: the `id`-from-rank gate (4.3), the
day-bucket gate (4.4), and the split-interval, zero-stamp and per-attachment
stamp censuses collected in 4.7. Every PyTorch-side member is **still missing**,
re-verified against the tree: `stream_seam_violations` (4.1), the widening of
`assert_ordered` to `unix_time` (4.2), the pre-clamp non-negativity assert (4.5),
and the `_compute_msg` override with its `memory_seen` buffer (4.6).

**One qualification on the word "built", and it applies to every gate named
below.** The r4 queries are validated **statically** — `gsql/` holds 17 scripts /
16 queries and `scripts/validate_stage1_static.py` passes over all of them — and
**nothing has been installed against a live TigerGraph instance.** No gate in
this section has ever run on data, because the corpus does not exist yet: the
generator of `docs/GENERATOR.md` is unbuilt and `data/corpus/` is absent. "Built"
here means the gate is written, registered and statically checked. The first
`install_all_gsql.sh` run against a fresh instance is still the real test.

### 4.1 `stream_seam_violations` — STILL MISSING, and re-verified as missing

**Verified defect, and still live.** `assert_ordered`
(`src/tfgnn/stage4/model.py:434`) is called **only per batch**, on
`item.event_time`, at exactly three sites: `src/tfgnn/stage4/train.py:160`,
`:232` and `:405`. **Nothing compares batch *N* to batch *N−1*.** `grep` over
`src/tfgnn/stage4/` finds no `_last_event_seq` — the fix below has not been
applied, and the r4 GSQL layer does not touch it, because the seam is between two
PyTorch batches and no in-database gate can see it.

So `random.shuffle(batches)`, a `DataLoader` with `shuffle=True` over the batch
list, or concatenating val before train **passes every existing check** and
destroys the entire temporal guarantee silently. `model.py`'s own header says
there is no per-seed filter to fall back on, unlike the Stage 2 sampler — so
there is no second line of defence. And a per-epoch shuffle is the reflex on
every other trainer in this repo, which `assert_ordered`'s docstring names as
the exact thing it exists to trip.

**Fix:** a Long buffer `self._last_event_seq`. `step()` refuses
`event_time[0] < self._last_event_seq` and sets it to `event_time[-1]` after the
write block; cleared only in `reset()`. One comparison per batch.

### 4.2 `assert_ordered` widened to `unix_time` — STILL MISSING

With `last_update` in seconds and batching on `event_seq`,
`GraphAttentionEmbedding`'s stated invariant (`last_update <= t` ALWAYS) requires
`unix_time` monotone in `event_seq` at **row** level, not merely at batch level.

Any within-day inversion produces a negative age, `.clamp(min=0)` zeroes it, and
the run silently reproduces the 2026-08-03 failure the file documents: **0 of
20,507 edges got a non-zero time feature.**

### 4.3 `id == 't%09d' % event_seq` — BUILT

An exact, in-database, O(1)-per-row gate, made free by the r4 rule that the
transaction id is **derived from** the rank. **No lens proposed it, and it is the
only check that sees a sub-second rank inversion.**

It is now written, as `id_rank_mismatch_MUST_BE_ZERO` in
`gsql/validate/assert_cardinality.gsql`, whose header states the case for it in
the same terms this entry does and records one implementation constraint worth
knowing: the expected id is **assembled**, as `"t"` plus the last nine characters
of `("000000000" + to_string(event_seq))`, and never parsed back, because
`str_to_int` is not on the list of functions probed as present on this instance
while `to_string`, `length` and `substr` are.

Why it matters at r4 scale: if ids are assigned in generation order and the six
mechanisms are stamped in a post-processing pass, **fraud rows sort late within
their second and the label enters the ordering key** — and
`assert_cardinality`'s `min == 1`, `max == N`, `sum == n(n+1)/2` checks **all
pass**, because the result is still a permutation. At ~0.76 events/second, **at
least** 33% of occupied seconds hold two or more events and **at least** ~19M
rows — about half the corpus — sit in a tied second. Both figures are lower
bounds: they are exact for a homogeneous Poisson process at λ = 0.759 events/s,
while the corpus contract specifies a two-peak intra-day profile at ~15:1 and a
Nov–Dec ramp, so the rate is strongly non-constant and clustering only raises
both numbers. The conclusion is strengthened, not weakened. Deriving the id from
the rank makes the failure unreachable rather than merely avoided.

### 4.4 Day-bucket monotonicity — BUILT, with its claimed coverage demoted

549 buckets, `MapAccum<INT, MinAccum<INT>>` plus `MaxAccum`, one pass:
`max(event_seq of day d) < min(event_seq of day d+1)`.

**Honest scope: it catches a gross multi-day scramble and CANNOT see the
within-second inversion it was originally introduced for.** The `id` check in
4.3 is what sees that. Keep the day-bucket check — it is one pass and it catches
a class the `id` check does not, a whole-day block landing in the wrong place —
but stop citing it as coverage for tie-breaking.

It is now `gsql/validate/assert_day_bucket_order.gsql`, the third load gate
beside `assert_cardinality` and `assert_edge_stamp`, and its own header carries
the demotion above verbatim rather than leaving it in this file only. Its keys are
`day_bucket_inversions_MUST_BE_ZERO`,
`transactions_at_zero_unix_time_MUST_BE_ZERO` — a row whose `unix_time` never
loaded reads 0, lands in bucket 0 and then inverts against every other bucket, so
without that key one unloaded column reports as a corpus-wide scramble — and
`empty_corpus_MUST_BE_ZERO`, because an empty corpus passes every other key here
and the gate vocabulary has no `_MUST_BE_POSITIVE`. It compares **every ordered
pair** of occupied buckets, not `d` against `d+1`: the day axis has gaps, and a
`containsKey(d+1)` form skips the comparison exactly where the corpus is already
odd.

### 4.5 Pre-clamp non-negativity assert — STILL MISSING

Compute `raw = t - last_update[src]` and raise if `(raw < 0).any()`. Keep the
clamp for `raw == 0` only; in seconds, ties are genuinely possible.

**Demote its original justification.** The cited evidence (0 of 20,507 edges,
raw delta in `[-708,-1]`) was a **reversed subtraction** (`last_update - t`), not
a future edge. Citing one defect as evidence for another is the
wrong-artifact-attribution error this repo names as its cardinal sin.

Keep the assert anyway, for a different and current reason: it is one
comparison, and with the static Card↔Card relations in the neighbourhood the
negative case is genuinely reachable. **Do NOT initialise `last_update` from
`Card.first_seen_unix_time`.** It looks safe — for a node's own first event
`first_seen == t`, so age reads 0 — and it breaks the moment a ring-mate card
that has never transacted becomes a sampled neighbour: its `last_update` holds a
**future** `first_seen`, `now - last_update` goes negative, and the existing
`.clamp(min=0)` converts a future read into "just active", the freshest possible
value. Clamp-at-`MAX_AGE` is the right answer — a never-active neighbour reads
maximally stale, which is true.

### 4.6 `ChunkedTGNMemory` must override `_compute_msg` — STILL MISSING

**Verified defect, still live, and the consequence is worse than saturation.** PyG's
`TGNMemory._compute_msg` computes `t_rel = t - self.last_update[src]` and passes
it **straight** to `self.time_enc`, which is `TimeEncoder = Linear(1, d)` then
`.cos()`. There is **no clamp and no `log1p` anywhere on that path** — the
repo's clamp lives only in its own `GraphAttentionEmbedding.forward`
(`src/tfgnn/stage4/model.py:212`).

For any node whose `last_update` is still 0 — every node's first appearance,
plus every node with an empty message store after a train→eval flush (§5 below)
— `t_rel` equals the raw `t`. Switching `t` from `event_seq` to `unix_time`
seconds makes that term ~50× larger **and** makes it an absolute calendar stamp
entering a learned encoder, monotone in calendar time, on exactly the population
where a temporal split turns it into a proxy: **41.1% of test cards never
appeared in training.**

And because `time_enc` ends in `.cos()`, the failure is **not** saturation to a
bound. `.cos()` **wraps**: a ~1.8e9-second stamp produces an essentially
arbitrary value that changes **discontinuously** with `t`. A saturating encoder
would at least be constant and therefore uninformative; a wrapping one is a
high-frequency function of the calendar.

**Fix:** `ChunkedTGNMemory` overrides `_compute_msg` and applies the same
treatment as the rest of the model — a `memory_seen` bool buffer per node set on
first `update_state`, and a 2-dim time-encoder input
`[log1p(clamp(age, 0, MAX_AGE_SECONDS)) * seen, seen]`. `last_update == 0` is
ambiguous with a legitimate stamp and indistinguishable from a genuinely quiet
card, so the `seen` bit is not optional. **Re-verified against the tree: `grep`
over `src/` finds neither `_compute_msg` nor `memory_seen`, so neither the
override nor the buffer exists.** Nothing in the r4 GSQL layer bears on this —
it is entirely inside PyG's message path.

Two related items that belong with this set:

- **`unix_time` must be exported as int64.** `TGNMemory` keeps `last_update` as
  a **Long** buffer and index-puts into it, so an int32 source raises "Index put
  requires the source and destination dtypes match" from inside PyG. The
  existing guard at `src/tfgnn/stage4/model.py:335-341` rejects only *floating*
  dtypes, so int32 passes the tripwire and fails deeper — in exactly the
  confusing place the guard exists to avoid. That guard must also be rewritten:
  it is right that a float raises, and wrong in its remedy, because it instructs
  the caller to pass `event_seq`, which is what put `last_update` in rank units
  in the first place.
- **`LastAggregator` ties are arbitrary.** It picks the max-`t` message per node
  via `scatter_argmax(t, index, ...)`, so with `t` in seconds two same-second
  events on one node tie and the pick is arbitrary. This is not a leak; it is a
  silent information loss, and the discarded events are the informative ones — a
  burst of small probes followed by one large hit is precisely the card-testing
  mechanism. Measure the fraction of `(node, batch)` pairs holding more than one
  pending event before defending the default.

### 4.7 The in-database censuses — BUILT, and they are members, not background

Three families that r3 left as prose in D-N1 and D-N7 are now gates with printed
keys. They belong in this set because each one is an ordering check wearing a
different name: a stamp that is zero, identical across a party's edges, or
disagreeing with the split calendar is a row whose position in time cannot be
stated, which under a retired D5 is the whole failure.

- **Split-interval disjointness**, `split_interval_overlaps_MUST_BE_ZERO` in
  `assert_cardinality.gsql` (schema gate 5). One `MinAccum` and one `MaxAccum`
  over `unix_time` per split; the key counts the three ordered-pair violations
  `max(warmup) >= min(train)`, `max(train) >= min(val)`,
  `max(val) >= min(test)`. This is D-N7's item 5 — the per-split histogram can be
  exactly right while the splits interleave in calendar time, and trusting the
  integers `0..3` to sort the corpus is the same mistake as trusting `event_seq`
  without checking it. A comparison against an empty split is skipped rather than
  failed, because emptiness is its own defect and warm-up emptiness has its own
  key, `warmup_split_empty_MUST_BE_ZERO`.
- **The zero-stamp censuses.** `<type>_at_zero_first_seen_MUST_BE_ZERO` in
  `assert_cardinality.gsql` covers **seventeen** vertex types — `card`,
  `merchant`, `merchant_location`, `city`, `state`, `zipcode` and the eleven PII
  value types — and `party_has_stamp_zero_MUST_BE_ZERO` plus the per-relation
  `*_stamp_zero_MUST_BE_ZERO` / `*_stamp_mismatch_MUST_BE_ZERO` pairs in
  `assert_edge_stamp.gsql` do the same on the edge side. A zero stamp is not a
  missing number, it is an element admitted at **every** cutoff, which is why the
  three static-relation exports skip zero-stamped rows rather than clamping them.
- **The per-attachment stamp gate**, D-N1's premise, now enforced rather than
  assumed. Keys below in D-N1.

### 4.8 What is NOT in this set, so nobody counts it twice

`gsql/validate/permutation_control.gsql` is **not** an ordering tripwire and its
`degree_sequence_mismatch_MUST_BE_ZERO` is not a leak gate. It is D7.2, a
structure-versus-volume control, and its own header says so at length. Passing it
is not evidence about leakage.

---

## 5. The mid-epoch mode switch

**Verified in the installed PyG.** `train(mode=False)` flushes via
`_update_memory(arange(num_nodes))` and then `_reset_message_store()`. PyG's
`scatter(reduce="max")` uses `include_self=False`, so **any node with an empty
message store gets `last_update = 0`.**

Today `reset()` at epoch start masks it. Under the r4 rule — memory resets at
**epoch start only, never at a split boundary** — it will not be masked, and
`ChunkedTGNMemory.train` reproduces the same flush in slices. Combined with 4.6,
a `last_update` of 0 in seconds is not a harmless sentinel: it feeds a raw
~1.8e9 through a wrapping cosine encoder for every affected node.

**Instrument:** the fraction of nodes with `last_update == 0` immediately after
each mode switch, reported in `run_manifest.json`.

**Fix:** run warm-up in `train()` mode under `torch.no_grad()` so no mode switch
happens mid-stream, and run val and test as **separate passes at the end**. This
also composes with D-N10: the pre-test replay is a cold-reset pass over
`[warm-up, train, val]` with no switch inside it.

---

## 6. What this file no longer contains, and where it went

| r3 content | Now in |
|---|---|
| the schema deltas of D8 | `gsql/schema/schema.gsql` r4 header, and `run_manifest.json` for everything that was a `Ctl_*` field |
| the link-prediction arm's specifics (D5) | nowhere; retired with the arm |
| fold geometry and fold-width reasoning (D10) | nowhere; one stream, four calendar splits |
| the refusal list for attributes | `docs/_r4_schema_spec.md` §10, which is longer and has the reasons |
