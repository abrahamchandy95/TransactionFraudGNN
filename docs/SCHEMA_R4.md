# Schema r4 — reference

**No. r4 adds zero attributes to `Payment_Transaction`: it deletes five, retypes
one (`is_fraud INT DEFAULT -1`), and adds nothing, because every attractive
addition either re-encodes a column that already ships, is a per-row derived
feature that has never been a schema attribute in this repo, is a decomposition
of the label, or is the issuer's own response to the event being scored.** The
real r4 work is elsewhere and it is subtractive: delete 26 build-output
attributes from `Card` and 25 from `Merchant`, delete the six `Resolved_Entity`
aggregates, and require the generator to emit **per-attachment** timestamps on
every `Party_Has_*` edge — the one premise the whole static-relation design rests
on (§6).

Thinking about the message passing does not change the answer, it *explains* it.
The fusion point is that the R-GCN's node input **is** the TGN memory vector —
`x_dict` is a partition of the memory table, nothing concatenated — so neither
`Card` nor `Merchant` has a feature role left, and per-event facts reach the model
through `raw_msg` (into memory) and the head's `x`, neither of which is a schema
attribute. A new column on the fact vertex would have to enter through one of
those two tensors, and both are declared in `src/tfgnn/features_meta.py` and
`src/tfgnn/stage4/stream.py`, not in a 36M-row schema migration.

**Authority: this file, not the working spec.** `docs/_r4_schema_spec.md` is the
*input* that produced it — a design artifact, preserved as written — and it is
superseded here on four specific points, each of which was caught by a
fact-check against the live repository after the spec was synthesized:

| the spec says | corrected here |
|---|---|
| `first_seen_unix_time UINT DEFAULT 0, first_seen_event_seq UINT DEFAULT 0` in the Card, Merchant and Party snippets | **no `DEFAULT`**, exactly as r3 declares them — `0` is the one value the generator contract says `first_seen_event_seq` must never hold (§2.1) |
| mean 2.53 locations per merchant, stated as fact | an **r4 design target**. The only measured figure is 640 `Merchant_Location` against 1,027 merchants = 0.62 (§2.3) |
| D-N4 names one corpus-final ER degree threshold | there are **two** — `pii_low_connections_limit = 100` and `pii_high_connections_limit = 25000` (§4.3) |
| top-merchant reach ≈ 26,500 cards, `C(26500,2) ≈ 3.5e8` | **25,009** cards and `≈ 3.13e8`, recomputed at the fitted `s = 0.52` |

Where this file states a number, the measurement or the section that produced it
is named. Where something is a modelling choice, the sentence says so.

---

## 1. `Payment_Transaction`

`ADD VERTEX Payment_Transaction(...) WITH STATS="OUTDEGREE_BY_EDGETYPE",
PRIMARY_ID_AS_ATTRIBUTE="true"` — the **vertex form is KEPT**. The migration to an
edge is refused in §8 with its reason.

r3 declares 16 attributes (`gsql/schema/schema.gsql:419-445`). r4 declares 11.

| Verdict | Attribute | r4 GSQL declaration | Consuming model layer |
|---|---|---|---|
| KEEP | `id` | `PRIMARY_ID id STRING` | join key only (`FACT_ID`), never a feature. **r4 rule: the id is DERIVED FROM the rank**, `'t%09d' % event_seq`, so `(unix_time, id)` reproduces `event_seq` by construction |
| KEEP | `card_number` | `card_number STRING DEFAULT ""` | join key / `NodeSpace.card` index |
| KEEP | `merchant_id` | `merchant_id STRING DEFAULT ""` | join key / `NodeSpace.merchant` index |
| KEEP (promoted) | `unix_time` | `unix_time UINT` | the **time encoder**, as a delta in seconds; populates `TGNMemory.last_update`. Exported to the stream as **int64** |
| KEEP | `event_seq` | `event_seq UINT` | ordering only: sort key, batch boundaries, GSQL cutoffs, `assert_ordered`, the admission filter on the three static relations. Never a feature |
| KEEP (domain widened) | `split_id` | `split_id INT DEFAULT -1` | gate only. Domain `{0 train, 1 val, 2 test, 3 warm-up}` (§1.2) |
| KEEP | `amount` | `amount DOUBLE` | head row feature (signed-log) and `raw_msg`. **No DEFAULT** (§1.1) |
| **RETYPE** | `is_fraud` | `is_fraud INT DEFAULT -1` | BCE loss only. Never in `raw_msg`, never in `x` (§8) |
| KEEP | `use_chip` | `use_chip STRING` | head row feature + `raw_msg`, one-hot at width `K_chip` declared in the generator manifest and asserted in `features_meta.py` |
| KEEP | `error` | `error STRING` (r3 declares no DEFAULT here; r4 adds none) | head row feature + `raw_msg`, one-hot at width `K_err` plus a `has_error` bit |
| KEEP | `is_online` | `is_online BOOL DEFAULT "false"` | head row feature + `raw_msg` |
| **DELETE** | `transaction_time` | — | vestigial: a `DATETIME` rendering of `unix_time`, read by nothing, 144–288 MB at 36M rows. Format at report time |
| **DELETE** | `mer_cat` | — | a join key into a dimension table that no longer exists. Category is a **merchant** property and reaches the head via `Merchant.mercat_code`, joined at export. This is the repo's coordinates rule applied consistently: `card_number` / `merchant_id` stay because they are derivable from nothing; a category is derivable from `merchant_id` |
| **DELETE** | `causal_fold` | — | its whole domain is the forward-chaining fold geometry, which the pivot deletes. Retires `FOLD_SOURCE_CAUSAL` in `src/tfgnn/tigergraph/plan.py`, the fold `MapAccum`s in `gsql/prepare/derive_build_plan.gsql`, the `causal_fold` entry in `FACT_ORDERING`, and `gsql/validate/assert_cardinality.gsql:154-157`'s three-clause cross-consistency check |
| **DELETE** | `label_resolution_status` | — | D-L1. Retired, not activated: `"confirmed_fraud"` names the label in a string |
| **DELETE** | `label_available_unix_time` | — | D-L1. Retired, not activated: as specified, `> 0` **is** `is_fraud` bit for bit. r3's protection was never discipline, it was that nothing writes them. The lag distribution relocates to `data/corpus/diagnostics/label_latency` |

**Zero ADDs.** Two design lenses wanted `fraud_mechanism` on this vertex and one
wanted `label_available_unix_time` activated. Both are refused in §8, with the
enforcement that replaces them: the diagnostics files are physically separated
(D-N5) and the `raw_msg` column list is hashed against a frozen constant (D5-R2).

### 1.1 The one retype, and why `amount` deliberately keeps no DEFAULT

`gsql/schema/schema.gsql:434` declares `is_fraud INT,` with **no DEFAULT**, so
GSQL's implicit default is `0` = NOT FRAUD, and `assert_cardinality`'s domain
check (`0 or 1`) passes a defaulted row silently. That is the exact failure class
that already forced `split_id` from UINT to `INT DEFAULT -1` — left in place on
the supervision target itself. Pre-pivot the label reached XGBoost through an
assembled matrix with its own row reconciliation; post-pivot it is the model's
only supervision at 0.13% prevalence, so a few thousand silently-defaulted rows
move the loss. `is_fraud INT DEFAULT -1`, and the new gate is
`count(is_fraud < 0) == 0`.

`amount` keeps **no** DEFAULT, deliberately. Two lenses proposed
`DOUBLE DEFAULT -1`; the refutation is not answerable.
`src/tfgnn/features_meta.py:479-482` records that `-1.0` is a **legal REFUND
amount** and is the stated reason `SENTINEL_GROUPS` exists, and the same proposal
prescribes `log1p` at export, which is undefined at `-1`. Detectability is
supplied instead by the generator gate `min(amount) > 0` plus the stream's
`row_block_written` provenance bit. The day refunds are modelled, `is_refund` is
added in the same commit and that gate moves.

### 1.2 `split_id` domain `{0,1,2,3}` — every mitigation site

Warm-up is `3`. One refuter argued for a negative code because `3` sorts above
`test`, so every surviving `split_id > k` / `< k` idiom silently changes meaning.
The value stands and the objection is real, so the mitigation is mandatory: **every
ordered comparison on `split_id` becomes a set-membership test.** Known sites:

| Site | r3 form | r4 form |
|---|---|---|
| `gsql/validate/assert_cardinality.gsql:152` | `IF t.split_id < 0 OR t.split_id > 2` | `split_id NOT IN (0,1,2,3)`. **Not** `> 3` |
| `src/tfgnn/tigergraph/plan.py` | raises on ids outside `(0,1,2)`; iterates `(0,1,2)` in two places | membership in `{0,1,2,3}`; iteration over the declared set |
| `src/tfgnn/tigergraph/preflight.py` | ordered comparison | membership |
| `src/baseline/split.py` | ordered comparison | membership |
| `src/tfgnn/stage4/stream.py` | filters `== 0/1/2` | must admit `3`. Today it would drop **every** warm-up row with no error; the count comes from the manifest histogram, not from 92/549, since warm-up carries no holiday peak |
| `src/tfgnn/features_meta.py:87` `SPLIT_IDS` | `{"train": 0, "val": 1, "test": 2}` | gains `"warmup": 3` |

Four further requirements, because the failure lives in Python, not in the DDL:

1. The trainer selects loss rows as `split_id == 0`, **never** as "not val and not
   test".
2. Assertion: **no row with `split_id == 3` may appear in any loss reduction**,
   and `count(split_id == 3) > 0` — an empty warm-up means the memory-reset
   semantics were never exercised.
3. Split boundaries are asserted as four pairwise-disjoint, calendar-ordered
   `[min(unix_time), max(unix_time)]` intervals — warm-up < train < val < test —
   rather than by trusting the integers to sort. This is the redundancy
   `causal_fold` used to supply.
4. `assert_cardinality`'s per-split histogram is compared to the manifest for
   **exact** equality. The dangerous direction is real training rows mislabelled
   `3`, which silently shrinks the training set and reads as a modelling result.

There is **no `split_id == 4` label-pending tail.** One lens proposed it; refused
with D-L1 (§8).

### 1.3 What is not on the vertex, and where it lives instead

| Wanted | Lives in | Why not the vertex |
|---|---|---|
| the 11 row-temporal features | stream parquet, `data/corpus/stream/`, from the generator's forward scan, reconciled against `gsql/aggregates/card_row_temporal.gsql` on a sampled slice | the nine existing ones were never schema attributes — the +0.3482 block has always been query output plus stream columns — and a GSQL `DEFAULT` on a parquet column is meaningless |
| `fraud_mechanism`, `mechanism_group_id`, `contagion_source_merchant_id`, episode ids, breach windows, label lag | `data/corpus/diagnostics/`, keyed on `transaction_id`, named by no loading job and not in the DDL | a column on the fact table is one `features_meta.py` edit away from being a feature, and the fact table is the one object every consumer reads |
| `device_key` / `ip_key` per event | nothing — refused (§8) | `Party_Has_Device` / `Party_Has_IP` already carry `edge_unix_time` / `edge_event_seq` (`schema.gsql:1033-1036`) |
| merchant category | `Merchant.mercat_code` | derivable from `merchant_id` |
| card / merchant account age | `Card.opened_unix_time`, `Merchant.first_seen_unix_time`, consumed as **capped deltas** | a delta, not a stamp; an absolute stamp is a calendar proxy |

---

## 2. `Card` and `Merchant`

The r3 build-output block is 26 attributes on `Card` and 25 on `Merchant`
(enumerated from `gsql/schema/schema.gsql:247-286` and `:321-353`), and **all 51
die.** Two independent reasons, either sufficient:

1. The R-GCN's node input is the TGN memory vector, so neither vertex has a
   feature role left. There is no `rgcn_node_feature` slot to put anything in;
   concatenating a static column would move each conv's `in_channels` off
   `memory_dim`, which `ChunkedTGNMemory`'s `GRUCell` couples end to end.
2. With the six forward-chaining builds gone there is **no cutoff to recompute
   any of them under**, so their only obtainable value is the whole-corpus one — a
   corpus-wide entity aggregate stamped on every one of that entity's
   transactions. That is the exact shape that already got
   `Card.max_travel_velocity_kmh` deleted in r3.

A `DEFAULT -1` column with no writer is **worse than absent**: `-1` correlates
with "appears later in time", so a future query that fills it corpus-wide creates
a calendar proxy in one commit.

### 2.1 `Card` (r4)

```
ADD VERTEX Card(
    PRIMARY_ID card_number STRING,     /* 'c%09d' */
    first_seen_unix_time  UINT,
    first_seen_event_seq  UINT,
    opened_unix_time      INT  DEFAULT -1    /* NEW */
) WITH STATS="OUTDEGREE_BY_EDGETYPE", PRIMARY_ID_AS_ATTRIBUTE="true";
```

**`first_seen_unix_time` / `first_seen_event_seq` carry NO DEFAULT, exactly as r3
declares them** (`gsql/schema/schema.gsql:251-252` for `Card`, `:324-325` for
`Merchant`, `:903-904` for `Party`). The omission is deliberate and it is the same
argument as the `is_fraud INT DEFAULT -1` retype read in mirror image: `0` is the
one value §7 says `first_seen_event_seq` **must never** hold, so writing
`DEFAULT 0` into the r4 DDL would declare the precise value the generator contract
forbids — and a declared default is exactly what makes that defect undetectable,
because every silently-upserted endpoint then passes the domain check instead of
surfacing as a missing attribute.

DELETED — all 26, each with its reason class:

| Deleted | Reason class |
|---|---|
| `pagerank`, `c_id`, `c_size`, `cc_degree`, `louvain_id`, `louvain_size`, `core_number` | per-build snapshot outputs; there are no builds; measured degenerate (16 community columns came out constant); as a node feature each encodes *which snapshot served the row* |
| `fastrp` | a graph embedding computed on `Card_Card`, measured 92% dense with 628 of 629 WCC components being isolated pairs |
| `nbr_pagerank_mean`, `nbr_pagerank_max`, `nbr_c_size_mean`, `nbr_c_size_max`, `nbr_txn_count_mean`, `nbr_txn_count_max` | `schema.gsql:242` concedes it: "a 1-hop mean is one GNN layer with weights fixed at 1/degree". Feeding it as a node input double-counts layer 1 and makes any layer-count ablation uninterpretable |
| `txn_count`, `total_amount`, `max_txn_amount`, `min_txn_amount`, `avg_txn_amount`, `max_amount_in_interval`, `max_txn_count_in_interval` | per-entity aggregates with no cutoff left to scope them. Unscoped, `avg_txn_amount` averages the card's whole lifetime *including the scored row* — leak rule 2, the `Merchant.fraud_proximity` argument verbatim. `entity_scale.py` measured `avg_txn_amount` alone acting as a primary key for 14,363 cards, train ROC-AUC rising 0.904 → 0.983 while test **fell** 0.896 → 0.829. The causal replacements are per-row and already exist |
| `distinct_merchant_count`, `repeated_merchant_count` | same argument |
| `re_id` | derived from `getvid`, not stable across reloads; ER membership reaches the model as a **relation** (`same_entity`), not as an id |
| `build_id`, `seen` | purely per-build; there are no builds |
| `max_travel_velocity_kmh`, `impossible_travel_count` | already deleted in r3; stay deleted (§8) |

`gsql/lifecycle/reset_build.gsql` is DELETED with the builds, and with it
`schema.gsql`'s "EVERY BUILD-SCOPED ATTRIBUTE MUST BE ADDED TO reset_build IN THE
SAME COMMIT" maintenance rule. **This is why the deletion must be total rather
than illustrative.** Because it is total, nothing is orphaned. A *partial*
deletion leaves the surviving columns frozen at whatever the last build wrote,
with nothing left to clear them — the clearing mechanism is the file being
deleted. Half a deletion is strictly worse than none.

### 2.2 `Card.opened_unix_time` — the one new attribute

Two independent lenses proposed a card-issuance stamp. One refuter called the
leak argument false as written, and correctly: "a difference from now carries no
calendar level" holds only when the subtrahend is another event on the same
stream. With a **static** subtrahend, `t - const` is `t` up to a shift, so for a
card present in more than one split the age is monotone in calendar time — the
`t_year` shape delivered by a subtraction, and `t_year` is the only refusal in
this project with a measured price (0.011 AUC-PR to undo). The objection is
answerable and the answer is a hard cap:

- **Capped-consumption rule.** Consumed **only** as
  `log1p(min(t - opened_unix_time, CAP))` with `CAP = 365 days`, plus a `defined`
  bit. Every card opened before the corpus starts saturates at the cap, so the
  column carries "opened before the window" versus "opened N days ago" and
  carries **no** calendar level within the corpus. Never emitted absolutely.
- **Never in `raw_msg`.** It is a slowly-varying card property, and `raw_msg` is
  replayed into memory on every event by `IdentityMessage`; a constant replayed
  into a GRU on every event is noise with a bias.
- **`INT DEFAULT -1`, not `UINT DEFAULT 0`.** The missingness option a refuter
  itself proposed (92% coverage with a `-1` sentinel) is unrepresentable in UINT,
  and with `0` meaning unknown the derived delta silently becomes ~1.8e9 seconds —
  a 57-year card age presented to the model as data. Sentinel discipline: `-1` is
  UNDEFINED, and there is no true knowable zero for an issuance stamp.
- **Why it earns its place**: it is the only covariate that **predates** the first
  transaction. `first_seen_*` *is* the first transaction, so its age is 0 at
  exactly the moment cold start needs a signal, and `row_card_tenure_seconds`
  cannot see "issued, then sat unused", which is the bust-out shape. A `Card` with
  zero transactions is therefore **legal**, not a generator bug.
- **Generator obligation and its null-structure gate.** Issuance is drawn
  **independently of `is_fraud`** for legitimate cards; reissues run 14 points
  routine to 4 points fraud-driven, so a recently-opened card is 3.5× more likely
  to be a routine reissue. The D7.1 null-structure regenerate is the gate: **if
  capped card age carries more than ~5% of gain on the null-structure corpus, the
  column is reading the plan and is deleted.** Coverage is settled the same way —
  if it carries under ~2% of gain, 100% coverage stands and the missingness
  question is moot.

`Merchant.onboarded_unix_time` is **REFUSED**: no data behind it, the breach
mechanism hits *existing* merchants so onboarding age should not separate the
class, and merchant cold start is served by a capped
`t - Merchant.first_seen_unix_time`, which needs no new column.

### 2.3 `Merchant` (r4)

```
ADD VERTEX Merchant(
    PRIMARY_ID id STRING,
    first_seen_unix_time  UINT,
    first_seen_event_seq  UINT,
    mercat_code           INT  DEFAULT -1,   /* NEW: the declared-enum index */
    mer_cat               STRING DEFAULT ""  /* NEW: human-readable, 25k rows */
) WITH STATS="OUTDEGREE_BY_EDGETYPE", PRIMARY_ID_AS_ATTRIBUTE="true";
```

DELETED — all 25: the identical topology block (`pagerank`, `c_id`, `c_size`,
`cc_degree`, `louvain_id`, `louvain_size`, `core_number`), `fastrp`, all six
`nbr_*`, the five amount aggregates (`txn_count`, `total_amount`,
`max_txn_amount`, `min_txn_amount`, `avg_txn_amount`), `distinct_card_count`,
`repeated_card_count`, `distinct_location_count`, `re_id`, `build_id`, `seen`.
Same reason classes as §2.1.

**The location figures below are r4 GENERATOR TARGETS, not measurements.** The only
measured location figure in this repo is the old corpus's, at
`docs/legacy/systemprompt_XGBOOST_ERA.md:2254`: 640 `Merchant_Location` (158
without coords, 68 distinct latitudes) and 7,115 `Street_Address` against 1,027
merchants — i.e. **0.62 locations per merchant**, measured. `mean 2.53 locations
per merchant`, `~5,500 online merchants at one location` and `~85% of physical
merchants at one location` are numbers **r4 asks the generator to hit** (5,500
online merchants alone is more than five times the old corpus's 1,027 total
merchants), and the ~88% arithmetic closes only on a 25,000-merchant corpus, which
is what confirms they are design figures. That is a legitimate basis for a design
decision — the generator is ours and these are its contract — but it is a
different kind of claim from a measurement, and the three arguments below rest on
the **target**, not on data.

`distinct_location_count` is deleted against one lens that wanted it written by
the generator as a static fact. Refused as weak — under the r4 targets 5,500
online merchants at 1 location plus 85% of physical merchants at 1 is ~88% of
merchants at value 1, and value 1 conflates "online, distance meaningless" with
"single store, distance exact" — and refused for claiming a `reset_build`
maintenance step on a file that no longer exists. The real question it stood in
for is answered directly instead: **`pair_home_distance_km` is the haversine from
the cardholder's home address to the merchant's location NEAREST that address**,
declared, not silently `location[0]`. That resolution is recorded because at the
r4 design target of mean 2.53 locations per merchant "which store was this" is
genuinely unanswerable from the r4 fact table, and the honest options are a
declared nearest-location rule or a 36M-edge `Transaction_At_Location`. r4 takes
the first. Should the generator land materially below that target, the
nearest-location rule costs nothing and the argument for it simply weakens; it is
not a rule whose correctness depends on the figure.

`mercat_code` is picked against three alternatives:

- against `Merchant.card_present_capable` — build-scoped, a near-duplicate of the
  per-event `is_online`, and unwritable today;
- against a `Merchant_Category` **relation** — the category is a node property
  one-hot, not a hop. As a relation, `Merchant_Assigned` is a ~24-node hub whose
  destination is featureless and which puts every merchant two hops from every
  other merchant: the worst structure available, burning half the hop budget the
  contagion path needs (§4);
- against a bare STRING — `INT` because the one-hot **width must be asserted from
  a declared enum**, not discovered from strings at load time.

The consumer correction matters: one lens declared `mercat_code` an
`rgcn_node_feature`, which **does not exist**. Category reaches the model as a
head row feature and inside `raw_msg`, and that also dissolves the lens's own
self-contradiction — it refused a category one-hot on the streamed *edge* as a
merchant-identity proxy for attention while blessing the identical constant
through the merchant's node vector into the identical attention.

`Merchant_Category` the **vertex** and `Merchant_Assigned` the **edge** are
DELETED. Their six aggregates were near-global constants at 10 categories and are
worse at 24. `merchant_category_stats`'s one real check survives as a **generator
gate**: zero merchants whose transactions carry more than one distinct category,
guaranteed by writing category from one in-generator array into `merchants` and
nowhere else — the fact table no longer carries `mer_cat` at all.

---

## 3. `Party`, `Resolved_Entity`, PII values, `Device`, `IP`

**The most consequential structural decision in r4, and both refuters who reached
it confirmed the reasoning: none of these is a PyG node type.**

`NodeSpace` (`src/tfgnn/stage4/model.py:123-137`) is `n_cards + n_merchants`, and
`TGNMemory.update_state(src, dst, t, msg)` takes exactly one src and one dst per
event — a payment is a `(card, merchant)` event. A `Party` has no payment events,
so a Party memory row would be `gru(0, 0)` forever: a per-type constant, which is
either dead weight or the learnable per-node ID embedding D3d forbids. Because
the fusion point is that the R-GCN's node input **is** the memory vector, a type
with no memory row cannot be an R-GCN node type either.

`src/tfgnn/stage2/schema_spec.py:265-277` already half-argued this for
Device/IP — "with featureless endpoints and mean aggregation, a bipartite
`Party->Device` edge can only ever deliver a constant 'has a device' bit" — and
r4 pushes it one hop further, to Card↔Card, so the sibling card's **real memory**
arrives in layer 1. This is also the answer to a hole a refuter opened against
three lenses at once: every ring hop through a Party or a `Resolved_Entity` would
pass a permanently-zero vector with `last_update == 0`, reproducing the measured
"structure but no recency" defect (attention 0.3824 against memory-only 0.3964).
Projecting to Card↔Card is what makes the ring relations load-bearing rather than
decorative.

**Invariant, true by construction rather than by review: R-GCN node types ==
memory-bearing types == {Card, Merchant}.** `NodeSpace` gains a type predicate
(`index < n_cards` is a Card) and no third offset.

These vertices therefore survive **only as export-side sources** for the derived
Card↔Card relations, and as the inspection surface for identity gates.

```
ADD VERTEX Party(
    PRIMARY_ID id STRING,
    party_type STRING,
    gender STRING,
    name STRING,                 /* display only. Full_Name is what matches. */
    first_seen_unix_time UINT,
    first_seen_event_seq UINT
) WITH STATS="OUTDEGREE_BY_EDGETYPE", PRIMARY_ID_AS_ATTRIBUTE="true";
```

Deleted from `Party`: `re_id` (unstable `getvid` derivative), `created_unix_time`
and `created_at` (read by nothing; the quantity that was actually wanted is
`Party_Has_Card`'s per-attachment stamp, §6). `party_type`, `gender` and `name`
are a matter of the generator's parity with the loader repo and are **never**
features; they are not deleted and not defended here.

`Resolved_Entity`: the **vertex survives** as an ER join point and inspection
target. **All six attributes are DELETED** — `member_count`,
`distinct_pii_count`, `max_pair_score`, `connected_card_count`,
`connected_merchant_count`, `build_id`.

```
ADD VERTEX Resolved_Entity(PRIMARY_ID reid UINT)
    WITH STATS="OUTDEGREE_BY_EDGETYPE", PRIMARY_ID_AS_ATTRIBUTE="true";
```

`schema.gsql:926` calls `connected_card_count` "the value that leaks hardest ...
computed without a cutoff it reads 'this person WILL later hold six cards'", and
with no builds the only obtainable value is the corpus-wide one. **D-N2 resolves
the question with no replacement column**: the quantity reaches the model as the
**sampled degree** of `same_holder` and `same_entity`, which is what the R-GCN
sees natively, plus `holder_card_count_at_onset` and
`entity_member_count_at_resolve` as edge features. Three candidate replacements
were each refused — recomputing at the train/val boundary (magnitude bounded by
`boundary - corpus start`, so the column encodes which side of the boundary the
row sits on), a per-seed `row_entity_card_count` on the fact table (a 3-hop
identity traversal per row at 36M rows is the shape costed at 21–72 days per
epoch, and its sentinel is broken: "0 never occurs" fails on every card's first
transaction under a strict `<` filter), and the vertex-side build-cutoff form.
**This refusal has a real cost and it goes in the report rather than being quietly
absorbed: `cre_distinct_pii_count` was 28.1% of the whole graph arm's gain and was
computed from the refused form.**

`Party_Resolved_As` keeps **zero attributes and carries no message passing.** One
lens proposed stamping it `visible_from_event_seq`; refuted fatally and
decisively, so it is dropped: a scalar stamp on a **star hub** cannot express
pairwise co-resolvability. Counterexample from the proposal's own MAX-over-
evidence rule — component `{A,B,C,D}` with `Same_As` `A-B@100`, `C-D@100`,
`B-C@9000`: each member's minimal chain maxes at 100, so all four admit at rank
100 and a seed at rank 200 reaches `A -> entity -> D`, a link that exists only
because of rank-9000 evidence. **r4 routes the ring path pairwise over `Same_As`,
never through the hub** (§4.4).

PII value vertices, 11 types — `Phone`, `Phone_Hash`, `Device`, `IP`,
`Street_Address`, `Email_Address`, `Email_Address_Hash`, `Full_Name`,
`Full_Name_Hash`, `Birthdate`, `Identity_Document`: `PRIMARY_ID` plus
`first_seen_unix_time` / `first_seen_event_seq` only. `Identity_Document.id_type`
is deleted — it has no reader anywhere in `gsql/` or `src/`.
`Street_Address.lat` / `lon` / `has_coordinates` are **kept**: they are the
cardholder endpoint of `gsql/aggregates/card_home_distance.gsql` and
`gsql/export/export_pair_features.gsql`, both of which survive the pivot and
produce `pair_home_distance_km`. **No `blocked_unix_time` on `Device` or `IP`,
ever** (§8). `Std_City` / `Std_Postcode` / `Std_State` survive as geography and
are **never** PII co-use types (§8).

`Same_As` is unchanged: `score FLOAT`, `resolved_at_event_seq UINT DEFAULT 0`,
`resolved_at_unix_time UINT DEFAULT 0`. `bottleneck_score` and `same_as_hops` are
computed by the projection (§4.4), not declared on `Resolved_Entity` — a refuter
correctly noted they had no writer, and the projection is now the writer.

`Party_Has_*` edges keep `edge_unix_time UINT` and `edge_event_seq UINT`, and r4
adds one hard requirement on their **semantics**: §6.

---

## 4. Edges

### 4.0 The five message-passing relation keys

| # | Relation key | Direction | Source | `edge_attr` dim |
|---|---|---|---|---|
| 1 | `(card, transacted, merchant)` | Card → Merchant | the event stream, in-process | `time_dim` |
| 2 | `(merchant, rev_transacted, card)` | Merchant → Card | same buffer, other orientation | `time_dim` |
| 3 | `(card, same_holder, card)` | undirected, both orientations in one CSR | derived export from `Party_Has_Card` | `time_dim + 2` |
| 4 | `(card, same_entity, card)` | undirected | derived export from `Same_As`, cross-party only | `time_dim + 3` |
| 5 | `(card, shares_pii, card)` | undirected | derived export from `Party_Has_{Device,IP,Phone,Street_Address}` | `time_dim + 6` |

`HeteroConv({rel: TransformerConv(memory_dim, out_dim // 2, heads=2,
edge_dim=<per-key>)})`, 2 layers, `aggr="sum"`, with **one shared time encoder**
hoisted out of `GraphAttentionEmbedding` (`src/tfgnn/stage4/model.py:164`
currently instantiates `nn.Linear(1, time_dim)` *inside* the module, so a
`HeteroConv` version would create one encoder per relation key). Every delta is
now in the same unit — seconds — so sharing pools five relations' data into one
encoder instead of training five from unequal samples. The encoder input is
**2-dim**: `[log1p(clamp(age, 0, MAX_AGE_SECONDS)) * seen, seen]`.

Keys 1 and 2 are split **in-process from `NodeSpace`**, not in the DDL.
`LastNeighborLoader.insert` already stores both orientations, and a returned edge
whose global index is `< n_cards` is a `Card -> Merchant` edge, so there is no
export column to forget and no reverse name to mis-key. Splitting it in the DDL
would double an edge nothing loads and recreate Stage 2's measured cost:
`load_edges` keyed on `triple[1]` alone silently skipped every directed reverse,
and 11 of 16 triples reached the graph before both backends refused to build one.

Keys 3–5 are **derived at export, not DDL edge types**, and the precedent cited
by the two lenses that wanted them as DDL edges refutes them:
`gsql/export/export_graph_edges.gsql:77-80` says in terms that
`Party_Shares_Device` / `Party_Shares_IP` are "NOT database edge types. Each is
derived HERE, per page ... The schema is untouched." Materialising them as
physical UNDIRECTED edges with no DISCRIMINATOR also puts them on the
`(FROM, TO)` upsert key this repo already paid for on
`Has_Interaction_With_Merchant`, so a per-edge `build_id` cannot detect a stale
row — it is silently overwritten — and each new type would need its own reset path
in a lifecycle layer that r4 deletes.

**Disposition of `gsql/export/export_graph_edges.gsql`: REWRITTEN, not kept.** It
is the most-cited surviving GSQL file in this document and it is the one file cited
here whose own fate would otherwise go unstated, so: the *pattern* is the precedent
r4 adopts, the *file as written* does not survive. Its co-use branches derive
**Party -> Party** — `Party_Shares_Device` at `:248` and `Party_Shares_IP` at
`:284`, described in its header at `:77` — and r4 retires Party-to-Party co-use in
favour of Card↔Card (§3), so both branches must project to card pairs through
`Party_Has_Card` instead of terminating at the party. The rewrite also picks up the
long format, `pii_kind`, `Party_Has_Phone` and `Party_Has_Street_Address` as
further kinds (§4.4), and `endpoint_party_degree_at_onset` in place of a
whole-corpus count. Its live `ELSE IF relation == "Party_Is_Merchant"` branch at
`:217-220` is deleted with that edge type (§4.5). The hub-exclusion logic at `:258-260` and the "CUTOFF: NONE, AND
DELIBERATELY" stance are the two parts kept verbatim.

**D-N3: identity-relation fan-in is NOT last-N.** The three static relations are
taken **in full up to a hard cap**, with truncations counted and reported, not
gated to zero. Last-N makes the sampled degree `min(true_degree, cap)`, so with
rings at 12–150 members and a cap of 10 the model sees 10 for every large ring and
the signal saturates exactly where it matters most. Card↔Merchant needs last-N
because one merchant reaches ~10% of cards; the identity relations are O(200k)
edges in total and need no cap for cost reasons at all. This is a utility finding,
not a leakage one, and must not be settled on test.

### 4.1 Keys 1 and 2 — the streamed card↔merchant edges

`edge_attr = time_encoder(log1p(clamp(t_seed_seconds - last_update[src], 0,
MAX_AGE_SECONDS)))`, dim `time_dim`. **v1 carries no per-event edge features.**
Picked against a 112-dim per-event edge tensor: the arithmetic never closed (the
proposed slot map pinned `has_error` at 108 and pair depth at 111, which requires
exactly 5 `use_chip` modes while the same lens's open question asks what that
cardinality is), and the sizing was never done — a side table aligned to
`LastNeighborLoader`'s per-epoch `e_id` counter is `36e6 × 112 × 4 B ≈ 16 GB`
resident, for a buffer whose live rows are only `num_nodes × N`, in a repo that
sizes everything in bytes per node (168 B/node at N=10; the 11,406 B/node
measurement that produced `ChunkedTGNMemory`). Per-event facts reach the model
through `raw_msg` and the head's `x`, which is where the fusion point puts them.

Mechanical warning that must survive into the code comments regardless:
`LastNeighborLoader.insert` computes `e_id = arange(cur_e_id, cur_e_id +
n).repeat(2)` and `reset_state()` sets `cur_e_id = 0`, so `e_id` is a **per-epoch
counter, not a transaction id**. Any future per-event edge tensor must be aligned
to `insert()` order or every edge silently reads another edge's amount.

### 4.2 Key 3 — `(card, same_holder, card)`

Export columns: `card_a`, `card_b`, `onset_unix_time`, `onset_event_seq`,
`holder_card_count_at_onset`, `card_open_gap_seconds`.

- `onset = MAX` of the two `Party_Has_Card.edge_unix_time` stamps: the pair is not
  observable until the holder demonstrably held both cards.
- **`Party_Has_Card` KEEPS its `REVERSE_EDGE="Card_Belongs_To_Party"`**
  (`gsql/schema/schema.gsql:993`). The `same_holder` derivation is card-to-card
  *via* the holding party, so the export walks `Card -> Party` and then back out to
  the party's other cards; without the reverse there is no way to get from a card
  to its holder. D3c's retirement of reverses — "no `REVERSE_EDGE` on any
  message-passing key" — is about keys 1 and 2, which are split in-process from
  `NodeSpace`. It says nothing about reverses on non-message-passing edges the
  export traverses, and `Card_Belongs_To_Party` is one of those: it is never a PyG
  relation key.
- Admission: `onset_event_seq < seed.event_seq`, strict.
- `edge_attr`, dim `time_dim + 2`:
  `[ time_enc(log1p(clamp(t_seed - onset_unix_time, 0, MAX_AGE))) |
  log1p(holder_card_count_at_onset) | log1p(clamp(card_open_gap_seconds, 0, MAX_AGE)) ]`.
- `holder_card_count_at_onset`: `INT`, sentinel `-1` = not computed. A legal value
  is `>= 2`, so `-1` is unambiguous and `0` never occurs.
- `card_open_gap_seconds`: `|opened_unix_time(a) - opened_unix_time(b)|`, from
  `Card.opened_unix_time` (§2.2), **not** from `first_seen_*`. Sentinel `-1` =
  either open date undefined; **`0` is a TRUE KNOWABLE ZERO** — two cards opened
  in the same second is the ring signature — and must not be coded `-1`. A refuter
  correctly killed the `first_seen_*`-based version: r3 has no card-open date, so
  the column asserted a fact the corpus could not supply and measured first co-use
  rather than the burst of openings the ring mechanism is defined by. r4 supplies
  the open date, so the column is now well-defined.

### 4.3 Key 4 — `(card, same_entity, card)`

Export columns: `card_a`, `card_b`, `resolved_at_unix_time`,
`resolved_at_event_seq`, `bottleneck_score`, `same_as_hops`,
`entity_member_count_at_resolve`.

- **Pairwise over `Same_As`, never through the `Resolved_Entity` hub** (§3).
  `resolved_at_*` is the **bottleneck**: `MIN over paths of (MAX along path)` of
  `Same_As.resolved_at_event_seq`, chain length capped at 3 hops. That is what
  kills the star-hub counterexample, and it is also the writer for `same_as_hops`
  and `bottleneck_score` (`MIN` of the path's `Same_As.score`).
- **MUST emit only pairs whose holding parties DIFFER.** A Party with no `Same_As`
  is still seeded into its own `Resolved_Entity` of size 1 (`schema.gsql:917`), so
  without this predicate every same-holder pair fires in both relations and
  `aggr="sum"` double-counts it. Gate:
  `|same_entity \ same_holder| / |same_entity| > 0.9`, and report `|same_entity|`.
  This is the reason two weight matrices are not spent on one signal.
- Excluded: any `Same_As` edge with `resolved_at_event_seq == 0`.
  `schema.gsql:1082-1086` records the quiet failure mode — skipping
  `stamp_same_as_provenance` returns "a full set of plausible-looking singletons
  with no error". The excluded count is **reported**, not silently absorbed.
- Kept as a **separate key** from `same_holder`: same-holder is an exact issuance
  fact, ER is a probabilistic match carrying a score and a provenance stamp. They
  have different leak surfaces and must be independently ablatable; sharing one
  weight matrix would make it impossible to ablate the ER channel without also
  ablating the certain one.
- `edge_attr`, dim `time_dim + 3`:
  `[ time_enc(log1p(clamp(t_seed - resolved_at_unix_time, 0, MAX_AGE))) |
  bottleneck_score | log1p(entity_member_count_at_resolve) | log1p(same_as_hops) ]`.
- `entity_member_count_at_resolve` counts only member parties whose `Same_As`
  evidence was stamped at or before `resolved_at_event_seq`. Sentinel `-1`; a
  legal value is `>= 2`. It exists because `cre_distinct_pii_count` was the single
  largest gain in the whole graph arm at 28.1%, and this is the causal form of
  that quantity.

The per-split-rebuild proposal is **DROPPED**: it reintroduces the
forward-chaining builds the pivot kills, with no rule for which build is resident
while a single epoch streams warm-up → train → val → test. r4 follows the repo's
own precedent (`export_graph_edges.gsql`: "CUTOFF: NONE, AND DELIBERATELY ... One
export serves all of them") — **one ER run over the whole corpus, one export, and
the per-seed `< seed.event_seq` filter does all the temporal work.** The residual
future-dependence in *admission* is declared, not hidden (D-N4): the blocking
predicate in `gsql/identity/03_match_parties.gsql` and the 1000-party hub
exclusion are **corpus-final degree statistics**, so both thresholds are set from
a **warm-up-window** degree measurement and both distributions are recorded in
`run_manifest.json`.

`03_match_parties.gsql` declares **two** such thresholds, not one, and both are in
scope: `pii_low_connections_limit = 100` at `:224` and
`pii_high_connections_limit = 25000` at `:225`. Its header at `:174-175` states the
division verbatim — `pii_low_connections_limit` "decides which PII vertices may
PROPOSE a pair (blocking)", `pii_high_connections_limit` decides which may score —
and only `pii_low` is read at `:292`. The second one is the more dangerous of the
pair here: the `25000` default was set against a ~8,000-party corpus, where it
excluded nothing, and r4 has **200,000 parties**, so the threshold changes meaning
under exactly the scale change r4 makes. Both go through the warm-up-window
measurement and both land in `run_manifest.json` with their measured degree
distributions.

### 4.4 Key 5 — `(card, shares_pii, card)`, and the collapse decision

The sharpest contradiction between lenses. Lens A: **one** relation key with a
4-dim multi-hot, because the ring mechanism is "k parties share phone AND device
AND address" — a **conjunction**; as four keys a ring pair appears as three
parallel edges in three relations and `aggr="sum"` adds three messages of
identical form, three times the magnitude with **no representation of the
conjunction**. Lens B: **four** keys, because a typed R-GCN keys on relation type
and per-mechanism attribution needs them separate.

**Pick: ONE key with a multi-hot.** (1) The conjunction argument is
representationally decisive and was confirmed by lens A's own refuter;
`TransformerConv` does route `edge_attr` into the attention logits via `lin_edge`,
so "a shared device outweighs a shared IP" is learnable as an attention weighting
rather than as four separately-trained weight matrices. (2) Rare-relation
undertraining is measured precedent here — 7 `Same_As` edges over 7,918 parties
left that relation inert — and four keys over two layers is ~700k weights fitted
on four disjoint and unequal samples. (3) Attribution comes from the **diagnostics
join on `fraud_mechanism`, not from relation topology.** A TigerGraph
`DISCRIMINATOR(endpoint_kind)` is invisible to `HeteroConv`, which is true and is
not the proposal: the collapse is a multi-hot **edge feature**, not a
discriminator.

**Export format is LONG, one row per (pair, endpoint kind)**:
`card_a`, `card_b`, `pii_kind`, `onset_unix_time`, `onset_event_seq`,
`endpoint_party_degree_at_onset`.

- `pii_kind ∈ {0 device, 1 ip, 2 phone, 3 street_address}`. Phone is derived from
  the **raw-value** edge `Party_Has_Phone`, never the hash: two parties sharing a
  *hash* but not a value is a blocking collision, not a shared phone.
- `onset` per kind = `MAX` of the two `Party_Has_<kind>.edge_unix_time` stamps —
  sharing becomes observable when the SECOND party attaches. The `MIN over
  endpoints` is taken **in the sampler at seed time**, not baked into the export.
- **`shared_endpoint_count` is DELETED.** A whole-corpus count on an edge admitted
  by a first-shared timestamp is the `Has_Interaction_With_Merchant.txn_count`
  trap applied to the lens's own new column, and it lands on the ring channel
  where the count is exactly the quantity that grows as the ring assembles. The
  long format makes the count a **per-seed aggregation over admitted rows**, which
  is both correct and free.
- `endpoint_party_degree_at_onset`: parties attached to that endpoint at or before
  `onset`. **`MIN`** over the pair's admitted endpoints, not mean — the strongest
  single piece of evidence is what makes the pair suspicious, and a mean lets one
  promiscuous phone dilute an exclusive device. A device held by exactly two
  parties is a ring; the same device held by 200 is an internet cafe, and
  `export_graph_edges.gsql:258-260` already excludes endpoints at 1000+ parties as
  hubs, so the entire discriminative range sits below that cap where the export
  currently records nothing.
- Hub cap **kept** at `outdegree < 1000` even though the r4 generator caps
  endpoint degree far lower, because the cap is what makes a future generator
  change fail loudly instead of silently producing a 300k-edge relation.
- `edge_attr`, built in the sampler, dim `time_dim + 6`:
  `[ time_enc(log1p(clamp(t_seed - MIN_over_admitted(onset), 0, MAX_AGE))) |
  multihot4(admitted kinds) | sum(multihot4)/4 |
  log1p(MIN_over_admitted(degree_at_onset)) ]`.
- **D-N6, a corpus requirement not a nicety.** If the only parties sharing
  phone+device+address are planted ring members, the mere **existence** of a
  `shares_pii` edge is the ring label and no argument about onsets, degrees or
  multi-hots rescues it. The generator plants households, offices and
  shared-landline noise at a declared rate and emits a benign-co-use group
  diagnostic. Gate: **`P(ring member | shares a device) < 0.05`**, and the same for
  each other kind.

### 4.5 DDL edges DELETED

| Deleted | Reason |
|---|---|
| `Card_Card`, `Merchant_Merchant` | The operative reason on record must be **LEAKAGE, not utility**: their `weight` is a per-BUILD count with no per-event time, so **no** sampler filter can make them cutoff-correct (`NOT_TIME_FILTERABLE`). `schema_spec.py` is explicit that the utility argument (92% dense, 628 of 629 components isolated pairs) expires if merchant churn is fixed upstream — and 1,027 → ~25,000 merchants **is** that fix, so the utility argument must not be the one on record. Independently, at r4 scale the projection is arithmetically impossible: the top merchant alone reaches ~25,009 cards, i.e. `C(25009,2) ≈ 3.13e8` pairs from one merchant |
| `Community`, `Has_Community` (and the `Community` vertex) | hold WCC/Louvain output; nothing writes them in r4; `cid` depended on `getvid` and was never stable across reloads |
| `Merchant_Category`, `Merchant_Assigned` (and the `Merchant_Category` vertex) | §2.3 |
| `Has_Interaction_With_Merchant` | its stated job was to be the cutoff guard for the two projections, which are gone. Its remaining attributes are the refused shape — `txn_count` / `total_amount` summarise the WHOLE window — and it declares no DISCRIMINATOR, so `(FROM, TO)` collapses multiple writes. Its one useful column, `home_distance_km`, moves to a generator-emitted pair file joined into the stream by `(card_number, merchant_id)` |
| `Card_Merchant_Transaction` (+ reverse `Merchant_Transaction_From_Card`) | picked against "keep declared, deliberately unloaded" and deleted outright: it carries its own duplicate `split_id`, `is_online`, `use_chip` and `error`, so keeping it declared ships r4 with two inconsistent representations of one fact; it has no consumer (the card↔merchant neighbourhood is in-process); and r4 is already a drop-and-recreate, so "declared avoids a migration" buys nothing. Its `split_id` goes with D8.7 — a second copy of the split with its own default is the same hazard as the deleted `is_train`/`is_val`/`is_test` triplet |
| `Party_Is_Merchant` (+ reverse `Merchant_Owned_By_Party`) | its only readers are `Resolved_Entity.connected_merchant_count` (deleted, §3) via `gsql/identity/07_resolved_entity_stats.gsql` and `08_stamp_resolved_entity_keys.gsql`, the live `ELSE IF relation == "Party_Is_Merchant"` branch at `export_graph_edges.gsql:217-220` (deleted with it in that file's rewrite, §4.0), and the retired Stage 2 relation loader. No generator file emits it. Same reasoning as `Card_Merchant_Transaction`: r4 does not ship declared-but-unloaded types |
| `Card_Send_Transaction`, `Transaction_To_Merchant` (+ their reverses) | **KEPT**, not deleted. See the vertex-to-edge refusal in §8. `gsql/validate/assert_edge_stamp.gsql` exists **solely** to prove `edge_event_seq == Payment_Transaction.event_seq`, and three cutoff predicates read `edge_event_seq`, so deleting these deletes the only verifier of that premise |

---

## 5. New vertices and edges: NONE

Recorded explicitly, with what was refused, so nobody re-adds any of it for
symmetry.

- No `Card_Same_Holder` / `Card_Same_Resolved_Entity` / `Card_Shares_Holder_PII` /
  `Card_Same_Party_Card` / `Card_Same_Entity_Card` /
  `Card_Shares_{Device,IP,Phone}_Card` DDL edges — all three relations are derived
  at export (§4.0).
- No `Party_Shares_Phone` DDL edge. `Party_Has_Phone_Hash` **is** on the ER match
  surface (`gsql/identity/03_match_parties.gsql`), so parties sharing a phone
  already land in one `Resolved_Entity` via `Same_As`, and a co-use relation
  stamped `MAX`-of-two-attachments becomes visible **earlier** than the `Same_As`
  path (whose stamp is `MAX` over *all* evidence) — a deliberate bypass of
  `resolved_at_event_seq`. Phone reaches the model as `pii_kind = 2`. The
  resulting pair set must be **reported**, because `Party_Has_Phone` was measured
  at ~6 sharing events and average degree 1.001 in the old load: a relation that
  is empty for loader reasons looks identical to one the data says nothing about.
- No `Card_Used_Device` / `Card_Used_IP`, and no `Payment_Transaction.device_key` /
  `ip_key` (§8).
- No `Ctl_Model_Run` vertex. One lens proposed 16 attributes on it; refused,
  because **most of them are PyTorch-side invariants that must CRASH the run**, and
  a value upserted after the run cannot gate what it was supposed to prevent —
  which is exactly why D8's `Ctl_Feature_Snapshot` was specified and never
  implemented. Every gate goes in one of two places: a Python assertion that
  **raises**, or a line in `run_manifest.json` written next to the artifacts. The
  individual tripwires survive; the vertex does not.
- No `Card_Reissued_From` edge: 4 of 18 churn points are fraud-driven, so the edge
  is a partial label proxy for the predecessor card's label. Person-level
  continuity already arrives as `same_holder` with no reason attached, which is
  what a real issuer's graph gives you.
- No `Transaction_At_Location` (§2.3), and no `Merchant_Location` deletion either:
  it survives, and because it is **unreachable** from any transaction its
  `first_seen_*` is set from its merchant's.

---

## 6. The per-attachment stamp requirement

**This is the single premise the whole static-relation design rests on. Every
`_at_onset` column in §4 assumes `Party_Has_Card` and `Party_Has_Device` / `_IP`
carry a per-attachment stamp, and in r3 they do not.**

Verified verbatim in this repo. `gsql/validate/assert_edge_stamp.gsql:52` records
`Party_Has_Card` as "the party's first-transaction rank -- an observability lower
bound, deliberately NOT the destination's rank", and `:49-51` records that
`Party_Has_Std_*` "was the party's FIRST-SEEN rank, identical on every tenure, and
was silently wrong for exactly that reason until 2026-07-30".
`gsql/export/export_graph_edges.gsql:88-95` puts `Party_Has_Device` / `_IP` in "the
same tier".

Under that stamping, **all** of a party's identity edges carry one value, so:

| Consequence | Effect |
|---|---|
| `onset = MAX` of two stamps | a RENAME, not a cutoff — both stamps are the same number |
| `holder_card_count_at_onset` | equals the party's **final** card count: verbatim the leak `schema.gsql:926` names |
| `endpoint_party_degree_at_onset` | reads the party's **final** PII set |
| `same_holder` / `shares_pii` admission | admits at the party's first transaction regardless of when the second card or device actually appeared |

Four fatals from one premise. **Kept, because three independent lenses proposed
onset-`MAX` cutoffs and the refutation is answerable: r4 regenerates the corpus
and the generator owns the stamps.** The answer is a requirement plus a gate, both
mandatory before any `_at_onset` column is built (D-N1):

1. The generator emits **per-attachment** `edge_unix_time` / `edge_event_seq` on
   every `Party_Has_*` edge: the moment that party was first observed holding that
   value. For a device acquired in month 14, that is month 14 — not the party's
   first transaction.
2. **Gate, in-database, on the loaded data.** For every party with `>= 2` edges of
   a given `Party_Has_*` type, the **count of distinct stamps must exceed 1** for
   at least **60%** of such parties, and the corpus-wide fraction of parties whose
   `Party_Has_*` stamps are all identical must be **reported**. A corpus that
   fails this gate is an r3-style lower-bound corpus, and **no `_at_onset` column
   may be built on it.**
3. `edge_time_basis` as a per-edge INT column is **REFUSED**. Its own mandatory
   gate (`count(basis != 0) == 0`) cannot pass on any corpus this project can
   have — a synthetic corpus's attachment times are generator plant times by that
   domain's own definition — so it is a gate that provably fails and therefore
   deletes the pivot's decided ring set. It is also a constant property of the
   *loader*, not of an edge: stamping one fact about how the load ran onto O(200k)
   edges is the per-entity-constant-on-every-row shape in mirror image. The
   provenance fact belongs in the generator manifest; the *test* is gate 2, which
   measures the data instead of trusting a label on it.

`gsql/schema/schema.gsql`'s "not stamp all of a party's `Party_Has_*` edges with
one value" is item 1 of §9.6's list of things the generator must deliberately NOT
do, and it is first on that list for this reason.

---

## 7. Load order, because defaults are the hazard

TigerGraph upserts unseen endpoints with schema defaults, so loading the fact
table first gives every `Card` `first_seen_unix_time = 0`, and a `0` stamp passes
every `first_seen_event_seq < cutoff` predicate **including cutoffs before the
entity existed** — a silent, metric-improving failure. Five phases:

1. `State`, `City`, `Zipcode`, then `Zip_Assigned_To_City`, `City_Located_In_State`.
2. `Merchant`, `Merchant_Location`, `Merchant_Has_Location`, `Location_In_City`,
   `Location_In_Zip`.
3. the 11 PII value vertices, then `Party`, then `Card`, then `Party_Has_Card`,
   then the 11 PII edge files, then `Party_Has_Std_*`.
4. `transactions` — the vertex **and both endpoint edges from the same line**,
   which is 2×36M fewer lines (~1.5 GB) and makes exactly-one-Card and
   exactly-one-Merchant true **by construction**.
5. `assert_cardinality`, `assert_edge_stamp`, the day-bucket gate, the
   `id == 't%09d' % event_seq` gate, and the per-attachment-stamp gate (§6).

`first_seen_*` is a **second pass**: `first_seen_event_seq` on a dimension vertex
is the rank of a **real transaction**, the min over transactions referencing it,
so the generator must complete the stream and the ranking before it writes any
vertex file. It must never be `0`.

---

## 8. REFUSED — attractive attributes that must not be added

Each with its reason, so a future reader does not re-propose it. This table is the
most valuable part of this file.

| Refused | Reason |
|---|---|
| `Merchant.fraud_proximity`, `recent_fraud_rate_30d`, `is_breached`, `breach_window_start/end`, `exposed_card_count`, or any merchant-level "recent fraud among my cards" | Permanently refused, and r4 makes the temptation **stronger** because this is the column that would make contagion a 1-hop problem. A merchant-level aggregate cannot exclude the contribution of the transaction reading it, so a fraud row reads a proximity its own label helped create (leak rule 2); and it is a direct function of OTHER rows' labels with no availability timestamp (leak rule 4). Breach windows are worse: the generator **plants** them, so they are the label's cause, hence strictly worse than the label. And this kills the "matured fraud count" workaround on its own merits — **contagion frauds land at OTHER merchants**, so a count of matured frauds at `M` is near-zero precisely for a breached `M`. The answer to contagion is a wider merchant fan-in, not a label aggregate |
| `Payment_Transaction.fraud_mechanism` / `mechanism_group_id` / `contagion_source_merchant_id` / `days_since_exposure` | Direct decompositions of the label on the one object every consumer reads. They live in `data/corpus/diagnostics/`, enforced by D-N5's three layers: the trainer's loader has no code path that reads that directory; the loader asserts `set(parquet.columns) == STREAM_COLUMNS` **exactly** and raises on any unexpected column; and the diagnostics are not in the DDL, so no GSQL query can read them and no export can project them. A naming convention (`diag_*`) is a comment |
| `Payment_Transaction.label_available_unix_time` / `label_resolution_status` / `label_available_event_seq` / `label_latency_days` / `split_id == 4` | D-L1. Three independent grounds: (a) D0 already says lag is a train-time realism issue, not a leak — training on `is_fraud` at `t` does not inflate the reported test metric, because test rows are strictly later and the model reads no label at inference; (b) at a 90-day p50 a label-pending tail removes ~3 of 10 train months of loss from a corpus with ~46,800 positives total; (c) as specified, `label_available_unix_time > 0` **is** `is_fraud` bit for bit, and `label_resolution_status = "confirmed_fraud"` names the label in a string |
| `Card.ever_fraud`, `Card.fraud_count`, `Party.is_fraud`, `Resolved_Entity.fraud_count` | Leak rule 2, and structurally absent today ("DELIBERATELY NO `Party.is_fraud`"). An entity-level flag tells every transaction on that card whether the card was EVER fraudulent, including rows *before* the fraud and the legitimate ones after the dispute — which also undoes the rule that ~25% of fraud cards keep transacting legitimately afterwards |
| `is_fraud`, or any function of it, in `raw_msg` | The single most destructive change available and the most natural-sounding ("the model should remember this card had a fraud"). `raw_msg` is written into `msg_store` and replayed into memory, so one labelled event contaminates that card's and that merchant's state for **every** subsequent event — a permanent leak, not a per-event one, with an excellent loss curve. It is also what makes the warm-up window sound: warm-up rows update memory and are never scored, and the **only** reason their labels cannot leak into training is that memory carries no label information at all. Enforced by D5-R2: hash the **ordered** message-column list at model construction against a frozen constant, and assert its intersection with `{is_fraud, event_seq, unix_time, split_id}` and with every diagnostics column is empty. Growing `FORBIDDEN_AS_FEATURES` is **inert on its own** — `LABEL = "is_fraud"` is a separate constant at `features_meta.py:72`, the set does not contain it, and its only reader is `features_meta.py:751`'s intersection with `ALL_FEATURE_COLUMNS`, which r4 deletes. The grown set needs a new reader, and that reader is this assertion |
| `Device.blocked_unix_time`, `IP.blocked_unix_time`, `Device.is_fraud_device` | Deleted in r3; the account-takeover mechanism is the excuse someone will use to bring them back. A blocklist entry is written AFTER fraud is confirmed, so the flag is a function of the label and "will look like your best feature". If a real block timestamp ever arrives, every read must be gated on `blocked_unix_time > 0 AND < seed.unix_time`, and it still may not enter `endpoint_party_degree_at_onset` |
| `Card.max_travel_velocity_kmh`, `Card.impossible_travel_count`, any per-card velocity column | Card-level aggregates against a per-transaction label: "this card had one suspicious hop at some point" cannot say WHICH row is fraud, and as a node feature the same value reaches every one of that card's rows unchanged. The permitted form is row-anchored, computed in the same forward scan as `row_card_gap_seconds` |
| any new `*_count` / `*_total` / `*_amount` on `Card`, `Merchant`, `Party` | With no builds there is no cutoff to recompute them under, so any such attribute is a whole-corpus aggregate: "this card WILL make 1,880 transactions". **This is the category the next reader will propose most**, because `Card` and `Merchant` now have almost no attributes and that feels wrong. It is not wrong: the R-GCN's node input is the memory vector by design, and memory is the component whose job is per-entity state |
| `Card` / `Merchant` `nbr_*` and `fastrp` as GNN node inputs | `schema.gsql:242` concedes a 1-hop mean **is** one GNN layer with weights fixed at 1/degree, so feeding it as a node input double-counts layer 1. `fastrp` ran on the degenerate `Card_Card`. The whole 37-column graph family measured +0.0098 against the nine row-temporal features' +0.3482 |
| `t_year`, `t_month`, `t_quarter`, absolute `unix_time`, `event_seq`, `id`, `split_id`, `first_seen_*` as features | An absolute stamp is a calendar proxy on a temporally split dataset, and this is the **only** refusal in the project with a measured price: `t_year` cost 0.011 AUC-PR to undo. `t_month` is **not** saved by being cyclic — on an 18-month corpus split by calendar time, test lands in Oct–Dec Y2 and month-of-year separates the splits almost perfectly. Hour-of-day and day-of-week **do** survive, as sin/cos. `first_seen_*` are refused as features by name in `src/tfgnn/stage2/schema_spec.py:88` ("the model would learn cards first seen later are riskier") and are KEPT as filter / ordering / assertion inputs — that distinction is the whole content of the refusal. `id` is now monotone in time by construction, so it stays in `METADATA_COLUMNS` |
| `Payment_Transaction.use_chip_code` / `error_code` / `entry_mode` / `auth_response` / `verification_flags` / `is_recurring` | `use_chip` and `error` already ship and are already `FACT_CATEGORICAL`; the stated problem (a one-hot width discovered from data) is exactly what `features_meta.py` exists to solve, so the fix is a declared vocabulary plus an assert in Python, not a schema migration and a 36M-row reload. `entry_mode` additionally declares two undefined codes for one condition (`-1` and `0 unknown`). `auth_response` is the issuer's decision **on the event being scored** — it does not exist at scoring time, and the proposed remedy (soften the generator until single-column AUC-PR drops under 0.05) inverts D7 from detection into calibration. `verification_flags`'s `-1` sentinel is **all bits set** in a bitmask, byte-identical to "everything attempted and matched", and its `*_match` / `*_passed` bits are response-side, hence un-gateable per bit inside one INT. Prior declines reach the model legitimately as `row_card_decline_count_1h` |
| `Payment_Transaction.device_key` / `ip_key`, `Card_Used_Device`, `Card_Used_IP`, `Transaction_From_Device` | The premise is false against the DDL: `Party_Has_Device` and `Party_Has_IP` already carry `edge_unix_time` and `edge_event_seq` (`schema.gsql:1033-1036`), and the derived co-use relations are timestamped at the second attachment and **declared** with a `time_attr` in `schema_spec.py:275-288` — D3a's hazard is about relations exported without *declaring* a time attribute, which is already closed. The relation it buys (`Card -> Device -> Card`) also contradicts `schema_spec.py:266-274`'s explicit refusal of Device/IP as node types, is the featureless-node embedding D3d names as the anti-pattern, and has **no representable input** in a model whose R-GCN node inputs are memory vectors. Per-transaction device would be 36M more edge objects (~24% on the whole graph) for a 10% mechanism |
| `Party_Has_Std_City` / `_Postcode` / `_State` as PII co-use kinds | The direct answer to "a shared DEVICE is far stronger evidence than a shared CITY": the city relation is not down-weighted, it is **EXCLUDED**. `schema.gsql:1041` forbids them in the identity edge set because ~8,000 parties over a few dozen cities is ~100 parties per city; at 200,000 parties it is 25× worse. Admitting them would make the multi-hot a near-constant column and blow `endpoint_party_degree_at_onset` past the hub cap on every row. Geography's useful form already shipped and is **per-pair**: `pair_home_distance_km` |
| four separate relation keys for the PII kinds | §4.4. `aggr="sum"` over three parallel edges is three times the magnitude with **no** representation of the conjunction that defines the ring mechanism |
| `shared_endpoint_count` / `shared_device_count` / `shared_ip_count` on a derived edge | A whole-corpus count on a time-gated edge: two cards sharing a device in month 3 and a phone in month 16 carry `2` on an edge admitted at month 3. That is the `Has_Interaction_With_Merchant.txn_count` trap, on the ring channel, where the count is exactly the quantity that grows as the ring assembles. Replaced by per-seed aggregation over the long-format export. It is also constant on `same_holder`, since a card belongs to one party |
| `Has_Interaction_With_Merchant.txn_count` / `total_amount` as edge features | Both summarise the whole build window, not the pre-`t` history, and no sampler filter fixes it: filtering on `last_event_seq` deletes the pair's legitimate past, and `first_event_seq` admits the pair while leaving the counts window-wide. The causal substitute is `row_pair_txn_count` |
| `Resolved_Entity.connected_card_count` / `member_count` / `distinct_pii_count` in their declared form, and a per-row `row_entity_card_count` / `row_entity_pii_count` replacement | §3, D-N2, including the stated cost: `cre_distinct_pii_count` was 28.1% of the graph arm's gain and was computed from the refused form |
| `nn.Embedding(num_cards, d)` or any learnable per-node ID embedding, including "just for cards with enough history" | D3d, and it is not merely a rule: **41.1% of test cards (5,287 of 12,868) never appeared in training** and 36.4% of test rows carried an unseen card or merchant, so a lookup table has **no row** for them. The architecture does not just leak, it does not function. `memory.memory` must be a **buffer**, not an `nn.Parameter`, and must not appear as a gradient leaf in `optimizer.param_groups` |
| target/label encoding of `merchant_id`, category, `use_chip` or `error`; a learned merchant embedding; `merchant_id` one-hot | `fraud_proximity` in tabular clothing, and a 25,000-way identity is entity fingerprinting: `entity_scale.py` measured `avg_txn_amount` alone acting as a primary key for 14,363 cards, with train ROC-AUC rising 0.904 → 0.983 while test **fell** 0.896 → 0.829. The eight-arm era also measured the model routing around a missing feature by memorising merchant identity, so this is a known attractor. The category one-hot is the sanctioned substitute |
| category one-hot on the card↔merchant **edge** | Category is a property of the destination **node**. On the edge it is constant per merchant, which hands attention a low-cardinality merchant-identity proxy |
| denormalising `row_amount_z` / `row_pair_txn_count` / `pair_home_distance_km` onto a 36M-edge relation | The stream tensor is built from the fact-table export joined to the row-temporal output (by `event_seq`) and the pair file (by `card_number` + `merchant_id`). Copying three columns onto 36M edges to save a pandas join is the coordinates mistake in a new costume: a join key is derivable from nothing and earns a copy, a derived feature is not |
| `Merchant_Location.lat` / `lon` copied onto `Payment_Transaction`; cardholder position at time of purchase | Refused in r3 for coordinates specifically, and stronger at 36M rows and at the r4 design target of mean 2.53 locations per merchant (a generator target, not a measurement — §2.3) — there is no single correct coordinate to copy. An issuer has no field for the holder's body, and in **generated** data such a coordinate is almost certainly drawn conditional on the fraud flag, a risk `schema.gsql:1156-1161` says is *higher* on a dataset you generate. `pair_home_distance_km` survives: it is a pair property, cannot fingerprint either endpoint, and the generator's own card-present mechanism (`popularity * exp(-miles/decay)`) makes it the generating mechanism rather than a leak |
| `is_cross_border`, `currency_code`, `session_key`, `terminal_id`, `risk_score`, `chargeback_amount` / `reason_code` / `dispute_count`, `is_supervisable` | In order: a pair constant derivable from two country codes; a near-constant column at zero variance; a burst identifier that TGN memory plus `row_pair_gap_seconds` already represents and that is a fingerprint as an id; near 1:1 with `Merchant_Location` and used by no mechanism; a model output, which makes the dataset self-referential and in generated data is a function of the mechanism; post-hoc consequences of the label; and fully derivable, so materialising it creates a second authority that can disagree with the boundary it came from |
| `Payment_Transaction` migrated from a VERTEX to an EDGE, or moved out of TigerGraph entirely | Argued on storage (36M vertices + 144M half-edges versus 72M half-edges) and on the model API (the TGN's unit of work is literally an edge). Refused for r4: the deletion silently orphans `gsql/aggregates/card_row_temporal.gsql` — the GSQL producer of the +0.3482 block that is the project's only result — plus `card_interval_max.gsql`, `card_home_distance.gsql`, `export_transaction_rows.gsql`, `assert_cardinality.gsql` and `assert_edge_stamp.gsql`, and the proposal named no replacement producer while citing that very file's header as authority for two new columns "free off the same scan". `assert_edge_stamp` matters especially: it exists **solely** to prove `edge_event_seq == Payment_Transaction.event_seq`, and its own header says that proof is not skippable because three cutoff predicates were switched to read `edge_event_seq`. Remove the vertex and the only verifier of that premise is gone, silently. The underlying question is legitimate and stays open |
| `Ctl_Model_Run` vertex / `Ctl_Feature_Snapshot` fields | §5. Most of these are PyTorch-side invariants that must CRASH the run, and a value upserted after the run cannot gate what it was supposed to prevent |
| `edge_time_basis` on the PII edges | §6, item 3: a gate that provably cannot pass, and a property of the loader stamped onto O(200k) edges |
| `Party_Resolved_As.visible_from_event_seq` / `visible_from_unix_time` | §3: a scalar on a star hub cannot express pairwise co-resolvability. Also mis-declared as an `rgcn_edge_feature`: `phi(t - last_update[src])` is a function of the neighbour's **memory age**, not of the edge's own stamp, so a static relation's stamp is consumed by the admission predicate and by nothing else |
| `Party.ring_id` / `household_id` / `is_mule` / `true_identity_id` | A generator-known grouping stamped on a resident vertex. The ring is supposed to be DISCOVERED by ER (document rings) or by `shares_pii` (infrastructure rings); handing over the grouping makes both relations decoration and the reported number measures the generator. Diagnostics only, and the derived ground-truth adjacency must **never** be exported as a relation — it is the fraud plan expressed as edges, with no observability time at all |
| `Merchant.onboarded_unix_time`, `Merchant.card_present_capable`, `Merchant.distinct_location_count` | §2.2, §2.3 |
| `row_card_distinct_merchant_count_24h` in the row block | It is the only two-hop mechanism hand-engineered into the head, which reproduces the eight-arm outcome by construction; and it is **not** free off the same forward scan (a sliding-window DISTINCT needs per-merchant occupancy counts, not the O(1) running accumulators the other counts use). If it is ever wanted, it is a separate reported arm |
