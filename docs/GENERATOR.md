# GENERATOR.md — the r4 corpus contract

**Status: the record.** This file specifies what the in-repo corpus generator must
emit, in what order it must be loaded, which distribution parameters are fitted to
a gate versus chosen, and which things the generator is forbidden to do. It is the
operative half of `docs/_r4_schema_spec.md` §9; the schema half is
`gsql/schema/schema.gsql` and `docs/DECISIONS_LEAK_CONTROL.md`.

Every path here is relative to the project root.

---

## 0. Why the generator is in-repo and seeded, and what that buys

**The generator lives in the repo, takes a seed, and writes one `manifest.json`
next to its output. That is a leak-control deliverable, not a convenience.**

The mechanism: a corpus is reproducible from (seed, manifest) alone, every
distribution parameter is a value in a file a reader can open, and every gate in
§7 executes against the same corpus that produced the reported number.

Three reasons, in order of weight:

1. **D7.1 is now the project's only non-temporal leak test, and it is a
   regenerate.** Retiring D5 removed the ability to audit a quantity by asking "is
   it label-free": the R-GCN's node input is the TGN memory vector and that memory
   is shaped by BCE gradients on `is_fraud`, so every input to every layer is
   label-derived by construction. The only remaining evidence that a reported lift
   is not pipeline leakage is that the same pipeline produces **no** lift on a
   regenerate where fraud is independent of topology. That makes
   `--structure-correlated-fraud=false` a required flag, and a required flag is
   only implementable if the generator is ours. **A run without a paired
   null-structure run reports nothing.**
2. **The old caveat was unfalsifiable, and that is why it was weak.** `README.md`
   §8 said "magnitudes reflect the generator" and could say nothing more, because
   nobody could inspect the generator. The eight-arm era's decisive fact — **one
   merchant reaching 51% of all cards**, with `Card_Card` coming out ~92% dense and
   WCC returning 629 components of which 628 were isolated pairs — was a property
   of a corpus that could be measured after the fact and not changed. r4 turns
   that class of finding into a **gate before training** (§4.1).
3. **A planted mechanism is only a claim if it is recoverable.** Per-mechanism
   recall — contagion at 35% of frauds against the i.i.d. arm at 10% — is the
   number that decides whether the graph earned anything, and it requires the
   generator to record which mechanism produced each fraud row. An aggregate
   AUC-PR cannot distinguish "caught contagion" from "caught card-testing twice as
   well and contagion not at all", which is precisely how the eight-arm run's
   zero-GNN-information result could have been misread.

**What it does not buy, and must be said in the report:** external validity.
Magnitudes still reflect the generator. `row_pair_gap_seconds` made first visits
**11.3×** more likely to be fraud (7.97% of rows, `P(fraud|first visit)` 0.801%
against `P(fraud|repeat)` 0.071%, 99.2% of first visits legitimate) — the direction
is credible, the magnitude is a property of how fraud was injected. Recall on a
planted mechanism measures the plant. Being able to read the plan is what makes the
caveat precise instead of decorative; it does not make the caveat go away.

---

## 1. The files

Written under `data/corpus/`, one `manifest.json` at the root.

### 1.1 Graph load (TigerGraph) — 39 files

Column order is the loading job's contract; column **names** below are the DDL
attribute names, and every `first_seen_*` pair is written by the second pass
(§2.1), never by the first.

**Geography — 5**

| file | target | columns |
|---|---|---|
| `states` | `State` | `id`, `first_seen_unix_time`, `first_seen_event_seq` |
| `cities` | `City` | `id`, `city`, `population`, `lat`, `lon`, `has_coordinates`, `first_seen_unix_time`, `first_seen_event_seq` |
| `zipcodes` | `Zipcode` | `id`, `lat`, `lon`, `has_coordinates`, `first_seen_unix_time`, `first_seen_event_seq` |
| `zip_to_city` | `Zip_Assigned_To_City` | `zipcode_id`, `city_id`, `edge_unix_time`, `edge_event_seq` |
| `city_to_state` | `City_Located_In_State` | `city_id`, `state_id`, `edge_unix_time`, `edge_event_seq` |

**Merchant — 5** (the spec's parenthetical "merchant 4 … — 5" corrects itself; the
count is 5)

| file | target | columns |
|---|---|---|
| `merchants` | `Merchant` | `id`, `first_seen_unix_time`, `first_seen_event_seq`, `mercat_code`, `mer_cat` |
| `merchant_locations` | `Merchant_Location` | `location_id`, `is_online`, `city`, `state`, `zipcode`, `lat`, `lon`, `has_coordinates`, `first_seen_unix_time`, `first_seen_event_seq` |
| `merchant_has_location` | `Merchant_Has_Location` | `merchant_id`, `location_id`, `edge_unix_time`, `edge_event_seq` |
| `location_in_city` | `Location_In_City` | `location_id`, `city_id`, `edge_unix_time`, `edge_event_seq` |
| `location_in_zip` | `Location_In_Zip` | `location_id`, `zipcode_id`, `edge_unix_time`, `edge_event_seq` |

`mercat_code` and `mer_cat` are written from **one in-generator array** to
`merchants` and to nowhere else. That is what makes
`merchant_category_stats`'s one surviving check — zero merchants whose
transactions carry more than one distinct category — true by construction rather
than by assertion: the fact table no longer carries `mer_cat` at all.

**Party and card — 3**

| file | target | columns |
|---|---|---|
| `parties` | `Party` | `id`, `party_type`, `gender`, `name`, `first_seen_unix_time`, `first_seen_event_seq` |
| `cards` | `Card` | `card_number`, `first_seen_unix_time`, `first_seen_event_seq`, `opened_unix_time` |
| `party_has_card` | `Party_Has_Card` | `party_id`, `card_number`, `edge_unix_time`, `edge_event_seq` |

`Party.name` is display-only and is never a feature (`Full_Name` is what matches).
`Party.re_id`, `build_id`, `seen` and `created_unix_time` are deleted from the DDL,
so they are not columns here. `Card.opened_unix_time` is `INT DEFAULT -1`: a card
open date is the only covariate that **predates** the first transaction, which is
exactly what a bust-out needs and what `first_seen_*` cannot give (its age is 0 at
the moment cold start needs a signal).

**`party_has_card.edge_unix_time` / `edge_event_seq` are PER-ATTACHMENT stamps**,
the moment that party was first observed holding that card — not the party's
first-transaction rank. This is the single requirement the whole static-relation
design rests on; see §2.2.

**PII value vertices — 11.** Each file is `<primary key>`,
`first_seen_unix_time`, `first_seen_event_seq`, plus the type's own extras:

| file | target | extra columns |
|---|---|---|
| `phones` | `Phone` (`phone_number`) | — |
| `phone_hashes` | `Phone_Hash` (`hash`) | — |
| `emails` | `Email_Address` (`email`) | — |
| `email_hashes` | `Email_Address_Hash` (`hash`) | — |
| `names` | `Full_Name` (`name`) | — |
| `name_hashes` | `Full_Name_Hash` (`hash`) | — |
| `birthdates` | `Birthdate` (`dob`) | — |
| `street_addresses` | `Street_Address` (`address`) | `lat`, `lon`, `has_coordinates` |
| `identity_documents` | `Identity_Document` (`id`) | — (`id_type` is deleted in r4 — no reader; see `SCHEMA_R4.md` §3) |
| `ips` | `IP` (`id`) | — |
| `devices` | `Device` (`id`) | — |

`Street_Address.lat`/`lon` are the **cardholder** endpoint of
`pair_home_distance_km` and are the reason `has_coordinates` exists: 7,115 rows at
`0,0` look identical to 7,115 geocoded ones in a stats view. They never reach the
model — `features_meta.py:547` lists the raw coordinate columns as forbidden
precisely so a future edit cannot make them features by accident.

**PII edges — 11.** Each file is `party_id`, `<value primary key>`,
`edge_unix_time`, `edge_event_seq`, per-attachment: `party_has_phone`,
`party_has_phone_hash`, `party_has_email_address`,
`party_has_email_address_hash`, `party_has_name`, `party_has_name_hash`,
`party_has_birthdate`, `party_has_street_address`,
`party_has_identity_document`, `party_has_ip`, `party_has_device`.

**Cardholder geography on Party — 3.** `party_has_std_city`,
`party_has_std_postcode`, `party_has_std_state`, each `party_id`,
`<city|zipcode|state id>`, `edge_unix_time`, `edge_event_seq`.

These three are **not** PII co-use kinds and must never be added to the identity
edge-type set. `schema.gsql:1041` forbids them because ~8,000 parties over a few
dozen cities is ~100 parties per city; at 200,000 parties it is 25× worse.
Admitting them would make `shares_pii`'s multi-hot a near-constant column and blow
`endpoint_party_degree_at_onset` past the 1000-party hub cap on every row.

**Fact table — 1**

| file | target | columns |
|---|---|---|
| `transactions` | `Payment_Transaction` + `Card_Send_Transaction` + `Transaction_To_Merchant` | `id`, `card_number`, `merchant_id`, `unix_time`, `event_seq`, `split_id`, `amount`, `is_fraud`, `use_chip`, `error`, `is_online` |

Eleven columns, and that is the whole r4 fact vertex. `transaction_time`,
`mer_cat`, `causal_fold`, `label_resolution_status` and
`label_available_unix_time` are deleted from the DDL and therefore absent here.
`is_fraud` is `INT DEFAULT -1` (retyped: `schema.gsql:434` declared it with no
DEFAULT, so GSQL's implicit `0` = NOT FRAUD passed `assert_cardinality`'s `0 or 1`
domain check on a silently-defaulted row — at 0.13% prevalence a few thousand of
those move the loss). `amount` keeps **no** DEFAULT, because `-1.0` is a legal
refund amount (`features_meta.py:479-482`) and the proposed `log1p` at export is
undefined there; detectability comes from `min(amount) > 0` plus the stream's
`row_block_written` bit instead.

### 1.2 Model artifacts (parquet, never loaded)

| directory | contents |
|---|---|
| `stream/` | the trainer's only input. `STREAM_COLUMNS` exactly, §8 |
| `pairs/` | `card_number`, `merchant_id`, `first_unix_time`, `first_event_seq`, `pair_home_distance_km` — ~7M rows, joined into the stream on `(card_number, merchant_id)` |
| `static_relations/` | three files, `same_holder`, `same_entity`, `shares_pii`, ~200k rows total. Columns per spec §4.3–4.5 |
| `diagnostics/` | §6. Never loaded, never in the DDL, never named by a loading job |

`pair_home_distance_km` is the haversine from the cardholder's home address to the
merchant's location **nearest that address** — declared, not silently
`location[0]`. At the r4 design target of mean 2.53 locations per merchant (§4.1),
"which store was this" is
genuinely unanswerable from the r4 fact table; the honest options were a declared
nearest-location rule or a 36M-edge `Transaction_At_Location`, and r4 takes the
first. `-1` means no coordinates (an online merchant), which is a TRUE UNDEFINED,
paired with a known bit in the head.

The three `static_relations/` files carry the columns in spec §4.3–4.5:

| file | columns |
|---|---|
| `same_holder` | `card_a`, `card_b`, `onset_unix_time`, `onset_event_seq`, `holder_card_count_at_onset`, `card_open_gap_seconds` |
| `same_entity` | `card_a`, `card_b`, `resolved_at_unix_time`, `resolved_at_event_seq`, `bottleneck_score`, `same_as_hops`, `entity_member_count_at_resolve` |
| `shares_pii` | `card_a`, `card_b`, `pii_kind`, `onset_unix_time`, `onset_event_seq`, `endpoint_party_degree_at_onset` — **long format**, one row per (pair, endpoint kind) |

`shares_pii` is long because a whole-corpus `shared_endpoint_count` on an edge
admitted by a first-shared timestamp is the
`Has_Interaction_With_Merchant.txn_count` trap landed on the ring channel, where
the count is exactly the quantity that grows as the ring assembles. Long format
makes the multi-hot and the min-degree a **per-seed aggregation over admitted
rows**, which is both correct and free. `pii_kind ∈ {0 device, 1 ip, 2 phone,
3 street_address}`; `Std_City`/`Postcode`/`State` are excluded, not down-weighted.

These three may be emitted by the generator with the in-database export as
reconciliation, or by the export with the generator as reconciliation. Either
direction is acceptable; **only one of them may be the writer** and the manifest
records which.

**The in-database side of that choice is now written.** The r3
`export_graph_edges.gsql` was deleted rather than patched: its derived co-use
branches produced **Party→Party** co-use, which r4 retires in favour of Card↔Card,
and it carried a live `Party_Is_Merchant` branch for an edge r4 deletes. Its one
`relation` parameter is replaced by **three per-relation queries**, one per file
above, each emitting exactly the columns in the table —
`gsql/export/export_same_holder.gsql`, `gsql/export/export_same_entity.gsql` and
`gsql/export/export_shares_pii.gsql`, with `gsql/export/export_node_index.gsql`
supplying the `getvid` → dense-index map they share. They are **statically
validated only**; `export_same_holder.gsql` and `export_shares_pii.gsql` each
record FIRST-INSTALL PROBE ITEMS in their headers for constructs never compiled
against TigerGraph.

### 1.3 What is deliberately NOT emitted

| not emitted | reason |
|---|---|
| separate `card_send_transaction` / `transaction_to_merchant` files | one loading-job line creates the `Payment_Transaction` vertex **and** both endpoint edges. That is `2 × 36M` fewer lines (~1.5 GB) and it makes **exactly-one-Card and exactly-one-Merchant true by construction** — the pair of counters `assert_cardinality` exists to check. Both edges take `edge_unix_time`/`edge_event_seq` from the same line's `unix_time`/`event_seq`, which is the premise `gsql/validate/assert_edge_stamp.gsql` exists solely to prove |
| `merchant_categories`, `merchant_assigned` | `Merchant_Category` the vertex and `Merchant_Assigned` the edge are deleted. Their six aggregates were near-global constants at 10 categories and are worse at 24, and as a relation a ~24-node hub puts every merchant two hops from every other merchant — the worst structure available, burning half the hop budget contagion needs |
| `has_interaction_with_merchant` | edge deleted. Its stated job was to be the cutoff guard for the two projections, which are gone; its one useful column, `home_distance_km`, is now `pairs/` |
| `card_card`, `merchant_merchant` | edges deleted for **LEAKAGE, not utility**: their `weight` is a per-build count with no per-event time, so no sampler filter can make them cutoff-correct. Independently, at r4 scale the projection is arithmetically impossible — the top merchant alone reaches ~25,009 cards, i.e. `C(25009,2) ≈ 3.13e8` pairs from one merchant |
| `same_as`, `party_resolved_as` | computed **in-database** by `gsql/identity/`, once over the whole corpus. Not generator output; the generator must not hand over the ER answer |
| any ground-truth ring adjacency, in any format | the ring is supposed to be DISCOVERED by ER (document rings) or by `shares_pii` (infrastructure rings). Exporting the plan as edges makes both relations decoration and the reported number measures the generator. It is also the one relation with no observability time at all |

---

## 2. Load order, five phases

**TigerGraph upserts unseen endpoints with schema defaults.** Load the fact table
first and every `Card` is created with `first_seen_unix_time = 0` and
`first_seen_event_seq = 0` — and a `0` stamp passes every
`first_seen_event_seq < cutoff` predicate **including cutoffs before the entity
existed**. That is a silent, metric-improving failure: no error, no null, a
plausible number, and every admission filter in the project quietly opens.

The order is therefore load-bearing, not tidiness:

1. `State`, `City`, `Zipcode`; then `Zip_Assigned_To_City`, `City_Located_In_State`.
2. `Merchant`, `Merchant_Location`, `Merchant_Has_Location`, `Location_In_City`,
   `Location_In_Zip`.
3. the 11 PII value vertices; then `Party`; then `Card`; then `Party_Has_Card`;
   then the 11 PII edge files; then `Party_Has_Std_*`.
4. `transactions` — vertex plus both endpoint edges, one job.
5. the gates: `assert_cardinality`, `assert_edge_stamp`, the day-bucket
   monotonicity gate, the `id == 't%09d' % event_seq` gate, and the
   per-attachment-stamp gate (§2.2).

Every endpoint of every edge exists before the edge is loaded, and every vertex
that will ever be referenced exists before phase 4, so **phase 4 upserts nothing**.
That is the invariant the order buys.

### 2.1 `first_seen_*` is a second pass

`first_seen_event_seq` on a dimension vertex is the rank of a **real
transaction** — the min over transactions referencing it. So the generator must
complete the stream and the ranking **before it writes any vertex file**, and
`first_seen_*` must never be `0`.

Two declared corrections and one declared rule:

- `Merchant_Location` is **unreachable** from any transaction (`Transaction_At_Location`
  was deleted in r3), so its `first_seen_*` is set from its merchant's.
- A `Card` with **zero** transactions is **legal**, not a generator bug. It is the
  "issued, then sat unused" shape `opened_unix_time` exists to expose, and cards
  are opened through the last day of the window. Such a card's `first_seen_*` is
  its `opened_unix_time` and rank 0 is still forbidden; it carries
  `memory_seen == 0` in the model and correctly reads the reset vector.
- Geography vertices (`City`, `Zipcode`, `State`) take the min over the
  transactions of the **merchants** located there. A `City` reached only through
  `Party_Has_Std_City` — no merchant, no transaction — takes the min over its
  parties' first transactions. This rule is a declaration, not a derivation from
  the spec, which settles `Merchant_Location` only.

### 2.2 The per-attachment stamp gate

`gsql/validate/assert_edge_stamp.gsql:52` records verbatim that `Party_Has_Card`
carries "the party's first-transaction rank — an observability lower bound,
deliberately NOT the destination's rank", and that `Party_Has_Std_*` "was the
party's FIRST-SEEN rank, identical on every tenure, and was silently wrong for
exactly that reason until 2026-07-30". Under that stamping **every `_at_onset`
cutoff in r4 is a rename**: `MAX`-of-two-identical-values is that value,
`holder_card_count_at_onset` equals the party's **final** card count — verbatim the
leak `schema.gsql:926` names — and `endpoint_party_degree_at_onset` reads the
party's final PII set. Four fatal defects from one premise.

r4 regenerates the corpus, so the generator owns the stamps and the requirement is
hard:

1. Every `Party_Has_*` edge carries the moment that party was first observed
   holding that value. A device acquired in month 14 is stamped month 14.
2. **Gate, in-database, on the loaded data:** for every party with `>= 2` edges of
   a given `Party_Has_*` type, the count of distinct stamps must exceed 1 for at
   least **60%** of such parties, and the corpus-wide fraction of parties whose
   `Party_Has_*` stamps are all identical is **reported**. A corpus that fails this
   gate is an r3-style lower-bound corpus and **no `_at_onset` column may be built
   on it.**
3. `edge_time_basis` as a per-edge INT column is **REFUSED**. Its own mandatory
   gate (`count(basis != 0) == 0`) cannot pass on any corpus this project can have
   — a synthetic corpus's attachment times are generator plant times by that
   domain's own definition — so it is a gate that provably fails and therefore
   deletes r4's decided ring set. The provenance fact belongs in the manifest; the
   test is gate 2, which measures the data instead of trusting a label on it.

---

## 3. `event_seq` construction, five steps

In this order, no exceptions:

1. generate every event with a **microsecond-resolution float** timestamp from the
   intra-day / intra-week / holiday seasonality model;
2. sort by that float;
3. `event_seq = arange(1, N+1)` over the sorted index — a dense permutation **by
   construction**, not by a groupby that could produce a duplicate-plus-gap pair;
4. `id = 't%09d' % event_seq`, zero-padded so lexicographic order equals numeric
   order;
5. `unix_time = floor(float timestamp)`.

**Step 4 is the load-bearing one.** If ids are assigned in generation order and the
six mechanisms are stamped in a post-processing pass, then **fraud rows sort late
within their second and the label enters the ordering key** — and
`assert_cardinality`'s `min == 1`, `max == N` and `sum == n(n+1)/2` checks **all
pass**, because the result is still a permutation. Deriving the id from the rank
makes that unreachable rather than merely avoided, and it hands over an exact,
O(1)-per-row, in-database gate — `id == 't%09d' % event_seq` — which is the **only**
check in the project that sees a sub-second rank inversion.

**The scale is not marginal.** At ~0.76 events/second, **at least ~33% of occupied
seconds hold two or more events and at least ~19M rows — about half the corpus — sit
in a tied second.** Both are lower bounds: the arithmetic is exact only for a
homogeneous Poisson process at that mean rate, while §4.5's own seasonality model
(two intra-day peaks at ~15:1, a Nov–Dec ramp) makes the rate strongly non-constant,
and clustering only raises both figures. A within-second ordering defect is therefore
a corpus-wide defect, not a tail case.

Three consequences to record:

- The **day-bucket monotonicity** gate (549 buckets,
  `max(event_seq of day d) < min(event_seq of day d+1)`) is kept and its claimed
  coverage is **demoted**: it catches a gross multi-day scramble and **cannot** see
  the within-second inversion it was originally introduced for. The `id` check is
  what sees that.
- Arithmetic headroom: at `n = 36e6`, `n(n+1)/2 = 6.48e14` and the intermediate
  `n(n+1) = 1.30e15`, both far inside 8-byte signed INT. Leave the INT
  accumulators alone. DOUBLE's exact-integer break for a dense sum is
  `n = 134,217,728`.
- `id` is now monotone in time, hence an **absolute calendar proxy**. It stays in
  `METADATA_COLUMNS` and never reaches the model. This is the only refusal in the
  project with a measured price: `t_year` cost 0.011 AUC-PR to undo.

Ties in `unix_time` are harmless downstream because `event_seq` is non-decreasing
in `unix_time`, so `assert_ordered` still holds and a tie gives age 0, which the
clamp handles. One live consequence is recorded rather than hidden:
`LastAggregator` picks its message per node via `scatter_argmax(t, index, ...)`, so
with `t` in seconds two same-second events on one node tie and the pick is
arbitrary — and a burst of small probes followed by one large hit is precisely the
card-testing mechanism, so the discarded events are the informative ones.

---

## 4. Distribution parameters

Every parameter below is marked **[MEASURED]** (it came from the old corpus or from
arithmetic), **[CHOICE]** (a modelling decision, to be reported as such), or
**[FITTED]** (its value is whatever satisfies a named gate, and the gate is the
authority).

### 4.1 Merchants, and the Zipf gate

**25,000 merchants, up from 1,027 [MEASURED, old corpus]. Reach is the constraint;
volume follows.**

Implement as a **finite rank-Zipf normalised by the generalised harmonic
`H(s, 25000)`, never by `zeta(s)`.** This is the single most important
implementation note in this file:

`numpy.random.zipf(a)` samples `P(k) ∝ k^-a / zeta(a)`, and `1/zeta(2.0) = 60.79%`,
`1/zeta(2.5) = 74.54%`. Implementing the brief's "exponent 2.0–2.5" that way puts
**61–75% of all transactions on one merchant** — strictly **worse** than the
51%-of-all-cards degeneracy being fixed. The failure is silent: the corpus loads,
every count reconciles, and the graph is a star.

The finite rank-Zipf, computed:

| quantity | value |
|---|---|
| `H(0.52, 25000)` | 267.47 |
| `p(rank 1)` | 0.3739% |
| top-merchant card reach at repertoire 27, 260k cards: `1-(1-p)^27` | 9.62% = 25,009 cards |
| the same at repertoire 20 | 7.22% — **fails the gate low** |
| the same at repertoire 35 | 12.29% — **fails the gate high** |

**`s` is [FITTED] and the gate is the authority: top-merchant card reach in
[8%, 12%].** `s ≈ 0.52` satisfies it and is recorded in the manifest as a fitted
parameter. **Do not publish an `alpha → s` formula** — `s = 1/(alpha-1)` is neither
of the two standard mappings (`s = 1/alpha` for order statistics of a
tail-index-`alpha` size distribution; `a = alpha + 1` for a discrete pmf), and the
value used sits outside its own derived range. Note that the gate **binds the
repertoire too**: repertoire and `s` are solved together, not chosen separately.

Additional gate: `top_merchant_txn_share < 0.15`.

**Say in the report that 8–12% is a deliberate understatement [CHOICE].** Real
top-merchant household reach is far higher — US panel data puts the largest grocer
near 90% of households annually. 8–12% is chosen to keep the graph non-degenerate,
which is a modelling decision in the model's favour and must be declared as one.

Physical merchants are restricted to the card's home city plus a ~5% out-of-area
tail [CHOICE]. That is what makes `pair_home_distance_km` informative, and it is
the generating mechanism (`popularity * exp(-miles/decay)`) rather than a leak,
which is why that column survives while raw coordinates do not.

Mean 2.53 locations per merchant [CHOICE]; ~5,500 online merchants at one location
and ~85% of physical merchants at one location [CHOICE]. These three are r4
generator **targets**, not measurements — the ~88% arithmetic below is internally
consistent for a 25,000-merchant corpus, which is what gives them away. What was
measured points the other way: `docs/legacy/systemprompt_XGBOOST_ERA.md:2254`
records 640 `Merchant_Location` (158 without coords, 68 distinct latitudes) against
1,027 merchants, i.e. **0.62 locations per merchant** [MEASURED, old corpus], and
r4 deliberately raises it. The targets are why `distinct_location_count` was deleted
rather than regenerated (~88% of merchants at value 1, and value 1 conflates
"online, distance meaningless" with "single store, distance exact").

### 4.2 Categories, and the jointly-solved repeat rate and repertoire

**24 category levels [CHOICE]**, each with log-normal amount parameters (median,
sigma) and per-pair repeat rates, keyed on `mercat_code`. The sigmas are
**[CHOICE]** and must be reported as such. Whether 24 buys anything over 12 is an
open item: with the category aggregates deleted the only consumers are the one-hot
width `K_mcc` and the parameter table, so if a 12-level grouping produces the same
amount histogram and the same `P(fraud|category)` spread, 24 is cosmetic.

**The repeat rate and the repertoire size must be solved JOINTLY, not asserted
separately.** A card's transaction count is fixed both by its intensity and by the
sum of `repeat_c` over its repertoire, and these over-determine each other. The
worked contradiction: an occasional card at 2.2 transactions/month over 18 months
has 39.6 transactions across 27 pairs — 1.47 per pair — while a category table
carrying a subscription repeat rate of 17 would consume **43% of that card's entire
budget from one merchant**.

**Resolution: repeat rate is conditioned on card intensity, and the repertoire size
is solved per card.** The manifest records the **realized first-visit share**, not
a nominal repertoire of 27. That realized share is the quantity the project's
strongest feature is made of — first visits were 7.97% of the old corpus — so a
nominal number in place of a measured one would be the one figure nobody could
check.

### 4.3 Cards, parties, dormancy, churn

| quantity | value | class |
|---|---|---|
| parties | 200,000 | [CHOICE] |
| cards | ~260,000, 1.33 per party | [CHOICE] |
| cards-per-party distribution | 75 / 19 / 5 / 1% at 1 / 2 / 3 / 4–6 cards | [CHOICE] |
| dormancy | two-state Markov | [CHOICE] |
| churn | 18% of cards closed mid-window: 14 points routine, 4 points fraud-driven | [CHOICE] |
| card open dates | 55% opened before the stream starts, 45% during it | [CHOICE] |

**1.33 cards/party is one issuer's share of a wallet, not a population figure** —
real US adults hold ~3.8 credit cards. Say so; a reader who reads 1.33 as a
population statistic will read the ring sizes wrong too.

The churn split is a leak-control parameter, not flavour. Because 4 of 18 churn
points are fraud-driven, a **`Card_Reissued_From` edge is refused**: it would be a
partial label proxy for the predecessor card's label. Person-level continuity
reaches the model as `same_holder`, with no reason attached — which is what a real
issuer's graph gives you. For the same reason **`opened_unix_time` is drawn
independently of `is_fraud` for legitimate cards**, and reissues run 14 points
routine to 4 points fraud-driven, so a recently-opened card is **3.5× more likely
to be a routine reissue** than a fraud-driven one. Its gate is the D7.1
null-structure regenerate: **if capped card age carries more than ~5% of gain on
the null-structure corpus, the column is reading the plan and is deleted.**

Card age is consumed only as `log1p(min(t - opened_unix_time, 365 days))` plus a
`defined` bit, never absolutely and never in `raw_msg`. Every card opened before the
corpus starts saturates at the cap, so the column carries "opened before the
window" versus "opened N days ago" and carries no calendar level inside the corpus.

### 4.4 Corpus size

**36,000,000 is a TARGET and the intensity model is solved to hit it [FITTED].**
The naive product is wrong and the arithmetic must not be repeated: 260k cards ×
549 days assumes every card is exposed for the whole window, which the
`opened_unix_time` block denies — 45% open mid-window and average ~9 months of
exposure, and 18% close early, so the product lands near 25–28M. Per-card intensity
(or card count) is the free parameter.

Gate: **realized total within 0.5% of 36M**, recorded in the manifest.

For context on what a reconciliation is worth here: the old corpus assembled
22,505,700 rows from 27,404,317 loaded [MEASURED]. A 4.9M-row discrepancy between
"loaded" and "assembled" is the kind of thing an exact per-split histogram catches
and a proportional expectation does not.

### 4.5 Seasonality, and the split geometry

| quantity | value | class |
|---|---|---|
| intra-day | two peaks, peak:trough ≈ 15:1 | [CHOICE] |
| intra-week | Fri/Sat highest | [CHOICE] |
| annual | Nov–Dec ramp peaking ~1.55, with a Dec 25 dip | [CHOICE] |
| fraud prevalence | **flat**, 0.10–0.17% every month, all 18 values in the manifest | [CHOICE, and it is a gate] |

**Fraud PREVALENCE is held flat month to month. The holiday multiplier raises
VOLUME, not RATE.** The reason is exact: if December's rate were higher,
`split_id` would become a **partial label proxy**, because the splits are calendar
intervals and one of them would carry a higher base rate for a reason the model can
read off the date. Hour-of-day and day-of-week survive as sin/cos features;
`t_month` does not, and is not saved by being cyclic — on an 18-month corpus split
by calendar time, test lands in Oct–Dec Y2 and month-of-year separates the splits
almost perfectly.

**The split geometry is favourable and must not be lost.** Four UTC boundaries in
the manifest:

| split | `split_id` | days | holiday peak |
|---|---|---|---|
| warm-up | 3 | 92 | none |
| train | 0 | 304 | **Nov–Dec Y1** |
| val | 1 | 61 | none |
| test | 2 | 92 | **Nov–Dec Y2** |

Both the fitted window and the scored window see one holiday season, and neither
warm-up nor val sees one. Record the boundaries **and the multiplier curve**, so a
future window shift is visible rather than absorbed.

Two consequences:

- **Row counts are NOT proportional to days**, because the holiday multiplier puts
  Nov–Dec in both train (Y1) and test (Y2). `assert_cardinality`'s per-split
  histogram is compared to the manifest for **exact** equality. The dangerous
  direction is real training rows mislabelled `3`, which silently shrinks the
  training set and reads as a modelling result; only the exact count catches it.
- `split_id` domain is `{0,1,2,3}` and every check on it is **set membership**, not
  an ordered comparison. `3` sorts above `test`, so every surviving `split_id > k`
  idiom silently changes meaning — `src/tfgnn/stage4/stream.py` filters
  `== 0/1/2`, which today would drop **every** warm-up row with no error. The size
  of that loss is not guessable from days: warm-up carries no holiday peak while
  train and test each carry one, so its share sits **below** 92/549, and the check is
  the per-split histogram compared to the manifest for **exact** equality. Gates:
  `split_id NOT IN (0,1,2,3)` is empty; `count(split_id == 3) > 0` (an empty
  warm-up means the memory-reset semantics were never exercised); no `split_id == 3`
  row appears in any loss reduction; and the four `[min(unix_time), max(unix_time)]`
  intervals are asserted pairwise disjoint and calendar-ordered rather than trusted
  to sort.

---

## 5. The six mechanisms

**Fraud: 0.13% ≈ 46,800 rows over ~15,500 cards.** Shares, and the row counts they
imply:

| # | mechanism | share | ≈ rows | primary path to the model | diagnostics file |
|---|---|---|---|---|---|
| 1 | compromised-merchant contagion | 35% | 16,380 | `card ← merchant ← cohort-card`, 2 hops | `merchant_compromise_episodes`, `card_exposure` |
| 2 | ring / mule | 20% | 9,360 | `same_entity` (document) and `shares_pii` (infrastructure), 1 hop | `rings` |
| 3 | card-testing | 15% | 7,020 | `row_card_decline_count_1h`, `row_pair_gap_seconds`, memory | `card_testing_episodes` |
| 4 | bust-out | 10% | 4,680 | capped card age + `same_holder`, memory | `bust_out` |
| 5 | device/IP sharing (account takeover) | 10% | 4,680 | `Party_Has_Device` stamp + confinement window | `takeover_episodes` |
| 6 | i.i.d. baseline | 10% | 4,680 | **none, by design** | `fraud_mechanism` only |

The row counts are the two published figures multiplied out, not separate
measurements. **The mechanism is stamped in `data/corpus/diagnostics/`, NEVER on
the fact vertex** (§6).

### 5.1 Contagion (35%)

**Plant.** Merchant `M` is compromised over `[breach_start, breach_end]`. Every card
that transacts at `M` inside that window is **exposed**. A fraction convert 2–30
days later, and **they go bad at OTHER merchants**.

**What must be in the data for it to be present.** Nothing on the fact row. The
exposing transaction is an ordinary transaction and the conversion is an ordinary
transaction at an unrelated merchant. The signal exists **only** as the two-hop
topology, which is the point.

**What must be written for it to be recoverable.** `merchant_compromise_episodes`
gives the window; `card_exposure` gives one row per exposed card with
`exposing_transaction_id`, `exposing_unix_time`, `converted` and
`conversion_unix_time`. The exposed-but-not-converted rows are the **denominator**,
which is why the file is per-exposure rather than per-fraud, and it is what makes
`contagion_path_reach` computable at all.

**Gate — contagion strength must be GATED, not maximised.** Oracle: score 1 if this
card transacted at a merchant inside a compromise window strictly before this
transaction, else 0. That oracle's **test AUC-PR must be under 0.35 and its
precision at or under 0.02.** If a 2-hop reach solves the task, the model measures
the generator. This is the only gate in the file that constrains a mechanism from
above.

**What the generator does not owe.** The merchant-side fan-in is a **sampler**
problem, not a generator one: a Zipf top merchant at ~10% of 260k cards carries
millions of transactions, so `LastNeighborLoader`'s last-10 buffer spans seconds of
its stream and a breach cohort from 2–30 days earlier is long evicted — the path
exists in the data and is absent from every sampled batch. The generator's whole
obligation is `card_exposure`, which turns that into a measured ceiling
(`contagion_path_reach`) instead of an assumption. That query is standalone over
the diagnostics table and **never a hook inside the sampler**, because a sampler
that preferentially kept the breach cohort would be a sampler reading the label.

### 5.2 Rings (20%) — and the split is not a free parameter

**The ring mechanism must be SPLIT, not "phone + device + address" uniformly.**

`Party_Has_Phone_Hash` **is** on the ER match surface
(`gsql/identity/03_match_parties.gsql`), so a ring that shares a phone collapses
into **one** `Resolved_Entity` — which `schema.gsql:836-846` names as the failure
that *deletes the structure the model exists to detect*. A uniform ring definition
therefore destroys its own signal.

| flavour | share of rings | shares | ER outcome | reachable via |
|---|---|---|---|---|
| document | ~40% | phone, phone-hash, address, birthdate | **merged** into one `Resolved_Entity` | `same_entity` |
| infrastructure | ~60% | 1–2 devices, 1–3 IPs, often an address; **no** phone/name/DOB overlap | left as singletons | `shares_pii` |

Both relations then carry distinct structure and neither is redundant — which is the
whole reason two weight matrices are spent.

**What must be written.** Per-attachment stamps on every `Party_Has_*` edge (§2.2):
the **burst of attachments** is the ring signature, and a single shared stamp turns
it into a rename. `Card.opened_unix_time` inside the burst, because
`card_open_gap_seconds == 0` (two cards opened in the same second) is a TRUE
KNOWABLE ZERO and the ring signature, and must not be coded `-1`. The `rings`
diagnostic carries `ring_id`, `flavour`, `party_id`, the shared endpoints, and
`burst_start_unix` / `burst_end_unix`.

**Gates.**

| gate | value | why |
|---|---|---|
| `same_entity` vs `same_holder` disjointness | `\|same_entity \ same_holder\| / \|same_entity\| > 0.9` | a Party with no `Same_As` is still seeded into its own `Resolved_Entity` of size 1 (`schema.gsql:917`), so without a cross-party predicate every same-holder pair fires in both relations and `HeteroConv`'s `aggr="sum"` double-counts it |
| benign co-use (D-N6) | `P(ring member \| shares a device) < 0.05`, and the same per kind | if the only parties sharing phone+device+address are planted ring members, the **existence** of a `shares_pii` edge **is** the ring label, and no argument about onsets, degrees or multi-hots rescues it. `fraud_mechanism` labels only frauds, so it cannot produce this precision number — `benign_co_use_groups` can |
| endpoint degree | below the 1000-party hub cap | a device held by exactly two parties is a ring; the same device held by 200 is an internet cafe. `export_shares_pii.gsql` excludes 1000+ endpoints as hubs, so the entire discriminative range sits below that cap. The cap stays even though the generator caps degree far lower, so a future generator change fails loudly — and it is the **parameter** `pii_hub_party_limit` (default 1000), echoed back as `pii_hub_party_limit_used`, not a literal |
| unstamped `Same_As` | excluded count **reported**, not absorbed | `schema.gsql:1082-1086` records that skipping `stamp_same_as_provenance` returns "a full set of plausible-looking singletons with no error" |
| `Party_Has_Phone` sharing | pair count **reported** | measured at ~6 sharing events / average degree 1.001 in the old load. A relation empty for loader reasons looks identical to one the data says nothing about |

Ring sizes run to 12–150 members, which is why the identity relations are taken **in
full up to a hard cap** with truncations counted, not last-N: a cap of 10 makes the
sampled degree `min(true_degree, cap)` and the signal saturates exactly where it
matters most.

**Refused, permanently:** `Party.ring_id`, `household_id`, `is_mule`,
`true_identity_id`. A generator-known grouping stamped on a resident vertex hands
over the answer.

### 5.3 Card-testing (15%)

**Plant.** A burst of small probes, then a large hit — often **within the same
second**.

**What must be in the data.** Decline codes in `error` on the probes; small amounts
that sit **inside the legitimate mass** (~4.5% of all rows below $5.00, so a $1.00
probe is not a fraud flag by itself).

**What makes it recoverable without the label.** `row_card_decline_count_1h` — prior
declines on this card in `[t-3600, t)` — reads prior rows' `error`, **never** their
`is_fraud`. It is free off the same forward scan as the other counts, and it ships:
`card_row_temporal.gsql` emits it at `DEFAULT 0`, which is a **true knowable zero**
(zero prior declines in the last hour) and needs no sentinel.

**Two producer defects this mechanism collided with, both verified, and both now
FIXED in `gsql/aggregates/card_row_temporal.gsql`:**

- The shipped query computed `mean_amt = amt_sum / (gap_n + 1)`, where `amt_sum`
  accumulated over **all** prior rows while `gap_n` counted only rows with a
  **strictly positive** gap. Any same-second pair on a card made `gap_n` smaller
  than the true prior count, so the mean was inflated, the variance could go
  negative, and `z` silently fell back to `-1`. **That mattered more in r4, not
  less**: card-testing is a probe then a hit, often inside one second, so a
  probe-then-hit is exactly where `z` should be largest and exactly where
  `gap == 0` corrupted it. The r4 query counts priors on a separate `prior_n`
  counter, incremented once per emitted row unconditionally, so the amount moments
  no longer depend on the positive-gap count. The scan order is now the stream
  order as well — the heap is
  `HeapAccum<TxnPoint>(heap_capacity, ut ASC, eseq ASC)`, where the shipped
  `ut ASC` alone left the within-second order arbitrary on the ~half of the corpus
  that sits in a tied second (§3).
- `features_meta.py` guarded `row_amount_z` with `row_card_gap_seconds`, which is
  `-1` only on a card's **first** transaction, while the query emitted `-1`
  whenever `gap_n <= 1` — the first **two** rows, not the first three: `gap_n` is
  incremented **after** the emit and only for a strictly positive gap, so `z` was
  `-1` on rows 1 and 2 and only row 2 was left unguarded by
  `row_card_gap_seconds == -1`. It also emitted `-1` whenever prior amounts were
  identical. So on a card's second row a real-looking `z` of `-1.0` reached the
  model behind a guard that read as valid. The fix has shipped:
  `row_amount_z_valid` is written by the same line that assigns `z`, and
  `SENTINEL_GROUPS` now guards `row_amount_z` with that flag — the wrong
  sibling-column entry `("row_card_gap_seconds", ["row_amount_z"])` is deleted
  rather than supplemented.

**Gates.** `amount` alone must have single-column test AUC-PR **< 0.010**;
decline-code lift is **allowed at 1.4–1.6×** because it is real, and 20× is a
generator artefact.

### 5.4 Bust-out (10%)

**Plant.** A card is opened, sits unused or at low volume, then ramps to a terminal
spend and stops.

**Why it needs `opened_unix_time`.** `row_card_tenure_seconds` is measured from the
first **transaction**, so it cannot see "issued, then sat unused" — which is the
bust-out shape. That is the entire justification for the one new `Card` attribute in
r4.

**What must be written.** `opened_unix_time` drawn independently of `is_fraud` for
legitimate cards (§4.3); terminal amounts **inside the card's own category-mix 99th
percentile**, so the mechanism is a change in the card's behaviour rather than an
out-of-distribution amount; `bust_out` diagnostics.

**Gate.** D7.1: card age carrying more than ~5% of gain on the null-structure
regenerate means the column is reading the plan.

### 5.5 Device/IP sharing — account takeover (10%)

**Plant.** A party acquires a new `Device` or `IP`, then fraud follows within a
confinement window.

**The only per-row resolution available.** Device and IP hang off `Party`, so the
only observable is the `Party_Has_Device` / `Party_Has_IP` stamp plus a **14-day**
confinement window. Per-transaction device columns are refused
(`Payment_Transaction.device_key`, `Card_Used_Device`, `Transaction_From_Device`):
36M more edge objects, ~24% on the whole graph, for a 10% mechanism, and no
representable input in a model whose R-GCN node inputs are memory vectors.

**Measurability is an open item, to be decided by measurement.** Compute
`P(fraud | this party acquired a new Device strictly within 14 days before this
transaction) / P(fraud)` over warm-up + train. **If the lift is under 2× the arm is
unmeasurable**, and the choice is between the refused per-transaction columns and
reallocating the 10% to contagion. Do not decide this by argument; the measurement
costs one query.

**Refused, and this arm is the excuse someone will use:** `Device.blocked_unix_time`,
`IP.blocked_unix_time`, `Device.is_fraud_device`. A blocklist entry is written
**after** fraud is confirmed, so the flag is a function of the label and will look
like your best feature. If a real block timestamp ever arrives, every read must be
gated on `blocked_unix_time > 0 AND < seed.unix_time`, and it still may not enter
`endpoint_party_degree_at_onset`.

### 5.6 The i.i.d. baseline (10%) — do not touch it

**These 4,680 rows are a simple random sample from the COMPLETED stream. Nothing is
re-drawn: not amount, not merchant, not time, not category, not `error`, not
`use_chip`.**

**Their job is to be undetectable.** They are the irreducible-error floor that caps
achievable recall, and that is the whole reason they exist. Making them "a bit
detectable" so the headline number looks better is refused, permanently, and it is
the change with the best cost-to-plausibility ratio in this entire file — it costs
one line and it destroys the only unbiased read on the ceiling.

**They are NOT D7.1.** A 10% i.i.d. subset inside a corpus whose other 90% is
structure-correlated measures recall on unstructured rows; it says nothing about
pipeline leakage. Claiming D7's name for it would retire the actual control
silently, which is worse than not having it.

---

## 6. The diagnostics directory

`data/corpus/diagnostics/`, keyed on `transaction_id` or an entity id. **Never
loaded, never in the DDL, never named by any loading job.**

| file | columns |
|---|---|
| `fraud_mechanism` | `transaction_id`, `mechanism`, `episode_id`, `days_since_exposure`. **Exactly one row per fraud** |
| `merchant_compromise_episodes` | `episode_id`, `merchant_id`, `breach_start_unix`, `breach_end_unix`, `exposed_card_count`, `converted_card_count` |
| `card_exposure` | `episode_id`, `card_number`, `exposing_transaction_id`, `exposing_unix_time`, `converted`, `conversion_unix_time` |
| `rings` | `ring_id`, `flavour` (document / infrastructure), `party_id`, shared endpoints, `burst_start_unix`, `burst_end_unix` |
| `card_testing_episodes` | per §5.3 |
| `bust_out` | per §5.4 |
| `takeover_episodes` | per §5.5 |
| `benign_co_use_groups` | household / office / shared-landline groups, for D-N6's precision number |
| `label_latency` | `transaction_id`, `label_available_unix_time`, `label_resolution_status` — the retired DDL block, relocated |

`label_latency` is where the dormant two-column label block went. It was deleted
from the DDL rather than activated, on three independent grounds: **D0** already
says chargeback lag is a train-time realism issue rather than a leak (test rows are
strictly later and the model reads no label at inference); at a 90-day p50 a
label-pending tail removes ~3 of 10 train months of loss from a corpus with ~46,800
positives total; and as specified, `label_available_unix_time > 0` **is** `is_fraud`
bit for bit, while `label_resolution_status = "confirmed_fraud"` names the label in
a string. r3's protection was never discipline — it was that nothing wrote them.

### 6.1 Three enforcement layers, none of them discipline

`fraud_mechanism` is the **most attractive and most destructive** column in the
corpus, so the enforcement is structural:

1. **It is not in the artifact the trainer opens.** `data/corpus/stream/` and
   `data/corpus/diagnostics/` are written by different functions, and the stream
   loader has **no code path** that reads the diagnostics directory.
2. **The stream loader asserts `set(parquet.columns) == STREAM_COLUMNS` exactly**
   and raises on any unexpected column (§8).
3. **The diagnostics are not in the DDL**, so no GSQL query can read them and no
   export can project them. Adding one requires a schema change, and in this repo a
   schema change is drop-and-recreate.

A naming convention (`diag_*`) is a comment. A column on the fact table is one
`features_meta.py` edit away from being a feature, and the fact table is the one
object every consumer reads.

### 6.2 The sentinel correction

**These files are fraud-only, one row per fraud, so the domain of `mechanism` is
`0..5` and there is no "not fraud" value.** The assertable invariant is
`row_count(fraud_mechanism) == count(is_fraud == 1)`.

The rejected alternative was `INT DEFAULT -1` with "`-1` = not a planted fraud (the
correct value on every legitimate row **and** on the i.i.d. baseline arm)". That
makes the ~4,680 i.i.d. frauds indistinguishable from ~36M legitimate rows —
exactly the failure the column exists to fix, since the i.i.d. arm's recall is the
floor every other mechanism is measured against.

Same correction for a contagion source id: use a **nullable/absent** column in a
fraud-only file rather than `""` meaning two things, so `contagion_path_reach` can
compute its own denominator.

### 6.3 The reporting rule that comes with it

Per-mechanism recall is **load-bearing for the report** and is also a selection
surface. **Read mechanism-stratified and sub-window numbers on `val` for any
architecture choice. Report the test numbers once, together, after selection is
closed.** Reading per-mechanism recall on TEST and then choosing an architecture
from it is selection contamination (leak rule 5). Record `test_pass_count == 1` in
`run_manifest.json`.

---

## 7. What the generator must deliberately NOT do

Ten items, each with its gate. Two of them carry the emphasis.

| # | must not | gate |
|---|---|---|
| 1 | stamp all of a party's `Party_Has_*` edges with one value | §2.2: distinct stamps > 1 for ≥60% of parties with ≥2 edges of a type; all-identical fraction reported |
| 2 | make PII co-use a ring indicator | plant households / offices / shared landlines at a declared rate; `P(ring \| shares device) < 0.05`, and the same per kind |
| 3 | **truncate a fraud card's history at its last fraud** | **~25% of fraud cards must keep transacting legitimately afterwards** |
| 4 | draw `error`, `use_chip`, `amount` or `opened_unix_time` conditional on `is_fraud` | within each category, two-sample KS between fraud and non-fraud log-amount **< 0.20**; single-column test AUC-PR of `amount` alone **< 0.010**; the fraud amount distribution's 1st and 99th percentiles both strictly inside the non-fraud percentiles for the same category; no level of any categorical with `P(fraud\|level) > 0.10` unless that level is also carried by ≥100× as many legitimate rows. Decline-code lift **allowed** at 1.4–1.6× |
| 5 | place fraud amounts outside the legitimate mass | **~4.5% of ALL rows** below $5.00; bust-out terminal amounts inside the card's own category-mix 99th percentile |
| 6 | **re-draw anything for the i.i.d. arm** | those 4,680 rows are a simple random sample from the completed stream — no re-drawing of amount, merchant, time, category, `error` or `use_chip` |
| 7 | compute the row-temporal block from the full timeline | it comes from the **same forward scan** that plants the mechanisms; `gsql/aggregates/card_row_temporal.gsql` is the **reconciliation reference** — it is written, it emits the same 11 columns in the same order, and the generator's scan is checked against it on a sampled slice with **the sample size recorded** |
| 8 | emit `is_fraud`-derived quantities anywhere except `data/corpus/diagnostics/` | §6's three layers |
| 9 | default `event_seq` or `unix_time` to 0 | `min(event_seq) == 1`; `count(unix_time == 0) == 0` |
| 10 | exceed `card_row_temporal`'s `heap_capacity` silently | record the busiest card's transaction count in the manifest and read the parameter from it; `cards_truncated_MUST_BE_ZERO` |

**Item 3 deserves the emphasis: truncating a fraud card's history at its last fraud
is survivorship leakage, and it is the single most effective way to fake a good
result.** If a card's last row is always its fraud, then "is this the card's last
observed transaction" is the label, and every recency feature in the row-temporal
block becomes a partial label proxy at once — including
`row_card_gap_seconds`, which carries part of the project's only measured gain.
The gate is a positive obligation, not an absence: ~25% of fraud cards keep
transacting legitimately after their fraud. This also interacts with an entity-level
refusal — `Card.ever_fraud` / `Card.fraud_count` / `Party.is_fraud` /
`Resolved_Entity.fraud_count` are refused partly because an entity-level flag would
undo the 25%-continue rule by telling every row on that card, including the ones
**before** the fraud, that the card was ever fraudulent.

**Item 6 deserves the emphasis for the opposite reason: the i.i.d. arm's job is to
be undetectable, and it is the irreducible-error floor.** See §5.6. Any re-draw
raises the headline number by moving the floor, which is the one number the
headline is supposed to be measured against.

Item 10's framing is demoted from one lens's version: the failure is **not** silent.
`card_row_temporal.gsql` uses `HeapAccum<TxnPoint>(heap_capacity, ut ASC, eseq ASC)`,
which keeps the smallest on overflow, so truncation drops trailing rows and the
row-count reconciliation catches it loudly — and the query prints
`cards_truncated_MUST_BE_ZERO` besides. It is a tunable parameter with a loud gate,
not a structural blocker.

Item 4's `opened_unix_time` clause is the one place a KS gate is not enough on its
own: an issuance date that is independent of `is_fraud` per card can still be
dependent through the reissue mix, which is why §4.3 fixes the mix (14 routine / 4
fraud-driven) and D7.1 gates the outcome.

---

## 8. The stream parquet contract

`data/corpus/stream/`. **The loader asserts `set(parquet.columns) == STREAM_COLUMNS`
for EXACT set equality and raises on any unexpected column.**

| group | columns |
|---|---|
| keys / ordering | `transaction_id`, `card_number`, `merchant_id`, `event_seq`, `unix_time` (**int64**), `split_id` |
| label | `is_fraud` |
| fact features | `amount`, `use_chip`, `error`, `is_online` |
| pair feature | `pair_home_distance_km` (`-1` = no coordinates, online merchant) |
| row-temporal, 11 | `row_card_gap_seconds`, `row_pair_gap_seconds`, `row_card_txn_count_1h`, `row_card_txn_count_24h`, `row_card_amount_24h`, `row_card_tenure_seconds`, `row_card_gap_ratio`, `row_amount_z`, `row_pair_txn_count`, `row_amount_z_valid`, `row_card_decline_count_1h` |
| provenance | `row_block_written` (BOOL) |

24 columns. `transaction_id` is the export rename of the vertex's `id`
(`features_meta.py:66` already declares `FACT_ID = "transaction_id"`).

**The row-temporal block is WIRED, not merely pre-registered.**
`gsql/aggregates/card_row_temporal.gsql` emits all 11;
`src/tfgnn/tigergraph/temporal.py`'s `FEATURE_COLUMNS` is 11 **in the query's emit
order** (it was 9, and silently dropped the two additions, which is the failure the
order comment now guards); `features_meta.py`'s `TEMPORAL_FEATURES` is 11 and its
`SENTINEL_GROUPS` guards `row_amount_z` with `row_amount_z_valid`; and
`scripts/smoke_stage1_offline.py`'s temporal fixture carries both new columns. What
is still unbuilt on this path is the generator's own forward scan, not the block's
registration.

**`unix_time` must be int64.** `TGNMemory` keeps `last_update` as a **Long** buffer
and index-puts into it, so an int32 source raises "Index put requires the source
and destination dtypes match" from inside PyG — and the existing dtype guard rejects
only *floating* dtypes, so int32 passes the tripwire and fails deeper, in the
confusing place the comment exists to avoid.

**`is_fraud` rides with the features, and that is unavoidable** — it is the
supervision. It is also why the file boundary is **not** the protection. The actual
protection is the `raw_msg` allowlist (D5-R2): hash the **ordered** message-column
list at model construction and compare against a frozen constant, then separately
assert that its intersection with `{is_fraud, event_seq, unix_time, split_id}` and
with every diagnostics column is empty. This is required because
`FORBIDDEN_AS_FEATURES` (`features_meta.py:547`) **omits `is_fraud`** — `LABEL` is a
separate constant at `features_meta.py:72` — and is never intersected with
`stream.MESSAGE_COLUMNS`; its only reader is `features_meta.py:751`'s intersection
with `ALL_FEATURE_COLUMNS`, which r4 deletes. **Growing `FORBIDDEN_AS_FEATURES` is
inert without a new reader**, and that reader is this assertion.

### 8.1 Why an allowlist and not a deny list

**An allowlist is the only version that catches a column nobody anticipated. A deny
list catches only the ones already regretted.** The maintainer already conceded
this in code: `features_meta.py:552-558` keeps listing `home_lat` / `home_lon`
"so a future edit that reintroduces them cannot make them features by accident" —
which works for coordinates because someone was burned by coordinates, and does
nothing for the next column.

The failure mode an allowlist closes is specific and cheap to reach: a generator
change adds `diag_days_since_exposure` to the stream frame for debugging, nobody
removes it, the scaler picks it up because it is numeric and non-constant, and the
run reports an excellent number. With exact set equality that run does not start.

### 8.2 Sentinel discipline inside the row block

**`-1` = UNDEFINED. `0` = a TRUE KNOWABLE ZERO. Applied uniformly, with no
exceptions inside the family.**

`row_block_written` exists because the family needs `-1` to mean UNDEFINED — a gap
that does not exist on a first transaction — and therefore **cannot also** use `-1`
to mean "not computed". One block-level detectability bit resolves the collision
that the current contract papers over by testing both against the same value.
Gate: `count(row_block_written == FALSE) == 0`. It belongs in
`FORBIDDEN_AS_FEATURES` alongside `build_id`.

The specific rejected variant: `row_card_amount_24h` with a `0` default while its
siblings got `-1`. That collapses "not written" with the true zero on a first
transaction. Every member of the block uses `-1` for undefined and writes true
zeros explicitly.

---

## 9. `manifest.json`

One file, at `data/corpus/manifest.json`. It is the second half of "seeded": a seed
with no parameter record reproduces a corpus nobody can interpret.

| key group | contents |
|---|---|
| provenance | generator commit, seed, wall clock, `structure_correlated_fraud` (true/false), which writer produced `static_relations/` |
| scale | realized transaction count (gate: within 0.5% of 36M), party count, card count, merchant count, realized fraud count and rate |
| merchants | fitted `s`, `H(s, 25000)`, `p(rank 1)`, realized top-merchant card reach (gate `[8%,12%]`), realized `top_merchant_txn_share` (gate `< 0.15`) |
| categories | the 24 levels, per-category log-normal (median, sigma), per-pair repeat rates, **realized first-visit share** |
| splits | four UTC boundaries, the per-split row histogram (compared for **exact** equality), the 18 monthly fraud-prevalence values, the seasonality multiplier curve |
| mechanisms | the six shares, realized per-mechanism row counts, the contagion oracle's test AUC-PR and precision, the ring document/infrastructure split, the benign co-use rate |
| one-hot widths | the declared `use_chip`, `error` and category enums, fixing `K_chip`, `K_err`, `K_mcc` — asserted in `features_meta.py`, never discovered from strings at load time |
| stamps | the `Party_Has_*` distinct-stamp fractions per type, and the all-identical fraction |
| thresholds | `pii_low_connections_limit`, `pii_high_connections_limit` and the 1000-party hub cap — **three** thresholds, each set from a **warm-up-window** degree measurement rather than from corpus-final degrees, with all three degree distributions recorded |
| producer parameters | `card_row_temporal`'s `heap_capacity` and the busiest card's transaction count; the row-temporal reconciliation sample size |

The threshold entry is a declared residual, not bookkeeping.
`gsql/identity/03_match_parties.gsql` declares **two** corpus-final degree
thresholds, not one: `pii_low_connections_limit = 100` at `:224` decides which PII
vertices may PROPOSE a pair (blocking; used at `:292`), and
`pii_high_connections_limit = 25000` at `:225` decides which may score — the division
is stated verbatim in its header at `:174-175`. The `25000` default was set against a
~8,000-party corpus, so at 200,000 parties it changes meaning under exactly the scale
change r4 makes. Together with `export_graph_edges.gsql`'s hub exclusion, all three
are **corpus-final degree statistics**, so a pair admitted (or hub-excluded) by a
degree it only reaches in month 14 is future-dependent admission at rank 100. Setting
all three from the warm-up window and recording all three distributions is the
mitigation; the residual is reported rather than hidden, and it is the largest
declared residual in r4.

---

## 10. Gate index

Every gate in this file, in one place. A corpus that fails any of them is not a
corpus this project reports from.

The fourth column names the **implementing query where one exists**. The
in-database half is written and statically validated; the generator-side half is
not, because the generator is not written. Nothing in either column has run against
a live TigerGraph instance.

| gate | value | §| implemented by |
|---|---|---|---|
| per-attachment stamps | distinct stamps > 1 for ≥60% of parties with ≥2 edges of a type | 2.2 | `gsql/validate/assert_edge_stamp.gsql` — `per_attachment_stamps_share_below_60pct_MUST_BE_ZERO`, `party_has_stamp_zero_MUST_BE_ZERO` |
| id ↔ rank | `id == 't%09d' % event_seq`, every row | 3 | `gsql/validate/assert_cardinality.gsql` — `id_rank_mismatch_MUST_BE_ZERO` |
| dense rank | `min(event_seq) == 1`, `max == N`, `sum == n(n+1)/2` | 3 | `assert_cardinality.gsql` — `zero_event_seq_MUST_BE_ZERO`, `max_event_seq_MUST_EQUAL_transaction_count`, `sum_gap_MUST_BE_ZERO` |
| day-bucket monotonicity | `max(event_seq of day d) < min(event_seq of day d+1)`, 549 buckets | 3 | `gsql/validate/assert_day_bucket_order.gsql` — `day_bucket_inversions_MUST_BE_ZERO`, `empty_corpus_MUST_BE_ZERO` |
| no zero stamps | `count(unix_time == 0) == 0` | 7 | `assert_day_bucket_order.gsql` — `transactions_at_zero_unix_time_MUST_BE_ZERO` |
| label domain | `count(is_fraud < 0) == 0` | 1.1 | `assert_cardinality.gsql` — `transactions_at_unset_label_MUST_BE_ZERO` |
| amount domain | `min(amount) > 0` | 1.1 | `assert_cardinality.gsql` — `transactions_at_nonpositive_amount_MUST_BE_ZERO` |
| split domain | `split_id NOT IN (0,1,2,3)` is empty; `count(split_id == 3) > 0`; four disjoint calendar-ordered intervals | 4.5 | `assert_cardinality.gsql` — `transactions_at_unset_split_MUST_BE_ZERO`, `split_id_outside_0_1_2_3_MUST_BE_ZERO`, `warmup_split_empty_MUST_BE_ZERO`, `split_interval_overlaps_MUST_BE_ZERO` |
| split histogram | **exact** equality with the manifest | 4.5 | half: `assert_cardinality.gsql` prints `rows_per_split` and the four per-split counts. The comparison needs the manifest, so it lands with the generator |
| corpus size | realized total within 0.5% of 36M | 4.4 | generator — not written |
| top-merchant reach | in `[8%, 12%]` | 4.1 | generator — not written |
| top-merchant volume | `top_merchant_txn_share < 0.15` | 4.1 | generator — not written |
| one category per merchant | zero merchants whose transactions carry more than one distinct category | 1.1 | generator — true by construction once it writes category from one array; not written |
| contagion strength | oracle test AUC-PR **< 0.35**, precision **≤ 0.02** | 5.1 | generator + `diagnostics/card_exposure` — not written |
| ring/PII precision | `P(ring member \| shares a device) < 0.05`, per kind | 5.2 | generator + `diagnostics/benign_co_use_groups` — not written |
| relation disjointness | `\|same_entity \ same_holder\| / \|same_entity\| > 0.9` | 5.2 | `gsql/export/export_same_entity.gsql` — `same_entity_overlaps_same_holder_MUST_BE_ZERO`, counted on the **emitted** pairs |
| amount is not the label | KS < 0.20 per category; single-column AUC-PR of `amount` < 0.010; fraud p1/p99 strictly inside non-fraud | 7 | generator — not written |
| categorical is not the label | no level with `P(fraud\|level) > 0.10` unless carried by ≥100× as many legitimate rows; decline lift 1.4–1.6× | 7 | generator — not written |
| small-amount mass | ~4.5% of all rows below $5.00 | 7 | generator — not written |
| survivorship | ~25% of fraud cards transact legitimately after their fraud | 7 | generator — not written |
| row block written | `count(row_block_written == FALSE) == 0` | 8.2 | the stream builder — not written |
| stream columns | `set(parquet.columns) == STREAM_COLUMNS`, exact | 8 | the stream loader — not written |
| heap capacity | `cards_truncated_MUST_BE_ZERO` | 7 | `gsql/aggregates/card_row_temporal.gsql` |
| mechanism coverage | `row_count(fraud_mechanism) == count(is_fraud == 1)` | 6.2 | generator diagnostics — not written |
| null-structure pairing | a run without a paired `structure_correlated_fraud = FALSE` run reports nothing | 0 | the run harness — not written. `gsql/validate/permutation_control.gsql` is **D7.2**, a different control: a degree-preserving rewire of the three static Card↔Card relations, read on VAL and never on test |

Two gates are **reported, not thresholded**, and that is deliberate: the excluded
unstamped-`Same_As` count and the `Party_Has_Phone` sharing-pair count. A relation
that is empty for loader reasons looks identical to one the data says nothing
about, and a threshold on either would convert a diagnosis into a pass. Both
already have their reporter: `export_same_entity.gsql` prints
`same_as_edges_unstamped_excluded` (with `05_unify_parties.gsql` printing
`same_as_edges_unstamped_MUST_BE_ZERO` upstream), and `export_shares_pii.gsql`
prints `rows_by_pii_kind` and `party_endpoint_pairs_scanned_by_pii_kind`, so the
phone kind's pair count is separable from the others.
