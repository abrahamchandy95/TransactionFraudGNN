# Schema r4 — working spec

> **SUPERSEDED AS A RECORD. This is a design INPUT, preserved as written.**
> The published documents are the authority:
> [`SCHEMA_R4.md`](SCHEMA_R4.md), [`DECISIONS.md`](DECISIONS.md),
> [`DECISIONS_LEAK_CONTROL.md`](DECISIONS_LEAK_CONTROL.md),
> [`GENERATOR.md`](GENERATOR.md), [`ARCHITECTURE.md`](ARCHITECTURE.md).
>
> A fact-check against the live repository after this file was synthesized found
> five errors in it. They are corrected in the published docs and **left standing
> here**, because editing a synthesis artifact after the fact makes it stop being
> evidence of what was actually decided and when:
>
> 1. The Card / Merchant / Party DDL snippets (§2.1, §2.3, §3) declare
>    `first_seen_event_seq UINT DEFAULT 0`. r3 declares no default, and `0` is the
>    exact value §9.2 forbids. See `SCHEMA_R4.md` §2.1.
> 2. "Mean 2.53 locations per merchant" (§2.3, §10) is stated as fact. It is an r4
>    design target; the only measurement is 0.62. See `GENERATOR.md` §4.1.
> 3. D-N4 (§8.3) names only `pii_low_connections_limit`. There are two
>    corpus-final ER degree thresholds; `pii_high_connections_limit = 25000` is
>    the one r4's 200,000 parties actually move. See `DECISIONS_LEAK_CONTROL.md`
>    D-N4.
> 4. §9.5 / §4.1 put top-merchant reach at ~26,500 cards. Recomputed at the fitted
>    `s = 0.52`: **25,009** cards, `C(25009,2) ≈ 3.13e8`.
> 5. The tie arithmetic (§9.2) is a **lower bound**, exact only for a homogeneous
>    Poisson process, which this corpus's own seasonality contract rejects.

**Status: internal working spec.** Input for the real docs (`schema.gsql` r4 header,
`DECISIONS_LEAK_CONTROL.md` r4, `README.md`, generator README). Not itself the
record. Every paragraph here is either a DECISION, a RETIREMENT WITH ITS REASON,
or an UNRESOLVED item with the evidence that would settle it. Nothing is a
suggestion.

Reconciled from five lenses (message-passing, tgn-memory, fact-vertex,
leak-control, generator-and-load) and five adversarial refutations. Where a
refuter said FATAL the item is dropped unless two independent lenses proposed it
and the refutation is answerable — those cases are kept and carry the objection
and the answer inline, marked **[CONTESTED / KEPT]**. Items refuted as SERIOUS
are kept only with a named mitigation, marked **[MITIGATED]**. Where lenses
contradicted each other the contradiction is stated and one side is picked,
marked **[PICKED]**.

Path convention: every path in this file is relative to the project root. No
absolute paths.

---

## 0. The one-paragraph answer to "do we need more attributes on Payment_Transaction?"

**No. r4 adds zero attributes to `Payment_Transaction`. It removes five, retypes
one, and moves everything else off the vertex.** The vertex was shaped by one
dead requirement — carry enough keys to be column-joined to five dimension
tables in pandas — and the pivot retires that requirement, not enlarges it.
Every attractive addition the lenses proposed fails in one of four ways: it
re-encodes a column that already ships (`use_chip_code`, `error_code`,
`entry_mode` — the one-hot *width* contract belongs in `src/tfgnn/features_meta.py`,
not in a 36M-row schema migration); it is a **per-row derived feature**, which
in this repo has never been a schema attribute at all (the nine row-temporal
features that carry the project's entire measured gain, +0.3482, exist only as
`gsql/aggregates/card_row_temporal.gsql` output and stream columns — so
"deliberately NOT in the DDL" is the status quo, not a decision); it is a
**decomposition of the label** (`fraud_mechanism`, `mechanism_group_id`,
`contagion_source_merchant_id`, `label_available_unix_time`), which must be
physically unreachable rather than merely unlisted; or it is **the issuer's own
response to the event being scored** (`auth_response`, the `*_match`/`*_passed`
verification bits), which does not exist at decision time and in a generated
corpus is drawn from the mechanism. The two genuine corrections on the vertex
are a missing DEFAULT on `is_fraud` — the exact failure class that forced
`split_id` from UINT to `INT DEFAULT -1`, left in place on the supervision
target itself — and the deletion of `mer_cat`, `transaction_time`,
`causal_fold` and the dormant two-column label block. The real r4 work is not on
the fact vertex at all: it is (a) deleting ~50 build-scoped attributes from
`Card` and `Merchant`, (b) requiring **per-attachment** timestamps on the PII
edges, which the r3 loader did not provide and which is the single premise the
whole static-relation design rests on, and (c) fixing three code-level defects —
rank-versus-seconds inside PyG's `_compute_msg`, the `raw`-argument coupling that
feeds the head vector into memory, and the absence of any batch-to-batch
ordering check.

---

## 1. `Payment_Transaction` — full r4 attribute list

`ADD VERTEX Payment_Transaction(...) WITH STATS="OUTDEGREE_BY_EDGETYPE",
PRIMARY_ID_AS_ATTRIBUTE="true"` — vertex form KEPT (see the refusal of the
vertex-to-edge migration in §10).

| Verdict | Attribute | r4 GSQL declaration | Consuming model layer |
|---|---|---|---|
| KEEP | `id` | `PRIMARY_ID id STRING` | join key only (`FACT_ID`). **r4 rule: the id is DERIVED FROM the rank**, `'t%09d' % event_seq`, so `(unix_time, id)` reproduces `event_seq` by construction |
| KEEP | `card_number` | `card_number STRING DEFAULT ""` | join key / `NodeSpace.card` index |
| KEEP | `merchant_id` | `merchant_id STRING DEFAULT ""` | join key / `NodeSpace.merchant` index |
| KEEP | `unix_time` | `unix_time UINT` | **PROMOTED**: the time encoder, as a delta in seconds. Exported to the stream as **int64** (§7) |
| KEEP | `event_seq` | `event_seq UINT` | ordering only: sort key, batch boundaries, GSQL cutoffs, `assert_ordered`. Never a feature |
| KEEP (domain widened) | `split_id` | `split_id INT DEFAULT -1` | gate only. Domain `{0 train, 1 val, 2 test, 3 warm-up}` |
| KEEP | `amount` | `amount DOUBLE` | head row feature (signed-log) and `raw_msg` |
| **RETYPE** | `is_fraud` | `is_fraud INT DEFAULT -1` | BCE loss only |
| KEEP | `use_chip` | `use_chip STRING` | head row feature + `raw_msg`, one-hot at a width declared in the generator manifest and asserted in `features_meta.py` |
| KEEP | `error` | `error STRING DEFAULT ""` | head row feature + `raw_msg` (one-hot + a `has_error` bit) |
| KEEP | `is_online` | `is_online BOOL DEFAULT "false"` | head row feature + `raw_msg` |
| **DELETE** | `transaction_time` | — | vestigial: a `DATETIME` rendering of `unix_time`, read by nothing, 144–288 MB at 36M rows. Format at report time |
| **DELETE** | `mer_cat` | — | a join key to a dimension table that no longer exists. Category is a **merchant** property; it reaches the head via `Merchant.mercat_code` joined at export. This is the repo's own coordinates rule applied consistently: `card_number`/`merchant_id` stay because they are derivable from nothing; a category is derivable from `merchant_id` |
| **DELETE** | `causal_fold` | — | its whole domain is the forward-chaining fold geometry. Retires `FOLD_SOURCE_CAUSAL` in `src/tfgnn/tigergraph/plan.py`, the fold `MapAccum`s in `gsql/prepare/derive_build_plan.gsql`, the `causal_fold` entry in `FACT_ORDERING`, and `assert_cardinality.gsql`'s three-clause cross-consistency check |
| **DELETE (retire with reason)** | `label_resolution_status`, `label_available_unix_time` | — | see §8 D-L1. Retired, not activated |

**Zero ADDs.** Two lenses wanted `fraud_mechanism` here and one wanted
`label_available_unix_time` written; both are refused in §10 with their
enforcement replacement in §9.

### 1.1 `is_fraud INT DEFAULT -1` — the one retype

`gsql/schema/schema.gsql:434` declares `is_fraud INT,` with no DEFAULT, so GSQL's
implicit default is `0` = NOT FRAUD, and `assert_cardinality`'s domain check
(`0 or 1`) passes a defaulted row. Pre-pivot the label reached XGBoost through an
assembled matrix with its own row reconciliation; post-pivot it is the model's
only supervision at 0.13% prevalence, so a few thousand silently-defaulted rows
move the loss. New gate: `count(is_fraud < 0) == 0`.

`amount` keeps **no** DEFAULT. Two lenses proposed `DOUBLE DEFAULT -1`;
refuted, and the refutation is not answerable: `features_meta.py:479-482` records
that `-1.0` is a legal REFUND amount and is the stated reason `SENTINEL_GROUPS`
exists, and the same proposal prescribes `log1p` at export, which is undefined
at `-1`. Detectability is supplied instead by the generator gate
`min(amount) > 0` plus the stream's `row_block_written` column (§9.4). The day
refunds are modelled, `is_refund` is added in the same commit and the gate moves.

### 1.2 `split_id` domain `{0,1,2,3}` — **[MITIGATED]**

The brief decides warm-up = 3. One refuter argued for a negative code because
`3` sorts above `test` and every surviving `split_id > k` / `< k` idiom silently
changes meaning. The brief's value stands; the objection is real and the
mitigation is named and mandatory:

1. `assert_cardinality.gsql:152` widens from `split_id < 0 OR split_id > 2` to a
   **set-membership** test, `split_id NOT IN (0,1,2,3)`. Not `> 3`.
2. Every ordered comparison on `split_id` in surviving code is rewritten to set
   membership. Known sites: `src/tfgnn/tigergraph/plan.py` (raises on ids outside
   `(0,1,2)`, and iterates `(0,1,2)` in two places), `src/tfgnn/tigergraph/preflight.py`,
   `src/baseline/split.py`, `src/tfgnn/stage4/stream.py` (filters `== 0/1/2`,
   which today would drop all ~6M warm-up rows with no error),
   `features_meta.py` `SPLIT_IDS` (gains `"warmup": 3`).
3. The trainer selects loss rows as `split_id == 0`, **never** as "not val and
   not test".
4. Python-side assertion, because that is where the failure lives: **no row with
   `split_id == 3` may appear in any loss reduction**, and
   `count(split_id == 3) > 0` (an empty warm-up means the memory-reset semantics
   were never exercised).
5. Split boundaries are asserted as four pairwise-disjoint, calendar-ordered
   `[min(unix_time), max(unix_time)]` intervals — warm-up < train < val < test —
   rather than by trusting the integers to sort. This is the check `causal_fold`
   used to provide by redundancy.

There is **no `split_id == 4` label-pending tail.** One lens proposed it; refuted
and dropped — see §8 D-L1.

### 1.3 What is NOT on the vertex, and where it lives instead

| Wanted | Lives in | Why not the vertex |
|---|---|---|
| the 11 row-temporal features | stream parquet (`data/corpus/stream/`), produced by the generator's forward scan, reconciled against `card_row_temporal.gsql` on a sample | the nine existing ones were never schema attributes; a GSQL `DEFAULT` on a parquet column is meaningless |
| `fraud_mechanism`, `mechanism_group_id`, `contagion_source_merchant_id`, per-mechanism episode ids, breach windows, label lag | `data/corpus/diagnostics/` parquet, keyed on `transaction_id`, never named by any loading job | a column on the fact table is one `features_meta.py` edit from being a feature, and the fact table is the one object every consumer reads |
| `device_key` / `ip_key` per event | nothing — refused (§10) | `Party_Has_Device`/`Party_Has_IP` already carry `edge_unix_time`/`edge_event_seq` |
| merchant category | `Merchant.mercat_code` | derivable from `merchant_id` |
| card/merchant account age | `Card.opened_unix_time`, `Merchant.first_seen_unix_time`, consumed as capped deltas | a delta, not a stamp |

---

## 2. `Card` and `Merchant` — full r4 attribute list

The r3 build-output block is ~26 attributes on each and **all of it dies**. Two
independent reasons, either sufficient: (1) the R-GCN's node input is the TGN
memory vector, so neither vertex has a feature role left; (2) with the six
forward-chaining builds gone there is no cutoff to recompute any of them under,
so their only obtainable value is the whole-corpus one — a corpus-wide entity
aggregate stamped on every one of that entity's transactions, the exact shape
that got `Card.max_travel_velocity_kmh` deleted. A `DEFAULT -1` column with no
writer is worse than absent: `-1` correlates with "appears later in time", so a
future query that fills it corpus-wide creates a calendar proxy in one commit.

### 2.1 `Card` (r4)

```
ADD VERTEX Card(
    PRIMARY_ID card_number STRING,     /* 'c%09d' */
    first_seen_unix_time  UINT DEFAULT 0,
    first_seen_event_seq  UINT DEFAULT 0,
    opened_unix_time      INT  DEFAULT -1    /* NEW */
) WITH STATS="OUTDEGREE_BY_EDGETYPE", PRIMARY_ID_AS_ATTRIBUTE="true";
```

DELETED, explicitly, each with its reason class:

| Deleted | Reason |
|---|---|
| `pagerank`, `c_id`, `c_size`, `cc_degree`, `louvain_id`, `louvain_size`, `core_number` | per-build snapshot outputs; no builds; measured degenerate (16 community columns constant); as a node feature each encodes *which snapshot served the row* |
| `fastrp` | a graph embedding computed on `Card_Card`, measured 92% dense with 628 of 629 components isolated pairs |
| `nbr_pagerank_mean/max`, `nbr_c_size_mean/max`, `nbr_txn_count_mean/max` | `schema.gsql:242` concedes it: "a 1-hop mean is one GNN layer with weights fixed at 1/degree". Feeding it as a node input to a GNN double-counts layer 1 and makes any layer-count ablation uninterpretable |
| `txn_count`, `total_amount`, `max_txn_amount`, `min_txn_amount`, `avg_txn_amount`, `max_amount_in_interval`, `max_txn_count_in_interval` | per-entity aggregates with no cutoff left to scope them: unscoped, `avg_txn_amount` averages the card's whole lifetime *including the scored row* — leak rule 2, the `Merchant.fraud_proximity` argument verbatim. Causal replacements are per-row and already exist |
| `distinct_merchant_count`, `repeated_merchant_count` | same argument |
| `re_id` | derived from `getvid`, not stable across reloads; ER membership reaches the model as a relation, not as an id |
| `build_id`, `seen` | purely per-build; no builds |
| `max_travel_velocity_kmh`, `impossible_travel_count` | already deleted in r3; stay deleted (§10) |

`gsql/lifecycle/reset_build.gsql` is DELETED with the builds, and with it
`schema.gsql`'s "EVERY BUILD-SCOPED ATTRIBUTE MUST BE ADDED TO reset_build IN THE
SAME COMMIT" maintenance rule. Because the deletion of build-scoped attributes is
total, nothing is orphaned — a *partial* deletion would leave columns frozen at
whatever the last build wrote, with nothing left to clear them. That is why §2 is
exhaustive rather than illustrative.

### 2.2 `Card.opened_unix_time` — **[CONTESTED / KEPT]**

Two independent lenses proposed a card-issuance stamp (`issued_unix_time`,
`opened_unix_time`). One refuter called the leak argument false as written, and
correctly: "a difference from now carries no calendar level" holds only when the
subtrahend is another event on the same stream. With a *static* subtrahend,
`t - const` is `t` up to a shift, so for a card present in more than one split
the age is monotone in calendar time — the `t_year` shape delivered by a
subtraction. The objection is answerable and the answer is a hard cap:

- Consumed **only** as `log1p(min(t - opened_unix_time, CAP))` with
  `CAP = 365 days`, plus a `defined` bit. Every card opened before the corpus
  starts saturates at the cap, so the column carries "opened before the window"
  versus "opened N days ago" and carries **no** calendar level within the corpus.
- Never emitted absolutely. Never in `raw_msg` (a slowly-varying card property
  replayed into memory on every event by `IdentityMessage`).
- `INT DEFAULT -1`, not `UINT DEFAULT 0`: the second refuter's own missingness
  option (`92% coverage with a -1 sentinel`) is unrepresentable in UINT, and with
  `0` as unknown the derived delta silently becomes ~1.8e9 seconds — a 57-year
  card age presented as data.
- It earns its place because it is the only covariate that **predates** the first
  transaction: `first_seen_*` is the first transaction, so its age is 0 at
  exactly the moment cold start needs a signal, and `row_card_tenure_seconds`
  cannot see "issued, then sat unused", which is the bust-out shape.
- Generator obligation and its own gate: issuance is drawn **independently of
  `is_fraud`** for legitimate cards; reissues run 14 points routine to 4 points
  fraud-driven, so a recently-opened card is 3.5× more likely to be a routine
  reissue; the D7.1 null-structure regenerate is the gate. If card age carries
  more than ~5% of gain on the null-structure corpus, the column is reading the
  plan and is deleted.

`Merchant.onboarded_unix_time` is **REFUSED** (one lens, refuted): no data behind
it, the breach mechanism hits *existing* merchants so onboarding age should not
separate the class, and merchant cold start is served by a capped
`t - Merchant.first_seen_unix_time` needing no new column.

### 2.3 `Merchant` (r4)

```
ADD VERTEX Merchant(
    PRIMARY_ID id STRING,
    first_seen_unix_time  UINT DEFAULT 0,
    first_seen_event_seq  UINT DEFAULT 0,
    mercat_code           INT  DEFAULT -1,   /* NEW: the declared-enum index */
    mer_cat               STRING DEFAULT ""  /* NEW: human-readable, 25k rows */
) WITH STATS="OUTDEGREE_BY_EDGETYPE", PRIMARY_ID_AS_ATTRIBUTE="true";
```

DELETED: the identical topology block (`pagerank`, `c_id`, `c_size`, `cc_degree`,
`louvain_id`, `louvain_size`, `core_number`), `fastrp`, all six `nbr_*`, the five
amount aggregates, `txn_count`, `distinct_card_count`, `repeated_card_count`,
`re_id`, `build_id`, `seen`, and `distinct_location_count`.

`distinct_location_count` deletion is a **[PICKED]** contradiction. One lens
wanted it written by the generator as a static fact; refuted as weak (5,500
online at 1 location plus 85% of physical at 1 = ~88% of merchants at value 1,
and value 1 conflates "online, distance meaningless" with "single store, distance
exact") and as claiming a `reset_build` maintenance step on a file that no longer
exists. Deleted. The real question it was standing in for is answered directly:
**`pair_home_distance_km` is the haversine from the cardholder's home address to
the merchant's location NEAREST that address**, declared, not silently
`location[0]`. That resolution is recorded because at mean 2.53 locations per
merchant, "which store was this" is genuinely unanswerable from the r4 fact
table and the honest options are a declared nearest-location rule or a 36M-edge
`Transaction_At_Location`, and r4 takes the first.

`Merchant.mercat_code` is **[PICKED]** against `Merchant.card_present_capable`
(refused: build-scoped, near-duplicate of the per-event `is_online`, and
unwritable today) and against a `Merchant_Category` **relation**. The category is
a node property one-hot, not a hop: as a relation, `Merchant_Assigned` is a ~24-node
hub whose destination is featureless and which puts every merchant two hops from
every other merchant — the worst structure available, burning half the hop budget
the contagion path needs. `INT` rather than the bare STRING because the one-hot
**width must be asserted from a declared enum**, not discovered from strings at
load time. Note the consumer correction: one lens declared it
`rgcn_node_feature`, which **does not exist** — the R-GCN's node input is the
memory vector and concatenating static features would move the conv's
`in_channels` off `memory_dim`. Category reaches the model as a head row feature
and inside `raw_msg`. That also dissolves the lens's self-contradiction (it
refused a merchant category one-hot on the streamed *edge* as a merchant-identity
proxy for attention, while blessing the identical constant through the merchant's
node vector into the identical attention).

`Merchant_Category` the **vertex** and `Merchant_Assigned` the **edge** are
DELETED. Their six aggregates were near-global constants at 10 categories and are
worse at 24. `merchant_category_stats`'s one real check survives as a **generator
gate**: zero merchants whose transactions carry more than one distinct category,
guaranteed by writing category from one in-generator array to both `merchants`
and (nowhere else — the fact table no longer carries `mer_cat`).

---

## 3. `Party`, `Resolved_Entity`, PII vertices, `Device`, `IP`

**The single most consequential structural decision in r4, and both refuters who
reached it confirmed the reasoning: none of these is a PyG node type.**

`NodeSpace` (`src/tfgnn/stage4/model.py:123-137`) is `n_cards + n_merchants`, and
`TGNMemory.update_state(src, dst, t, msg)` takes exactly one src and one dst per
event — a payment is a `(card, merchant)` event. A `Party` has no payment events,
so a Party memory row would be `gru(0, 0)` forever: a per-type constant, which is
either dead weight or the learnable per-node ID embedding D3d forbids. Because
the decided fusion point is that **the R-GCN's node input IS the memory vector**,
a type with no memory row cannot be an R-GCN node type either. `Stage 2` already
half-argued this for Device/IP (`src/tfgnn/stage2/schema_spec.py:265-277`:
"with featureless endpoints and mean aggregation, a bipartite `Party->Device` edge
can only ever deliver a constant 'has a device' bit"); r4 pushes it one hop
further, to Card↔Card, so the sibling card's **real memory** arrives in layer 1.

This is also the answer to a hole a refuter opened against three of the five
lenses at once: as decided, every ring hop through a Party or a `Resolved_Entity`
would pass a permanently-zero vector with `last_update == 0`, reproducing the
measured "structure but no recency" defect (attention 0.3824 against memory-only
0.3964). Projecting to Card↔Card is what makes the ring relations load-bearing
rather than decorative. **Invariant, true by construction rather than by review:
R-GCN node types == memory-bearing types == {Card, Merchant}. `NodeSpace` gains a
type predicate (`index < n_cards` is a Card) and no third offset.**

So these vertices survive **only as export-side sources** for the derived
Card↔Card relations, and as the inspection surface for identity gates.

```
ADD VERTEX Party(PRIMARY_ID party_id STRING,
                 first_seen_unix_time UINT DEFAULT 0,
                 first_seen_event_seq UINT DEFAULT 0) ...;
```
Deleted from `Party`: `re_id`, `build_id`, `seen`, `created_unix_time` (read by
nothing; `Party_Has_Card`'s per-attachment stamp is the quantity that was wanted).
`name` and the display PII columns are a matter for the generator's parity with
the loader repo and are out of scope here; they are never features.

`Resolved_Entity`: the **vertex survives** as an ER join point and inspection
target. **All six attributes are DELETED**: `connected_card_count`,
`connected_merchant_count`, `member_count`, `distinct_pii_count`,
`max_pair_score`, `build_id`. `schema.gsql:926` calls `connected_card_count` "the
value that leaks hardest ... computed without a cutoff it reads 'this person WILL
later hold six cards'", and with no builds the only obtainable value is the
corpus-wide one. See §8 D-N2 for the resolution of the `connected_card_count`
question, which is *not* a replacement column.

`Party_Resolved_As` keeps **zero attributes and carries no message passing.** One
lens proposed stamping it `visible_from_event_seq`; refuted FATALLY and the
refutation is decisive, so it is dropped: a scalar stamp on a **star hub** cannot
express pairwise co-resolvability. Counterexample from the proposal's own rule
(MAX over the member's evidence chain): component `{A,B,C,D}` with `Same_As`
`A-B@100`, `C-D@100`, `B-C@9000`; each member's minimal chain maxes at 100, so all
four admit at rank 100 and a seed at rank 200 reaches `A -> entity -> D`, a link
that exists only because of rank-9000 evidence. **r4 routes the ring path
pairwise over `Same_As`, never through the `Resolved_Entity` hub** (§4).

PII value vertices (11 types: `Phone`, `Phone_Hash`, `Device`, `IP`,
`Street_Address`, `Email_Address`, `Email_Address_Hash`, `Full_Name`,
`Full_Name_Hash`, `Birthdate`, `Identity_Document`): `PRIMARY_ID` plus
`first_seen_unix_time` / `first_seen_event_seq` only. No `blocked_unix_time` on
`Device` or `IP`, ever (§10). `Std_City` / `Std_Postcode` / `Std_State` survive as
geography and are **never** PII co-use types (§10).

`Same_As` is unchanged: `score FLOAT`, `resolved_at_event_seq UINT DEFAULT 0`,
`resolved_at_unix_time UINT DEFAULT 0`. `min_pair_score` and `same_as_hops` on the
derived relation are computed by the projection (§4.4), not declared on
`Resolved_Entity` — one refuter correctly noted they had no writer; the projection
is now the writer.

`Party_Has_*` edges keep `edge_unix_time UINT` and `edge_event_seq UINT`, and
r4 adds **one hard requirement on their semantics** (§8 D-N1): they must be
**per-attachment** stamps, not the party's first-transaction rank.

---

## 4. Edges — every relation, direction, r4 attributes, and the `edge_attr` contract

### 4.0 Message-passing relation set (five keys)

| # | Relation key | Direction | Source | edge_attr |
|---|---|---|---|---|
| 1 | `(card, transacted, merchant)` | Card → Merchant | the event stream, in-process | `phi(t - last_update[src])`, dim `time_dim` |
| 2 | `(merchant, rev_transacted, card)` | Merchant → Card | same buffer, other orientation | same, dim `time_dim` |
| 3 | `(card, same_holder, card)` | undirected (both orientations in one CSR) | derived export from `Party_Has_Card` | `time_dim + 2` (§4.3) |
| 4 | `(card, same_entity, card)` | undirected | derived export from `Same_As`, cross-party only | `time_dim + 3` (§4.4) |
| 5 | `(card, shares_pii, card)` | undirected | derived export from `Party_Has_{Device,IP,Phone,Street_Address}` | `time_dim + 6` (§4.5) |

Keys 1 and 2 are split **in-process from `NodeSpace`**, not in the DDL. One lens's
own refusal is right and stands: `LastNeighborLoader.insert` already stores both
orientations, and a returned edge whose global index is `< n_cards` is a
`Card -> Merchant` edge, so there is no export column to forget and no reverse
name to mis-key. Splitting it in the DDL would double an edge nothing loads and
recreate Stage 2's measured cost (`load_edges` keyed on `triple[1]` alone silently
skipped every directed reverse; 11 of 16 triples reached the graph before both
backends refused to build one).

Keys 3–5 are **derived at export, not DDL edge types.** **[PICKED]**, decisively:
two lenses proposed `ADD UNDIRECTED EDGE Card_Same_Holder` / `Card_Same_Entity_Card`
/ `Card_Shares_*_Card`, and the precedent they cited refutes them —
`gsql/export/export_graph_edges.gsql:77-80` says in terms that
`Party_Shares_Device` / `Party_Shares_IP` are "NOT database edge types. Each is
derived HERE, per page ... The schema is untouched." Materialising them as
physical UNDIRECTED edges with no DISCRIMINATOR also puts them on the `(FROM, TO)`
upsert key this repo already paid for on `Has_Interaction_With_Merchant`, so a
per-edge `build_id` cannot detect a stale row — it is silently overwritten — and
each new type would need its own reset path in a lifecycle layer that r4 deletes.

### 4.1 Edges DELETED from the DDL

| Deleted | Reason |
|---|---|
| `Card_Card`, `Merchant_Merchant` | The operative reason on record must be **LEAKAGE, not utility**: their `weight` is a per-BUILD count with no per-event time, so **no** sampler filter can make them cutoff-correct (`NOT_TIME_FILTERABLE`). `schema_spec.py` is explicit that the utility argument (92% dense, 628 of 629 components isolated pairs) expires if merchant churn is fixed upstream — and 1,027 → ~25,000 merchants **is** that fix, so the utility argument must not be the one on record. Independently, at r4 scale the projection is arithmetically impossible: the top merchant alone reaches ~25,009 cards, i.e. `C(25009,2) ≈ 3.13e8` pairs from one merchant |
| `Community`, `Has_Community` | hold WCC/Louvain output; nothing writes them; `cid` depended on `getvid` and was never stable across reloads |
| `Merchant_Category`, `Merchant_Assigned` | §2.3 |
| `Has_Interaction_With_Merchant` | its stated job was to be the cutoff guard for the two projections, which are gone. Its remaining attributes are the refused shape (`txn_count` / `total_amount` summarise the WHOLE window; `schema_spec.py:61-67`'s residual case 1), and it declares no DISCRIMINATOR so `(FROM, TO)` collapses multiple writes. Its one useful column, `home_distance_km`, moves to a generator-emitted pair file (§9.1) joined into the stream by `(card_number, merchant_id)` |
| `Card_Merchant_Transaction` | **[PICKED]** against "keep declared, deliberately unloaded". Deleted outright: it carries its own duplicate `split_id`, `is_online`, `use_chip` and `error`, so keeping it declared ships r4 with two inconsistent representations of one fact; it has no consumer (the card↔merchant neighbourhood is in-process); and r4 is already a drop-and-recreate, so "declared avoids a migration" buys nothing |
| `Card_Send_Transaction`, `Transaction_To_Merchant` (+ reverses) | **KEPT**, not deleted. See §10 on the vertex-to-edge migration |

### 4.2 `(card, transacted, merchant)` / `(merchant, rev_transacted, card)`

`edge_attr = time_encoder(log1p(clamp(t_seed_seconds - last_update[src], 0, MAX_AGE_SECONDS)))`,
dim `time_dim`. **v1 carries no per-event edge features.** **[PICKED]** against a
112-dim per-event edge tensor: the arithmetic never closed (the slot map pinned
`has_error` at 108 and pair depth at 111, which requires exactly 5 `use_chip`
modes while the same lens's open question asks what that cardinality is), and the
sizing was never done — a side table aligned to `LastNeighborLoader`'s per-epoch
`e_id` counter is `36e6 x 112 x 4 B ≈ 16 GB` resident for a buffer whose live rows
are only `num_nodes x N`, in a repo that sizes everything in bytes per node
(168 B/node at N=10; the 11,406 B/node measurement that produced
`ChunkedTGNMemory`). The per-event facts reach the model through `raw_msg`
(memory) and the head's `x`, which is where the fusion point puts them. The
widened variant and its ring-buffer alternative are §11.

Mechanical warning that must survive into the code comments regardless:
`LastNeighborLoader.insert` computes `e_id = arange(cur_e_id, cur_e_id + n).repeat(2)`
and `reset_state()` sets `cur_e_id = 0`, so `e_id` is a **per-epoch counter, not a
transaction id**. Any future per-event edge tensor must be aligned to `insert()`
order or every edge silently reads another edge's amount.

### 4.3 `(card, same_holder, card)` — same person's other cards

Export columns: `card_a`, `card_b`, `onset_unix_time`, `onset_event_seq`,
`holder_card_count_at_onset`, `card_open_gap_seconds`.

- `onset = MAX` of the two `Party_Has_Card.edge_unix_time` stamps: the pair is not
  observable until the holder demonstrably held both cards.
- Admission: `onset_event_seq < seed.event_seq`, strict.
- `edge_attr` (dim `time_dim + 2`):
  `[ time_enc(log1p(clamp(t_seed - onset_unix_time, 0, MAX_AGE))) |
     log1p(holder_card_count_at_onset) | log1p(clamp(card_open_gap_seconds,0,MAX_AGE)) ]`.
- `holder_card_count_at_onset`: `INT`, sentinel `-1` = not computed; a legal value
  is `>= 2`, so `-1` is unambiguous and `0` never occurs.
- `card_open_gap_seconds`: `|opened_unix_time(a) - opened_unix_time(b)|`, from
  `Card.opened_unix_time` (§2.2), **not** from `first_seen_*`. Sentinel `-1` =
  either open date undefined; `0` is a TRUE KNOWABLE ZERO (two cards opened in the
  same second, which is the ring signature) and must not be coded `-1`. A
  refuter correctly killed the `first_seen_*`-based version: the schema has no
  card-open date in r3, so the column asserted a fact the corpus could not
  supply and measured first co-use rather than the burst of openings the ring
  mechanism is defined by. r4 supplies the open date, so the column is now
  well-defined.

### 4.4 `(card, same_entity, card)` — entity-resolved rings

Export columns: `card_a`, `card_b`, `resolved_at_unix_time`,
`resolved_at_event_seq`, `bottleneck_score`, `same_as_hops`,
`entity_member_count_at_resolve`.

- **Pairwise over `Same_As`, never through the `Resolved_Entity` hub** (§3).
  `resolved_at_*` is the **bottleneck**: `MIN over paths of (MAX along path)` of
  `Same_As.resolved_at_event_seq`, chain length capped at 3 hops. This is what
  kills the star-hub counterexample and it is also the writer for `same_as_hops`
  and `bottleneck_score` (`MIN` of the path's `Same_As.score`), which a refuter
  correctly noted had no writer in the original proposal.
- **MUST emit only pairs whose holding parties DIFFER.** A Party with no `Same_As`
  is still seeded into its own `Resolved_Entity` of size 1 (`schema.gsql:917`), so
  without this predicate every same-holder pair fires in both relations and
  `HeteroConv`'s `aggr="sum"` double-counts it. New gate:
  `|same_entity \ same_holder| / |same_entity| > 0.9` (the two relations must be
  effectively disjoint), and report `|same_entity|` — a refuter's missed item, and
  the reason two weight matrices are not spent on one signal.
- Excluded: any `Same_As` edge with `resolved_at_event_seq == 0`.
  `schema.gsql:1082-1086` records the quiet failure mode — skipping
  `stamp_same_as_provenance` returns "a full set of plausible-looking singletons
  with no error". The excluded count is **reported**, not silently absorbed.
- Kept as a **separate key** from `same_holder`: same-holder is an exact issuance
  fact, ER is a probabilistic match carrying a score and a provenance stamp; they
  have different leak surfaces and must be independently ablatable. Sharing one
  weight matrix would make it impossible to ablate the ER channel without also
  ablating the certain one.
- `edge_attr` (dim `time_dim + 3`):
  `[ time_enc(log1p(clamp(t_seed - resolved_at_unix_time,0,MAX_AGE))) |
     bottleneck_score | log1p(entity_member_count_at_resolve) | log1p(same_as_hops) ]`.
- `entity_member_count_at_resolve` counts only member parties whose `Same_As`
  evidence was stamped at or before `resolved_at_event_seq`. It exists because
  `cre_distinct_pii_count` was the single largest gain in the whole graph arm at
  28.1%, and this is the causal form of that quantity. Sentinel `-1`; a legal
  value is `>= 2`.

**The per-split-rebuild proposal is DROPPED.** One lens made the relation
"rebuilt per split boundary and cleared by `reset_identity`"; refuted as
reintroducing the forward-chaining builds the pivot kills, with no rule for which
build is resident while a single epoch streams warm-up → train → val → test. r4
follows the repo's own precedent instead (`export_graph_edges.gsql`: "CUTOFF:
NONE, AND DELIBERATELY ... One export serves all of them"): **one ER run over the
whole corpus, one export, and the per-seed `< seed.event_seq` filter does all the
temporal work.** The residual future-dependence in *admission* is declared in §8
D-N4 rather than hidden.

### 4.5 `(card, shares_pii, card)` — the collapse decision

**[PICKED]** — this is the sharpest contradiction between lenses.

- Lens A: **one** relation key with a 4-dim multi-hot, because the ring mechanism
  is "k parties share phone AND device AND address" — a **conjunction**. As four
  keys, a ring pair appears as three parallel edges in three relations and
  `HeteroConv`'s `aggr="sum"` adds three messages of identical form: three times
  the magnitude with **no representation of the conjunction**.
- Lens B: **four** relation keys, because a typed R-GCN keys on the relation type
  and per-mechanism attribution needs them separate.

**Pick: ONE key with a multi-hot.** Reasons: (1) the conjunction argument is
representationally decisive and was CONFIRMED by lens A's refuter;
`TransformerConv` does route `edge_attr` into the attention logits via `lin_edge`,
so "a shared device outweighs a shared IP" is learnable as an attention weighting
rather than as four separately-trained weight matrices. (2) Rare-relation
undertraining is measured precedent here — 7 `Same_As` edges over 7,918 parties
left that relation inert — and pooling four unequal samples into one weight
matrix is the fix; four keys over two layers is ~700k weights fitted on four
disjoint and unequal samples. (3) Lens B's attribution objection is answered
without relation keys: **per-mechanism recall comes from the diagnostics join on
`fraud_mechanism`, not from the relation topology.** Note what lens B's refuter
actually confirmed — that a TigerGraph `DISCRIMINATOR(endpoint_kind)` is invisible
to `HeteroConv`. That is true and is not the proposal here: the collapse is a
multi-hot **edge feature**, not a discriminator.

**Export format is LONG, one row per (pair, endpoint kind)** — this is the fix
for the fatal `shared_endpoint_count` defect:

`card_a, card_b, pii_kind, onset_unix_time, onset_event_seq, endpoint_party_degree_at_onset`

- `pii_kind ∈ {0 device, 1 ip, 2 phone, 3 street_address}`.
- `onset` per kind = `MAX` of the two `Party_Has_<kind>.edge_unix_time` stamps
  (sharing becomes observable when the SECOND party attaches). The `MIN over
  endpoints` is taken **in the sampler at seed time**, not baked into the export.
- **`shared_endpoint_count` is DELETED.** Refuted FATALLY and correctly: a
  whole-corpus count on an edge admitted by a first-shared timestamp is the
  `Has_Interaction_With_Merchant.txn_count` trap applied to the lens's own new
  column, and it lands on the ring channel where the count is exactly the quantity
  that grows as the ring assembles. The long format makes the count a **per-seed
  aggregation over admitted rows**, which is both correct and free.
- `endpoint_party_degree_at_onset`: the number of parties attached to that
  endpoint at or before `onset`. `MIN` over the pair's admitted endpoints, not
  mean — the strongest single piece of evidence is what makes the pair
  suspicious, and a mean lets one promiscuous phone dilute an exclusive device.
  A device held by exactly two parties is a ring; the same device held by 200 is
  an internet cafe, and `export_graph_edges.gsql:258-260` already excludes
  endpoints at 1000+ parties as hubs, so the entire discriminative range sits
  below that cap where the export currently records nothing.
- Hub cap **kept** at `outdegree < 1000` even though the r4 generator caps
  endpoint degree far lower, because the cap is what makes a future generator
  change fail loudly instead of silently producing a 300k-edge relation.
- Sampler-built `edge_attr` (dim `time_dim + 6`):
  `[ time_enc(log1p(clamp(t_seed - MIN_over_admitted(onset),0,MAX_AGE))) |
     multihot4(admitted kinds) | sum(multihot4)/4 | log1p(MIN_over_admitted(degree_at_onset)) ]`.

### 4.6 What the refuters got right about the *timestamps*, and the answer — **[CONTESTED / KEPT]**

The single most important refutation across all five lenses: **every `_at_onset`
attribute above assumes `Party_Has_Card` and `Party_Has_Device`/`_IP` carry a
per-attachment stamp, and in r3 they do not.**
`gsql/validate/assert_edge_stamp.gsql:52` records `Party_Has_Card` as "the party's
first-transaction rank — an observability lower bound, deliberately NOT the
destination's rank", and `export_graph_edges.gsql:88-95` puts
`Party_Has_Device`/`_IP` in "the same tier". Both are verified verbatim in this
repo. Under that stamping, *all* of a party's identity edges carry one value, so
`MAX`-of-two is a rename rather than a cutoff, `holder_card_count_at_onset` equals
the party's **final** card count — verbatim the leak `schema.gsql:926` names —
and `endpoint_party_degree_at_onset` reads the party's final PII set. Four fatals
from one premise.

**Kept, because three independent lenses proposed onset-`MAX` cutoffs and the
refutation is answerable: r4 regenerates the corpus and the generator owns the
stamps.** The answer is a requirement plus a gate, both mandatory before any
`_at_onset` column is built (§8 D-N1):

1. The generator emits **per-attachment** `edge_unix_time` / `edge_event_seq` on
   every `Party_Has_*` edge: the moment that party was first observed holding that
   value, which for a device acquired in month 14 is month 14.
2. Gate, in-database, on the loaded data: for every party with `>= 2` edges of a
   given `Party_Has_*` type, the **count of distinct stamps must exceed 1** for
   at least 60% of such parties, and the corpus-wide fraction of parties whose
   `Party_Has_*` stamps are all identical must be **reported**. A corpus that
   fails this gate is an r3-style lower-bound corpus and **no `_at_onset` column
   may be built on it.**
3. `edge_time_basis` as a per-edge INT column is **REFUSED** (one lens, refuted
   FATALLY and correctly): its own mandatory gate (`count(basis != 0) == 0`)
   cannot pass on any corpus this project can have — a synthetic corpus's
   attachment times are generator plant times by that domain's own definition —
   so it is a gate that provably fails and therefore deletes the pivot's decided
   ring set. It is also a constant property of the *loader*, not of an edge:
   stamping one fact about how the load ran onto O(200k) edges is the
   per-entity-constant-on-every-row shape in mirror image. The provenance fact
   belongs in the generator manifest, and the *test* is gate 2 above, which
   measures the data instead of trusting a label on it.

---

## 5. New vertices and edges

**None in the DDL.** Recorded explicitly so nobody re-adds them for symmetry:

- No `Card_Same_Holder` / `Card_Same_Resolved_Entity` / `Card_Shares_Holder_PII` /
  `Card_Same_Party_Card` / `Card_Same_Entity_Card` / `Card_Shares_{Device,IP,Phone}_Card`
  DDL edges — derived at export (§4.0).
- No `Party_Shares_Phone` DDL edge. One lens proposed it; refuted, and the
  refutation is decisive: `Party_Has_Phone_Hash` **is** on the ER match surface
  (`gsql/identity/03_match_parties.gsql`), so parties sharing a phone already land
  in one `Resolved_Entity` via `Same_As`, and a co-use relation stamped
  `MAX`-of-two-attachments becomes visible **earlier** than the `Same_As` path
  (whose stamp is `MAX` over *all* evidence) — a deliberate bypass of
  `resolved_at_event_seq`. Phone reaches the model as `pii_kind = 2` inside
  `shares_pii`, derived from the **raw-value** edge `Party_Has_Phone` (two parties
  sharing a *hash* but not a value is a blocking collision, not a shared phone),
  and the resulting pair set must be **reported** because `Party_Has_Phone` was
  measured at ~6 sharing events / average degree 1.001 in the old load — a
  relation that is empty for loader reasons looks identical to one the data says
  nothing about.
- No `Card_Used_Device` / `Card_Used_IP`, and no `Payment_Transaction.device_key` /
  `ip_key` (§10).
- No `Ctl_Model_Run` vertex. One lens proposed 16 attributes on it; refuted, and
  the refutation is right on the decisive point: **most of these are PyTorch-side
  invariants that must CRASH the run**, and a value upserted after the run cannot
  gate what it was supposed to prevent — which is exactly why D8's
  `Ctl_Feature_Snapshot` was specified and never implemented. r4 puts every gate
  in one of two places: a Python assertion that **raises**, or a line in
  `run_manifest.json` written next to the artifacts. The individual tripwires
  survive; the vertex does not (§7.4, §8).
- No `Card_Reissued_From` edge: 4 of 18 churn points are fraud-driven, so the edge
  is a partial label proxy for the predecessor card's label. Person-level
  continuity already arrives as `same_holder` with no reason attached, which is
  what a real issuer's graph gives you.
- No `Transaction_At_Location` (§2.3).

---

## 6. The message-passing contract, in tensor terms

### 6.1 Node inputs

`x_dict` is a **partition of the memory table**, nothing else:

```
s, last_update = memory(n_id)            # READ before any update
x_dict = {"card":     s[space.is_card(n_id)],        # [n_c, memory_dim]
          "merchant": s[~space.is_card(n_id)]}       # [n_m, memory_dim]
```

`memory_dim = 100` (current default). **No static node features are
concatenated.** Concatenating would move each conv's `in_channels` off
`memory_dim`, which `ChunkedTGNMemory`'s `GRUCell` couples end to end; category
and tenure go to the head and to `raw_msg` instead (§2.3). Every R-GCN node input
is therefore a memory vector, as the fusion point requires, and there are no
featureless node types and no `Embedding(1, hidden)` adapters.

### 6.2 Layers

`HeteroConv({rel: TransformerConv(memory_dim, out_dim // 2, heads=2,
edge_dim=<per-key>)})`, **2 layers**, `aggr="sum"`. Per-key `edge_dim`:
`time_dim` for keys 1–2, `time_dim + 2` for `same_holder`, `time_dim + 3` for
`same_entity`, `time_dim + 6` for `shares_pii`.

**ONE shared time encoder**, hoisted out of `GraphAttentionEmbedding`
(`src/tfgnn/stage4/model.py:164` currently instantiates
`nn.Linear(1, time_dim)` *inside* the module, so a `HeteroConv` version would
create one per relation key). Every delta is now in the same unit (seconds), so
sharing pools five relations' data into one encoder instead of training five from
unequal samples — the same parameter-sharing argument that collapses the four PII
types. The encoder input is **2-dim**, `[log1p(clamp(age,0,MAX_AGE)) * seen, seen]`
(§7.3).

Layer count 2 is the decision: the contagion path
`Card <- Merchant <- cohort-card` is exactly 2 hops, and a 3rd hop
(`c -> M -> c2 -> M''`) tells you where the cohort went, which is diffuse, while
re-opening the neighbourhood explosion Stage 2 had to cap. 2-vs-3 is §11.

### 6.3 `raw_msg` and `raw_dim`

`raw_msg` is the only channel by which per-event information reaches memory, and
under `IdentityMessage` it is the only channel with **no learnable transform in
front of it**, so every field arrives pre-scaled and pre-encoded.

```
raw_dim = 8 + K_chip + K_err + K_mcc
```

| slots | field |
|---|---|
| 1 | `sign(amount) * log1p(|amount|) / log1p(AMOUNT_SCALE)` |
| 1 | `clip(row_amount_z, -8, 8) / 8` |
| 1 | `row_amount_z_valid` (explicit indicator; see §6.5) |
| 1 | `is_online` |
| `K_chip` | `use_chip` one-hot, width from the manifest enum, with an `UNKNOWN` slot |
| `K_err` | `error` one-hot, width from the manifest enum |
| 1 | `has_error` |
| `K_mcc` | `Merchant.mercat_code` one-hot, with an `OTHER` slot |
| 1 | `log1p(clamp(row_pair_gap_seconds,0,MAX_AGE)) / log1p(MAX_AGE)` |
| 1 | `first_visit` bit (which IS the undefined indicator for the line above, so the pair costs 2 slots and needs no separate mask) |
| 1 | `log1p(row_pair_txn_count) / log1p(1000)`, with `row_pair_txn_count == -1` mapped to `0` **and** flagged by `first_visit` — the `-1 -> log1p -> -inf` defect in the original proposal is fixed here |

The fixed part is **8**, not 18. One lens pinned `raw_dim = 27` and simultaneously
published `raw_dim = 16 + K_chip + K_err + K_mcc + 2 = 37`; both
`IdentityMessage.out_channels` (`raw_dim + 2*memory_dim + time_dim`) and
`FraudHead`'s first `Linear` width derive from this number, so the arithmetic is
restated here as the contract. `UNKNOWN`/`OTHER` slots are exempt from any
constant-column drop: they are the out-of-vocabulary guard and are correctly
all-zero on train.

Everything **per-card and running** — the 1h/24h counts, the 24h amount, the gap
ratio, tenure, decline count — is in the head's `x` and **not** in `raw_msg`,
because memory is the component whose job is running per-entity state. Handing it
a precomputed summary duplicates what it is being asked to learn *and*, with the
builds gone, drags an uncutoffed aggregate into a stream that has none.

`row_amount_z` is deliberately in **both** `raw_msg` and `x`: the head reads the
instantaneous value while memory integrates the *sequence* of z-scores into
persistent "this card has been running hot" state, which is what bust-out and
card-testing look like across several events. It bootstraps rather than
short-circuits: to build it itself, memory would have to carry a running mean AND
a running second moment through a GRU and then form a ratio, and a GRU is poor at
variance estimation.

**Mandatory code change:** `step()` currently passes the same `raw` tensor to
`self.head(card_memory, merchant_memory, raw)` and to
`self.memory.update_state(src, dst, event_time, raw)`
(`src/tfgnn/stage4/model.py:382/385`). Split it into `raw_msg` and `x`. This
coupling is exactly how the 2026-08-03 head-fairness widening
(`MESSAGE_COLUMNS = FACT_MESSAGE_COLUMNS + GRAPH_FEATURES + TEMPORAL_FEATURES`)
pushed 37 build-scoped graph columns into memory, of which 21 were dead, so ~44
of 96 input slots carried nothing and the run scored 0.1888 against memory-only's
0.3964.

### 6.4 The head's `x`

```
x_dim = 26 + K_chip + K_err + K_mcc
```

`MLP([h_c, h_m, h_c * h_m, s_c, s_m, phi(age_c), phi(age_m), x])`, with
`x = [ signed-log amount (1) | is_online (1) | use_chip one-hot (K_chip) |
error one-hot (K_err) | mercat one-hot (K_mcc) | hour sin/cos (2) |
day-of-week sin/cos (2) | log1p(pair_home_distance_km) + known bit (2) |
capped log1p(card_account_age) + defined bit (2) | capped log1p(merchant tenure) (1) |
the 11 row-temporal columns (11) | phi(age_c), phi(age_m) as [log1p*seen, seen] pairs (4) ]`.

`phi(age_c)` / `phi(age_m)` in the **head** are flagged for ablation (§11): in
TRAIN mode `last_update` lags by one appearance, so `phi(age_c)` is a noisy,
mode-dependent version of `row_card_gap_seconds`, which the same row carries
exactly. That is a train/serve mismatch rather than a leak — it depresses the
score and scrambles attribution. They stay in the **attention** module
regardless: there, per-neighbour `last_update` is the only recency available.

### 6.5 The 11 row-temporal columns, pre-registered

`TEMPORAL_FEATURES` grows from 9 to 11 and is **pre-registered before the first
training run**. Any later addition is a separately reported arm, not a fix. The
project's measured history is that this family absorbed +0.3482 and left the GNN
with zero, so the width of the row block is itself an experimental parameter.

Existing 9: `row_card_gap_seconds`, `row_pair_gap_seconds`,
`row_card_txn_count_1h`, `row_card_txn_count_24h`, `row_card_amount_24h`,
`row_card_tenure_seconds`, `row_card_gap_ratio`, `row_amount_z`,
`row_pair_txn_count`.

ADD 2:
- `row_amount_z_valid` (BOOL). This fixes a **verified, previously unrecorded
  bug**: `features_meta.py:489` guards `row_amount_z` with `row_card_gap_seconds`,
  which is `-1` only on a card's FIRST transaction, but
  `card_row_temporal.gsql:229` emits `-1` whenever `gap_n <= 1` — the first
  **three** transactions — and also whenever prior amounts are identical
  (`var_amt <= 0`). So today a real-looking `z` of `-1.0` reaches the model on the
  second and third transaction of every card. A neural net cannot take NaN, so the
  sentinel becomes an explicit flag written by the same code that decides the
  value.
- `row_card_decline_count_1h` (INT, default `0` = a TRUE KNOWABLE ZERO). Prior
  declines on this card in `[t-3600, t)`, free off the same forward scan. The
  card-testing mechanism's direct fingerprint: it reads prior rows' `error`, never
  their `is_fraud`.

**REFUSED for the row block:** `row_card_distinct_merchant_count_24h`. One lens
proposed it as "the cheap version of the two-hop signal, so the graph claim
becomes measurable". Refused: it is the only two-hop mechanism hand-engineered
into the head, which reproduces the eight-arm outcome by construction; and it is
**not** free off the same scan (a sliding-window DISTINCT needs per-merchant
occupancy counts, not the O(1) running accumulators the other counts use). If it
is ever wanted, it is a separate reported arm.

**Also a verified bug to fix in the producer:** `card_row_temporal.gsql:230-231`
computes `mean_amt = amt_sum / (gap_n + 1)` and
`var_amt = amt_sq / (gap_n + 1) - mean_amt^2`, but `amt_sum`/`amt_sq` accumulate
over ALL `hi` prior rows while `gap_n` counts only prior rows with a strictly
**positive** gap. Any same-second pair on a card makes `gap_n < hi`, so the mean
is inflated, the variance can go negative, and `z` silently falls back to `-1`.
This matters more in r4, not less: the card-testing mechanism is a small probe
then a large hit, often within the same second, so the rows where `z` should be
largest are exactly the rows where `gap == 0` corrupts it.

### 6.6 The exact hop path that carries compromised-merchant contagion

Mechanism: merchant `M` is breached over `[b_start, b_end]`; a card `c` that
shopped at `M` inside that window goes bad 2–30 days later **at other merchants**.
For a seed `(c, M', t)`:

```
layer 1:  cohort card c2  --(transacted)-->        M      # c2 shopped at M before t
layer 2:  M               --(rev_transacted)-->    c      # c shopped at M before t
head:     h_c (which now carries M, which now carries c2's memory)
```

Exactly 2 hops, so 2 layers suffice **structurally**. The binding constraint is
**not** the layer count and **not** a merchant-level aggregate (that is
`fraud_proximity`, permanently refused). It is the **merchant-side fan-in**:

- A Zipf top merchant at ~10% of 260k cards carries millions of transactions, so
  `LastNeighborLoader`'s last-10 buffer spans **seconds** of its stream and the
  breach cohort from 2–30 days earlier is long evicted. The path exists in the
  data and is absent from every sampled batch.
- **`LastNeighborLoader` cannot be tuned into the fix.** The installed buffer
  holds exactly two tensors, `neighbors` and `e_id`, both `[num_nodes, size]`, and
  evicts by `e_id.topk` — **there is no per-slot timestamp**, so "reservoir over a
  trailing 45-day window" is a *replacement component*, not a parameter: it must
  store a time per slot, be reset per epoch alongside memory, and carry its own
  memory budget and its own leak surface (any eviction rule reading anything but
  time is a sampler decision that needs its own argument). This is the single
  piece of work the whole contagion claim depends on, and it is the largest
  unbudgeted item in r4.
- **Gate it before training, not after.** `contagion_path_reach`: for each
  contagion-mechanism fraud row at `(c, M', t)`, is the breached `M` still inside
  `c`'s sampled merchant fan-in at `t`, AND is any breach-window cohort card still
  inside `M`'s sampled card fan-in at `t`? That fraction is the **ceiling on what
  any layer count can achieve**. Enabled by the diagnostics-only
  `contagion_source_merchant_id` (§9.3), computed by a standalone query over the
  diagnostics table — **never** as a hook inside the sampler, because a sampler
  that preferentially kept the breach cohort would be a sampler reading the label.
  Gate the run on it the way `card_merchant_degree_stats` gates a build.
- Card-side dedup is a live question (§11): a card averaging ~138 transactions
  over 18 months has `N=32` nominally spanning ~4 months, but cards revisit
  merchants, so 32 *edges* may be 6 distinct merchants and a single visit to the
  breached merchant is evicted by a weekly grocery run. The ring buffer has no
  dedup and this cannot be fixed by tuning `N`.

Ring path, for contrast: `c --(shares_pii/same_entity/same_holder)--> c2` is
**1 hop** to a sibling card's real memory, and 2 hops to that sibling's merchants.
That is the whole reason for projecting to Card↔Card rather than routing through
Party (`d -> q -> p -> c` is three hops to reach another card's real state, and 2
layers deliver only a constant party vector plus a degree count).

---

## 7. Time: what stores what, and which call sites change

### 7.1 The two quantities and their jobs

| Quantity | Stored on | Job | Never |
|---|---|---|---|
| `event_seq` | `Payment_Transaction.event_seq` (UINT), every edge's `edge_event_seq`, every vertex's `first_seen_event_seq` | **ORDERS** the stream: `sort` key in `stream.load_stream`, batch boundaries, `assert_ordered`, every GSQL cutoff predicate, the admission filter on the three static relations | a feature; a time-encoder input |
| `unix_time` | `Payment_Transaction.unix_time` (UINT), every edge's `edge_unix_time` | drives the **TIME ENCODER** as a delta in **seconds**; populates `TGNMemory.last_update` | a feature in absolute form |

`event_seq` is a **dense tie-free rank over `(unix_time, id)` from 1**, and the
`id` is derived FROM the rank (§9.2), so the rank is reproducible from the two
columns by construction. Because `event_seq` is non-decreasing in `unix_time`,
`assert_ordered` still holds and ties in `unix_time` are harmless
(`last_update == t` gives age 0, which the clamp handles).

### 7.2 Call sites that change

1. **`src/tfgnn/stage4/model.py:212`** — `age = (t - last_update[edge_index[0]]).clamp(min=0)`
   is computed in `event_seq` RANK units and `log1p`'d. Replace with a **seconds**
   delta. In rank units a busy hour and a quiet week can produce a comparable
   delta; the encoding is distorted by the diurnal and seasonal volume multiplier
   rather than measuring elapsed time. (Note for the docs: do **not** repeat the
   lens's supporting figure. `last_update` holds a **global** `event_seq`, so an
   idle week is ~4.6e5 ranks at 0.76 events/s, not ~2,700. The rank-unit encoding
   is wrong because it measures *stream position* and the docstring claims elapsed
   time; it is not wrong by 170×.)
2. **`src/tfgnn/stage4/model.py:335-341`** — the `TypeError` guard is right that a
   float raises inside `update_state` and wrong in its remedy: it instructs the
   caller to pass `event_seq`, which is what puts `last_update` in rank units.
   Rewrite it to require an **integer seconds** tensor, and add a companion
   assertion that the stream is sorted by `event_seq`.
3. **dtype: the stream must export `unix_time` as int64.** `TGNMemory` keeps
   `last_update` as a **Long** buffer and index-puts into it, so an int32 source
   raises "Index put requires the source and destination dtypes match" from inside
   PyG — and the existing guard rejects only *floating* dtypes, so int32 passes
   the tripwire and fails deeper, in the confusing place the comment exists to
   avoid. One lens specified int32; corrected here.
4. **`ChunkedTGNMemory` must override `_compute_msg`.** This is a FATAL
   refutation of "the seconds correction is mechanical and needs no code change",
   and it is correct: `TGNMemory._compute_msg` computes `t_rel = t - last_update[src]`
   and hands it straight to `TimeEncoder` (`Linear(1).cos()`) with **no `log1p`
   and no clamp anywhere on that path**. The repo's clamp lives only in its own
   `GraphAttentionEmbedding.forward`. For any node whose `last_update` is still 0
   — every node's first appearance, plus every node with an empty message store
   after the train→eval flush (§7.5) — `t_rel` equals the raw `t`. Switching `t`
   from `event_seq` to `unix_time` seconds makes that term ~50× larger **and** an
   absolute calendar stamp entering a learned encoder, monotone in calendar time,
   on precisely the population where a temporal split makes it a proxy (41.1% of
   test cards never appeared in training). Override `_compute_msg` to apply the
   same clamp-and-flag treatment as §7.3.
5. **Hoist one shared time encoder** out of `GraphAttentionEmbedding` (§6.2).
6. **`gsql/topology/tgn_window_neighbors.gsql` is DELETED**, and its cost header
   must be **moved into the r4 docs before the file goes**, not deleted with it:
   lines 9–15 are the repo's only measurement of per-batch GSQL sampling
   (~28.4M edge visits per batch, 21–72 days per epoch), and that number is still
   the standing justification for exporting the three static relations once and
   sampling them in-process. Deleting a file records nothing. Its own reason for
   existing was the six forward-chaining cutoffs; there are none.

### 7.3 Cold start: the `seen` bit, and `MAX_AGE_SECONDS`

A node never updated has `last_update == 0`, which in seconds is 1970, so
`t - 0 ≈ 1.8e9` and `log1p ≈ 21` against ~14.7 for a real 30-day gap. **Encoding
node novelty as a continuous extreme is a calendar proxy**, because novelty
correlates with lateness in a calendar-split stream. Two mandatory pieces:

- A **`memory_seen` bool buffer** per node, set on first `update_state`. A
  refuter's missed item, and it is the cheapest thing in the design: one lens's
  own D3d defence appeals to "its `memory_seen=0` flag" as though it exists, and
  `grep` over `src/` finds no such thing. `last_update == 0` is ambiguous with a
  legitimate stamp and indistinguishable from a genuinely quiet card.
- Every time-encoder input is the 2-dim pair
  `[log1p(clamp(age, 0, MAX_AGE_SECONDS)) * seen, seen]`.
- `MAX_AGE_SECONDS = 2_592_000` (30 days) provisionally. Settled by the quantiles
  of `row_card_gap_seconds` and `row_pair_gap_seconds` over the training months:
  set the cap at the 99.5th percentile of the card gap and confirm under 0.5% of
  rows saturate. **If a large share of PAIR gaps exceed it, the cap is erasing the
  long-dormant-relationship signal the contagion mechanism depends on** and must
  be raised or made per-relation.
- **Do NOT initialise `last_update` from `Card.first_seen_unix_time`.** It looks
  safe (for a node's own first event `first_seen == t`, so age reads 0) and breaks
  once the static Card↔Card relations enter the neighbourhood: a ring-mate card
  that has never transacted becomes a sampled neighbour, its `last_update` holds a
  **future** `first_seen`, `now - last_update` goes negative, and the existing
  `.clamp(min=0)` converts a future read into "just active" — the freshest
  possible value. Clamp-at-`MAX_AGE` is the right answer: a never-active
  neighbour reads maximally stale, which is true.

### 7.4 Ordering tripwires

- **`stream_seam_violations` — the single best find across all five lenses,
  confirmed by two refuters and verified here.** `assert_ordered`
  (`model.py:434`) is called **per batch**, on `item.event_time` only
  (`train.py:160/232/405`). Nothing compares batch *N* to batch *N-1*, so
  `random.shuffle(batches)`, a `DataLoader` with `shuffle=True` over the batch
  list, or concatenating val before train **passes every existing check** and
  destroys the whole guarantee silently — and `model.py`'s own header says there
  is no per-seed filter to fall back on, unlike Stage 2's sampler. Fix: a Long
  buffer `self._last_event_seq`; `step()` refuses `event_time[0] < self._last_event_seq`
  and sets it to `event_time[-1]` after the write block; cleared only in `reset()`.
  One comparison per batch.
- **`assert_ordered` widened to `unix_time`.** With `last_update` in seconds and
  batching on `event_seq`, `GraphAttentionEmbedding`'s stated invariant
  (`last_update <= t` ALWAYS) requires `unix_time` monotone in `event_seq` at ROW
  level. Any within-day inversion produces a negative age, `.clamp(min=0)` zeroes
  it, and the run silently reproduces the 2026-08-03 failure the file documents:
  0 of 20,507 edges got a non-zero time feature.
- **`id == 't%09d' % event_seq`** — an exact, in-database, O(1)-per-row gate that
  the id-from-rank construction makes free, and which no lens proposed. It is the
  *only* check that sees a sub-second rank inversion.
- **Day-bucket monotonicity** (549 buckets, `MapAccum<INT, MinAccum<INT>>` +
  `MaxAccum`, one pass): `max(event_seq of day d) < min(event_seq of day d+1)`.
  Keep it, but demote its claimed coverage: it catches a gross multi-day scramble
  and **cannot** see the within-second inversion it was originally introduced for.
  The `id` check above is what sees that.
- **Pre-clamp non-negativity assert.** Compute `raw = t - last_update[src]` and
  raise if `(raw < 0).any()`; keep the clamp for `raw == 0` only (in seconds, ties
  are genuinely possible). Demote its justification: the cited evidence (0 of
  20,507 edges, raw delta in `[-708,-1]`) was a **reversed subtraction**
  (`last_update - t`), not a future edge, and citing one defect as evidence for
  another is the wrong-artifact-attribution error this repo names as its cardinal
  sin. Keep the assert anyway — it is one comparison, and with static relations in
  the neighbourhood the negative case is reachable by the `first_seen`
  initialisation path in §7.3.

### 7.5 The mid-epoch mode switch

Verified in the installed PyG: `train(mode=False)` flushes via
`_update_memory(arange(num_nodes))` then `_reset_message_store()`, and PyG's
`scatter(reduce="max")` uses `include_self=False`, so **any node with an empty
message store gets `last_update = 0`**. Today `reset()` at epoch start masks it;
under "memory resets at EPOCH start only, never at a split boundary" it will not,
and `ChunkedTGNMemory.train` reproduces the same flush in slices. Instrument the
fraction of nodes with `last_update == 0` immediately after each mode switch. The
fix: **run warm-up in `train()` mode under `torch.no_grad()`** so no switch happens
mid-stream, and run val and test as separate passes at the end.

---

## 8. Leak control in r4

Retiring D5 removes the project's **only non-temporal leak test.** Under D5 any
quantity could be audited by asking "is it label-free"; in r4 the R-GCN's node
input is the TGN memory and that memory is shaped by BCE gradients on `is_fraud`,
so every input to every layer is label-derived by construction and that question
now always answers "no". **Every leak question collapses into a TIME question**,
which is why §7.4's tripwires must be exhaustive and why D7.1 becomes a gate.

### 8.1 r3 decisions that SURVIVE

- **D0** survives unchanged, and it is load-bearing in a new way: it is the answer
  to the chargeback-lag claim (§8.2 D-L1). Training information reaching later
  scoring is what production does; the named hazard is **model-selection
  coupling**.
- **D1** survives. All splits resident in one instance; separation by cutoff, not
  by absence.
- **D2** survives, with its fitting-exclusion table intact and its *scope*
  narrowed: with the six builders gone, the surviving fitted quantities are
  exactly three — the stream feature scaler, `pos_weight`, and the ER run. All
  three are fitted on the **train window** and applied from its first event, which
  is a train-window-internal dependence the repo has already reasoned about and
  accepted (`stream.py:131-133`). **It is explicitly carved out** rather than left
  to be discovered by a new gate: one lens proposed a `param_max_event_seq`
  parameter-causality clause and never scoped it, under which
  `train.py:471`'s `pos_weight` (computed over every train batch's labels) and the
  scaler both fail on a design the repo defends. Scoped: the clause applies to
  **per-node state and per-relation admission**, not to train-window-fitted
  scalars, and every such scalar is named in `run_manifest.json`.
- **D3a** survives with an **INVERTED membership set.** In r3 the load-bearing set
  was `TARGET_EQUIVALENCE_GROUP` (relations reconstructing the link-prediction
  target). In r4 there is no such target; the load-bearing set is **every relation
  not advanced by the stream** — the three static Card↔Card relations, which are
  the complement of the r3 set. `schema_spec.assert_time_filtered` is KEPT (it
  takes the sampler's own record of what it filtered, never a hand-written list);
  only its membership set changes. Assert `untimed_sampled_relation_count == 0`.
  Redefining the group is not bookkeeping: keeping r3's set would assert the
  filter on the relations that no longer need it and omit it on the ones that do.
- **D3b** survives, satisfied structurally: memory and the neighbourhood are read
  **before** `update_state` and `insert`.
- **D3d** survives and gains an assertion: `memory.memory` must be a **buffer**,
  not an `nn.Parameter`, and must not appear as a gradient leaf in
  `optimizer.param_groups`. `TGNMemory`'s `num_nodes x memory_dim` table looks
  exactly like the lookup table D3d forbids and is not one — its values are a
  deterministic function of the node's event history through shared GRU weights,
  and an unseen card correctly reads the reset vector plus `memory_seen == 0`. The
  measured inductive reach makes this concrete rather than theoretical: 41.1% of
  test cards (5,287 of 12,868) never appeared in training, and 36.4% of test rows
  carried an unseen card or merchant.
- **D4** rules 1–5 survive verbatim. Rule 4 (a label may enter a feature only once
  its availability precedes the consuming event) now has **no consumer**, because
  r4 declares no label-derived feature at all; recorded so nobody reads its
  survival as permission.
- **D6** survives, all four bullets, plus the new §7.5 finding.
- **D7** survives and **D7.1 is promoted from a listed item to a GATE.** With D5
  gone, no artifact can be audited by inspection, so the only evidence that a
  reported lift is not pipeline leakage is that the same pipeline produces no lift
  on a regenerate where fraud is independent of topology
  (`structure_correlated_fraud = FALSE`). **A run without a paired null-structure
  run reports nothing.** This makes the generator's `--structure-correlated-fraud`
  flag a required deliverable (§9.5) — and it also means
  `gsql/validate/permutation_control.gsql` must be **rewritten, not deleted**:
  it overwrites every attribute §2 removes so it cannot install against r4, yet it
  is the repo's only structure-versus-activity-volume control (D7.2's sibling), and
  deleting it silently leaves the pivot with no answer to "is the memory carrying
  structure or activity volume" — the exact question the eight-arm result raised.
  This is one lens's missed item and it is a real gap.

### 8.2 r3 decisions RETIRED, with their reasons

- **D5 — RETIRED.** The new model is supervised by design, so bullet 1 (the label
  never enters the GNN) is void. Bullets 3 and 4 (negative-collision check,
  negative regime as a reported hyperparameter) die with the negatives. Bullet 5
  was a cost note. **Bullet 2 does not die — it changes shape**: the r4 "target"
  is the transaction being scored and its equivalents are the stream side-effects
  `memory.update_state` and `neighbors.insert`, so the `(type, reverse_type)`
  machinery is replaced by the score-then-update sequencing plus
  `stream_seam_violations`. D5's *silent* jobs get two explicit replacements:
  - **D5-R1, the no-feedback rule.** A supervised TGN's memory for an entity **is**
    a learned per-entity risk score persisted across the stream —
    `Merchant.fraud_proximity`, learned. It is legitimate **inside** the forward
    pass because it is updated only from strictly past events, never includes the
    seed's own contribution, and takes the label only through `theta`. It stops
    being legitimate the moment it is written out and joined back onto rows: at
    that point it is a label-derived entity aggregate whose cutoff nobody can
    state. **No artifact of this model — memory vector, node embedding, logit —
    may be exported, written to a TigerGraph vertex attribute, or joined onto a
    transaction row.** `LinkHead`, `objective == "link"`, `entity_embeddings()` and
    `replay_with_snapshots` are **removed, not merely unused**; leaving
    `objective="link"` as a live switch means the model can silently optimise
    something else. Note that D5 must be recorded as **retired**, not as "a
    legitimate declared override": `model.py`'s `*** 4a DELIBERATELY BREAKS D5 ***`
    framing only made sense while a D5-compliant sibling arm existed to be
    compared against, and the pivot deletes that sibling.
  - **D5-R2, the `raw_msg` allowlist.** Hash the **ordered** message-column list at
    model construction and compare against a frozen constant; separately assert
    its intersection with `{is_fraud, event_seq, unix_time, split_id}` and with
    every diagnostics column is empty. This is required because
    `FORBIDDEN_AS_FEATURES` **omits `is_fraud`** (`LABEL` is a separate constant at
    `features_meta.py:72`) and is **never** intersected with
    `stream.MESSAGE_COLUMNS`; its only consumer is
    `features_meta.py:751`'s intersection with `ALL_FEATURE_COLUMNS`, which r4
    deletes. So "grow `FORBIDDEN_AS_FEATURES`" is inert on its own — the grown set
    needs a *new* reader, and that reader is this assertion. Adding `is_fraud` to
    `raw_msg` is the fastest way to destroy this project and it would look like a
    triumph: memory becomes a per-entity fraud blocklist and the loss curve is
    excellent. It is also what makes the warm-up window sound — warm-up rows
    update memory and are never scored, and the **only** reason their labels
    cannot leak into training is that memory carries no label information at all.
- **D3c — RETIRED with its reason.** Target/reverse edge exclusion existed for the
  link-prediction arm; there is no target relation, no `REVERSE_EDGE` on any
  message-passing key (both card↔merchant orientations are derived in-process),
  and no edge masks. `TARGET_RELATION`, `TARGET_EQUIVALENCE_GROUP` and
  `exclusion_pairs()` go with it. Note the dependency: `assert_time_filtered`
  interpolates `TARGET_RELATION` in its error message and
  `schema_spec.py`'s module validation requires it, so the function must be
  reworded in the same commit that deletes the constant.
- **D8.1 (`Payment_Transaction.visible_from_event_seq`) — RETIRED, never
  implemented.** Verified: it appears in exactly one place in the repo,
  `docs/DECISIONS_LEAK_CONTROL.md:145`, and in no DDL and no query. Its purpose
  was to unify the filter expression across forward-chaining folds, validation and
  test; forward chaining is gone and the stream position replaces it for the
  transaction itself. **Its argument is the best thing in D8 and is carried over
  intact to the static relations**: one identically-named field on every
  filterable element, so the filter expression is byte-identical for warm-up,
  train, val and test, and a bug fails loudly on training data instead of quietly
  on test data. That is why §4's derived relations all use the same
  `onset_event_seq` / `resolved_at_event_seq` admission shape rather than a
  per-relation invented name. Leaving a specified-but-absent attribute in the
  record is how someone re-derives it as a requirement in six months.
- **D8.2–D8.6 (`Ctl_Feature_Snapshot` fields) — RETIRED.** Specified, never
  implemented (they appear only in the two docs). Replaced by
  `run_manifest.json` + raising assertions (§5).
- **D8.7 (edge-level `train_mask`/`val_mask`/`test_mask`) — RETIRED** with D3c.
  `Card_Merchant_Transaction.split_id` goes with it: a second copy of the split
  with its own default is the same hazard as the deleted
  `is_train`/`is_val`/`is_test` triplet.
- **D-L1: the dormant label block — RETIRED, and deleted from the DDL.**
  **[PICKED]** — the sharpest contradiction in the whole set. One lens wanted
  `label_available_event_seq` added and the block activated, with a
  `split_id == 4` label-pending tail and a "matured fraud count" merchant feature.
  Refuted, and the refutation wins on three independent grounds: (a) **D0** already
  says lag is a train-time realism issue, not a leak — training on `is_fraud` at
  `t` does not inflate the reported test metric, because test rows are strictly
  later and the model reads no label at inference; (b) at a 90-day p50 the tail
  removes ~3 of 10 train months of loss from a corpus with ~47,000 positives
  total; (c) as specified, `label_available_unix_time > 0` **is** `is_fraud` bit
  for bit, and `label_resolution_status = "confirmed_fraud"` names the label in a
  string — so activating it puts an exact label duplicate on the one object every
  consumer reads. r3's protection was never discipline; it was that **nothing
  writes them**. So: delete both columns, and if right-censoring must be
  measurable, the generator writes the lag distribution to
  `data/corpus/diagnostics/` where the same three enforcement layers as
  `fraud_mechanism` apply (§9.3). The `Merchant.fraud_proximity` pressure this was
  meant to relieve is refused separately in §10 — including on the additional
  ground that a count of matured frauds **at** `M` is near-zero precisely for a
  breached `M`, because contagion frauds land at OTHER merchants.

### 8.3 NEW r4 decisions

- **D-N1 (the static-PII-relation question, RESOLVED).** Device / IP / Phone /
  Street_Address co-use enters the model as **one** derived Card↔Card relation key
  with a per-kind multi-hot (§4.5), exported **long** so the multi-hot and the
  min-degree are aggregated per seed rather than baked in, admitted strictly by
  `onset_event_seq < seed.event_seq` with `onset = MAX` of the two attachment
  stamps and `MIN` over admitted endpoints, hub-capped at 1000 parties, and
  **conditional on the generator emitting per-attachment stamps**, verified by the
  distinct-stamp gate in §4.6. `edge_time_basis` is refused. Party↔Party co-use
  relations are retired: Party is not an event endpoint, so its memory is
  permanently the reset vector.
- **D-N2 (the `connected_card_count` question, RESOLVED).** `connected_card_count`
  and its five siblings are **deleted from `Resolved_Entity` and not replaced by a
  column anywhere.** Three candidate replacements were proposed and all three are
  refused: recomputing it once at the train/val boundary is *worse* than the
  corpus-wide version, because its magnitude is then bounded by
  `(boundary - corpus start)` so the column encodes which side of the boundary the
  row sits on (`card_row_temporal.gsql:18-25`'s exact objection); a per-seed
  `row_entity_card_count` on the fact table is refused on cost (a 3-hop identity
  traversal per row at 36M rows is the shape costed at 21–72 days per epoch, and
  "the sampler already walks it" is false — the sampler is in-process PyG, not
  GSQL, and a capped sampler yields `min(true_degree, cap)` anyway) and on a
  broken sentinel (its "0 never occurs, the minimum is 1, the seed's own card"
  claim fails on every card's first transaction under a strict `<` filter, so
  ~260,000 rows conflate 0 with the `-1` sentinel); and the vertex-side
  build-cutoff form is the leak `schema.gsql:926` names. **The quantity reaches
  the model as the sampled degree of `same_holder` and `same_entity`, which is
  what the R-GCN sees natively**, plus `holder_card_count_at_onset` and
  `entity_member_count_at_resolve` as edge features. This refusal has a real cost
  and must be **stated in the report rather than quietly absorbed**:
  `cre_distinct_pii_count` (28.1% of the graph arm's gain) was computed from the
  refused form.
- **D-N3 (identity-relation fan-in is NOT last-N).** The static relations must be
  taken **in full up to a hard cap**, with truncations **counted and reported**,
  not gated to zero. Last-N or a fan-out cap makes the sampled degree
  `min(true_degree, cap)`, so with rings at up to 12–150 members and a cap of 10
  the model sees 10 for every large ring and the signal saturates exactly where it
  matters most. Card↔Merchant needs last-N because one merchant reaches ~10% of
  cards; the identity relations are O(200k) edges in total and need no cap for cost
  reasons at all. This is a **utility** finding, not a leakage one, and must not
  be settled on test.
- **D-N4 (the ER cutoff residual, DECLARED not hidden).** With the builds gone,
  `Same_As` is computed **once over the whole corpus** and
  `resolved_at_event_seq` does the temporal work per seed. Two residual
  future-dependences are declared: (a) `03_match_parties.gsql`'s blocking predicate
  (`1 < outdegree(@@edge_type_set) < pii_low_connections_limit`) and
  `export_graph_edges.gsql`'s 1000-party hub exclusion are **corpus-final degree
  statistics**, so a pair admitted (or hub-excluded) by a degree it only reaches in
  month 14 is future-dependent admission at rank 100; (b) `resolved_at_event_seq`
  records when the **evidence** became available, not when the **match decision**
  was computable. Mitigation: set `pii_low_connections_limit` and the hub cap from
  a **warm-up-window** degree measurement rather than from corpus-final degrees,
  record both thresholds and both degree distributions in `run_manifest.json`, and
  report the residual in the docs. No lens raised this; it is the largest declared
  residual in r4.
- **D-N5 (diagnostics are physically separated, and the gate is an ALLOWLIST).**
  Three layers, none of them discipline: (1) the diagnostics are **not in the
  artifact the trainer opens** — `data/corpus/stream/` and
  `data/corpus/diagnostics/` are written by different functions and the stream
  loader has no code path that reads the diagnostics directory; (2) the stream
  loader asserts `set(parquet.columns) == STREAM_COLUMNS` **exactly** and raises on
  any unexpected column — an allowlist is the only version that catches a column
  nobody anticipated, whereas a deny list catches only the ones already regretted
  (`features_meta.py:552-558` is the maintainer conceding this, having to keep
  listing `home_lat`/`home_lon` "so a future edit that reintroduces them cannot
  make them features by accident"); (3) the diagnostics are **not in the DDL**, so
  no GSQL query can read them and no export can project them, and adding one
  requires a schema change, which in this repo is drop-and-recreate.
- **D-N6 (benign co-use is a corpus requirement, not a nicety).** If the only
  parties sharing phone+device+address are planted ring members, then the mere
  **existence** of a `shares_pii` edge is the ring label and no argument about
  onsets, degrees or multi-hots can rescue it. `fraud_mechanism` labels only
  frauds, so it cannot produce a precision number for the relation. The generator
  must plant households, offices and shared-landline noise at a declared rate, and
  emit a benign-co-use group diagnostic. Gate: **`P(ring member | shares a device) < 0.05`**
  and the same for each other kind. A refuter's missed item, aimed at the lens's
  own centrepiece relation.
- **D-N7 (`split_id` domain and the loss mask).** §1.2.
- **D-N8 (`stream_seam_violations` and the ordering gate set).** §7.4.
- **D-N9 (test is read once, and the six sub-windows are one report).** The pivot
  buckets test into six rolling-origin sub-windows. Six reported numbers are six
  selection opportunities and a larger contamination surface than the
  mechanism-stratified metrics: leak rule 5 applies directly. Record
  `test_pass_count == 1` in `run_manifest.json`, read mechanism-stratified and
  sub-window numbers on **val** for any architecture choice, and report the test
  sub-windows once, together, after selection is closed. A refuter's missed item.
- **D-N10 (weights and memory provenance before test).** `rebuild_memory` exists
  (`train.py:246-261`) because restoring the best **weights** is not enough:
  memory is state, and the memory in the model was built by the last epoch's
  weights, so a test pass from that memory "trains, scores and exports without any
  error". Before the test pass: hash the `state_dict` and compare against the
  best-val checkpoint; assert the replay covered exactly `[warm-up, train, val]`
  from a cold reset; and assert `memory.last_update.max() < first_test_unix_time`,
  which catches both a missing reset and the catastrophic case where the replay
  runs **through** test and test is scored from memory containing itself. Note the
  benign inverse for contrast: resetting at the val boundary scores val from cold
  memory and **depresses** the metric — train/serve mismatch, not leakage.

---

## 9. Generator output contract

### 9.1 Files

Written under `data/corpus/`, seeded, with one `manifest.json`.

**Graph load (TigerGraph):** geography 5 (`states`, `cities`, `zipcodes`,
`zip_to_city`, `city_to_state`); merchant 4 (`merchants`, `merchant_locations`,
`merchant_has_location`, `location_in_city`, `location_in_zip` — 5); party/card 3
(`parties`, `cards`, `party_has_card`); PII values 11; PII edges 11; geography-on-party
3 (`party_has_std_city|postcode|state`); fact 1 (`transactions`). **No**
`merchant_categories` / `merchant_assigned` (deleted, §2.3), **no**
`has_interaction_with_merchant` (edge deleted), **no** separate
`card_send_transaction` / `transaction_to_merchant` files.

**Model artifacts (parquet, never loaded):** `stream/` (the trainer's input),
`pairs/` (`card_number`, `merchant_id`, `first_unix_time`, `first_event_seq`,
`pair_home_distance_km` — ~7M rows, joined into the stream), `static_relations/`
(three files: `same_holder`, `same_entity`, `shares_pii` — the §4.3–4.5 column
lists, ~200k rows total, emitted by the export **or** by the generator with the
export as reconciliation), `diagnostics/` (§9.3).

Do not emit the transaction edges as separate files: the loading job creates the
`Payment_Transaction` vertex **and** both endpoint edges from the same line, which
is 2×36M fewer lines (~1.5 GB) and makes exactly-one-Card and exactly-one-Merchant
true **by construction** — the pair of counters `assert_cardinality` exists to
check.

### 9.2 Load order, and `event_seq` construction

**Load order, five phases** (TigerGraph upserts unseen endpoints with schema
defaults, so loading the fact table first gives every `Card`
`first_seen_unix_time = 0`, and a `0` stamp passes every
`first_seen_event_seq < cutoff` predicate **including cutoffs before the entity
existed** — a silent, metric-improving failure):

1. `State`, `City`, `Zipcode`, then `Zip_Assigned_To_City`, `City_Located_In_State`.
2. `Merchant`, `Merchant_Location`, `Merchant_Has_Location`, `Location_In_City`,
   `Location_In_Zip`.
3. the 11 PII value vertices, then `Party`, then `Card`, then `Party_Has_Card`,
   then the 11 PII edge files, then `Party_Has_Std_*`.
4. `transactions` (vertex + both edges, one job).
5. `assert_cardinality`, `assert_edge_stamp`, the day-bucket gate, the
   `id == 't%09d' % event_seq` gate, the per-attachment-stamp gate (§4.6).

**`first_seen_*` is a second pass.** `first_seen_event_seq` on a dimension vertex
is the rank of a **real transaction** — the min over transactions referencing it —
so the generator must complete the stream and the ranking **before** it writes any
vertex file. It must never be `0`. Two corrections to one lens's version of this
rule: `Merchant_Location` is **unreachable** from any transaction (r3 deleted
`Transaction_At_Location`), so its `first_seen_*` is set from its merchant's; and
a `Card` with **zero** transactions is **legal**, not a generator bug — it is the
"issued and sat unused" shape `opened_unix_time` exists to expose, and cards are
opened through the last day of the window.

**`event_seq` construction, five steps, in this order:**

1. generate every event with a **microsecond-resolution** float timestamp from the
   intra-day / intra-week / holiday seasonality model;
2. sort by that float;
3. `event_seq = arange(1, N+1)` over the sorted index — a dense permutation **by
   construction**, not by a groupby that could produce a duplicate-plus-gap pair;
4. `id = 't%09d' % event_seq`, zero-padded so lexicographic order equals numeric
   order;
5. `unix_time = floor(float timestamp)`.

Why step 4 is the load-bearing one: **if ids are assigned in generation order and
the six mechanisms are stamped in a post-processing pass, fraud rows sort late
within their second and the label enters the ordering key** — and
`assert_cardinality`'s `min == 1`, `max == N`, `sum == n(n+1)/2` checks **all
pass**, because the result is still a permutation. Deriving the id from the rank
makes that unreachable rather than merely avoided. The scale is not marginal: at
~0.76 events/second, **~33% of occupied seconds hold two or more events and ~19M
rows (about half the corpus) sit in a tied second** — one lens published 15% and
~5M for these, both wrong by 3–4×, and the corrected figures make the case
stronger.

Arithmetic headroom: at `n = 36e6`, `n(n+1)/2 = 6.48e14` and the intermediate
`n(n+1) = 1.30e15`, both far inside 8-byte signed INT. Leave the INT accumulators
alone; DOUBLE's exact-integer break for a dense sum is `n = 134,217,728`.

Ordering consequence to record: `id` is now monotone in time, hence an absolute
calendar proxy, so it stays in `METADATA_COLUMNS` and never reaches the model.

### 9.3 Diagnostics (never loaded, never in the DDL)

`data/corpus/diagnostics/`, keyed on `transaction_id` or an entity id:

| File | Columns |
|---|---|
| `fraud_mechanism` | `transaction_id`, `mechanism`, `episode_id`, `days_since_exposure`. Exactly one row per fraud |
| `merchant_compromise_episodes` | `episode_id`, `merchant_id`, `breach_start_unix`, `breach_end_unix`, `exposed_card_count`, `converted_card_count` |
| `card_exposure` | `episode_id`, `card_number`, `exposing_transaction_id`, `exposing_unix_time`, `converted`, `conversion_unix_time` — this is what makes `contagion_path_reach` computable |
| `rings` | `ring_id`, `flavour` (document / infrastructure), `party_id`, shared endpoints, `burst_start_unix`, `burst_end_unix` |
| `card_testing_episodes`, `bust_out`, `takeover_episodes` | per §9.5 |
| `benign_co_use_groups` | household / office / shared-landline groups, for D-N6's precision number |
| `label_latency` | `transaction_id`, `label_available_unix_time`, `label_resolution_status` — the retired DDL block, relocated |

**Sentinel rule, corrected.** One lens wrote `fraud_mechanism` as
`INT DEFAULT -1` with "`-1` = not a planted fraud (the correct value on every
legitimate row **and** on the i.i.d. baseline arm)", which makes ~4,700 i.i.d.
frauds indistinguishable from ~36M legitimate rows — exactly the failure the
column exists to fix. Because these files are **fraud-only** (one row per fraud),
the domain is `0..5` for the six mechanisms with no "not fraud" value needed, and
the assertable invariant is `row_count(fraud_mechanism) == count(is_fraud == 1)`.
Same correction for a contagion source id: use a nullable/absent column in a
fraud-only file rather than `""` meaning two things, so
`contagion_path_reach` can compute its own denominator.

`fraud_mechanism` is the **most attractive and most destructive** column in the
corpus. It is also **load-bearing for the report**: per-mechanism recall on
contagion (35%, the only two-hop signal) against the i.i.d. arm (10%) is the
number that decides whether the graph earned anything, and an aggregate AUC-PR
cannot distinguish "caught contagion" from "caught card-testing twice as well and
contagion not at all" — which is precisely how the eight-arm run's zero-GNN-information
result could have been misread. Second-order hazard: **reading per-mechanism recall
on TEST and then choosing an architecture from it is selection contamination**
(leak rule 5), so mechanism-stratified numbers are read on **val** and reported
once on test (D-N9).

### 9.4 Stream parquet contract

`STREAM_COLUMNS`, asserted for **exact** set equality by the loader (D-N5):

- keys/ordering: `transaction_id`, `card_number`, `merchant_id`, `event_seq`,
  `unix_time` (int64), `split_id`
- label: `is_fraud` — **and this is the one place the label rides with the
  features**, which is unavoidable (it is the supervision) and is why the
  `raw_msg` allowlist hash (D5-R2) is the actual protection, not the file boundary
- fact features: `amount`, `use_chip`, `error`, `is_online`
- pair feature: `pair_home_distance_km` (`-1` = no coordinates, online merchant)
- the 11 row-temporal columns
- provenance: `row_block_written` (BOOL). One block-level detectability bit for
  the whole family, because the family needs `-1` to mean UNDEFINED (a gap that
  does not exist on a first transaction) and therefore **cannot also** use `-1` to
  mean "not computed" — the current contract papers over that collision by testing
  both against the same value. Gate: `count(row_block_written == FALSE) == 0`. It
  belongs in `FORBIDDEN_AS_FEATURES` alongside `build_id`.

Sentinel discipline inside the block: `-1` = UNDEFINED, `0` = a TRUE KNOWABLE
ZERO, applied **uniformly**. One lens gave `row_card_amount_24h` a `0` default
while its siblings got `-1`, which collapses "not written" with the true zero on a
first transaction; with `row_block_written` present, every member uses `-1` for
undefined and writes true zeros explicitly.

### 9.5 Distribution parameters

**Merchants (25,000).** Reach is the constraint; volume follows.
Implement as a **finite rank-Zipf normalised by the generalised harmonic
`H(s, 25000)`, never by `zeta(s)`.** The load-bearing catch, and it is correct:
`numpy.random.zipf(a)` samples `P(k) ∝ k^-a / zeta(a)`, so `a = 2.0` puts
`1/zeta(2) = 60.8%` of all draws on rank 1 and `a = 2.5` puts `74.5%` there —
implementing the brief's "exponent 2.0–2.5" that way would give one merchant
61–75% of the corpus, **strictly worse** than the 51%-of-cards degeneracy being
fixed. **Do not publish an `alpha → s` formula**: one lens derived
`s = 1/(alpha-1)`, which is neither of the two standard mappings
(`s = 1/alpha` for order statistics of a tail-index-`alpha` size distribution;
`a = alpha + 1` for a discrete pmf), and then used `s = 0.52`, outside its own
derived range. **`s` is chosen to satisfy a GATE, and the gate is the authority:**
top-merchant **card reach** in `[8%, 12%]`. At repertoire 27 and 260k cards,
`s ≈ 0.52` satisfies it (`H(0.52, 25000) ≈ 266`, `p(rank 1) ≈ 0.377%`, reach
≈ 25,009 cards ≈ 10.2%); the value is recorded in the manifest as a fitted
parameter, not derived. Additional gates: `top_merchant_txn_share < 0.15`.
**Say in the report** that real top-merchant household reach is far higher (US
panel data puts the largest grocer near 90% of households annually), so 8–12% is a
**deliberate understatement** chosen to keep the graph non-degenerate — a
modelling choice, not a measured fact. Physical merchants are restricted to the
card's home city plus a ~5% out-of-area tail, which is what makes
`pair_home_distance_km` informative.

**Categories (24 levels)** with per-category log-normal amount parameters
(median, sigma) and per-pair repeat rates, keyed on `mercat_code`. Two constraints
must be **solved jointly, not asserted separately**: a card's transaction count is
fixed both by its intensity and by the sum of `repeat_c` over its repertoire, and
these over-determine each other — an occasional card at 2.2/month over 18 months
has 39.6 transactions across 27 pairs (1.47/pair), while the category table's
subscription rate of 17 would consume 43% of that card's entire budget from one
merchant. **Resolution: repeat rate is conditioned on card intensity, and the
repertoire size is solved per card**, with the manifest recording realized
first-visit share rather than a nominal 27. The sigmas are **modelling choices**
and must be reported as such.

**Cards (~260,000) and parties (200,000).** 1.33 cards/party (75/19/5/1% at
1/2/3/4–6) — a **modelling choice** representing one issuer's share of a wallet,
not a population figure (real US adults hold ~3.8 credit cards). Two-state Markov
dormancy; 18% closed mid-window (14 points routine, 4 points fraud-driven); 55%
of cards opened before the stream starts, 45% during it.

**Corpus size: 36,000,000 is a TARGET, and the intensity model is solved to hit
it.** One lens's 36M identity assumed all 260k cards were exposed for all 549
days, which its own `opened_unix_time` block denies — 45% opened mid-window
average ~9 months of exposure and 18% close early, so the naive product lands near
25–28M. The brief fixes 36M, so per-card intensity (or card count) is the free
parameter. Gate: realized total within 0.5% of 36M, recorded in the manifest.

**Splits.** Four UTC boundaries in the manifest; warm-up 92 / train 304 / val 61 /
test 92 days. Row counts are **not** proportional to days, because the holiday
multiplier puts Nov–Dec in both train (Y1) and test (Y2). `assert_cardinality`'s
per-split histogram is compared to the manifest for **exact** equality — the
dangerous direction is real training rows mislabelled 3, which silently shrinks
the training set and reads as a modelling result, and only the exact count catches
it.

**Seasonality.** Two-peak intra-day (peak:trough ≈ 15:1), intra-week with Fri/Sat
highest, an annual Nov–Dec ramp peaking ~1.55 with a Dec 25 dip. **Fraud
PREVALENCE is held flat** at 0.10–0.17% every month, with all 18 monthly values in
the manifest: the holiday multiplier raises volume, not rate, so `split_id` cannot
become a partial label proxy. **The split geometry is favourable and must not be
lost**: train contains the Nov–Dec Y1 peak and test contains the Nov–Dec Y2 peak,
while warm-up and val contain none, so both fitted and scored windows see one
holiday season. Record the boundaries and the multiplier curve so a future window
shift is visible.

**Fraud: 0.13% ≈ 46,800 rows over ~15,500 cards.** Six mechanisms with the
brief's shares. Two design points that are **not** free parameters:

- **The ring mechanism must be SPLIT, not "phone+device+address" uniformly.**
  `Party_Has_Phone_Hash` **is** on the ER match surface, so a ring sharing a phone
  collapses into ONE `Resolved_Entity` — which `schema.gsql:836-846` names as the
  failure that *deletes the structure the model exists to detect*. So ~40% of
  rings are **document rings** sharing phone/phone-hash/address/birthdate, which
  ER **does** merge, and which is what makes `same_entity` load-bearing; ~60% are
  **infrastructure rings** sharing 1–2 devices and 1–3 IPs (and often an address)
  with **no** phone/name/DOB overlap, so ER leaves them singletons and they are
  reachable only via `shares_pii`. Both relations then carry distinct structure and
  neither is redundant.
- **Contagion strength must be gated, not maximised.** Oracle check: score 1 if
  this card transacted at a merchant inside a compromise window strictly before
  this transaction, else 0. That oracle's test AUC-PR must be **under 0.35** and
  its precision **at or under 0.02**. If the relational mechanism is strong enough
  that a 2-hop reach solves the task, the model measures the generator.

### 9.6 What the generator must deliberately NOT do

1. **Not** stamp all of a party's `Party_Has_*` edges with one value (§4.6). This
   is the single requirement without which the entire static-relation design
   reverts to the r3 leak.
2. **Not** make PII co-use a ring indicator: plant households/offices/shared
   landlines at a declared rate and pass D-N6's `P(ring | shares device) < 0.05`.
3. **Not** truncate a fraud card's history at its last fraud — that is
   survivorship leakage and the single most effective way to fake a good result.
   ~25% of fraud cards must keep transacting legitimately afterwards.
4. **Not** draw `error`, `use_chip`, `amount` or `opened_unix_time` conditional on
   `is_fraud`. Gates: within each category, two-sample KS between fraud and
   non-fraud log-amount < 0.20; single-column test AUC-PR of `amount` alone
   < 0.010; the fraud amount distribution's 1st and 99th percentiles both strictly
   inside the non-fraud percentiles for the same category; no level of any
   categorical has `P(fraud|level) > 0.10` unless that level is also carried by
   ≥100× as many legitimate rows. Decline-code lift is **allowed** at 1.4–1.6× (it
   is real); 20× is a generator artefact.
5. **Not** place fraud amounts outside the legitimate mass: ~4.5% of **all** rows
   must be below $5.00 so a $1.00 probe is not a fraud flag, and bust-out terminal
   amounts must sit inside the card's own category-mix 99th percentile.
6. **Not** re-draw anything for the i.i.d. arm. Those 4,680 rows are a **simple
   random sample from the completed stream** — no re-drawing of amount, merchant,
   time, category, error or `use_chip`. Their job is to be undetectable: they are
   the irreducible-error floor that caps achievable recall. Making them "a bit
   detectable" so the headline number looks better is refused. Note they are **not**
   D7.1: a 10% i.i.d. subset inside a corpus whose other 90% is structure-correlated
   measures recall on unstructured rows, not the presence of pipeline leakage. One
   lens claimed D7's name for it; that would retire the actual control silently.
7. **Not** compute the row-temporal block from the full timeline. It comes from the
   **same forward scan** that plants the mechanisms, so a bug computing it
   acausally would be silent; `card_row_temporal.gsql` is retained as a
   reconciliation on a sampled slice, and the sample size must be recorded (a
   100k-row check covers 0.3% of 36M, which is a weak check honestly labelled
   rather than a strong one assumed).
8. **Not** emit `is_fraud`-derived quantities anywhere except
   `data/corpus/diagnostics/`.
9. **Not** default `event_seq` or `unix_time` to 0. Gates:
   `min(event_seq) == 1`, `count(unix_time == 0) == 0`. `stream.py` sorts on
   `event_seq` with no such predicate today, so a 0-stamped row sorts to the head
   of the stream and is scored and absorbed into memory before everything else; in
   seconds a `unix_time` of 0 additionally makes `t - last_update` negative and
   fires §7.4's pre-clamp assert on a data defect nothing names.
10. **Not** exceed `card_row_temporal`'s `heap_capacity` silently. Record the
    busiest card's transaction count in the manifest and read the parameter from
    it. (Demote one lens's framing: the failure is **not** silent —
    `card_row_temporal.gsql:97-102` says `HeapAccum(cap, ut ASC)` keeps the
    smallest on overflow so truncation drops trailing rows, which the row-count
    reconciliation catches loudly, and `cards_truncated_MUST_BE_ZERO` gates it. It
    is a tunable parameter with a loud gate, not a structural blocker.)

---

## 10. REFUSED — attractive attributes that must not be added

Each with the reason, so a future reader does not re-propose it.

| Refused | Reason |
|---|---|
| `Merchant.fraud_proximity`, `recent_fraud_rate_30d`, `is_breached`, `breach_window_start/end`, `exposed_card_count`, or any merchant-level "recent fraud among my cards" | Permanently refused, and r4 makes the temptation **stronger** because this is the column that would make contagion a 1-hop problem. A merchant-level aggregate cannot exclude the contribution of the transaction reading it, so a fraud row reads a proximity its own label helped create (leak rule 2); and it is a direct function of OTHER rows' labels with no availability timestamp (leak rule 4). Breach windows are worse: the generator **plants** them, so they are the label's cause, hence strictly worse than the label. Additionally — and this kills the "matured fraud count" workaround on its own merits — **contagion frauds land at OTHER merchants**, so a count of matured frauds at `M` is near-zero precisely for a breached `M`. The answer to contagion is a wider merchant fan-in (§6.6), not a label aggregate |
| `Payment_Transaction.fraud_mechanism` / `mechanism_group_id` / `contagion_source_merchant_id` / `days_since_exposure` | Direct decompositions of the label on the one object every consumer reads. Diagnostics parquet (§9.3), enforced by D-N5's three layers. A naming convention (`diag_*`) is a comment |
| `Payment_Transaction.label_available_unix_time` / `label_resolution_status` / `label_available_event_seq` / `label_latency_days` / `split_id == 4` | §8.2 D-L1. `> 0` **is** the label |
| `Card.ever_fraud`, `Card.fraud_count`, `Party.is_fraud`, `Resolved_Entity.fraud_count` | Leak rule 2, and structurally absent today ("DELIBERATELY NO `Party.is_fraud`"). An entity-level flag tells every transaction on that card whether the card was EVER fraudulent, including rows *before* the fraud and the legitimate ones after the dispute — which also undoes the 25%-continue-after-fraud rule |
| `is_fraud` (or any function of it) in `raw_msg` | The single most destructive change available and the most natural-sounding ("the model should remember this card had a fraud"). `raw_msg` is written into `msg_store` and replayed into memory, so one labelled event contaminates that card's and that merchant's state for **every** subsequent event — a permanent leak, not a per-event one, with an excellent loss curve. Enforced by D5-R2 |
| `Device.blocked_unix_time`, `IP.blocked_unix_time`, `Device.is_fraud_device` | Deleted in r3; the account-takeover mechanism is the excuse someone will use to bring them back. A blocklist entry is written AFTER fraud is confirmed, so the flag is a function of the label and "will look like your best feature". If a real block timestamp ever arrives, every read must be gated on `blocked_unix_time > 0 AND < seed.unix_time`, and it still may not enter `endpoint_party_degree_at_onset` |
| `Card.max_travel_velocity_kmh`, `Card.impossible_travel_count`, any per-card velocity column | Card-level aggregates against a per-transaction label: "this card had one suspicious hop at some point" cannot say WHICH row is fraud, and as a node feature the same value reaches every one of that card's rows unchanged. The permitted form is row-anchored, computed in the same forward scan as `row_card_gap_seconds` |
| any new `*_count` / `*_total` / `*_amount` on `Card`, `Merchant`, `Party` | With no builds there is no cutoff to recompute them under, so any such attribute is a whole-corpus aggregate: "this card WILL make 1,880 transactions". This is the category the next reader will propose most, because `Card` and `Merchant` now have almost no attributes and that feels wrong. It is not wrong — the R-GCN's node input is the memory vector by design, and memory is the component whose job is per-entity state |
| `Card`/`Merchant` `nbr_*` and `fastrp` as GNN node inputs | `schema.gsql:242` concedes a 1-hop mean **is** one GNN layer with weights fixed at 1/degree; feeding it as a node input double-counts layer 1. `fastrp` ran on the degenerate `Card_Card`. The whole 37-column graph family measured +0.0098 |
| `t_year`, `t_month`, `t_quarter`, absolute `unix_time`, `event_seq`, `id`, `split_id`, `first_seen_*` as features | An absolute stamp is a calendar proxy on a temporally split dataset, and this is the **only** refusal in the project with a measured price: `t_year` cost 0.011 AUC-PR to undo. `t_month` is **not** saved by being cyclic — on an 18-month corpus split by calendar time, test lands in Oct–Dec Y2 and month-of-year separates the splits almost perfectly. Hour-of-day and day-of-week **do** survive, as sin/cos. `first_seen_*` are refused as features by name in `schema_spec.py:88` ("the model would learn cards first seen later are riskier") and are KEPT as filter/ordering/assertion inputs — that distinction is the whole content of the refusal |
| `Payment_Transaction.use_chip_code` / `error_code` / `entry_mode` / `auth_response` / `verification_flags` / `is_recurring` | `use_chip` and `error` already ship and are already `FACT_CATEGORICAL`; the stated problem (a one-hot width discovered from data) is exactly what `features_meta.py` exists to solve, so the fix is a declared vocabulary plus an assert in Python, not a schema migration and a 36M-row reload. `entry_mode` additionally declares two undefined codes for one condition (`-1` and `0 unknown`). `auth_response` is the issuer's decision **on the event being scored** — it does not exist at scoring time, and the proposed remedy (soften the generator until single-column AUC-PR drops under 0.05) inverts D7 from detection into calibration. `verification_flags`'s `-1` sentinel is **all bits set** in a bitmask, byte-identical to "everything attempted and matched", and its `*_match`/`*_passed` bits are response-side, hence un-gateable per bit inside one INT. Prior declines reach the model legitimately as `row_card_decline_count_1h` |
| `Payment_Transaction.device_key` / `ip_key`, `Card_Used_Device`, `Card_Used_IP`, `Transaction_From_Device` | The premise is false against the DDL: `Party_Has_Device` and `Party_Has_IP` already carry `edge_unix_time` and `edge_event_seq` (`schema.gsql:1033-1036`), and the derived co-use relations are timestamped at the second attachment and **declared** with a `time_attr` in `schema_spec.py:275-288` — D3a's hazard is about relations exported without *declaring* a time attribute, which is already closed. The relation it buys (`Card -> Device -> Card`) also contradicts `schema_spec.py:266-274`'s explicit refusal of Device/IP as node types, is the featureless-node embedding D3d names as the anti-pattern, and has **no representable input** in a model whose R-GCN node inputs are memory vectors. Per-transaction device would be 36M more edge objects (~24% on the whole graph) for a 10% mechanism |
| `Party_Has_Std_City` / `_Postcode` / `_State` as PII co-use kinds | This is the direct answer to "a shared DEVICE is far stronger evidence than a shared CITY": the city relation is not down-weighted, it is **EXCLUDED**. `schema.gsql:1041` forbids them in the identity edge set because ~8,000 parties over a few dozen cities is ~100 parties per city; at 200,000 parties it is 25× worse. Admitting them would make the multi-hot a near-constant column and blow `endpoint_party_degree_at_onset` past the hub cap on every row. Geography's useful form already shipped and is **per-pair**: `pair_home_distance_km` |
| four separate relation keys for the PII kinds | §4.5. `aggr="sum"` over three parallel edges is three times the magnitude with **no** representation of the conjunction that defines the ring mechanism |
| `shared_endpoint_count` / `shared_device_count` / `shared_ip_count` on a derived edge | A whole-corpus count on a time-gated edge: two cards sharing a device in month 3 and a phone in month 16 carry `2` on an edge admitted at month 3. That is the `Has_Interaction_With_Merchant.txn_count` trap, on the ring channel, where the count is exactly the quantity that grows as the ring assembles. Replaced by per-seed aggregation over the long-format export (§4.5). It is also constant on `same_holder` (a card belongs to one party) |
| `Has_Interaction_With_Merchant.txn_count` / `total_amount` as edge features | Both summarise the whole build window, not the pre-`t` history, and no sampler filter fixes it: filtering on `last_event_seq` deletes the pair's legitimate past, and `first_event_seq` admits the pair while leaving the counts window-wide. The causal substitute is `row_pair_txn_count` |
| `Resolved_Entity.connected_card_count` / `member_count` / `distinct_pii_count` in their declared form, and a per-row `row_entity_card_count` / `row_entity_pii_count` replacement | §8.3 D-N2, including the stated cost |
| `nn.Embedding(num_cards, d)` or any learnable per-node ID embedding, including "just for cards with enough history" | D3d, and it is not merely a rule: 41.1% of test cards never appear in training, so a lookup table has **no row** for them — the architecture does not just leak, it does not function |
| target/label encoding of `merchant_id`, category, `use_chip` or `error`; a learned merchant embedding; `merchant_id` one-hot | `fraud_proximity` in tabular clothing, and a 25,000-way identity is entity fingerprinting: `entity_scale.py` measured `avg_txn_amount` alone acting as a primary key for 14,363 cards, with train ROC-AUC rising 0.904 → 0.983 while test **fell** 0.896 → 0.829. The eight-arm era also measured the model routing around a missing feature by memorising merchant identity, so this is a known attractor. The category one-hot is the sanctioned substitute |
| category one-hot on the card↔merchant **edge** | Category is a property of the destination **node**. On the edge it is constant per merchant, which hands attention a low-cardinality merchant-identity proxy |
| denormalising `row_amount_z` / `row_pair_txn_count` / `pair_home_distance_km` onto a 36M-edge relation | The stream tensor is built from the fact-table export joined to the row-temporal output (by `event_seq`) and the pair file (by `card_number` + `merchant_id`). Copying three columns onto 36M edges to save a pandas join is the coordinates mistake in a new costume: a join key is derivable from nothing and earns a copy, a derived feature is not |
| `Merchant_Location.lat/lon` copied onto `Payment_Transaction`; cardholder position at time of purchase | Refused in r3 for coordinates specifically, and stronger at 36M rows and mean 2.53 locations (there is no single correct coordinate to copy). An issuer has no field for the holder's body, and in **generated** data such a coordinate is almost certainly drawn conditional on the fraud flag — a risk `schema.gsql:1156-1161` says is *higher* on a dataset you generate. `pair_home_distance_km` survives: it is a pair property, cannot fingerprint either endpoint, and the generator's own card-present mechanism (`popularity * exp(-miles/decay)`) makes it the generating mechanism rather than a leak |
| `is_cross_border`, `currency_code`, `session_key`, `terminal_id`, `risk_score`, `chargeback_amount` / `reason_code` / `dispute_count`, `is_supervisable` | In order: a pair constant derivable from two country codes; a near-constant column at zero variance; a burst identifier that TGN memory plus `row_pair_gap_seconds` already represents and that is a fingerprint as an id; near 1:1 with `Merchant_Location` and used by no mechanism; a model output, which makes the dataset self-referential and in generated data is a function of the mechanism; post-hoc consequences of the label; fully derivable, so materialising it creates a second authority that can disagree with the boundary it came from |
| `Payment_Transaction` migrated from a VERTEX to an EDGE, or moved out of TigerGraph entirely | One lens argued this on storage (36M vertices + 144M half-edges versus 72M half-edges) and on the model API (the TGN's unit of work is literally an edge). Refused for r4: the deletion silently orphans `card_row_temporal.gsql` — the GSQL producer of the +0.3482 block that is the project's only result — plus `card_interval_max.gsql`, `card_home_distance.gsql`, `export_transaction_rows.gsql`, `assert_cardinality.gsql` and `assert_edge_stamp.gsql`, and the proposal named no replacement producer while citing that very file's header as authority for two new columns "free off the same scan". `assert_edge_stamp` matters especially: it exists **solely** to prove `edge_event_seq == Payment_Transaction.event_seq`, and its own header says that proof is not skippable because three cutoff predicates were switched to read `edge_event_seq`. Remove the vertex and the only verifier of that premise is gone, silently. The underlying question is legitimate and is §11 |
| `Ctl_Model_Run` vertex / `Ctl_Feature_Snapshot` fields | §5 |
| `edge_time_basis` on the PII edges | §4.6, item 3 |
| `Party_Resolved_As.visible_from_event_seq` / `visible_from_unix_time` | §3: a scalar on a star hub cannot express pairwise co-resolvability. Also mis-declared as `rgcn_edge_feature`: `phi(t - last_update[src])` is a function of the neighbour's **memory age**, not of the edge's own stamp, so a static relation's stamp is consumed by the admission predicate and by nothing else |
| `Party.ring_id` / `household_id` / `is_mule` / `true_identity_id` | A generator-known grouping stamped on a resident vertex. The ring is supposed to be DISCOVERED by ER (document rings) or by `shares_pii` (infrastructure rings); handing over the grouping makes both relations decoration and the reported number measures the generator. Diagnostics only, and the derived ground-truth adjacency must **never** be exported as a relation — it is the fraud plan expressed as edges with no observability time at all |

---

## 11. Unresolved — and the evidence that would settle each

1. **The merchant-side fan-in, and the sampler that replaces `LastNeighborLoader`.**
   The binding constraint on the whole contagion claim (§6.6). Decision leaning:
   reservoir-sample `K=32` cards **uniformly over a trailing 45-day window** on the
   merchant side, card side last-`N` at `N=32`. Settled by running
   `contagion_path_reach` over the regenerated corpus for the grid
   `N_card ∈ {10,32,64} × K_merchant ∈ {10,32,128} × {recency, trailing-window
   reservoir}` and reporting the fraction of contagion fraud rows whose 2-hop path
   is intact. Gate the run on that fraction. **Unbudgeted work**: the replacement
   buffer must store a time per slot and reset per epoch alongside memory.
2. **Card-side dedup by merchant.** Whether `N=32` edges is fewer than ~12 distinct
   merchants. Settled by measuring distinct-merchant coverage at `N=32` on the new
   corpus; if below ~12, replace the card-side buffer with
   last-`N`-events UNION last-8-distinct-merchants and re-run the reach gate.
3. **2 versus 3 layers.** Decision is 2. Settled by an ablation with fan-in held
   constant, reported **per mechanism** via the diagnostics join — an aggregate
   delta cannot distinguish "layer 3 helped rings" from "layer 3 hurt contagion".
4. **Whether the streamed card↔merchant `edge_attr` should be widened beyond the
   time encoding.** Settled by (a) the byte sizing of a per-event side table
   (~16 GB at 36M × 112 × 4 B) against the ring-buffer-aligned alternative
   (`[num_nodes, size]`, which is a materially different design and must be chosen
   deliberately), and (b) an A/B once the reach gate passes. Blocked on the
   declared `use_chip` / `error` / category cardinalities, which fix `edge_dim` and
   `raw_dim` as contract constants rather than run-time discoveries.
5. **`endpoint_party_degree_at_onset` versus as-of-seed-`t`.** At-onset is static,
   cheap and one export column. As-of-`t` is strictly stronger — an endpoint
   accumulating parties *between* onset and `t` is precisely a growing ring — but
   needs a time-indexed degree series per endpoint and a per-seed lookup, moving
   the attribute from static to per-batch. Settled by building both for **Device
   only** (cheapest and strongest kind) and comparing ring-mechanism recall.
6. **Whether the merchant fan-in may be stratified on FEATURES of the candidate
   card** (e.g. prefer recent high amount-z). It would raise reach for a given `K`
   and reads no label, but it is one step from a sampler that reads the label, and
   a stratified sample changes the aggregation's implied distribution in a way the
   attention weights cannot see. Settled by: if uniform-over-window reservoir at
   `K=32` clears the reach gate, refuse stratification and do not revisit;
   otherwise it needs its own leak argument and its own null-structure run.
7. **`MAX_AGE_SECONDS`.** §7.3.
8. **`IdentityMessage` versus a learnable message module.** The case FOR is
   specific to this code and stronger than "add capacity": `TGNMemory` **deep-copies**
   the message module into `msg_s_module` and `msg_d_module`, and because `src` is
   always the card and `dst` always the merchant, `msg_s_store` is keyed by cards
   only and `msg_d_store` by merchants only — so a learnable module yields a
   card-specific and a merchant-specific message function for free, which the
   shared `GRUCell` over a shared index space cannot express. It also shrinks the
   GRU input from `raw_dim + 2*memory_dim + time_dim` to `~128`. The case AGAINST:
   with a shared module a single `Linear` is nearly redundant with the GRU's own
   input projection, and the paper's TGN uses identity, so the swap must be
   **reported as an architecture change** rather than absorbed. Settled by a paired
   run at fixed seed with only the message module swapped. `raw_msg`'s
   normalisation is not optional either way — no `Linear` repairs a 4.7e7-magnitude
   input.
9. **`LastAggregator` versus `MeanAggregator`.** `LastAggregator` picks the max-`t`
   message per node via `scatter_argmax`, so once `t` is seconds two same-second
   events on one card tie and the pick is arbitrary; and it already discards ALL
   but one pending message per node per batch regardless of ties. Settled by the
   fraction of `(node, batch)` pairs holding more than one pending event at batch
   size 4096. If it exceeds a few percent, `Last` is throwing away real events —
   and a burst of small probes followed by one large hit is precisely the
   card-testing mechanism, so the discarded events are the informative ones.
10. **`phi(age_c)` / `phi(age_m)` in the head.** §6.4. Settled by ablating them with
    the exact gaps present.
11. **Whether the 36M events need to be in TigerGraph at all.** The vertex stays for
    r4 (§10), but the underlying question is live: a full sequential scan read
    exactly once is the access pattern a graph database is worst at. Settled by
    enumerating every GSQL query that survives the pivot and checking whether any
    needs a transaction resident. If the answer is only the static-relation export
    plus `assert_cardinality` and `assert_edge_stamp`, and if the row-temporal block
    moves to the generator with a sampled GSQL reconciliation, the load is pure
    cost. Also needs a load wall-time calibration: **there is no surviving
    calibration point in this repo** — the 27.4M-row load ran in a different
    instance and its wall time is recorded nowhere. Settled by a timed 1M-row load
    on the target instance, extrapolated linearly, plus a disk estimate.
12. **`Payment_Transaction.transaction_time`.** Deleted here as vestigial. If any
    surviving consumer needs a `DATETIME`, name it; otherwise the deletion stands
    with its reason.
13. **Whether 24 categories buy anything over 12.** With the category aggregates
    deleted, the only consumers are the one-hot width and the amount/repeat
    parameter table. Settled by whether a 12-level grouping produces the same
    amount histogram and the same `P(fraud|category)` spread; if so, 24 is cosmetic
    and 12 halves three one-hot widths.
14. **The account-takeover arm's measurability.** Device/IP hang off Party, so the
    only per-row resolution is the `Party_Has_Device` stamp plus a 14-day
    confinement window. Settled by measuring
    `P(fraud | this party acquired a new Device strictly within 14 days before this
    transaction) / P(fraud)` over warm-up + train. If the lift is under 2×, the arm
    is unmeasurable and the choice is between per-transaction device columns
    (refused above, at ~24% more edge objects) and reallocating the 10% to
    contagion. **Do not decide this by argument**; the measurement costs one query.
15. **`Card.opened_unix_time` coverage.** 100% is the honest issuer and the
    dishonest simulation; a missingness rate with a `-1` sentinel is the reverse.
    Settled by the feature's gain: if capped card age carries under ~2% of gain the
    question is moot and 100% stands.
