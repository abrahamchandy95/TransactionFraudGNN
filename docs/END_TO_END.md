# The end-to-end workflow

This document walks the entire pipeline of TransactionFraudGNN from the raw graph
sitting in TigerGraph to a fraud score and a report. It covers the math, what
happens to data as it leaves TigerGraph, what is cached when the graph is not
downloaded, what every GSQL query is for, and which parts of the schema this
project does and does not actually use.

Everything here was read directly from the source. Claims cite `file:line` so you
can verify them.

---

## 1. Project Abstract 

TigerGraph holds a payment graph: The PoC contains 43,798,919 payment transactions spanning
three calendar years, connected to the cards, merchants, devices, accounts, IPs, and people involved.
The Python side trains one supervised model that reads a single payment authorization
and returns one fraud logit, using three sources of information: the payment's
attributes, a learned per-entity state vector (TGN "memory") for the card,
merchant, and device involved, and a small graph neighborhood around them processed by a typed attention GNN.

Nothing the model reads may come from at or after the moment of the payment being scored.
In deployment, the scoring is the authorization request, before the
response exists, so the model should be able to decline the payment. 

---

## 2. Data leaving TigerGraph

The live TigerGraph instance can export the data in two ways:

1. **The export path** (using `make export`): page the graph
   into Parquet files on disk, with consistency gates and manifests. Training can
   then run offline from that snapshot (`--source cached`). Suitable for
   smaller graphs
2. **The streaming path** (the default using `make`): never write the event stream to disk at all. A
   bounded pre-pass ("bootstrap") learns a few megabytes of summary state, then
   training pages events straight from TigerGraph, encodes them in RAM, and
   replays them from RAM for later epochs.

Both paths call the same installed GSQL queries and share the same client,
pagination, and sorting machinery. The sections below follow the data in this
order: the schema it starts in, the GSQL queries that read it, the client
mechanics that move it, then each path, then preprocessing, the model math, the
training loop, and serving.

### 2.1 A short vocabulary

Six words recur constantly below and each one has a precise meaning here.

**Seed.** The thing you are building a neighborhood around. In this project the
seeds of a batch are the transactions being scored right now. Everything else
gathered for that batch (the card's earlier payments, the merchant's earlier
customers) is a candidate, and the rule "a seed can never appear in its own
history" means the transaction being scored must not turn up among its own
evidence.

**Dense.** `event_seq` runs 1, 2, 3, ... 43,798,919 with no gaps and no
duplicates: every integer in the range is exactly one transaction. Contrast an
ordered but sparse id like 1, 5, 17, 4001. Density is what lets the code do
arithmetic on positions ("the 10,000 rows after 500,000 are exactly 500,001
through 510,000") and detect a missing row by counting.

**Page.** One slice of a result. A GSQL query builds its whole answer in server
memory and prints it as one JSON document, so nobody can ask for 17 million rows
at once. The client asks for 10,000 at a time, and each page is an independent
query call.

**Keyset.** The columns whose value identifies where you stopped, here
`(event_seq, transaction_id)`. Keyset pagination asks for "rows after this key
value" rather than "rows 10,001 through 20,000", which is both faster (no
skipping) and safe against rows being inserted or deleted mid-walk.

**Cursor.** The remembered key value itself, a pair of numbers the client passes
back as query parameters. TigerGraph holds no state between calls, so the cursor
lives entirely on the client. That is why an interrupted export can resume: the
cursor is written to `_cursor.json` next to the data.

**Conjunction and disjunction.** ANDs and ORs in a WHERE clause. The difference
matters because a single-column index can serve a conjunction on that column but
not a disjunction across two columns.

---

## 3. The graph schema 

Defined in `gsql/schema/schema.gsql` . The catalog after it runs: 12 vertex
types, 16 forward edge types, 16 auto-generated reverse edge types.

### 3.1 Three clocks

Every temporal decision in the project rests on three fields of the
`Payment_Transaction` vertex (`gsql/schema/schema.gsql:20-35`):

| field | type | role |
|---|---|---|
| `event_time` | DATETIME | operator readability only (second resolution) |
| `event_ts_ms` | UINT | the authoritative event time, in milliseconds |
| `event_seq` | UINT | a deterministic total order: unique, dense from 1 through N, ordered by `(event_ts_ms, transaction_id)` |

`event_seq` being dense and gap-free (measured: in our PoC it goes from 1 through 43,798,919) is
load-bearing. It is what makes keyset pagination, range-bounded exports, split
arithmetic, and the parallel reader's correctness checks possible.

### 3.2 Vertex types

- **Payment_Transaction**: the supervised event. Attributes: the three clocks;
  `amount`, `amount_present`, `currency`, `transaction_type`, `channel`,
  `entry_mode`, `card_present`, `is_cross_border`, `is_recurring`,
  `merchant_category_code`; geo (`has_event_location`, `event_latitude`,
  `event_longitude`); event-time risk scores (`device_risk_score`,
  `ip_risk_score`, with `-1` meaning "unavailable", not "low risk"); and
  supervision metadata (`fraud_label`, `label_known`, `label_available_seq`,
  `label_available_ts_ms`, `label_source`). 
- **Card, Merchant, Device**: the three entity types the model keeps memory for.
- **Account, Merchant_Location, IP_Address**: transaction endpoints the model
  does not keep memory for (more on why under "what is not used").
- **Party, Email, Phone, Address, Identity_Document**: people and tokenized PII
  value nodes. Shared PII creates traversable topology; raw PII is never stored
  (IDs are salted/tokenized join keys).

Every persistent vertex carries `first_seen_seq` / `first_seen_ts_ms`, and all
its non-key attributes are immutable first-observation snapshots (known no later
than first sight, never overwritten with later state). That immutability is what
makes exporting the full node table safe for historical sampling.

### 3.3 Edge types

- **6 event (participation) edges**, one per endpoint of a payment, each carrying
  `(event_ts_ms, event_seq)` copied from the transaction:
  `Transaction_From_Account`, `Transaction_Used_Card`, `Transaction_At_Merchant`,
  `Transaction_At_Location`, `Transaction_Used_Device`, `Transaction_From_IP`.
- **10 slowly changing (static) edges**, each carrying a validity window
  `(valid_from_seq, valid_to_seq)` plus provenance `(confidence, source_system)`:
  `Party_Owns_Account`, `Account_Has_Card`, `Party_Has_Email`, `Party_Has_Phone`,
  `Party_Has_Address`, `Party_Has_Identity_Document`, `Party_Has_Device`,
  `Party_Has_IP`, `Party_Operates_Merchant`, `Merchant_Has_Location`.
  `valid_to_seq == 0` means "no known end". A static edge is visible to a seed at
  sequence `s` only when `valid_from_seq <= s AND (valid_to_seq == 0 OR s < valid_to_seq)`.

### 3.4 Schema v2: one index, and why it only helps in pairs

`gsql/schema/schema_v2_event_seq_index.gsql` adds exactly one thing: a secondary
index on `Payment_Transaction(event_seq)`, named
`payment_transaction_event_seq_idx`, applied by hand in a maintenance window.

An index is the database's equivalent of the index at the back of a book: it
lets the engine jump straight to the rows with a given value instead of reading
every row. Without it, each page of the export makes TigerGraph walk all
43,798,919 transaction vertices to find the few thousand it wants. That is the
roughly 3.2 seconds of fixed cost measured on every page.

The catch is that an index only helps when the WHERE clause constrains the
indexed column directly. The paged export's condition does not:

```
(event_seq > A  OR  (event_seq = A AND transaction_id > B))   AND   event_seq <= C
```

The bracketed part is an OR across two different columns. For one particular
value of `event_seq` the answer still depends on `transaction_id`, so the engine
cannot answer from the `event_seq` index alone and falls back to the full scan.
(In query-planner vocabulary, an OR across columns is a "disjunction" and a
single-column index cannot serve it; a chain of ANDs on one column is a
"conjunction" and it can.)

The range-bounded queries in `gsql/export/exports_range.gsql` were written to
have the shape the index can serve:

```
event_seq > A   AND   event_seq <= C
```

Only ANDs, only the indexed column. That is a range lookup: jump to A in the
index, walk forward to C, stop.

So "ship both or ship neither" means: the index alone changes nothing, because
no existing query has a shape that can use it, and the range queries alone are
still doing full scans. The speedup exists only when both are present.

None of this affects the ORDER of events or which rows come back. `event_seq`
already defines the order. This is purely about how fast the database can FIND
a page's rows.

---

## 4. Queries 

We have 33 installed queries in TigerGraph. They are registered once in
Python (`src/tfgnn/tigergraph/queries.py`), each with a role that maps to one of
three least-privilege credentials: TOPOLOGY (label-free bulk reads), SUPERVISION
(reads labels), ONLINE (single-seed serving). A quick GSQL primer for reading the
descriptions: `SELECT t FROM Type:t WHERE ... ACCUM ...` traverses vertices/edges
and runs the ACCUM block once per match; accumulators (`@@global`, `@per_vertex`)
collect results; `PRINT` blocks become the JSON response; every bulk query pages
by "keyset" (a cursor value, strict greater-than) because TigerGraph has no native
pagination and does not guarantee the order of the returned list, so the Python
client re-sorts every page.

### 4.1 Validation and profiling (`gsql/validate/operations.gsql`)

| query | purpose |
|---|---|
| `tfgnn_graph_stats()` | Census: per-type vertex counts, transaction count, min/max of both clocks, label histogram, known/unknown/fraud counts. Registered in Python but never called from code; the README workflow has the operator run it by hand. |
| `tfgnn_validate_graph()` | The hard integrity gate (about 40 checks, every one printed as a key ending `_MUST_BE_ZERO`). Verifies: every participation edge repeats its transaction's clocks exactly; endpoint `first_seen` never postdates the event; label domain rules (known rows have labels in {0,1} and nonzero availability stamps not earlier than the event; unknown rows have label -1 and zero stamps); cardinality (exactly one account and merchant, at most one card/location/device/IP); and the arithmetic-series sentinel `sum(event_seq) == N(N+1)/2` with `min == 1, max == N`, which proves the sequence is a permutation-free 1..N (necessary, not sufficient; the client proves exact density row by row). Called by the export before any paging. |
| `tfgnn_profile_shared_identifiers(cutoff_seq, cutoff_ts, hub_degree)` | Histograms of how many cutoff-visible Parties share each Email/Phone/Address/Document/Device/IP. Used by operators to pick sampler fanouts. Never called from Python. |

### 4.2 Dataset management (`gsql/validate/dataset_management.gsql`)

| query | purpose |
|---|---|
| `tfgnn_validate_point_in_time_topology()` | Re-validates master data at each transaction's own `event_seq` (not just the graph high-water mark): every event must have a visible account owner and exactly one visible merchant operator at its own moment, and the card/location must belong to the event's account/merchant at that moment. Called by the export gates. Known issue: it OOMs the instance at full 43.8M scale, one reason exports have run with `--skip-gates` as a recorded decision. |
| `tfgnn_snapshot_manifest(export_through_event_seq)` | A label-free fingerprint of one export view: counts of every node/edge type at the cutoff, snapshot clock ranges, and gates proving the cutoff is a real event that does not split an equal-millisecond group, plus the sequence sentinel over the snapshot. The export runs it before and after paging and requires the canonicalized JSON to be byte-equal; any difference means the graph changed mid-export (`SnapshotDrift`). This is the project's entire snapshot-consistency mechanism; there is no cryptographic hashing. |
| `tfgnn_supervision_manifest(cutoff, labels_as_of_seq, labels_as_of_ts_ms)` | The supervision-side companion: counts of label-eligible rows (known, both availability stamps nonzero and at or before both as-of clocks), split fraud/legitimate, plus known-but-immature and unknown counts. Run pre and post, compared the same way. |
| `tfgnn_profile_temporal_splits(8 params)` | Profiles a proposed warmup/train/validation/test geometry server-side: per-window row counts, label maturity under two separate as-of clocks (a training clock and a later evaluation clock), endpoint coverage, novelty counts (entities first seen after train end), and a label-delay histogram. Gates on empty windows, windows without mature labels, or a class missing entirely. Operator-run; never called from Python. |
| `tfgnn_profile_temporal_fanout(cutoff_seq, cutoff_ts, lookback_ms, hub_degree)` | Degree histograms of transaction history per endpoint type within a lookback window (default 30 days), for choosing sampler fanouts and spotting hubs. Operator-run; never called from Python. |

### 4.3 Server-side encoder statistics (`gsql/validate/bootstrap_stats.gsql`)

`tfgnn_bootstrap_stats(after_seq, through_seq, train_end_ts_ms, amount_sample_target,
amount_sample_max, max_distinct_per_categorical)` computes, in two passes over a
sequence range, everything the feature encoder needs: per-column counts, means,
min/max, centered sums of squares, categorical
value counts, log-space moments for `amount`, and a deterministic `amount` sample
for quantile edges. The sample accepts a row iff

```
(event_seq * 2654435761) mod 1,000,000 < accept_per_million
```

which is a Weyl-style low-discrepancy selection: the multiplier is odd and coprime
to 10^6, so the map is a bijection and the selection is reproducible across runs
and partition layouts. It reads no label attribute (TOPOLOGY role). It exists to
replace the encoder-fitting third of a ten-hour client-side pre-pass with one
aggregate call; it is consumed only by the opt-in `--fast-bootstrap` path
(`src/tfgnn/stream/fast_bootstrap.py`). It even prints `natural_log_probe_MUST_BE_ONE`
(the value of `log(e)`) to catch a GSQL build where `log` is base 10.

### 4.4 Transaction and label pages (`gsql/export/exports_transactions.gsql`)

| query | purpose |
|---|---|
| `tfgnn_export_transactions_page(after_seq, after_id, through_seq, page_size)` | The workhorse. Keyset-pages label-free transaction rows (19 fields: id, the three clocks, and the 15 event-time attributes) in `(event_seq, transaction_id)` order, up to 10,000 per page. Used by the Parquet export, both bootstrap implementations, the streaming source, the verification harnesses, and the latency harness (to fetch real seed ids). |
| `tfgnn_export_labels_page(after_seq, after_id, through_seq, labels_as_of_seq, labels_as_of_ts_ms, page_size)` | The only keyset bulk export that reads labels (the fused fill page described later also reads them; both carry the SUPERVISION role). Same keyset cursor, but each row must also pass a maturity predicate: `label_known` and both availability stamps nonzero and at or before both as-of clocks. Row: `(transaction_id, event_seq, fraud_label, label_available_seq, label_available_ts_ms, label_source)`. The two cutoffs (event inclusion vs label maturity) are deliberately separate: what happened by time T and what was knowable by time T are different sets. |

An important GSQL subtlety both queries encode: inside one SELECT, ACCUM runs
before ORDER BY/LIMIT, so each query first selects the page with a bare
ORDER BY/LIMIT and only then, in a second SELECT over that bounded set, collects
rows into accumulators. Collecting in the paging SELECT would materialize the
whole remaining tail.

### 4.5 Node pages (`gsql/export/exports_nodes.gsql`, 11 queries)

One structurally identical query per persistent vertex type
(`tfgnn_export_parties_page`, `_accounts_`, `_cards_`, `_merchants_`,
`_merchant_locations_`, `_devices_`, `_ip_addresses_`, `_emails_`, `_phones_`,
`_addresses_`, `_identity_documents_page`). Each pages by primary id (strict
greater-than on the id string, up to 5,000 per page), includes only vertices with
`first_seen_seq <= export_through_event_seq`, and emits the type's full attribute
row. By default the pipeline exercises only three of the eleven (Card, Merchant,
Device: the memory types); the other eight are installed and reachable but not
exercised by any default path.

### 4.6 Relation pages (`gsql/export/exports_relations.gsql`, 4 queries)

| query | purpose |
|---|---|
| `tfgnn_export_event_relations_page(...)` | Pages the same transaction windows as the transactions page and emits one row per participation edge across all six relations: `(source_type, source_id, relation_type, reverse_relation_type, target_type, target_id, event_ts_ms, event_seq)`. Reverse edges are never exported; the row names the reverse relation so a downstream store can build it by swapping endpoints. |
| `tfgnn_export_party_relations_page(...)` | Static relations sourced at Party (8 of the 10 static edge types). Pages by source vertex; every edge visible at the cutoff is emitted with `valid_to_seq` masked to 0 when the stored end postdates the cutoff (that future end was not knowable). Uses a 50,000-row heap; if a source page overflows it, the query returns zero rows and keeps the cursor. No automatic retry exists client-side: the pager sees an unchanged cursor and raises, and the operator re-runs with a smaller page size. |
| `tfgnn_export_account_relations_page(...)` | Same pattern for `Account_Has_Card`. |
| `tfgnn_export_merchant_relations_page(...)` | Same pattern for `Merchant_Has_Location`. |

The three static-relation pages are OFF by default (`--static-relations`): the
graph channels they feed measured 0.99x to 1.14x lift, indistinguishable from
base rate, so the default export does not pay hours for an inert channel. One
flagged discrepancy: their source pages clamp at 5,000 on the server, but the
Python registry declares a 10,000 cap for these three queries, so a
registry-guided caller asking for 10,000 would be clamped; the queries' own
`page_size_valid` tripwire makes the pager raise rather than page at an
unbelieved size.

### 4.7 Range-bounded exports (`gsql/export/exports_range.gsql`, 2 queries)

`tfgnn_export_transactions_range(after_seq, through_seq)` and
`tfgnn_export_memory_relations_range(after_seq, through_seq)` are index-eligible
variants used only by the parallel streaming reader (probed from the installed
catalog, never selected by flag). Differences from the keyset pages:

- The predicate is a pure conjunction on `event_seq`, so the v2 index applies.
- The range IS the page (max width 10,000); because `event_seq` is dense, the
  expected row count is exactly `through - after`, and the response carries
  `expected_rows` so every page is a free density proof.
- The memory-relations variant is narrowed twice: only the three relations whose
  targets carry memory (Card, Merchant, Device; measured 46.0% of the old
  relation payload was parsed and discarded), and only 4 of 8 fields. Measured
  effect per 10,000-row page: the relation payload drops from 15.36 MB to
  3.74 MB, a 76% reduction (these are before-and-after measurements, not a
  range).
- One trap the code documents: the keyset cursor `(c, "")` is inclusive of
  sequence `c`, but these range queries are exclusive of `after_seq`, so a chunk
  `[lo, hi]` maps to `range(lo - 1, hi)`. The reader needs no underflow guard
  because its chunk grid is anchored to the window's first real row and
  `event_seq` is strictly positive.

### 4.8 The fused fill page (`gsql/export/exports_fill_fused.gsql`, 1 query)

`tfgnn_export_fill_page_range(after_seq, through_seq, labels_as_of_seq,
labels_as_of_ts_ms)` fuses the three per-page streaming queries into one call
returning three lists (transactions, memory endpoints, mature labels) for one
sequence range. The insight: the three queries selected the same 10,000 vertices
three times, and the labels query does no traversal at all (label fields live on
the transaction vertex). Endpoint and label rows carry no `transaction_id`; the
client joins by `event_seq`, which is unique and dense (the two heaviest repeated
strings never cross the wire). It reads labels, so it is a SUPERVISION-role query
kept in its own file so the topology credential cannot run it. The parallel
reader probes for it first, then falls back to the range pair, then to keyset.

### 4.9 Serving queries (`gsql/serve/temporal_context.gsql`, 4 queries)

All four are read-only and single-seed. The two fetch queries enforce both
clocks strictly on historical candidates (`h.event_seq < seed_seq AND
h.event_ts_ms < seed_ts_ms`), so a seed can never appear in its own history.
The audit query deliberately over-selects across the clocks in order to count
violations, and the explanation query touches no event history at all (it
applies the sequence clock to static edges and first-seen stamps).

| query | purpose |
|---|---|
| `tfgnn_get_temporal_context(seed, recent_per_relation=32, lookback_ms=30d)` | The online serving fetch: for one transaction, return up to 32 (max 512, via bounded heaps) most recent strictly-earlier events per relation (account, card, merchant, location, device, IP histories), each with its full event-time attributes, plus cutoff-visible master-data counts (owners, cards, locations, operators) as scalars. Device and IP anchor ids are blanked so tokenized infrastructure ids never leave the database. This is the query the latency harness times; its p99 is the pessimistic serving bound. |
| `tfgnn_get_cutoff_features(seed, lookback_ms)` | A reference point-in-time feature computation for one seed: account velocity counts and amount sums over 1h/24h/7d/30d windows, time since the account's prior event, distinct devices/IPs used by the account in 30d, distinct accounts on the seed's device/IP in 30d, new-device/new-IP flags, merchant 30d volume. Exists as a specification of "what a feature service should compute"; never called from Python. |
| `tfgnn_audit_temporal_context(seed, lookback_ms)` | The leakage audit: deliberately over-selects candidates (including cross-clock anomalies the serving query's predicate would silently hide) and gates that no selected candidate or edge stamp violates the seed cutoff, and that the static-visibility predicate is self-consistent. Never called from Python. |
| `tfgnn_party_link_explanation(seed, max_paths=100)` | Bounded, cutoff-valid shared-PII explanation paths (seed account owner shares an email/phone/address/document with another party), exposing only when links became visible, never token values, never `confidence`/`valid_to_seq` (which may have been learned after the seed). Never called from Python. |

None of these four supplies a model feature. They are the online boundary, that
is, the contract for what a live scoring service is allowed to ask the graph,
and each answers a different production question: how to rebuild a neighborhood
on a cold start (`temporal_context`), what a classical point-in-time feature
service would compute if you built one instead of learning it
(`cutoff_features`), whether the serving selection still obeys the cutoff
(`audit_temporal_context`), and why a particular card was linked to a known-bad
party (`party_link_explanation`, for the decline explanation a compliance team
will ask for). Training needs none of them, which is exactly why three have no
Python caller today.

One flagged defect in this group: the Python registry's declared parameter
names for all four serving queries do not match the installed GSQL signatures
(for example, the registry lists `transaction_id, cutoff_event_seq,
cutoff_ts_ms, lookback_ms, per_relation_limit` where the GSQL takes
`seed_transaction, recent_per_relation, lookback_ms`). The catalog check
compares query names only, not parameters, so it cannot catch this. The latency
harness works because it passes the GSQL parameter names directly instead of
binding through the registry; any future registry-mediated call to these four
would ship parameters pyTigerGraph silently ignores.

### 4.10 Install (`gsql/install/install_queries.gsql`)

One batched `INSTALL QUERY -force` naming all 33 queries. `make install-queries`
runs `python -m tfgnn.tigergraph.install`, which CREATEs each source file in
dependency order, prefixes each with `USE GRAPH`, and scans the GSQL transcript
for failure markers because the GSQL CLI exits 0 even on compile errors.
`tfgnn.tigergraph.catalog_check` (run by `make check`) asserts that the Python
registry, the CREATE statements, and the INSTALL list agree; the motivating
incident was a pair of queries that shipped CREATEd but uninstalled, leaving a
fast path silently unreachable forever.

### 4.11 Which queries Python actually calls

Called from code: `tfgnn_validate_graph`, `tfgnn_validate_point_in_time_topology`,
both manifests, `tfgnn_bootstrap_stats`, the transactions/labels/event-relations
pages, the Card/Merchant/Device node pages, the three range/fused queries, the
three static-relation pages (behind `--static-relations`), the other eight node
pages (only if explicitly requested via `--node-types`), and
`tfgnn_get_temporal_context` (latency harness only).

Installed but never called from any Python code (operator-run or simply
unexercised): `tfgnn_graph_stats`, `tfgnn_profile_shared_identifiers`,
`tfgnn_profile_temporal_splits`, `tfgnn_profile_temporal_fanout`,
`tfgnn_get_cutoff_features`, `tfgnn_audit_temporal_context`,
`tfgnn_party_link_explanation`.

---

## 5. What happens to data as it moves out of TigerGraph

### 5.1 Connection and authentication

Credentials come from `.env` at the repo root,
via `src/tfgnn/settings.py`: host, secret, graph name (guarded to be
`TransactionFraud_GNN` unless `TFGNN_ALLOW_ANY_GRAPH` is set), and four timeouts.
The client (`src/tfgnn/tigergraph/client.py`) builds one pyTigerGraph connection,
mints a REST token from the secret (about a 30-day lifetime), and then makes two
surgical modifications:

- It wraps the underlying `requests.Session` with a default
  `(connect_timeout, read_timeout)` because pyTigerGraph issues bare requests in
  several helpers; without it a stalled connection hangs forever. The settings
  validator requires `read_timeout > query_timeout` so a slow query reports as
  the timeout it is rather than a closed socket.
- It disables pyTigerGraph's "auth sniff" re-parse: stock 2.0.x runs a full
  `json.loads` over every 2xx body just to sniff for auth failures, then parses
  the same bytes again. Measured cost: 76 to 97 ms per 22 MB page, and with 4
  parallel readers those sniff parses serialize on the GIL. The trade: an
  expired token now fails loudly instead of being silently re-minted.

### 5.2 Running a query: retries and detached execution

`Client.run` calls the installed query over REST with a server-side timeout and a
response size limit. Retry policy: 4 attempts, delays 2s/4s/8s, retrying
connection-level errors (`ConnectionError`, `ChunkedEncodingError`) and read
timeouts (wrapped into a `ClientQueryTimeoutError` carrying the deadline). HTTP
errors are never retried (4xx is a bad request; 5xx from this instance has meant
a real OOM). Retries are safe because every page read is a read-only keyset query: the
same cursor returns the same rows. Long-running validation queries go through
`Client.run_detached` (submit async, poll status with exponential backoff capped
at the poll interval, fetch results on completion).

### 5.3 Pagination: how a page is requested, sorted, and never duplicated

TigerGraph has no native result pagination and `PRINT` buffers the whole result,
so every bulk query implements keyset paging and the Python side
(`src/tfgnn/export/pager.py`) is the generic client half:

1. **Cursor**: transaction-shaped queries use the compound cursor
   `(after_event_seq, after_transaction_id)`; node and static-relation pages use
   the primary id string. Initial cursors are `0` and `""`; the empty string is a
   safe exclusive lower bound because `tfgnn_validate_graph` separately gates
   that no real primary id is empty.
2. **Page select**: the server applies the strict greater-than predicate, orders,
   and limits. But the returned list order is still NOT guaranteed (accumulator
   merge order is nondeterministic), so:
3. **Client sort**: `sort_page` re-sorts every page by its documented stable keys
   (for transactions: `(event_seq, transaction_id)`). This is a correctness
   requirement, not tidiness: a temporal model trained on a shuffled stream is
   silently wrong.
4. **Advance**: the next cursor comes from `next_*` control fields in the
   response. The pager asserts the cursor strictly advanced (else it raises
   rather than looping forever) and stops only when the query's declared
   `end_field` reaches zero. A short page is deliberately NOT an end condition,
   because static-relation pages bound source vertices and can legitimately
   return few rows while having more to give.
5. **No dedup step exists, by design**: duplicates are structurally impossible
   because the predicate is a strict `>`, a retried page returns identical rows,
   and the monotonicity check prevents re-emitting a shard.

Windowing: `--start-after-seq` opens the window from below, and `stop_after_seq`
closes it by STREAM POSITION, not by row count. The event-relations page emits
about 5.6 rows per transaction, so bounding by rows would silently desynchronize
which transactions the two exports cover (a real defect this replaced).

### 5.4 The export path in full (`src/tfgnn/export/run.py`)

The order is the correctness argument, because TigerGraph offers no read
transaction across a multi-hour page walk:

1. **Gates**: run `tfgnn_validate_graph` and `tfgnn_validate_point_in_time_topology`
   detached; any response key ending `_MUST_BE_ZERO` that is nonzero raises
   `GateFailure`. (The gate checker is convention-driven: it walks the whole
   response for that suffix, so new GSQL gates are enforced without Python
   changes.)
2. **Pre-manifests**: run both manifests at the chosen cutoff and write their
   canonicalized JSON (`json.dumps(..., sort_keys=True)`) to
   `manifest_pre.json` and `supervision_manifest_pre.json`.
3. **Topology paging**: transactions, event relations, node pages (default:
   only Card, Merchant, Device), and optionally static relations. Every page is
   sorted and appended to an Arrow buffer; every 250,000 rows a
   `part-NNNNN.parquet` shard is written (zstd compression) and a `_cursor.json`
   checkpoint is saved beside it, so a killed export resumes losing at most one
   shard (about 6 minutes at the measured 668 rows/s).
4. **Labels**: paged separately, with the two as-of clocks fixed. (The
   SUPERVISION role is an instance-side access boundary and a registry
   annotation; the Python export itself runs everything over the single secret
   in `.env` and performs no credential switch.)
5. **Reconcile**: re-run both manifests, write the `_post` files, and require
   canonical equality with the `_pre` files. Any difference raises
   `SnapshotDrift`: "The Parquet on disk is a mixture of two graph states and
   must not be trained on."

Output layout:

```
data/snapshot/
  manifest_pre.json / manifest_post.json
  supervision_manifest_pre.json / supervision_manifest_post.json
  transactions/      part-00000.parquet ... + _cursor.json
  event_relations/   ...
  nodes/Card/  nodes/Merchant/  nodes/Device/
  labels/            ...
  static_relations/Party|Account|Merchant/   (only with --static-relations)
  export_summary.json
```


### 5.5 The streaming path: pages into tensors, nothing onto disk

`RemoteStreamSource` (`src/tfgnn/stream/source.py`) issues, per 10,000-row page,
three lockstep keyset queries: transactions, event relations, labels. All three
share the same cursor shape, so page k of one covers exactly the transactions of
page k of the others and the join is positional. Two mechanics worth knowing:

- The label cursor is realigned to the transaction cursor every page, because
  the labels page filters to mature rows server-side and its own cursor would
  run ahead into transactions the current page never covered.
- Assembly maps each relation row's `target_id` through the bootstrap's entity
  index into dense integers; an id absent from the index raises (it means the
  graph changed between the bootstrap pass and this pass). The assembled page is
  immediately encoded (`encoder.transform`) into a float32 feature matrix, and
  the contract's forbidden-column and raw-clock assertions run over the emitted
  feature names on every page.

The unit of delivery is an `EventPage`: `transaction_id` (list of str),
`event_seq` and `ts_ms` (int64 arrays), `event_features` (float32 `[n, width]`),
`label` (bool), `label_available_ts_ms` (int64, 0 meaning "no usable label"),
and per-type dense `endpoints` with -1 for absent.

`ParallelRemoteStreamSource` (`src/tfgnn/stream/parallel_source.py`) runs N
reader threads without changing the stream: the window is cut into arithmetic
chunks of `page_size` rows anchored at the window's first real row, workers claim
chunk indices in ascending order, and a capacity-bounded reorder buffer (default
2 pages per reader, about 3.3 MB per page) releases pages strictly in order. An
unconditional density check verifies every page starts exactly one past the
previous page's last sequence and is internally gapless, which catches every
reordering, gap, overlap, and duplicate this design could produce. Even
`--readers 1` routes through this reader so the fused query is reachable. (A
raw serial generator still exists in the code, and stale help text describes
`--readers 0` as selecting it, but the CLI refuses any value below 1, so that
path is unreachable in practice.) Fetch mode is probed from the installed
catalog: fused query first, then the range pair, then plain keyset.

`ReplayStreamSource` wraps either source: the first epoch streams from TigerGraph
and retains the ENCODED pages in RAM (float32 features and int64 ids; it drops
`transaction_id`, whose Python strings would cost more than every tensor
combined); epochs 2..N replay from RAM with zero REST calls. Cap: `--max-replay-rows`
(CLI default 4,000,000; the Makefile passes 20,000,000, about 3.5 GB, sized to
exceed the default window). Above the cap it loudly re-pages every epoch.

---

## 6. Cache optimization

**One JSON file, containing only what was learned from the stream.** Everything else is bounded RAM.

### 6.1 The bootstrap problem

Before the first training page can be consumed, four things must exist
(`RemoteBootstrap`, `src/tfgnn/stream/source.py:122-129`):

1. **The entity index**: a mapping from external string ids to dense integers for
   Card, Merchant, Device (275,774 entities total). Dense ids are the sorted
   rank of the id set, so they are a pure function of the set, not of arrival
   order.
2. **The split plan**: four window boundaries (warmup/train/validation/test) plus
   two label as-of clocks.
3. **The encoder**: feature vocabularies, means, stds, log-moments, and one
   quantile grid, fitted on the training window only.
4. **The row count** of the window.

The default way to learn these (`bootstrap_remote`) is one read-only walk of the
whole window over the same paged REST queries training uses: roughly 8 to 10
hours for the 17.4M-row window. It asserts sequence density row by row, cuts the
splits at row quantiles using fractions `(0.15, 0.55, 0.15, 0.15)` (positions
`0, int(0.15R), int(0.70R), int(0.85R), R-1`, clamped), records the timestamp at
each cut, and feeds the encoder fitter only whole equal-millisecond groups that
end at or before the train cut.

The opt-in alternative (`--fast-bootstrap`, `src/tfgnn/stream/fast_bootstrap.py`)
computes the same three products server-side in minutes: about 56 node pages for
the entity index (the node table is 63x smaller than the transaction window),
5 point lookups (page size 1) for the split-cut timestamps (density makes "the
row at position k" pure arithmetic), and one `tfgnn_bootstrap_stats` aggregate
call for the encoder. Two documented non-identities versus the walking pass: the
fast entity index is a superset (it pages every vertex first seen by the cutoff,
not just the window's active ones), so every dense id shifts; and the amount
quantile sample differs (deterministic Weyl selection vs a seeded NumPy
reservoir), so the 13 PLE edges are statistically equivalent but not
bit-identical. `make verify-bootstrap` exists precisely to diff the two
implementations end to end, finishing with a column-by-column comparison of
transformed features on real sampled rows.

### 6.2 The one disk artifact: `artifacts/bootstrap_cache.json`

Because a dropped connection at hour 14 of that walk once discarded the whole
pass, the SUMMARY of the bootstrap is persisted
(`src/tfgnn/stream/bootstrap_cache.py`). The file contains:

```
format_version : 1  (older files are refused, never guessed at)
window         : the cache key (below)
rows           : the window row count
index          : {node_type: {external_id: dense_int}} for Card/Merchant/Device
plan           : four windows (start/end ms each) + training and evaluation
                 label clocks + labels_pre_filtered
encoder        : vocab, mean, std, numeric, categorical, dropped,
                 ple_edges, log_mean, log_std
```

Size: a few megabytes (the entity index dominates at 275,774 string-to-int
mappings). The write is atomic (write `.partial`, then rename) and best-effort:
a run that trains correctly but cannot write its cache is still a correct run.

The cache key (`_window_key`) is "everything that changes what a bootstrap would
learn":

```
cutoff_seq, start_after_seq, stop_after_seq,
labels_as_of_seq, labels_as_of_ts_ms,
drop_columns (sorted), bootstrap_impl ("remote" or "fast")
```

`drop_columns` is in the key because an ablation control fits a different
encoder over the same window; reusing the full-column encoder would silently
hand the control the very feature it exists to remove. `bootstrap_impl` is in
the key because the two bootstrap implementations assign different dense ids to
the same entity; loading one path's cache on the other would remap every memory
row without raising anything.

Reading the cache is opt-in (`--reuse-bootstrap`, off by default) and validated:
absent file, unreadable JSON, version mismatch, or any window-key mismatch means
the full pass runs again. Mismatch is refused, never adapted. One
backward-compatibility rule: a cache written before `bootstrap_impl` existed is
read as "remote", because the fast path did not exist in any commit that could
have written such a cache (verified against history, not assumed).

### 6.3 What is deliberately NOT cached

- **The event stream.** No transaction, relation, or label row is ever written
  to disk in streaming mode. The module docstring frames the principle: remote
  training's "writes nothing locally" property is about the data (gigabytes of
  rows); it was over-applied to the derived summary (a few MB), and caching the
  summary breaks no principle worth keeping.
- **Neighbor state and memory.** Both are rebuilt from the stream each epoch
  (and both reset together at epoch start). For a resumable checkpoint they
  travel via `state_dict` mechanisms instead: the model's registered buffers
  carry the memory table, and `StreamBatcher.state_dict()` carries the neighbor
  ring buffers, precisely because restoring one without the other produces warm
  memory with empty neighborhoods and no error.

For completeness, a legacy path exists but is off: `RemoteStreamSource` accepts a
`cache_dir` that writes per-page Parquet shards (transactions, event_relations,
labels) for `CachedStreamSource` to replay. Remote training passes `None`, and
the parallel reader refuses a `cache_dir` outright because N threads would
interleave shard indices.

### 6.4 What lives in RAM instead

| structure | size | note |
|---|---|---|
| Replayed encoded pages (`ReplayStreamSource`) | about 172 bytes/row; ~3.5 GB at the 20M-row cap | epochs 2..N make zero REST calls |
| `EventMemory` table | ~185 MB at `memory_dim=128` over 275,774 entities | the model's state, see the math section |
| 2 neighbor ring-buffer stores | ~150 MB at 16 slots/entity | constant in stream length |
| One in-flight page | ~10,000 rows | plus ~50 MB transient JSON per reader |

The design property this buys applies to the ITERATION MACHINERY: the memory
table, the neighbor stores, and the in-flight page all grow with the number of
memory-bearing entities and not with the length of the stream, so a 2M-event
stream and a 2B-event stream cost the same to iterate. Measured together that is
about 1,182 bytes per entity, roughly 0.31 GiB at 275,774 entities.

`ReplayStreamSource` is the deliberate exception and it is NOT bounded that way:
it holds the encoded stream, so it is O(rows) at about 172 bytes per row. It is
an opt-in speed optimization with a hard cap (`--max-replay-rows`), and above
the cap it drops the retained copy loudly and re-pages every epoch rather than
swapping. Any scaling argument about this pipeline has to treat replay
separately from the bounded core.

---

## 7. Preprocessing: from exported rows to model tensors

### 7.1 The contract: which columns may exist at all

`src/tfgnn/contract.py` is the single source of truth. Of the 19 exported
transaction columns:

- **Control** (never features): `transaction_id`, `event_time`, `event_ts_ms`,
  `event_seq`. Deltas of `event_ts_ms` are allowed; raw clocks are not.
- **Constant** (measured constant on all 43.8M rows, asserted then dropped):
  `transaction_type` ("purchase"), `is_recurring` (False), `is_cross_border`
  (False), `amount_present` (True). Dead inputs are not merely wasteful: a
  historical run with 44 of 96 dead memory-message slots scored 0.1888 versus
  0.3964 without them.
- **Redundant** (dropped): `channel` and `card_present`, both equivalent to
  `entry_mode != "ecommerce"`.
- **Forbidden** (must never reach any tensor, each with a written reason):
  `fraud_label`, `label_known`, `label_source`, `label_available_seq`,
  `label_available_ts_ms` (the availability stamps are a measured PERFECT leak:
  every legitimate row adjudicates at exactly 120.0 days and every fraud
  strictly before 90, so the delay alone separates the classes), `valid_to_seq`,
  `confidence`, `source_system`.
- A blanket suffix rule refuses any feature column ending `_seq`, `_ts_ms`, or
  `_time`

What survives is 9 model feature columns: `amount`, `currency`, `entry_mode`,
`merchant_category_code`, `has_event_location`, `event_latitude`,
`event_longitude`, `device_risk_score`, `ip_risk_score`.

### 7.2 The encoder math (`src/tfgnn/data/load.py`)

All statistics are fitted on the training window only (strict
`ts_ms < train_end_ts_ms`) and applied everywhere. A vocabulary or mean computed
over the full corpus encodes the future into every row; it never errors and it
inflates the metric.

**Numeric columns.** For each column with train mean `mu` and population std
`sigma` (columns with zero variance are dropped as dead):

```
z = (v - mu) / sigma
```

**Sentinel columns** (`device_risk_score`, `ip_risk_score`, where -1 means
"unavailable"): the moments are fitted excluding the sentinel, and transform
emits an extra mask column:

```
present = 1[v != -1]        v <- 0 where absent, then z-scored as above
```

Unavailable is never imputed to a plausible value; imputing to zero would teach
the model that unknown is safe, so the mask column rides beside the z-score.

**The heavy-tailed column** (`amount`) gets two more encodings. First a log
z-score:

```
lz = (log1p(max(v, 0)) - mu_log) / sigma_log
```

Second, piecewise-linear quantile encoding (PLE, after Gorishniy et al.): take
the train quantiles at 13 deliberately tail-dense levels

```
(0.001, 0.005, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.995, 0.999)
```

collapse duplicates into K unique edges `e_1 < ... < e_K`, and emit K features:

```
PLE_t(v) = 1                                  if v >= e_{t+1}
           clip((v - e_t) / (e_{t+1} - e_t), 0, 1)   otherwise
```

(the first bin, with lower bound minus infinity, degenerates to the indicator
`1[v >= e_1]`). This makes any train-quantile threshold linearly readable. The
measured failure it fixes: amount's train mean is 114.6 with std 115.2, but
`amount < 2` is 24 out of 25 fraud; under a bare z-score, amount 0.5 (fraud) and
amount 50 (base rate) sit within 0.43 standard deviations of each other, and an
early run scored 0.0031 on event features alone because of exactly this.

**Categorical columns** (`currency`, `entry_mode`, `merchant_category_code`):
the vocabulary is the sorted distinct train values, coded `value -> rank + 1`,
with index 0 reserved for `<unk>`. A category first seen after the train window
maps to 0: novelty is a real signal for a fraud model, not a missing value.
Transform emits a one-hot of width `len(vocab) + 1`. Categoricals with one or
zero distinct train values are dropped as dead.

The full feature width on the shipped configuration is 33.

**The streaming fitter** (`EncoderFitter`) computes the same statistics
incrementally so memory does not grow with the stream, using Chan's mergeable
moments (for a batch of `n` values with batch mean `m`):

```
delta  = m - mean
m2    += sum((x - m)^2) + delta^2 * count * n / (count + n)
mean  += delta * n / (count + n)
count += n
std    = sqrt(m2 / count)
```

and a bounded 250,000-row reservoir (seeded, bottom-k by random key) for the
amount quantiles. Consequence: the offline path computes exact train quantiles;
the streaming path computes them over a sample. Both print what they did.

### 7.3 Splits, the two clocks, and label maturity

The corpus has a property that makes naive supervision catastrophically wrong:
fraud outcomes are confirmed at exactly 30 days and legitimate outcomes at
exactly 120 days. `src/tfgnn/data/splits.py` encodes the consequences.

- Splits are calendar windows, half-open `[start, end)`, never a stored flag.
  The default plan: warmup 181 days, train about 610 days, validation 92 days,
  test 93 days, and the usable stream deliberately ends 120 days before the
  corpus does (the trailing 5,014,402 immature rows are unusable as supervised
  targets; they carry `fraud_label = 0` with `label_known = FALSE`, so
  `fraud_label` alone would assert evidence that does not exist yet).
- Two label as-of clocks, never one: `training_labels_as_of_ts_ms` (what was
  adjudicated by the moment fitting stops; set to the validation start) and
  `evaluation_labels_as_of_ts_ms` (set to corpus end). One clock either starves
  training or hands it outcomes it could not have known, and the second failure
  is invisible in every metric.
- `SplitPlan.validate()` enforces the geometry: contiguous windows, training
  clock at or before the evaluation clock, training clock not reaching into
  validation, and evaluation clock at least `test end + 120 days` (a partially
  adjudicated test set reports a fraud rate that is wrong by construction).
- **The one supervision definition** (`supervised_mask`):

```
exists = label_available_ts_ms > 0
supervised = exists AND (event_ts_ms + MATURITY_MS <= as_of_ts_ms)
```

  with `MATURITY_MS = 120 days`. The test is on the event time plus the FULL
  horizon, not on `label_available_ts_ms <= as_of`. The weaker per-label test
  fails in the most dangerous direction: on any training window between 30 and
  120 days long it admits every fraud (30-day delay) and zero legitimate rows
  (120-day delay), the supervised set becomes 100% positive, and the model
  collapses to predicting fraud everywhere while the loss curve looks healthy.
  The tabular reference model calls this exact function, so the tree and the
  GNN cannot drift onto different label rules; the GNN trainer applies the same
  rule re-stated over torch tensors, and the function's docstring names itself
  as the one definition both must match.
- Windowed (small) exports instead cut splits at row quantiles (fractions
  0.15/0.55/0.15/0.15), because volume is diurnal: an early pilot's 15% time
  slice held 77% of the rows.

### 7.4 Batching: equal milliseconds are atomic

`batch_boundaries` (`src/tfgnn/data/splits.py:333-373`) cuts the stream into
batches of at least `batch_size` rows (default 4096), then extends each batch to the end of its
equal-millisecond group (`searchsorted(ts, ts[end-1], side="right")`). Reason:
the model scores an entire timestamp group against pre-group memory and only
then applies updates; a cut through a group would let the first half's memory
update inform the second half's score, and same-millisecond events have no
causal ordering that could justify it. During training the batch grid is
re-jittered each epoch (a TGL-style random first-chunk draw,
`rng = default_rng((seed+1) * 1_000_003 + epoch)`, first batch size uniform in
`[batch_size/4, batch_size]`), because with a fixed grid the same pairs of
events share a batch every epoch; evaluation always uses the fixed grid so
reported numbers do not depend on drawn boundaries.

### 7.5 The neighbor store (streaming) and TimedCSR (offline)

Both implement the same idea: for each entity, keep its past events so a batch
can sample "the most recent neighbors strictly before my time".

The streaming `TemporalNeighborStore` (`src/tfgnn/stream/neighbors.py`) is a
fixed ring buffer per entity:

```
neighbor: int64[num_nodes, slots]   (-1 = empty)
ts_ms:    int64[num_nodes, slots]
cursor:   int64[num_nodes]          (next write position)
filled:   int64[num_nodes]          (capped at slots)
```

Insertion (after scoring, never before) writes both orientations of each event
edge and costs O(batch). Sampling selects, per seed, the `fanout` most recent
neighbors with `ts < before_ts` (strictly):

```
valid = (neighbor >= 0) & (ts_ms < before_ts)
order = argsort(-where(valid, ts_ms, -1))[:, :fanout]
```

The strict `<` is the point: PyG's `NeighborLoader` temporal cutoff is `<=`
(verified against torch-geometric 2.8.0), which would admit the seed's own
authorization into its own neighborhood. The offline `TimedCSR`
(`src/tfgnn/data/build.py`) gets the same strictness structurally via
`searchsorted(..., side="left")` over per-node time-sorted adjacency.

Two stores cover the four model relations (card-merchant and card-device, read
from both ends). The shipped defaults: 16 slots per entity, fanout 16, one hop
(an optional second hop samples fanout2 = 8 and requires `--layers 2`). At
275,774 entities and 16 slots this is about 150 MB, independent of stream
length. There is no per-batch REST sampling call: the
event edges ARE the stream, so the store accumulates them as training consumes
it (a per-batch k-hop REST call was measured and would cost about 89 hours per
epoch in pure network time).

---

## 8. The model, with all the math

Notation: `B` batch size, `d_m = memory_dim = 128`, `d_t = time_dim = 64`,
`d_h = hidden_dim = 128`, `d_e = event_dim` (33 as shipped), `H = heads = 2`,
`N` = total memory rows (275,774 on this corpus). Defaults from `ModelConfig`
(`src/tfgnn/model/fused.py:42-79`).

### 8.1 The memory tables (`src/tfgnn/model/memory.py`)

**Layout.** One flat table holds all three entity types; Card rows first, then
Merchant, then Device (`MemoryLayout`, offsets by running sum). One table rather
than three because the GRU is shared and a flat table makes an update a single
scatter. The offsets are the only place type identity enters.

**The seven persistent tensors** (all registered buffers, not parameters, so
memory resets at epoch start and travels with `state_dict` without the optimizer
touching it):

| buffer | shape | dtype | meaning of row i |
|---|---|---|---|
| `memory` | `[N, 128]` | float32 | entity i's state vector `s_i` |
| `last_update` | `[N]` | int64 | ms timestamp of the last event applied to row i |
| `seen` | `[N]` | bool | whether row i was ever written (`last_update == 0` is ambiguous with a real epoch stamp, so novelty gets its own bit) |
| `pend_valid` | `[N]` | bool | row i has a stored, not-yet-applied message |
| `pend_other` | `[N]` | int64 | the counterpart entity in row i's pending event |
| `pend_t` | `[N]` | int64 | the pending event's timestamp |
| `pend_event_features` | `[N, 33]` | float32 | the pending event's encoded features |

All start at zero. The pending store holds exactly ONE message per entity, the
latest by stream order (TGN's "last" aggregation, tensorized).

**The message and the GRU.** The message dimension is

```
d_msg = 2*d_m + d_t + d_e = 256 + 64 + 33 = 353
```

and for a node i with a pending event against counterpart `other(i)`:

```
(1)  m_i = [ s_i ; s_other(i) ; phi(dt_i, seen_i) ; e_i ]      in R^353
```

concatenated exactly in that order: own state, counterpart state, time encoding,
event features. The update is a standard GRU cell (`nn.GRUCell(353, 128)`), with
`m = m_i` and hidden state `s = s_i`:

```
(2)  r  = sigmoid(W_ir m + b_ir + W_hr s + b_hr)      reset gate
(3)  z  = sigmoid(W_iz m + b_iz + W_hz s + b_hz)      update gate
(4)  n  = tanh(W_in m + b_in + r * (W_hn s + b_hn))   candidate state
(5)  s' = (1 - z) * n + z * s                          new state
```

`W_i*` are `[128 x 353]`, `W_h*` are `[128 x 128]`.

**The delayed-message design.** An event's message is STORED when the event is
committed and CONSUMED at the next read that touches the node. This is TGN's own
design, kept for two reasons at once:

- Leakage: a transaction must not contribute to the state that scores it.
  Storing rather than applying guarantees that structurally.
- Gradient: the GRU runs inside the differentiable read path, feeding the loss.
  That is the ONLY differentiable path into the GRU's parameters. The obvious
  first implementation (apply the GRU inside the no-grad write) trains the head
  perfectly well while the GRU stays at random initialization, and nothing in
  the loss curve reveals it.

**The read path** (`updated_state`, differentiable). For requested nodes:
gather `base = memory[ids]`; if none has a pending message, return base
unchanged. Otherwise build message (1), run GRU (2)-(5) on all gathered rows,
and mask:

```
(6)  state    = where(pend_valid, s', base)
     eff_t    = where(pend_valid, pend_t, last_update)
     eff_seen = seen OR pend_valid
```

`read(ids, now_ms)` additionally returns the age `log1p(clamp(now - eff_t, 0, MAX_AGE))`
and the seen bit (details under the time encoder). One subtlety a beginner should
not miss: the counterpart state `s_other` is read at CONSUME time, not frozen at
store time. Only the timestamp and event features of the pending message are
frozen.

**The write path** (`commit`, under `torch.no_grad()`). Inputs are the batch's
event edges (src, dst, time, features, stream order). Each endpoint gets a
message whose counterpart is the other end (arrays are symmetrized). Then:

1. **Flush**: for every touched node with a pending message, run the same
   `updated_state` math and write the results back into `memory`,
   `last_update`, and `seen`, clearing `pend_valid`. This flush is the only
   place those three buffers are ever mutated (besides reset). So
   `last_update[i]` changes lazily: at the NEXT commit touching node i, not at
   the commit that stored the message.
2. **Store, keeping the last event per node**: sort by the composite key
   `node * stride + order` (with `stride = max(order) + 2`), mark the last row
   of each node's run, and write those winners into the pending buffers.
   Explicitly not `scatter_argmax`, which over an empty index group returns a
   valid index (a real PyG defect: a node with no message receives another
   node's message). A node with no rows has no run, so no fabricated winner.

**Lifecycle across batches, epochs, and splits:**

- After every batch: `commit` (write) then `detach()` (reassign
  `memory = memory.detach()`), which cuts the autograd graph so backprop cannot
  walk the entire stream history.
- At epoch start, and ONLY there: `reset()` zeroes all seven buffers (together
  with the neighbor rings). Never at a split boundary: resetting at the
  validation boundary would score validation from cold memory, a train/serve
  mismatch.
- Across validation and test: memory keeps advancing via `commit`, just with no
  gradient (the trainer passes no optimizer). This is what "memory is advanced
  through the validation data" means.
- Checkpointing: everything is a registered buffer, so the memory travels inside
  `state_dict`. One legacy shim remaps the old buffer name `memory.pend_raw` to
  `memory.pend_event_features` when loading old checkpoints.
- Within a batch, every event reads memory as it stood before the batch, so two
  transactions on the same card in one batch do not see each other:
  conservative, never leaky, and it makes the equal-millisecond rule hold
  automatically because batch boundaries never split a millisecond group.

Memory cost: `bytes_held` sums the seven buffers; about 185 MB at these
dimensions (the `[275,774 x 128]` float32 state table is ~141 MB, the
`[275,774 x 33]` pending-feature buffer ~36 MB, and the five id/flag vectors
~7 MB). The project's streaming doc quotes ~162 MB, a figure that predates the
33-wide event encoding.

Why this module exists at all instead of PyG's `TGNMemory`: four measured
defects, reproduced against torch-geometric 2.8.0.post1 and documented at the
top of the file: an unclamped time delta fed into `cos` (wraps on raw epoch
stamps and accepts negative ages), `LastAggregator` fabricating messages for
message-less nodes via `scatter_argmax`, unconditional write-back clobbering
quiet entities, and O(num_nodes) Python-dict work per step (measured 11.9x
slower on MPS than CPU purely from launch overhead).

### 8.2 The time encoder (`src/tfgnn/model/time_encoder.py`)

Constants:

```
MAX_AGE_MS  = 400 days = 34,560,000,000 ms
LOG_MAX_AGE = log1p(MAX_AGE_MS) = 24.2659
```

**Bounded age.** For a query time `now`, a last-update time `last`, and the
seen bit:

```
(7)  delta = clamp(now - last, 0, MAX_AGE_MS)        computed in int64
(8)  age   = where(seen, delta, MAX_AGE_MS)          unseen reads maximally stale
(9)  a     = log1p(age)   in [0, 24.2659],  s = float(seen)
```

Three deliberate choices: the min-clamp kills negative deltas; the max-clamp
makes a never-active entity read as maximally stale (true) rather than wrapping
a cosine into an arbitrary value; and `log1p` puts three seconds and three days
a usable distance apart (linearly they differ by five orders of magnitude and
the network sees one number). The subtraction MUST happen in int64: a ~1.7e12 ms
epoch stamp sits where consecutive float32 values are 131,072 ms (two minutes)
apart, which would collapse the entire card-testing burst window to zero.

**The encoder.** One shared module for every relation and every memory message
(all deltas are milliseconds, so one encoder pools all samples):

```
(10)  phi(a, s) = cos( W [a, s]^T + b )    in R^64,  W in R^{64x2}, b in R^64
```

Trainable, but with a custom initialization: `dim/2 = 32` frequencies log-spaced
from 2.0 down to 0.125 cycles across the full log-age range,

```
(11)  omega_k = 2 * pi * c_k / LOG_MAX_AGE,   c_k = logspace(log10 2.0, log10 0.125, 32)
```

each emitted twice at phases 0 and -pi/2 (so unit pairs are cos/sin in
quadrature), the seen column starting at zero weight. Quadrature makes the
encoding norm constant in age (no age is intrinsically "louder") and keeps the
derivative with respect to age nonzero at age 0, exactly where the freshest
events live. The bug this replaces is documented with a measurement: PyTorch's
default init sweeps ~17 radians across the input range, the cosine wraps, and
over 20 seeds the encoding of "1 minute ago" was NEGATIVELY correlated with
"1 day ago" (-0.13) but positively with "30 days ago" (+0.13): precisely
backwards for a model whose signal is that compromised cards burn out inside 7
days.

**Edge ages.** Every sampled graph edge gets the same treatment relative to its
destination's reference time (a seed's own event time, or an intermediate's
hop-2 cutoff):

```
(12)  edge_age = log1p(clamp(ref_ts - edge_ts, 0, MAX_AGE_MS)),  seen = 1
```

### 8.3 The relational half (`src/tfgnn/model/relational.py`)

Four relation keys, each its own attention convolution inside a `HeteroConv`:

```
(Card, transacted_at, Merchant)     (Merchant, rev_transacted_at, Card)
(Card, used_device, Device)         (Device, rev_used_device, Card)
```

These are projections of the event edges to direct entity-entity edges: the
database routes through the `Payment_Transaction` vertex, which has no memory
row, so message passing through it would deliver a reset vector.

Each relation r uses a `TransformerConv` (Shi et al. 2021) with `H = 2` heads of
`C = d_h / H = 64` channels, and the edge attribute is the 64-dim time encoding
of the edge age, routed into both the attention key and the value (this is why
`TransformerConv` was chosen: `RGCNConv` and `HGTConv` cannot consume edge
attributes, and a relation whose messages cannot be modulated by WHEN the edge
happened is not a temporal model). Per head h, for edge j -> i with edge
attribute `e_ij`:

```
(13)  q_i = W_q x_i
      k_j = W_k x_j + W_e e_ij
      v_j = W_v x_j + W_e e_ij                       each in R^64
(14)  alpha_ij = softmax over j in N_r(i) of ( q_i . k_j / sqrt(64) )
(15)  msg_i^(r) = concat over heads of ( sum_j alpha_ij v_j )   in R^128
```

with dropout 0.1 on the attention weights. Messages are averaged across the
relations that delivered edges to node i:

```
(16)  msg_i = mean over r of msg_i^(r)
```

Every sub-conv runs with `root_weight=False, bias=False`; these are bug fixes,
not tuning. `HeteroConv` reduces one conv per relation, and the number of
relations delivering edges varies per batch; with per-conv self-transforms and
biases, a node's self-term would be multiplied by a batch-dependent count. The
self-transform is applied exactly once, outside, per layer i and node type t:

```
(17)  h_t^(i+1) = LayerNorm_t( ELU( R_t h_t^(i) + msg_t ) )
```

with zeros substituted for `msg` when a type received no messages. The default
depth is one layer, on TGN's own ablation logic: the merchant's MEMORY already
aggregates every card that transacted there, so the two-hop breach path
(card -> merchant -> other compromised cards) is traversed in one conv hop; the
second hop happened in event time, not message-passing depth. Depth 2 is
configurable and only meaningful together with hop-2 sampling
(`--layers 2 --hops 2`; the runner refuses the first without the second).

Crucially, the R-GCN's node input IS the memory: `x_dict[type]` is
`memory.updated_state(n_id)` (the same differentiable read the seeds get), so
neighbors' states are as current as the stream allows, and gradient reaches the
GRU through the relational half too. The alternative (a learned per-TYPE
embedding, used when `relational_reads_memory=False`) exists as the
"structure only" ablation cell; a per-node embedding is deliberately avoided
because it cannot generalize to entities unseen in training.

### 8.4 The fused forward pass and the head (`src/tfgnn/model/fused.py`)

Per batch, in this exact order (the ordering IS the leak argument; there is no
filter to forget):

```
1. READ   memory for each seed's Card/Merchant/Device endpoints,
          as it stood before this batch
2. SAMPLE each seed's typed neighborhood, every edge strictly earlier
3. R-GCN  over those neighbors, whose node features ARE their memory
4. HEAD   logit = MLP([event features, memory slots, relational slots])
5. COMMIT memory writes and neighbor inserts, only now
```

**Step 1 detail.** For each type, `state, age, seen = memory.read(ids, t_ms)`,
and the per-type slot is

```
(18)  slot_type = [ state * p ; (age / 24.2659) * p ; seen * p ; p ]   in R^131
```

where `p` is the endpoint-presence bit. Absent endpoints contribute exact zeros
plus `p = 0` telling the head that the zero means "absent" rather than "an
entity whose state happens to be zero". The age is divided by
`LOG_MAX_AGE = 24.2659` to sit in [0, 1]; unscaled it entered the head at ~20x
the scale of the other coordinates and got ~20x the functional leverage per
Adam step (a measured conditioning defect this fixed).

**Step 4 detail.** With gates `g_e, g_m, g_r` in {0.0, 1.0} (the ablation
switches; every arm runs the identical forward pass and a gated-off block is
bit-exactly zero):

```
(19)  z = [ event_features * g_e ; memory_block * g_m ; relational_block * g_r ]
      head_in = d_e + 3*(128 + 3) + 3*128 = 33 + 393 + 384 = 810
(20)  logit = W3 ELU( W2 Dropout(ELU(W1 z + b1)) + b2 ) + b3
```

(an MLP 810 -> 128 -> 64 -> 1 with ELU and dropout 0.1).

**Step 5 detail.** Two event-edge pairs update state: (Card, Merchant), the
payment itself, and (Card, Device), the same event observed through its device.
The `use_event_features` gate is applied to the GRU message here too (not just
at the head), so ablation arms that claim "no row features" genuinely exclude
them from memory as well; that was a real, fixed interpretability defect.

**The output bias starts at the base rate.** With prevalence `pi` and positive
class weight `w`, weighted BCE converges at the population optimum to
`w*pi / (w*pi + 1 - pi)`, so the head's final bias is initialized to

```
(21)  b0 = log( w * pi / (1 - pi) )
```

which at `pi = 0.001353, w = 50` is about -2.69 (the unweighted formula gives
about -6.60 and is called out in the code as "the easy mistake"). The final layer's weight is zeroed at init so the
opening logit actually IS the prior instead of prior plus dominant noise. The
prevalence is a hyperparameter supplied before the stream is read (default
0.001353), never measured from evaluation data.

### 8.5 The loss

In `src/tfgnn/train/loop.py`. Weighted binary cross-entropy with logits over
supervised rows only:

```
(22)  L = mean over {i : supervised_i} of
          [ -w * y_i * log sigmoid(l_i) - (1 - y_i) * log(1 - sigmoid(l_i)) ]
```

with `w = pos_weight = 50.0`. Class weighting was chosen over negative
subsampling because dropping negatives would break the memory update sequence
(every event must flow through memory, labeled or not). Immature rows still
update memory but contribute no gradient. Warmup batches are scored but get a
hard-zero loss. Under causal supervision the mask is tightened per batch to the
full-horizon rule from the splits section (`t_ms + 120d <= training_as_of`).
There is no focal loss anywhere.

---

## 9. The training loop, end to end

### 9.1 One batch

(`loop.run_split` / `stream_run._step`.)

1. **Stream guard**: four checks per batch (sequence and timestamp
   non-decreasing within the batch; the batch's first sequence and timestamp not
   before the previous batch's last). The cross-batch "seam" check is the one a
   shuffled stream fails; any violation raises, because a reordered stream
   produces a plausible number that is silently worthless.
2. **Forward** (equations 18-20). Gradients are enabled for warmup and train
   batches (warmup still never backpropagates; its loss is a hard zero) and
   disabled for validation and test.
3. **Loss** (equation 22), masked to mature rows; zero for warmup.
4. **Backward and step**: `zero_grad(set_to_none=True)`, `loss.backward()`, then
   clip the gradient norm to 1.0, write the scheduled learning rate into the
   optimizer (Adam, lr 1e-3, weight decay 1e-5), and step. The schedule is
   hand-rolled: linear warmup over the first 200 steps, then cosine from 1.0
   down to 0.05 across `lr_decay_epochs`:

   ```
   scale    = min((step + 1) / 200, 1)
   progress = min(epoch_index / decay_epochs, 1)
   lr       = base_lr * scale * (0.05 + 0.95 * 0.5 * (1 + cos(pi * progress)))
   ```

   One default worth knowing: `--lr-decay-epochs` defaults to 0, which means
   "follow the 60-epoch ceiling", and since patience usually stops runs long
   before epoch 60, the shipped default is effectively the flat 1e-3.

5. **Commit, strictly after scoring**: `model.commit(batch)` (memory), then the
   batcher's neighbor-ring insert in the same hook (so the two state updates
   cannot drift apart), then `model.detach_memory()`.

### 9.2 One epoch, one seed, one run

- Epoch start: reset memory AND neighbor rings together; re-jitter the batch
  grid for training epochs (fixed grid for evaluation).
- Split order within an epoch: warmup (memory only, zero loss), train
  (gradient), validation, test (both no-grad, memory still advancing). A batch
  belongs to the split of its first row, so seam contamination is bounded by one
  batch per boundary and is measured and recorded per seam rather than hidden.
- **Checkpoint selection is smoothed**: the selection score is the trailing mean
  of the last 3 validation AUC-PRs, not the raw best (a measured trace went
  0.6238 to 0.5148 to 0.6128 on consecutive epochs; a strict argmax over ~20
  such draws selects the luckiest epoch and inflates the report). Improvement
  needs `smoothed > best + 1e-4`.
- **Early stopping**: patience 8 epochs counted from the END of the selection
  window, minimum 8 epochs, ceiling 60. Reaching the ceiling means the patience
  rule never fired, which is the definition of unconverged; the run is flagged
  `ceiling_bound` rather than trusted.
- **The evaluation pass**: reload the best checkpoint and replay the ENTIRE
  window (warmup, train, validation, test) from cold memory with no gradient
  and the fixed batch grid. Test metrics therefore come from the
  best-validation weights scored with exactly the state a fresh forward replay
  builds. Test is read once; a zero-supervised-rows tripwire raises if the mask
  ever selects nothing (that failure mode is otherwise silent because the empty
  BCE returns a zero-gradient constant).
- Multiple seeds (default `0,1,2,3,4` via the Makefile) train sequentially or as
  forked workers sharing the warmed in-RAM replay copy-on-write; results
  aggregate as mean and sample standard deviation.

### 9.3 The metrics math (`src/tfgnn/train/metrics.py`)

**Average precision (AUC-PR)**, the headline metric (ROC-AUC is reported only
for continuity; at 0.135% prevalence it is dominated by the negative class).
Group rows by descending score (ties share a group, since no threshold can split
them). With `tp_k` cumulative positives through group k, `seen_k` cumulative
rows, and `P` total positives:

```
(23)  precision_k = tp_k / seen_k
      recall_k    = tp_k / P
      AP = sum_k precision_k * (recall_k - recall_{k-1})
```

The fast implementation is verified against `sklearn.average_precision_score`
to 1e-9 inside every report call.

**Bootstrap interval**: a multinomial count vector IS a bootstrap resample, so
each draw reweights the pre-sorted groups with `w ~ Multinomial(n, 1/n)` and
recomputes AP without re-sorting; the interval is the 2.5 and 97.5 percentiles.
The headline test report and every paired delta use 400 draws; validation and
per-epoch reports use 200.

**Paired delta**: for comparing scorer b against scorer a, one multinomial draw
is permuted into each scorer's own sort order and the two APs are differenced
INSIDE the draw. Overlapping marginal intervals do not imply the difference is
indistinguishable from zero; the pairing is the point. "BEATS" requires the
interval's lower bound above zero.

**Recall at fixed FPR**: computed from sklearn's `roc_curve` with linear
interpolation, because the naive quantile-threshold version is wrong under tied
scores. The degenerate case is instructive: a constant scorer was once published
at recall 1.0 "at 0.1% FPR" when its actual FPR was 100%.

**Precision at k**: mean label over the top-k scores.

### 9.4 Baselines and the reference model

Four null baselines (`src/tfgnn/train/baselines.py`), all strictly causal (score
row i using only rows before i, and a fraud label becomes usable only at its
confirmation time, not its event time):

```
recency_7d:        score = exp(-age_days / 7)         (age since last known fraud on the entity)
persistence:       score = (bad + 0.5) / (seen + 1)   (Laplace-smoothed entity fraud rate)
edgebank_30d:      score = 1[ last known fraud within 30 days ]
edgebank_unbounded score = 1[ any known fraud ever ]
```

Two honesty gates filter them: `is_degenerate` (constant scores) and
`is_uninformative` (AP not strictly above prevalence; a constant scorer's AP
equals prevalence exactly, and a documented incident had a varying scorer whose
AP equaled prevalence to sixteen digits get selected and "beat" by +0.49). If no
informative null survives, the runner refuses to print a margin at all
(`NO_INFORMATIVE_NULL`), because the delta would be model minus prevalence, an
identity rather than a comparison.

The comparison that actually bounds any claim is the tabular reference model
(`src/tfgnn/train/tabular.py`): a `HistGradientBoostingClassifier` on the same
33 encoder columns, same causal split, same label clock (it calls the same
`supervised_mask` function), class-balanced, with stage selection on validation
AP over a coarse grid. It answers "how much would a tree have gotten for free
without the graph and the memory". If the fused model does not clear the tree
with a paired interval excluding zero, the graph did not pay for itself.

---

## 10. Serving

The serving story is a measurement, not a service: `make serve-latency`
(`src/tfgnn/serve/latency.py`) fetches real transaction ids (real, because
neighborhood sizes are power-law distributed and invented ids would measure the
wrong tail), then times `tfgnn_get_temporal_context` per seed over the network,
reporting nearest-rank percentiles (min/p50/p90/p95/p99/max/mean) against a
100 ms authorization budget, adding the measured model forward (~0.86 ms at
batch 1 on CPU) for an end-to-end p99. What it deliberately does not measure:
memory-table maintenance (no service maintains a live memory table yet) and the
write path. A production system would read a resident memory table instead of
calling the query at all, so this is the pessimistic bound. Nothing in
`src/tfgnn/serve/` is imported by training.

### 10.1 What actually runs when you score a transaction

**During evaluation and testing today**, nothing incremental happens: the
evaluation pass reloads the best checkpoint and replays the whole window from
cold memory with no gradients, using the same queries training uses. Test scores
fall out of that replay. So testing runs `tfgnn_export_transactions_page`,
`tfgnn_export_event_relations_page`, and `tfgnn_export_labels_page` (or their
fused/range equivalents), exactly like training.

**In a live deployment**, scoring one authorization needs four things:

1. The transaction's own attributes, which arrive inside the authorization
   request. No graph call.
2. Its card, merchant, and device ids, also in the request.
3. The memory rows for those three entities.
4. Their recent neighborhoods.

If (3) and (4) are resident in the scoring process, **zero graph queries run in
the request path**. That is the intended design: the memory table is registered
as model buffers precisely so it travels inside the checkpoint, and
`StreamBatcher.state_dict()` exists so the neighbor rings travel with it. The
graph is then not in the hot path at all, and the cost is the ~0.86 ms forward
pass.

If (3) and (4) are NOT resident, on a cold start or a cache miss, you rebuild
the neighborhood from the database with `tfgnn_get_temporal_context`. That is
the fallback the latency harness measures against the 100 ms budget.

The honest gap: no service maintains a live memory table yet. Warm start is
possible in principle from a checkpoint plus the batcher state, but nothing
operates it, and a real deployment also needs a writer that advances memory as
authorizations settle.

---

## 11. What in the schema is NOT used

The strict answer first, then the useful one.

### 11.1 Strictly orphaned schema elements: none

An exhaustive audit (every vertex type, every edge type, every attribute,
grepped across all GSQL queries and all Python, with the schema files themselves
excluded as evidence) found zero elements with no consuming reference: every
attribute is at least projected by an export query or checked by a validation
query, and all 16 reverse edges are traversed somewhere (serving history reads,
point-in-time validation) or named in export rows. An adversarial second pass
confirmed the empty "unused" list and found nothing missed.

### 11.2 But usage is strongly tiered

**Tier 1: what the model actually consumes** (the training path reads from
payloads): `transaction_id`, `event_seq`, `event_ts_ms`; the 9 feature columns
(`amount`, `currency`, `entry_mode`, `merchant_category_code`,
`has_event_location`, `event_latitude`, `event_longitude`, `device_risk_score`,
`ip_risk_score`); `fraud_label` and `label_available_ts_ms` (supervision);
`Transaction_Used_Card` / `Transaction_At_Merchant` / `Transaction_Used_Device`
edges (with their `event_seq`); and the `card_id` / `merchant_id` / `device_id`
primary ids. That is the whole model-facing surface.

**Tier 2: exported to Parquet but never filtered on and never read by Python**
(the nearest thing to dead weight; the export deliberately keeps full rows for
diffability): every descriptive entity attribute, namely `Party.home_country`;
`Account.account_type/base_currency/country_code`;
`Card.card_type/card_network/card_product/is_virtual`;
`Merchant.merchant_category_code/merchant_country/merchant_type/is_online`;
`Merchant_Location.country_code/region_code/postal_code_prefix/latitude/longitude/has_coordinates`;
`Device.device_type/os_family/browser_family`;
`IP_Address.country_code/asn/network_type`; `Email.domain`;
`Phone.country_code/line_type`; `Address.country_code/region_code/postal_code_prefix`;
`Identity_Document.document_type/issuing_country`; plus
`Payment_Transaction.event_time` and `label_source`; plus `confidence` and
`source_system` on all ten static edges (`confidence` and `source_system` are
additionally FORBIDDEN as features by the contract).

**Tier 3: exported, then asserted constant or redundant and dropped client-side**:
`transaction_type`, `is_recurring`, `is_cross_border`, `amount_present`
(constants), `channel`, `card_present` (redundant with `entry_mode`).

**Tier 4: whole subgraphs the model never touches.** The model keeps memory and
relations only for Card, Merchant, Device. Therefore:

- **Vertex types unused by training**: `Party`, `Account`, `Merchant_Location`,
  `IP_Address`, `Email`, `Phone`, `Address`, `Identity_Document` (8 of 12).
  They are used only by validation queries, the serving queries, and optional
  exports. `IP_Address` is excluded from memory by an explicit measured
  decision: 850,306 IPs would be 75% of the memory table, bought for the weakest
  measured channel (1.03x lift).
- **Event relations unused by training**: `Transaction_From_Account`,
  `Transaction_At_Location`, `Transaction_From_IP`. The offline loader reads
  their rows from the relations export and discards them. The streaming fill
  drops them server-side in its fused and range fetch modes; in keyset mode
  (the fallback, and the serial path) they still cross the wire and are
  discarded client-side, the measured 46% waste the narrowed query exists to
  remove.
- **All 10 static (slowly changing) relations** are unused by the default
  training path. They feed only the optional Card-to-Card ablation channels
  (`same_account`, `same_party`, `shares_device_owner`, `shares_document`),
  which are OFF by default because they measured 0.99x to 1.14x lift. The
  validity windows (`valid_from_seq` / `valid_to_seq`) are used heavily by
  validation and serving queries as sampling filters, but never as features
  (`valid_to_seq` is FORBIDDEN: a currently-known end date is future
  information for an earlier seed).
- **Label metadata used only as filters, never values**: `label_known` gates
  server-side export eligibility and is never projected into Python payloads at
  all. `label_available_seq` and `label_source` are projected into the labels
  page (and land in the labels Parquet), but no Python code ever reads them,
  and the fused fill page drops them server-side. `label_available_ts_ms` is
  the one label clock Python reads, and only to build the loss mask and the
  baselines' causal replay clock. All of them are refused as features.

**Tier 5: installed-but-idle query surface**: 8 of the 11 node-page exports
(all but Card/Merchant/Device) are never exercised by any default path, and the
7 queries listed at the end of the GSQL section have no Python caller at all
(`tfgnn_graph_stats`, both profile queries, the temporal-splits profiler, and
three of the four serving queries).

One adjacent finding worth knowing even though it is not schema:
**`config.yaml` at the repo root is dead legacy.** Its vocabulary (XGBoost
parameters, identity-resolution weights, Louvain/pagerank knobs) belongs to a
deleted pre-pivot pipeline; the loader functions for it in `src/tfgnn/config.py`
have zero callers. The live configuration surface is `.env` (connection), the
Makefile variables, and `stream_run.py` argparse flags.

---

## 12. Operator walkthrough: the commands, in order

```
make env                # venv + requirements
$EDITOR .env            # TG_HOST, TG_SECRET (graph name defaults correctly)
make install-queries    # CREATE + INSTALL all 33 GSQL queries, in dependency order
make check              # interpreter, torch/PyG, device, catalog sync, live auth
make probe              # re-measure the corpus; refuses on drift from contract.MEASURED
make smoke              # 30,001 live rows, 1 seed, 2 epochs: proves wiring, never science
make                    # the real thing: stream, bootstrap, train 5 seeds, control,
                        #   results summary + charts into artifacts/train/
make verify-bootstrap   # 2-minute gate on --fast-bootstrap (exit 0 AGREE / 1 DIFFER
                        #   / 2 UNVERIFIED); necessary, not sufficient
make verify-bootstrap-full  # the same diff on the real 397-day window; run this
                        #   before quoting any --fast-bootstrap number
make verify-readers     # gate before READERS>1 (offline, ~10 s)
make verify-batcher     # gate on the vectorized batcher (offline)
make export             # optional: page a Parquet snapshot (pause writes for the duration)
make SOURCE=cached      # train from that snapshot instead of streaming
make results / report / client / digest    # summaries and charts from metrics JSON only
make serve-latency      # time the single-seed serving query against the live instance
make ping               # liveness only; safe alongside a paging job
```

Defaults worth knowing: the training window is `START_AFTER_SEQ=21379423` to
`CUTOFF_SEQ=38779423` (397 days, 17.4M rows, sized so the training window
exceeds the 120-day outcome horizon and the test window exceeds the 30-day
fraud-confirmation delay), labels as of sequence 43,798,919 at the corpus-end
timestamp, page size 10,000, `SUPERVISION=causal` (which refuses to run on
windows too short for any causal supervision), `READERS=1`,
`MAX_REPLAY_ROWS=20,000,000`.

---

## 13. Honest caveats the project itself states

- The corpus is synthetic, and its label-delay constants (30/120 days) are both
  the central leak hazard and an artifact of the generator.
- `docs/RESULTS.md` (start with its "Amendments" heading) retracts four earlier
  claims, including a "340x the baseline" margin that was arithmetically
  `model - prevalence`, and instructs readers to quote the audited 0.4279 rather
  than the methodologically better but unaudited 0.8532.
- Several performance-path GSQL files (`exports_range.gsql`,
  `exports_fill_fused.gsql`, `bootstrap_stats.gsql`) carry headers written
  before they ever compiled on the instance; the corpus profile's later
  verification records all 33 queries installed and in sync as of 2026-08-12.
  Adoption of the fast paths is gated on the verify harnesses, not on the
  headers.
- Exports have run with `--skip-gates` as a recorded, triaged decision: 3 of 43
  gates fail as loaded (notably 2,174 of 3,692 merchants lack an operating
  Party) and the point-in-time validator OOMs the instance at full scale.
- Write-pause discipline during export is assumed, not enforced; the manifest
  reconciliation detects drift, it cannot prevent it.
