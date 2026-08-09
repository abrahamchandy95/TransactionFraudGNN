# GSQL contract for `TransactionFraud_GNN`

This directory is the complete TigerGraph 4.2.x boundary for the repurposed
transaction-fraud project. It contains a fresh graph schema and installed-query
definitions. It deliberately contains no loading job, data generator, Python
pipeline, or model implementation.

The expected resident data spans three years and roughly 150,000 individual
parties, plus any company or merchant-operator parties present in the source.
Those figures are measured load properties, not constants in DDL or query
limits.

## Architecture decision

`Payment_Transaction` is both the supervised target vertex and the ordered event
record. Typed edges connect it to the initiating/funding account, optional card,
merchant, optional merchant location, optional device, and optional IP address.
Each transaction
has at most one observed Device and at most one observed IP address. Slowly
changing master-data edges connect Party to accounts, tokenized PII, associated
devices/IPs, and operated merchants; accounts to cards; and merchants to
locations. `Party.party_type` distinguishes individuals, companies, and other
legal/operational party roles without fragmenting them into separate schemas.
The resulting v1 catalog has 12 vertex types, 16 canonical forward edge types,
and 16 explicit reverse edge types.

“One Account” means one customer-side funding source for one merchant-payment
authorization, not that only one account participates in the wider economic
settlement. The Merchant is the receiving endpoint in v1. True account-to-account
transfers or one-record split funding require a later schema version with
role-specific source/destination account relations; they must not be squeezed
into this cardinality contract.

The shape is derived from the TigerGraph fraud kit without copying every
dimension. Merchant category is a transaction/merchant attribute; geography is
carried by `Merchant_Location`; raw Full_Name/DOB and derived
Community/PageRank/Concept structures are intentionally absent. A normalized
category or geography hierarchy is a later schema version only if real source
hierarchy and model use justify it.

The two Device/IP relation families have different meanings and are both
intentional:

- `Party_Has_Device` and `Party_Has_IP` represent cutoff-valid associations
  known for a party.
- `Transaction_Used_Device` and `Transaction_From_IP` record the exact endpoint
  observed for one payment event.

A popular Device or shared IP may consequently have thousands of historical
event edges. Bulk export preserves those observations; the downstream temporal
sampler must filter to history before the seed, cap fanout, and retain a bounded
recent subset instead of expanding the hub in full.

The future model uses all three information sources:

- raw transaction features for facts topology cannot invent, including amount,
  currency, channel, entry mode, merchant category, and event-time components;
- TGN memory for ordered account↔merchant behavior, read before the current
  event and updated only after scoring;
- typed R-GCN message passing for relational context such as shared devices,
  IPs, accounts, cards, locations, PII, and Party-operated merchants.

TigerGraph is the authoritative graph, validation engine, bulk-export backend,
and single-seed serving/debugging backend. Bulk training exports a versioned
snapshot once, converts it to Parquet/cuDF, and uses cuGraph-PyG for GPU
mini-batch sampling. Training never calls REST once per mini-batch.

## Layout

Directories group by function; the numbering below is a *dependency* order, not
an alphabetical one.

```text
gsql/
  schema/     the DDL of record. Fresh instances only -- see the warning below
  validate/   read-only census, hard gates, and the manifests that make an
              export a snapshot. Nothing here mutates graph data
  export/     bounded keyset-paged exports: the bulk offline path
  serve/      single-seed point-in-time queries: the online path, plus its
              audit and explanation companions
  install/    one batched INSTALL over everything the other files created
```

| Order | File | Purpose |
|---:|---|---|
| 0 | `schema/schema.gsql` | Fresh-create `TransactionFraud_GNN`; no loading job. |
| 1 | `validate/operations.gsql` | Census, hard integrity gates, PII hub profile. |
| 2 | `validate/dataset_management.gsql` | Point-in-time topology gate, topology/supervision manifests, split readiness, event-fanout profile. |
| 3 | `export/exports_transactions.gsql` | Label-free event pages and separate as-of label pages. |
| 4 | `export/exports_nodes.gsql` | One cutoff-bound stable-ID export per non-transaction vertex type. |
| 5 | `export/exports_relations.gsql` | Cutoff-bound event and static typed-relation pages. |
| 6 | `serve/temporal_context.gsql` | Single-seed context, cutoff features, leakage audit, explanation. |
| 7 | `install/install_queries.gsql` | Explicitly compile/install every query above. |

That order is encoded once, in `QUERY_FILES` at
[`src/tfgnn/tigergraph/install.py`](../src/tfgnn/tigergraph/install.py), which is
what actually runs the files:

```bash
make install-queries
```

On a fresh TigerGraph instance, execute the schema once, then create the query
files in the order above and run `install/install_queries.gsql`. On an already
populated `TransactionFraud_GNN` instance, do not rerun the schema file; create
and install only the queries — which is exactly what `make install-queries`
does, and why it never touches `schema/`.

## Installed queries

The installed surface contains 33 queries: 3 operations, 5 dataset-management
queries, 1 bootstrap aggregate, 2 transaction/supervision exports, 11 node
exports, 4 relation exports, 3 range-shaped fill queries (the two range
variants plus the fused fill page), and 4 single-seed temporal operations.
`tfgnn.tigergraph.catalog_check` (run by `make check`) asserts this list, the
CREATE statements, and the INSTALL list agree. Entity-resolution match/unify
queries are not part of v1.
The normalized Party/PII topology already supplies shared-identity signals to
the GNN; entity resolution can be added later as a separately versioned,
cutoff-safe module if a concrete use case justifies it.

### Operations

- `tfgnn_graph_stats()` reports actual vertex counts, event range, and label
  counts.
- `tfgnn_validate_graph()` checks event ordering sentinels, labels and label
  availability, required/optional endpoint cardinality, edge timestamp/sequence
  equality, endpoint first-seen clocks no later than their events,
  nonempty exportable IDs, persistent-vertex observation stamps, static
  validity windows, lifecycle dates no later than first observation, and
  at least one cutoff-visible owning Party per Account plus exactly one
  cutoff-visible operating Party per Merchant at the graph high-water mark.
  Every `*_MUST_BE_ZERO` value is a hard stop.
- `tfgnn_profile_shared_identifiers(cutoff_event_seq, cutoff_ts_ms, hub_degree)`
  reports a fixed-bucket histogram of cutoff-visible Party-sharing degrees for
  tokenized email, phone, address, identity-document, Device, and IP nodes. The
  cutoff must name one exact event at the end of its timestamp group. Fanout/hub
  policy must be chosen from this output, not a guessed corpus size.

### Dataset management and readiness

- `tfgnn_validate_point_in_time_topology()` verifies at every transaction's own
  sequence that its Account has a visible owning Party, its Merchant has exactly
  one visible operating Party, its optional Card belongs to that Account, and
  its optional Merchant_Location belongs to that Merchant. Device/IP-to-Party
  agreement is intentionally not mandatory: a new or apparently unrelated
  endpoint can itself be fraud signal.
- `tfgnn_snapshot_manifest(export_through_event_seq)` is the label-free source
  of expected cutoff-qualified counts for transactions, all 11 persistent node
  types, all six canonical event relations, and all ten canonical static
  relations. It also rejects a nonexistent cutoff, a failed min/max/count/sum
  sequence sentinel, timestamp-order disagreement, or a cutoff that divides an
  equal-millisecond group. The sentinel is a necessary condition, not proof of
  uniqueness; the export client must additionally prove the exact sequence
  `1..N`. Run the manifest before and after an export and require equal
  canonicalized output (JSON object key order is not significant).
- `tfgnn_supervision_manifest(export_through_event_seq,
  labels_as_of_event_seq, labels_as_of_ts_ms)` is the separate supervision-side
  reconciliation contract. Its eligible count and class histogram exactly match
  `tfgnn_export_labels_page` without exposing transaction IDs. Run it before and
  after label paging with unchanged cutoffs.
- `tfgnn_profile_temporal_splits(warmup_end_ts_ms, train_end_ts_ms,
  validation_end_ts_ms, test_end_ts_ms, training_labels_as_of_event_seq,
  training_labels_as_of_ts_ms, evaluation_labels_as_of_event_seq,
  evaluation_labels_as_of_ts_ms)` profiles the four half-open chronological
  windows. Training labels are judged at the model-fit cutoff; validation/test
  labels are judged at the later evaluation cutoff. It reports mature
  fraud/legitimate labels, unknown versus immature labels,
  endpoint coverage, counts of validation/test transactions involving entities
  unseen during training, shadow events, and a bounded observed label-delay
  histogram. The histogram is right-censored, so interpret it together with the
  unknown/immature counts. All four windows must be nonempty; validation and
  test must be fully mature and contain both classes. Every `*_MUST_BE_ZERO`
  output is a split-readiness gate; no split flag is stored on a vertex.
- `tfgnn_profile_temporal_fanout(cutoff_event_seq, cutoff_ts_ms, lookback_ms,
  hub_degree)` reports fixed degree buckets, maxima, active nodes, and hub counts
  for transaction history around Account, Card, Merchant, Merchant_Location,
  Device, and IP_Address. Use it together with
  `tfgnn_profile_shared_identifiers` to tune the high-risk event and shared-
  identifier relations. Choose remaining static-relation fanouts conservatively
  and measure them again from the exported GPU graph.

The split profile and supervision manifest are supervision-sensitive because
they read labels. The topology snapshot manifest and both topology/fanout
operations are label-free.

### Transactions and supervision

- `tfgnn_export_transactions_page(after_event_seq, after_transaction_id,
  export_through_event_seq, page_size)` exports every event and allowed
  event-time feature through a fixed snapshot high-water mark. It contains no
  fraud or label-availability field by construction.
- `tfgnn_export_labels_page(after_event_seq, after_transaction_id,
  export_through_event_seq, labels_as_of_event_seq, labels_as_of_ts_ms,
  page_size)` exports labels only for events inside the requested event horizon
  and only when adjudication is mature by both label-as-of clocks. Requiring
  both clocks is conservative if source availability stamps disagree.

This physical separation is intentional. Model-input code consumes the event
export; loss construction joins the separate supervision export by
`transaction_id`/`event_seq`.

### Nodes

`export/exports_nodes.gsql` defines these stable external-ID pages:

```text
tfgnn_export_parties_page
tfgnn_export_accounts_page
tfgnn_export_cards_page
tfgnn_export_merchants_page
tfgnn_export_merchant_locations_page
tfgnn_export_devices_page
tfgnn_export_ip_addresses_page
tfgnn_export_emails_page
tfgnn_export_phones_page
tfgnn_export_addresses_page
tfgnn_export_identity_documents_page
```

Every node query has the signature shape
`(after_<id>, export_through_event_seq, page_size)` and exports only vertices
whose `first_seen_seq` is no later than the shared snapshot high-water mark.

The tokenized PII, Device, and IP IDs are exported only as controlled topology
join keys. They must not enter feature tensors, explanations, logs, dashboards,
or user-visible output. Raw PII is never present in this schema.

Every exported persistent-node attribute is an immutable first-observation
snapshot known by that node's `first_seen_seq`/`first_seen_ts_ms`. Loaders must
not overwrite it with later state. Mutable device, IP, merchant, account, or
Party observations must instead be event-time transaction fields or separately
versioned facts. The sampler also rejects a node for seed `s` when
`node.first_seen_seq > s`.

### Relations

- `tfgnn_export_event_relations_page(after_event_seq, after_transaction_id,
  export_through_event_seq, page_size)` exports the six
  transaction-participation relations with exact event stamps. Device and IP
  are optional but have maximum cardinality one per transaction.
- `tfgnn_export_party_relations_page(after_party_id,
  export_through_event_seq, page_size)` exports
  Party→Account/Email/Phone/Address/Identity_Document/Device/IP_Address/Merchant
  associations, including the merchant-operator relation.
- `tfgnn_export_account_relations_page(after_account_id,
  export_through_event_seq, page_size)` exports Account→Card.
- `tfgnn_export_merchant_relations_page(after_merchant_id,
  export_through_event_seq, page_size)` exports Merchant→Merchant_Location.

Only canonical forward stored edges are transferred. Each row also names its
reverse relation so the GPU graph can add the reverse by swapping endpoints.
`valid_from_seq` and `valid_to_seq` are sampler/audit control fields only;
`confidence` and `source_system` are provenance only. None of these fields may
enter node features, edge features, TGN messages, or R-GCN messages. In
particular, a currently known relationship end can be future information for an
earlier seed. Confidence and source system are immutable observations captured
at `valid_from_seq`; revised evidence must be versioned, never overwritten.
Static exports retain expired history needed by older seeds but
exclude sources, targets, and relations first observed after
`export_through_event_seq`. If an edge's stored end lies after that cutoff, the
export masks `valid_to_seq` to `0` (not yet known to end) in the snapshot.
Static relation pagination bounds source vertices, not the sum of their
outdegrees. A fixed 50,000-row heap prevents an oversized REST result. If
`page_complete=false`, no rows are returned and the cursor is deliberately not
advanced; retry the same cursor with a smaller source page. A single source
that still exceeds the cap is a load-quality/operational exception and must be
handled with a dedicated offline export. Otherwise advance from
`sources_returned`/the next source cursor even when `static_relation_rows` is
empty.

### Single-seed temporal operations

- `tfgnn_get_temporal_context` returns bounded recent prior events by relation.
- `tfgnn_get_cutoff_features` computes reference point-in-time velocity,
  novelty, and reuse features without reading any fraud label.
- `tfgnn_audit_temporal_context` proves that selected historical candidates and
  edge stamps obey the seed cutoff.
- `tfgnn_party_link_explanation` returns a bounded set of cutoff-valid tokenized PII
  sharing paths without exposing token values or label-derived evidence.

These queries are for online serving, debugging, explanation, and sampled
reconciliation. They are not the offline training sampler.

## Time and leakage contract

The event clock has three fields:

```text
event_time   DATETIME  # operator-readable, second-resolution
event_ts_ms  UINT      # authoritative high-resolution time
event_seq    UINT      # deterministic unique order and export cursor
```

For seed sequence `s`:

```text
historical_transaction.event_seq < s

static_edge.valid_from_seq <= s
AND (static_edge.valid_to_seq == 0 OR s < static_edge.valid_to_seq)
```

Historical events are strict so the seed cannot enter its own memory, feature,
or neighborhood before scoring. A master-data fact already known at the request
may begin at the seed sequence itself.

Never persist lifetime counts, totals, fraud rates, PageRank, communities,
embeddings, or model outputs back onto entity vertices as model features. The
reference cutoff-feature query computes only from prior events and writes
nothing.

For equal millisecond timestamps, the downstream TGN scores the entire timestamp
group against pre-group memory and only then applies every update. The stable
transaction-ID tie-break controls export order, not causal visibility.

## Production access boundary

Use separate least-privilege TigerGraph credentials for (1) topology/event
exports, (2) supervision export and split profiling, and (3) online single-seed
scoring. The first must not execute `tfgnn_export_labels_page`,
`tfgnn_export_fill_page_range` (it returns label attributes alongside the
topology), `tfgnn_profile_temporal_splits` or `tfgnn_supervision_manifest`; the
second must not execute model-input exports; the online role must not execute
either bulk or label exports.
Redact opaque Email/Phone/Address/Identity_Document/Device/IP join keys from
query logs, HTTP traces, dashboards, and explanation responses. Role creation
is environment-specific deployment administration and is intentionally not
embedded in graph DDL.

## Pagination and output rules

TigerGraph does not provide native GSQL response pagination, and `PRINT` buffers
the result. Every bulk query therefore implements keyset pagination with a
caller-supplied page size. Transaction and event-relation pages advance by
`(event_seq, transaction_id)`; node and static-relation pages advance by stable
primary ID. Every topology/event page shares the exact
`export_through_event_seq` accepted by the pre-export manifest. No export uses
`getvid()` as a portable identifier.

Accumulator merge order and parallel file output are not guaranteed. Callers
must sort every transaction, label, event-relation, node, and static-relation
page by its documented stable keys and assert cursor monotonicity, page
non-overlap, event-sequence continuity, and agreement between `event_seq` and
the global `(event_ts_ms, transaction_id)` order.

Do not add the GSQL `SAMPLE` clause. Under TigerGraph's SELECT semantics it is
applied before `WHERE`, so future edges can consume fanout before the temporal
filter. It is also unsupported with Syntax V2 in TigerGraph 4.2. Online context
queries filter first and retain bounded recent eligible rows with `HeapAccum`;
offline multi-seed temporal sampling belongs to cuGraph-PyG.

## Required export workflow

1. Pause graph writes and run `tfgnn_graph_stats`, `tfgnn_validate_graph`, and
   `tfgnn_validate_point_in_time_topology`; stop on every nonzero hard gate.
2. Run `tfgnn_profile_temporal_splits` with the proposed month boundaries and
   separate model-fit and evaluation label-as-of clocks. Shift validation/test
   backward until both evaluation windows are fully mature; training masks
   outcomes unavailable at the model-fit cutoff.
3. Choose `export_through_event_seq` at the end of an entire equal-millisecond
   group, then run `tfgnn_snapshot_manifest` and retain its JSON.
4. Page transactions, cutoff-qualified nodes, event relations, and
   cutoff-qualified static relations with that same high-water mark. Page labels
   separately under the supervision role and its fixed as-of clocks; bracket
   that paging with `tfgnn_supervision_manifest` using the same parameters.
   The label export uses the later evaluation as-of pair; loss construction must
   additionally mask training labels whose availability exceeds the recorded
   model-fit pair.
5. Run both manifests again; require canonicalized equality with their pre-export
   results. Reconcile every total, sort all rows by the documented key, and hash
   the resulting Parquet files.
6. Run both fanout profiles and record the chosen relation-specific fanouts in
   the model run manifest before training.

The manifest detects changed counts and incomplete pages, but it is not a
database snapshot transaction. Keeping writes paused across steps 3–5 is still
mandatory.

## Verification status

Local static checks can verify file inventory, graph names, schema references,
balanced query bodies, forbidden label reads, and absence of GSQL `SAMPLE`.
They cannot replace TigerGraph compilation. Do not claim live compatibility
until every file has been created and `install/install_queries.gsql` has
successfully compiled on the target TigerGraph 4.2.x instance.
