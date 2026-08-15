# The fill pass: where the time goes, and what moves into TigerGraph

Status: research. Measured numbers are labeled MEASURED and cite where they were
taken; everything else is a projection and says so. Nothing in this document has
been run against the live instance, and nothing here should be run while the
current training run is in flight.

The question this answers: *the fill is ~13.4 hours; how much of its work can
the TigerGraph server do instead, and what does each move buy?*

---

## 1. What the fill actually does, per page

The fill is the first pass of `ReplayStreamSource` over `RemoteStreamSource`
(`src/tfgnn/stream/source.py`). For each 10,000-row page it:

| step | where | work |
|---|---|---|
| 1 | server | `tfgnn_export_transactions_page` — full scan of 43.8M `Payment_Transaction` vertices, ORDER BY over the qualifying tail, LIMIT 10,000 |
| 2 | server | `tfgnn_export_event_relations_page` — the same scan again, then six edge traversals from the page |
| 3 | server | `tfgnn_export_labels_page` — the same scan a third time, with the maturity conjuncts |
| 4 | wire | three JSON responses, MEASURED 22.23 MB per page (tx 4.94, rel 15.36, labels 1.93 — `gsql/export/exports_range.gsql` header) |
| 5 | client | JSON decode, `sort_page` ×3, positional join via a `row_of` dict, entity-id → dense-int lookups, label join |
| 6 | client | `Encoder.transform` (vectorized numpy) → float32 tensors, retained in RAM |

MEASURED (`src/tfgnn/stream/parallel_source.py` header): ~27.6 s per page,
~362 rows/s, → **~13.4 h** for the 17.4M-row window. The un-indexed scan is only
a few seconds of that (commit `d24a75b`: "the index alone is not the fix");
the majority is server-side JSON serialization of the ListAccums, transfer, and
client parse — i.e. **payload volume × round trips** is the cost driver, not
the predicate.

Client compute is not the bottleneck: encoding is "numpy in milliseconds"
(same header), and replay epochs prove the point — once the stream is in RAM an
epoch takes minutes, not hours.

So every optimization worth having does one of three things:
**(a) fewer round trips, (b) fewer bytes per row, (c) more rows in flight at
once.** The server-side memory contract bounds all of them: global `@@`
accumulators only — a per-vertex `@accum` allocates across all 43.8M
transaction vertices regardless of WHERE, on a 64 GB box holding ~40 GB of
graph that has OOMed once.

---

## 2. Already built, sitting in the repo, waiting for the run to end

These exist, are tested to the extent possible offline, and none has ever
executed on the live instance. They are the first ~6–9× and they cost nothing
new to design. (The fused fill-page query has since joined this list.)

1. **`event_seq` attribute index** (`gsql/schema/schema_v2_event_seq_index.gsql`)
   — removes the full scan + tail sort from every call that can use it.
   Hand-run, in a window, never while a fill or export is in flight.
2. **Range-bounded query pair** (`gsql/export/exports_range.gsql`, wired in
   `c650f17`) — turns the keyset disjunction into a two-term conjunction the
   index can serve, and narrows the relations payload to the three
   memory-bearing relations and four fields: MEASURED on the 2M snapshot,
   relations 15.36 → 3.74 MB (−76%), page total 22.23 → 10.61 MB (−52%).
   46.0% of the old relation rows were parsed and discarded client-side;
   they now never leave the server. **This is the "move work into GSQL" idea
   in its purest form: the filter the client ran in Python
   (`if node_type is None: continue`) became a WHERE-shaped absence — the
   edges are simply never traversed.**
3. **Parallel readers** (`--readers`, `src/tfgnn/stream/parallel_source.py`) —
   N connections walk disjoint sequence ranges, delivery stays strictly
   ordered and density-verified. Attacks the round-trip latency that neither
   the index nor the payload cut touches. `SAFE_READERS = 4`; rehearse at 2,
   then 4.
4. **Server-side bootstrap** (`--fast-bootstrap`,
   `gsql/validate/bootstrap_stats.gsql`) — not the fill itself, but it deletes
   the fill's twin: the ~10.4 h pre-pass collapses to ~56 node pages + 5 point
   lookups + 1 aggregate query. `make verify-bootstrap` must print agreement
   before any long run trusts it.

Order of operations after the current run completes: `make install-queries`
(now 33 queries, fused included) → `make verify-bootstrap` → index (in a
window) → `--readers 2` on a short window → 4. The reader's probe prefers
fused over range over keyset on its own; no flag changes.

---

## 3. The fused fill-page query — BUILT

Status: implemented since this section was first written as a proposal. The
query ships as `gsql/export/exports_fill_fused.gsql`, wired into the registry,
`install.QUERY_FILES` and the INSTALL list (33/33 in `catalog_check`); the
parallel reader probes for it and prefers it over the range pair; and
`verify_parallel_reader` proves all three fetch modes -- keyset, range, fused
-- deliver the byte-identical stream (207 offline checks). Like the range
pair, it has never compiled on the instance: it becomes real at the next
`make install-queries`.

The same work fixed a latent defect the new mode checks exposed: the range
fetch looped `while seen < wanted`, so a chunk ending past the graph's last
row re-issued the same bind, collected the same partial rows again, and
aborted the pass. Range-shaped fetches are now single-shot -- the range IS the
page -- and the stop-past-graph-end case is verified in every mode.

### 3.1 The observation

The three per-page queries select **the same 10,000 vertices three times**.
`tfgnn_export_event_relations_page` already demonstrates the pattern that makes
fusion trivial: select the page once, then run bounded traversals *from* it.
Labels need no traversal at all — `fraud_label`, `label_available_seq`,
`label_available_ts_ms` are attributes **on the same transaction vertices**;
the labels query re-finds the page only because it lives in a separate query.

One query can therefore return all three lists for a range:

- one page selection (one index lookup once the index exists — versus three),
- one HTTP round trip (versus three),
- the label maturity predicate evaluated inline on already-selected vertices,
  so its unmeasured selectivity (the reason the labels query was left keyset —
  `exports_range.gsql` header) stops mattering: it filters a 10,000-row
  candidate set, not 43.8M.

### 3.2 Draft GSQL

**The shipped file `gsql/export/exports_fill_fused.gsql` is authoritative**;
the draft below is the design record. One deliberate change between draft and
shipped: the label maturity predicate runs as a SECOND `SELECT ... FROM Page`
rather than a `CASE` statement inside the first `POST-ACCUM` — the set is at
most 10,000 vertices so the second pass is noise, and it keeps the predicate
textually identical to `tfgnn_export_labels_page`'s WHERE instead of relying
on statement-form CASE semantics. Both follow `exports_range.gsql` exactly:
global accumulators only, range guard that refuses rather than clamps,
density fields in the control block.

```gsql
CREATE OR REPLACE DISTRIBUTED QUERY tfgnn_export_fill_page_range(
    UINT after_event_seq,      /* EXCLUSIVE, as in the range pair */
    UINT through_event_seq,
    UINT labels_as_of_event_seq,
    UINT labels_as_of_ts_ms
) FOR GRAPH TransactionFraud_GNN SYNTAX V2 {

  /* Field-for-field identical to tfgnn_export_transactions_range's row. */
  TYPEDEF TUPLE<
      STRING transaction_id, DATETIME event_time, UINT event_ts_ms,
      UINT event_seq, DOUBLE amount, BOOL amount_present, STRING currency,
      STRING transaction_type, STRING channel, STRING entry_mode,
      BOOL card_present, BOOL is_cross_border, BOOL is_recurring,
      STRING merchant_category_code, BOOL has_event_location,
      DOUBLE event_latitude, DOUBLE event_longitude,
      DOUBLE device_risk_score, DOUBLE ip_risk_score
  > TransactionExportRow;

  /* Joins by event_seq, which is unique and dense (schema contract), so no
     transaction_id string rides along: position = event_seq - page_first. */
  TYPEDEF TUPLE<UINT event_seq, STRING relation_type, STRING target_id>
      MemoryEndpointRow;
  TYPEDEF TUPLE<UINT event_seq, INT fraud_label, UINT label_available_ts_ms>
      LabelRow;

  ListAccum<TransactionExportRow> @@tx_rows;
  ListAccum<MemoryEndpointRow>    @@endpoint_rows;
  ListAccum<LabelRow>             @@label_rows;
  MapAccum<STRING, SumAccum<INT>> @@relation_counts;
  SumAccum<INT> @@row_count, @@label_count, @@relation_count;
  MinAccum<UINT> @@min_event_seq;
  MaxAccum<UINT> @@max_event_seq;
  SumAccum<INT> @@invalid_parameters;

  UINT range_width = 0;
  UINT selected_through = after_event_seq;
  BOOL range_valid = TRUE;

  IF through_event_seq <= after_event_seq THEN
    @@invalid_parameters += 1;
    range_valid = FALSE;
  END;
  IF range_valid THEN
    range_width = through_event_seq - after_event_seq;
    IF range_width > 10000 THEN
      @@invalid_parameters += 1;
      range_valid = FALSE;
    END;
  END;
  IF range_valid THEN
    selected_through = through_event_seq;
  END;

  Page = SELECT t
      FROM Payment_Transaction:t
      WHERE t.event_seq > after_event_seq
        AND t.event_seq <= selected_through
      POST-ACCUM (t)
        @@tx_rows += TransactionExportRow(
            t.transaction_id, t.event_time, t.event_ts_ms, t.event_seq,
            t.amount, t.amount_present, t.currency, t.transaction_type,
            t.channel, t.entry_mode, t.card_present, t.is_cross_border,
            t.is_recurring, t.merchant_category_code, t.has_event_location,
            t.event_latitude, t.event_longitude,
            t.device_risk_score, t.ip_risk_score
        ),
        @@row_count += 1,
        @@min_event_seq += t.event_seq,
        @@max_event_seq += t.event_seq,
        /* The labels query's WHERE, verbatim, as an inline CASE over vertices
           already selected. Event inclusion and label maturity stay separate
           cutoffs, exactly as documented in exports_transactions.gsql. */
        CASE WHEN t.label_known == TRUE
              AND t.label_available_seq > 0
              AND t.label_available_ts_ms > 0
              AND t.label_available_seq <= labels_as_of_event_seq
              AND t.label_available_ts_ms <= labels_as_of_ts_ms THEN
          @@label_rows += LabelRow(
              t.event_seq, t.fraud_label, t.label_available_ts_ms),
          @@label_count += 1
        END;

  /* The three memory-bearing relations only, as in
     tfgnn_export_memory_relations_range. Bounded: <= 10,000 seeds, at most
     one Card, exactly one Merchant, at most one Device per transaction
     (cardinality contract, gsql/README.md). */
  UsedCard = SELECT t
      FROM Page:t -(Transaction_Used_Card>:e)- Card:c
      ACCUM
        @@endpoint_rows += MemoryEndpointRow(
            e.event_seq, "Transaction_Used_Card", c.card_id),
        @@relation_count += 1,
        @@relation_counts += ("Transaction_Used_Card" -> 1);

  AtMerchant = SELECT t
      FROM Page:t -(Transaction_At_Merchant>:e)- Merchant:m
      ACCUM
        @@endpoint_rows += MemoryEndpointRow(
            e.event_seq, "Transaction_At_Merchant", m.merchant_id),
        @@relation_count += 1,
        @@relation_counts += ("Transaction_At_Merchant" -> 1);

  UsedDevice = SELECT t
      FROM Page:t -(Transaction_Used_Device>:e)- Device:d
      ACCUM
        @@endpoint_rows += MemoryEndpointRow(
            e.event_seq, "Transaction_Used_Device", d.device_id),
        @@relation_count += 1,
        @@relation_counts += ("Transaction_Used_Device" -> 1);

  PRINT @@tx_rows AS transaction_rows;
  PRINT @@endpoint_rows AS event_relation_rows;
  PRINT @@label_rows AS label_rows;
  PRINT "TransactionFraud_GNN_fill_page_range_v1" AS contract_version,
        @@row_count AS rows_returned,
        range_width AS expected_rows,
        @@label_count AS label_rows_returned,
        @@relation_count AS relation_rows_returned,
        @@relation_counts AS relation_counts,
        after_event_seq AS after_event_seq,
        through_event_seq AS through_event_seq,
        @@min_event_seq AS min_event_seq,
        @@max_event_seq AS max_event_seq,
        10000 AS maximum_range_width,
        @@invalid_parameters AS invalid_parameters_MUST_BE_ZERO;
}
```

### 3.3 Server memory safety (the constraint that matters on this box)

Global accumulators only, every one bounded by the range width:

    @@tx_rows        <= 10,000 tuples
    @@endpoint_rows  <= 30,000 tuples  (cardinality contract: <=3 per row)
    @@label_rows     <= 10,000 tuples

Peak accumulator memory ≈ what the three separate queries hold today **summed
into one query's lifetime instead of three** — a few MB, unchanged in order.
The traversals fan out from ≤10,000 seeds across three edge types; no
per-vertex accumulator anywhere. With N readers the server holds N of these,
same as today's N × 3 — actually less, because at any instant a reader has one
query in flight instead of up to three queued.

### 3.4 What it buys (projection)

Per page: 3 round trips → 1; 3 page selections → 1; payload from 10.61 MB
(range pair + keyset labels) to roughly **~9 MB** — the labels list drops
`transaction_id` (string) and `label_source`/`label_available_seq` (the client
reads neither: `_assemble` uses exactly `fraud_label` and
`label_available_ts_ms`), and the endpoint list drops the `source_id` string
in favor of the `event_seq` it already carries.

If per-call fixed cost (HTTP, query dispatch, serialization setup) is even
2–3 s of today's ~9 s/call, fusion saves 4–6 s/page on top of the payload cut.
Projected serial rate: ~27.6 s/page → **~6–9 s/page**; with 4 readers,
17.4M rows in **~45–75 min**. These are projections from the measured
decomposition, not measurements — rehearse on a short window first, exactly as
`verify-readers` rehearses ordering.

### 3.5 Two design costs, stated

1. **Role boundary.** The split between topology and labels exports is a
   production access boundary (`gsql/README.md`): the topology credential must
   not read supervision. The fused query reads both, so it is a SUPERVISION-role
   query by definition — name it accordingly, register it with
   `role=Role.SUPERVISION`, and keep the serve path and the GPU snapshot export
   on the split queries. The fill is a training job that already holds both
   roles; nothing new is exposed to it.
2. **Client changes — done.** `RemoteStreamSource._assemble_fused` joins by
   event_seq (an int-keyed position map instead of the string `row_of` dict),
   sharing its encode tail with `_assemble` through one `_encode_page` so the
   two paths cannot drift; the parallel reader's `_fetch_fused` collapses
   three calls into one. The serial keyset path stays untouched, same as the
   range pair: probe the catalog, use when present, fall back when absent.
   `verify_parallel_reader` now runs every equivalence, corruption and
   stop-past-end check in all three modes — 207 checks, and fused mode is
   additionally checked to issue exactly one call per chunk with the labels
   and relation queries never running.

---

## 4. Smaller moves, ranked

**4.1 Labels range variant — moot.** A one-line predicate change to
`tfgnn_export_labels_page` was the fallback if fusion were deferred; the fused query is
built, and in fused mode the labels query is never called at all.

**4.2 Check whether responses are already gzip-compressed. Zero code.**
`requests` sends `Accept-Encoding: gzip, deflate` by default; whether RESTPP
(or the TG Cloud nginx in front of it) compresses is a server property nobody
has measured. One `curl -v` against a one-row query after the run answers it.
If compression is off and can be enabled, JSON of this shape compresses ~5–10×
and the wire term nearly vanishes — though server serialization CPU is
untouched, so the win is bounded by how much of the ~9 s/call is transfer.
Measure before believing.

**4.3 Drop `transaction_id` from the fill's transaction rows.** ~36 bytes/row
of the 4.94 MB is the id string, and the fill's consumers never use it once
joins move to `event_seq` (`ReplayStreamSource` already discards it; serving
and the Parquet snapshot keep their own queries). This breaks the
"row-identical to the paged query" diff property that `exports_range.gsql`
deliberately preserves — do it only inside the fused query, which is a
new contract anyway, not by narrowing the existing range query.

**4.4 Pack rows as delimited strings server-side.** TigerGraph prints tuple
field names on every row; at 19 fields × 10,000 rows that is plausibly ~40–60%
of the transaction payload. A `ListAccum<STRING>` of concatenated rows would
cut it — but it trades a typed contract for a parser, and free-text fields
(`merchant_category_code`, ids) would need escaping. **Not recommended** until
4.2 is measured: gzip makes repeated key names nearly free on the wire, which
removes most of this idea's payoff at none of its risk.

**4.5 Dense entity ids as vertex attributes (schema v3 — after the server
upgrade).** Store `dense_id UINT` on Card/Merchant/Device, assigned once by a
loader job, and export ints instead of id strings. Kills the client-side
`index[node_type][external_id]` dict lookups and roughly halves the endpoint
payload. At today's 275,774 entities the client dict is trivial, so this buys
little — **but it is the scale story**: at 100M cards the client-side index is
tens of GB of Python dict, and dense ids must live where the entities live, in
the graph. Requires: a schema change window, an idempotent assignment job, and
a consistency rule against the `sorted(ids)`+`enumerate` convention both
bootstrap paths use (the same trap `bootstrap_impl` in the cache key exists to
prevent). Design it when the bigger Savanna instance exists; it is the one
item on this list that genuinely wants the memory headroom.

**4.6 Wider ranges.** Once the index serves the predicate, `RANGE_MAX_WIDTH`
could rise above 10,000 to amortize per-call cost further. Two reasons to
leave it alone for now: the response-size limit and the client's ~50 MB/page
undecoded-JSON transient both scale with it, and **page boundaries are batch
boundaries** — `StreamBatcher` cuts within pages, so changing page size
changes gradient steps and makes runs incomparable across the change. Touch
only alongside a deliberate re-baseline.

---

## 5. What deliberately stays in Python

The principle that sorts every candidate: **move reductions to the server;
keep expansions on the client.**

- **Encoder application** stays. `Encoder.transform` *expands* 19 columns to 33
  (PLE alone turns `amount` into 15 columns). Doing it in GSQL would grow the
  wire payload ~2×, serialize floats as JSON text, and duplicate vectorized
  numpy with per-vertex string math. The encoder *fit* — a reduction to
  moments, vocabularies, and quantile edges — already moved
  (`bootstrap_stats.gsql`).
- **The TGN itself** stays. Memory updates are a learned `nn.GRUCell` on the
  GPU; event *n* depends on event *n−1*. No graph query expresses that, and
  no useful approximation of it fits the global-accumulator budget.
- **Feature-column selection** stays measured-in-Python
  (`contract.CONSTANT_COLUMNS`): encoding a measured corpus property into GSQL
  turns a future reload into a silent feature loss instead of an error
  (`exports_range.gsql` header — the columns argument).

## 6. Projected end state

| stage | today (MEASURED) | built, unrehearsed | + fused query (also built) |
|---|---|---|---|
| bootstrap | ~10.4 h | minutes (`--fast-bootstrap`) | same |
| fill | ~13.4 h | ~1.5–2 h (index + range + 4 readers) | **~45–75 min** |
| pre-ML total | ~24 h | ~2 h | **~1 h** |

Right-hand columns are projections; every one has a rehearsal step
(`verify-bootstrap`, `verify-readers`, short-window timing) that must print
agreement before a long run depends on it. Nothing here touches the model, the
supervision, or the delivered stream order — `_verify_dense` and `StreamGuard`
remain the arbiters, and any variant that cannot pass them is wrong by
definition, however fast.

---

## 7. The second audit: beyond the fill

A five-lens audit (client hot path, training loop, replay RAM, ops tooling,
GSQL surface) with adversarial verification of every finding — 8/8 confirmed,
several by the verifiers re-running their own micro-benchmarks. Everything
implemented below is gated on the same rule as the fill work: no change to
delivered stream bytes, no change to training numerics, nothing runs against
the server.

### Implemented

1. **The client parsed every page TWICE.** Stock pyTigerGraph 2.0.x sniffs
   every 2xx response body for an auth-failure JSON with a full
   `json.loads(res.content)` — ~76–97 ms per 22 MB page, measured — then
   parses the same bytes again for real. `Client` now declares its token
   user-supplied, which skips the sniff branch (`client.py,
   _disable_auth_sniff_reparse`; the 401-auto-refresh trade is documented
   there). Verified stock-vs-PyPI, so the fix is in our repo, portable.
2. **orjson was dormant.** Stock 2.0.4 prefers orjson when importable and
   nobody had installed it; every parse ran stdlib-under-the-GIL (measured:
   4 reader threads parse at 3.98× one thread's wall — zero overlap). Now in
   `requirements.txt`. Caveat recorded there: orjson refuses bare
   NaN/Infinity literals — fails loudly, rehearse one short window.
3. **`StreamBatcher.build` spent ~15 ms of every ~27 ms batch on per-edge
   Python** (dict-genexpr global→local mapping, set/sorted numbering),
   5,220 batches per epoch per seed. Replaced with a stamp array +
   `np.setdiff1d` — **bit-identical**: NumPy fancy assignment and dict
   insertion share last-occurrence-wins semantics for duplicated seeds.
   `make verify-batcher` keeps the old dict path alive as the reference and
   compares every tensor of every batch (225 batches / 5,850 fields, hops 1
   and 2, duplicated-seed stress). ~1 h per 15 h training block on CPU, and
   it shrinks the host-side floor a future GPU will wait on.
4. **The null landscape was recomputed identically five times per config.**
   The eval pass runs on the fixed grid, so the baselines, their bootstrap
   reports, the informativeness gate, the best-null choice and the tree's
   report are seed-invariant; they are now computed once per config and
   reused, guarded by a fingerprint assertion that refuses if seeds ever
   disagree. Safe because `metrics` resamplers use locally-seeded RNGs, never
   the global stream. ~20 min per 5-seed block, certain.
5. **`fit_hgb` held the run's two largest allocations**: a redundant 2.30 GB
   full-stream concat (a second copy of pages already resident in the replay)
   and sklearn's 4.59 GB float64 conversion for the staged prediction walk.
   The matrix is never materialized now — fit/validation subsets assemble
   page-wise (byte-identical: the pages ARE the matrix's row blocks) and the
   prediction walk runs in ~500k-row page chunks (bit-identical scores,
   verified `np.array_equal` on synthetic data; tree traversal is
   row-independent). Peak RSS for the tabular stage: ~11 GB → ~6.5 GB, and
   the stage stops being the process peak. At the 100M-row scale story this
   term alone would have been ~26 GB — the first thing to OOM a 64 GB box.
6. **The 5-seed block is embarrassingly parallel** — each seed reseeds both
   RNGs from its constant and shares only the read-only replay — so
   `--parallel-seeds N` (default 1 = the untouched sequential loop) forks N
   workers that inherit the ~3 GB of encoded pages copy-on-write. ~15 h →
   ~4–7 h on a multicore box. Guards refuse the fork and fall back to
   sequential, with the reason printed, when the replay does not hold the
   whole window (forked seeds would otherwise re-page over REST, N at once),
   on non-POSIX platforms, or when a CUDA context predates the fork. Child
   logs land beside the checkpoints; results return via pickle files (a pipe
   deadlocks at 64 KB). **Rehearse before relying on it**: same short window,
   `--seeds 0,1` sequential then `PARALLEL_SEEDS=2`, diff the metrics JSONs
   — identical apart from timing fields.

### Deferred, deliberately

**Per-batch host↔device syncs** (~21 per batch: scalar `.item()`-style reads,
six `.cpu().numpy()` round-trips in `batcher.commit` of arrays that were host
numpy moments earlier). Confirmed real — but worth ~0 on CPU, where tensors
share memory with their source arrays. It becomes the per-batch floor on the
CUDA box, so it belongs to the CUDA migration, executed with the same
assert-equal rehearsal the batcher got. `Trainer.step`'s device-tensor
grad_norm is the in-repo precedent.

### Negative results, worth as much as the wins

* **Per-page assembly is 55 ms of a 27,600 ms page (0.2%).** Do not optimize
  `_assemble`, `sort_page`, or the pyarrow conversion; the measurement says
  no.
* **Compression is already negotiated client-side** — `Accept-Encoding: gzip,
  deflate, zstd` goes out on every query. The only open question is whether
  the server honors it: one `curl -v` after the run (the gzip check above), zero code.
* **The epoch is ~91% model compute on CPU.** The 3–8× lever is CUDA + AMP +
  `torch.compile` — numerics-changing, so it is the first post-final-run
  re-baseline, never a mid-campaign patch.
* **`bootstrap_stats` has no unapplied reviewer corrections**; its
  self-flagged vocab-overflow limitation has no sound in-query fix, and a
  size gate would be worse than the documented behavior.
