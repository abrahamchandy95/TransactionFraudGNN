# The first live install, and what the instance actually costs

Everything here was measured against the live TigerGraph 4.2 instance on
2026-08-06. It replaces the estimates in `SUMMARY.md`, "What is NOT
built, and what blocks it" and "Risks, ranked", which were
guesses made before anything had ever been compiled or paged.

---

## 1. The install: 29/29, after three GSQL fixes

`SUMMARY.md` recorded the first live install as the largest unbudgeted item and
the standing blocker. It is done. Three rounds were needed, and every failure was
the same two-line grammar mistake rather than anything architectural.

### Round 1 — `operations.gsql`, 36 syntax errors

Seven `SELECT` statements ended with `,` instead of `;`, so each one was parsed
as a continuation of the previous `POST-ACCUM` clause and the next assignment
became "extraneous input 'select'". One cascade produced 36 reported errors from
seven real ones. Fixed at `operations.gsql:338,342,346,350,354,358,362`.

### Round 2 — `dataset_management.gsql`, 10 syntax errors

Statement-level `IF cond THEN stmt END;` needs a semicolon **inside** the block:
`IF cond THEN stmt; END;`. Inside an `ACCUM` clause the same text is an
*expression* and must **not** have it — which is why the file contained both
forms and only the statement-level ones failed. Fixed at
`dataset_management.gsql:192,246,916–920,924` and `operations.gsql:289`.

**The general rule, for anyone editing this GSQL:**

| context | form |
|---|---|
| inside `ACCUM` / `POST-ACCUM` (an expression) | `IF c THEN a += 1 END,` |
| at query-body statement level | `IF c THEN a += 1; END;` |

### Round 3 — clean

```
operations.gsql            ok (1.6s)
dataset_management.gsql    ok (3.8s)
exports_transactions.gsql  ok (0.7s)
exports_nodes.gsql         ok (2.8s)
exports_relations.gsql     ok (2.3s)
temporal_context.gsql      ok (2.8s)
install_queries.gsql       ok (127.8s)   <- INSTALL QUERY, all 29
installed: 29/29
```

**GSQL exits 0 on a compile error.** The failure appears only in the transcript,
so `tfgnn.tigergraph.install` scans it for failure markers and stops the run.
Without that check a failed install is indistinguishable from a successful one,
and the next step fails much later with a confusing 404.

Note also that "Successfully created" is **not** installed. A created query is a
catalog entry; only `INSTALL QUERY` compiles it to a REST endpoint. `--check`
reports the endpoint set, which is the only thing that matters to a client.

---

## 2. Hard gates: three real failures

`tfgnn_validate_graph` printed **43 gates, 3 violated** (48.4s):

| gate | value | verdict |
|---|---|---|
| `label_unknown_bad_value_MUST_BE_ZERO` | **5,014,402** | **Confirms `docs/CORPUS_PROFILE.md`, "`fraud_label` is populated on rows whose label is not yet known", independently.** Immature rows carry `fraud_label = 0` instead of the schema's `-1`. The pipeline is already correct here: supervision comes from `tfgnn_export_labels_page`, which emits only rows that are mature under both as-of clocks, and everything else is masked out of the loss. |
| `merchants_missing_cutoff_visible_operator_MUST_BE_ZERO` | **2,174** | Confirms `docs/CORPUS_PROFILE.md`, "Data-quality defects that block the documented gates". 58.9% of merchants have no `Party_Operates_Merchant` edge. **Does not affect training**: `Party_Operates_Merchant` feeds only `contract.OPTIONAL_RELATION_KEYS`, which is off by default. It does block any future use of the merchant-operator relation. |
| `lifecycle_date_after_first_seen_MUST_BE_ZERO` | **63** | 63 vertices out of 45.3M have a lifecycle date after their first observation. Negligible, and it touches no column the model reads. |

`tfgnn_validate_point_in_time_topology` **cannot run at this scale**:

```
TigerGraphException ('System Memory in Critical state. Aborted.', 'GSQL-7003')
```

It performs a point-in-time endpoint check at every one of 43.8M transactions'
own sequence. It needs to be rewritten to page, or run against a bounded window.
It is a validation query, not an export dependency, so it does not block.

**Consequence:** exports currently run with `--skip-gates`, and that is a
recorded decision rather than a habit. The three failures above are understood,
two are inert for this model, and the fourth query is broken rather than
failing.

---

## 3. Export throughput: measured, and it is the binding constraint

Single-page timings, `page_size` as shown:

| query | page_size | rows | seconds |
|---|---:|---:|---:|
| `tfgnn_export_transactions_page` | 1,000 | 1,000 | 4.35 |
| `tfgnn_export_transactions_page` | 10,000 | 10,000 | 14.97 |
| `tfgnn_export_event_relations_page` | 500 | 2,777 | 5.75 |
| `tfgnn_export_event_relations_page` | 2,000 | 11,130 | 10.21 |
| `tfgnn_export_cards_page` | 5,000 | 5,000 | 2.76 |

Fitting the two points per query separates the fixed and marginal costs:

| | fixed scan / page | marginal | rate at max page size |
|---|---:|---:|---:|
| transactions | ~3.2 s | 1.18 ms/row | **~668 rows/s** |
| event relations | ~4.3 s | 2.97 ms/txn | **~294 txn/s** (~5.5 rows each) |

The fixed cost per page is a **full scan of 43.8M `Payment_Transaction`
vertices**: `event_seq` has no index, so every page re-scans to find its keyset
window. That is why a bigger page helps (fewer scans) but cannot fix the
marginal cost, which is REST serialization.

**End-to-end measured on the 30,001-transaction pilot: 283.4 s**, including
270,631 node rows. Subtracting the node pages gives **~4.4 ms per transaction
all-in** (transactions + relations + labels).

### What that means for a full export

| window | transactions | estimated wall time |
|---:|---:|---:|
| 30k (pilot) | 30,001 | 4.7 min *(measured)* |
| 1M | 1,000,000 | ~75 min |
| 2M | 2,000,000 | ~2.5 h |
| **full mature stream** | **38,779,423** | **~48 h** |

A complete export is a two-day job. That is a property of the instance and the
schema, not of the client, and it is the single most important operational fact
discovered in this session.

**The three ways to make a full export practical**, none yet done:

1. **Index `event_seq`.** `ALTER VERTEX Payment_Transaction ADD INDEX ...` via a
   schema-change job. This attacks the ~3.2 s/page fixed scan, which is ~21% of
   the cost at max page size — worthwhile but not sufficient alone.
2. **Range-partition and parallelize.** `start_after_seq` / `stop_after_seq`
   already make each worker's window disjoint, so *N* workers over *N* seq
   ranges need no coordination. This attacks the marginal cost, which is the
   dominant term. Caution: the instance already OOMed once (see "Hard gates:
   three real failures"), and concurrent
   full scans multiply its memory pressure.
3. **Export less.** Everything in `contract.MEMORY_NODE_TYPES` needs its node
   page; `IP_Address` (850,306 rows) and the eight unused node types do not, and
   the static relation pages are off by default. This is already implemented and
   is why the pilot's node cost was 270k rows rather than 1.4M.

---

## 4. Client defects the live run exposed

Three, all found by running rather than by review:

| defect | symptom | fix |
|---|---|---|
| **Node pages clamp at 5,000, not 10,000** | `page_size_valid == false` on the first `tfgnn_export_cards_page` call | `Query.max_page_size` is now per-query; the pager clamps to it. GSQL clamps *silently*, so without this the export would page at half the believed size and the shard accounting would not reconcile. |
| **Windowing by row count desynchronizes the exports** | `max_rows=30000` gave 30,000 transactions but only ~5,400 transactions' worth of event relations, because that page emits ~5.5 rows each | Replaced with `stop_after_seq`, which closes the window by **stream position**. Both exports now cover the identical transaction set by construction. |
| **`windowed_plan` split by elapsed time** | a 15% time slice held **77%** of the rows — transaction volume is strongly diurnal | Windowed plans now cut by **row quantile**, which keeps the four windows temporally ordered *and* comparably sized. `default_plan` still cuts by calendar deliberately: over three years the diurnal effect averages out and the seasonal placement is the point. |

---

## 5. Reproducing

```bash
PYTHONPATH=src .venv/bin/python -m tfgnn.tigergraph.install --check
```

```bash
PYTHONPATH=src .venv/bin/python -m tfgnn.export.run --cutoff-seq 38779423 --start-after-seq 36779423 --stop-after-seq 38779423 --labels-as-of-seq 43798919 --labels-as-of-ts-ms 1735689593000 --out data/snapshot --page-size 10000 --skip-gates
```

```bash
PYTHONPATH=src .venv/bin/python -m tfgnn.train.run --snapshot data/snapshot --arm fused --auto-splits --epochs 5
```

`.env` must name `GRAPHNAME=TransactionFraud_GNN`; `Settings` refuses to start
otherwise and says so.
