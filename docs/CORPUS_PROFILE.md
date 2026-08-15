# Corpus profile — measured, not assumed

Every number here was read from the live TigerGraph instance on 2026-08-06 against
graph `TransactionFraud_GNN`, by interpreted GSQL over the full vertex set. Nothing
in this file is an estimate, a plan, or carried over from the retired pre-pivot era.

Reproduce with `python -m tfgnn.probe.profile` (see "Reproducing this file" for the exact queries).

> **This file is the description of the data, and the only one.** There is no
> generator: the corpus is resident and was loaded outside this repository. An
> earlier design specified an in-repo seeded generator (200k parties, 25k
> merchants, 36M events, six planted mechanisms); that corpus was never built,
> its spec has been deleted, and none of its parameters match what is loaded.
> One consequence is load-bearing and appears throughout the docs: there are **no
> mechanism labels**, so mechanism-stratified recall is not available.

---

## 1. Scale

| | count |
|---|---:|
| `Payment_Transaction` | 43,798,919 |
| `IP_Address` | 850,306 |
| `Device` | 142,542 |
| `Card` | 129,540 |
| `Account` | 109,167 |
| `Party` | 60,000 |
| `Email` | 59,942 |
| `Phone` | 59,918 |
| `Identity_Document` | 58,344 |
| `Address` | 36,334 |
| `Merchant` | **3,692** |
| `Merchant_Location` | 2,970 |
| **total vertices** | **45,311,674** |
| **total edges** (forward + reverse) | **489,464,834** |

`event_seq` is a dense, gap-free `1 … 43,798,919`. The `id == 't%09d' % event_seq`
convention from the r4 era does **not** hold here and must not be assumed.

**Window:** `event_ts_ms` spans 1,640,995,200,000 → 1,735,689,593,000, i.e.
**2022-01-01T00:00:00Z → 2024-12-31T23:59:53Z** — exactly three calendar years.

---

## 2. Labels, and the two things that will silently ruin a run

**Prevalence.** 52,466 fraud / 43,798,919 = **0.1198%**. Over mature rows only:
52,466 / 38,784,517 = **0.1353%**.

### 2.1 `fraud_label` is populated on rows whose label is not yet known

| | rows |
|---|---:|
| `fraud_label == 1`, `label_known == TRUE` | 52,466 |
| `fraud_label == 1`, `label_known == FALSE` | **0** |
| `fraud_label == 0`, `label_known == TRUE` | 38,732,051 |
| `fraud_label == 0`, `label_known == FALSE` | **5,014,402** |
| `fraud_label == -1` (schema default) | **0** |

The schema declares `fraud_label INT DEFAULT -1` so that "unknown" is representable.
**The loader never used it.** Every immature row carries a concrete `0`. So
`fraud_label` alone is *not* a valid supervision signal: 5,014,402 rows assert
"legitimate" on evidence that does not exist yet.

`label_known` is the only correct filter, and it is exactly equivalent to
`label_available_seq != 0` (both partitions are 5,014,402). The immature rows occupy
`event_seq` 38,779,424 → 43,798,919, and they **interleave** with mature rows —
`known_max_seq` is 43,581,142, not 38,779,423. A prefix cut on `event_seq` will not
separate them; the predicate must be `label_known`.

### 2.2 Label latency is a perfect label proxy

`label_available_ts_ms - event_ts_ms`, bucketed over all 38,784,517 mature rows:

| delay | fraud | legitimate |
|---|---:|---:|
| < 1 day | 0 | 0 |
| 1–7 days | 0 | 0 |
| 8–30 days | 0 | 0 |
| **31–90 days** | **52,466** | 0 |
| **91–180 days** | 0 | **38,732,051** |
| > 180 days | 0 | 0 |

Re-measured exactly on the 2M-event export: **fraud is adjudicated at exactly
30.0 days and legitimate at exactly 120.0 days** — `min == max` for both classes,
not merely bucketed. The first pass reported these as "31–90" and "91–180"
because it read them through histogram buckets; the underlying values are two
constants.

**Consequence:** `label_available_seq`, `label_available_ts_ms`, and anything derived
from them separate the classes with certainty. They are supervision-control fields
only. They must never reach a feature tensor, a TGN message, an R-GCN edge feature, or
the head. This is a hard tripwire, not a style note.

### 2.3 What this costs

A fully-mature evaluation window must end 120 days before the corpus ends. The last
5,014,402 transactions (11.4%) are unusable as supervised targets. The usable labeled
stream ends around **2024-09-02**, leaving ~32 months of supervised data.

---

## 3. Where the signal actually is

This is the section that decides the architecture, and it does not agree with the
r4 design.

### 3.1 Per-card fraud is bursty — the TGN's case

7,289 of 129,540 cards (5.63%) carry at least one fraud. Fraud per compromised card:

| fraud txns on the card | cards |
|---|---:|
| exactly 1 | 462 |
| 2–5 | 2,497 |
| 6–20 | 4,261 |
| 20+ | 69 (max 44) |

**93.7% of compromised cards carry two or more fraudulent transactions** (mean 7.2).
And the run is tight — time from a card's first fraud to its last:

| span | cards | share |
|---|---:|---:|
| < 1 hour | 1,155 | 15.8% |
| 1 hour – 1 day | 2,601 | 35.7% |
| 1 day – 7 days | 3,040 | 41.7% |
| 7–30 days | 15 | 0.2% |
| > 30 days | 478 | 6.6% |

**93.2% of compromised cards complete their entire fraud run inside 7 days.** Once a
card goes bad it stays bad, briefly. That is precisely a per-entity latent state
evolving in event time — the thing TGN memory exists to model.

**The obvious objection, and why it does not hold here.** A "has this card had a
confirmed fraud recently" counter looks like it would capture exactly this. It
cannot, and the reason is the label clock rather than the burst structure:
**fraud is confirmed at exactly 30 days (see "Label latency is a perfect
label proxy") and 93.2% of runs finish inside 7
days.** The confirmation lands roughly three weeks after the card has stopped
being used. Measured on the 2M window, that counter scores AUC-PR **0.0013**.

So the burst is real signal *and* it is unreachable from confirmed labels, which
is precisely the gap a model over row features, memory and topology can fill. It
still has to clear the counter — that is what `train/baselines.py` is for — but
clearing it is a low bar, not the decisive test. See "What the profile
implies for the model".

### 3.2 Merchant breach cohorts — the R-GCN's case

1,688 of 3,692 merchants carry fraud. Counting **distinct compromised cards** per
merchant:

| distinct fraud cards at the merchant | merchants |
|---|---:|
| 1 | 606 |
| 2–5 | 567 |
| 6–20 | 362 |
| 21–100 | 126 |
| **100+** | **27** (max **1,809**) |

One merchant is the common point of purchase for **1,809 distinct compromised cards**.
A single merchant accounts for 5,486 fraudulent transactions — **10.5% of all fraud in
the corpus**. 351 merchants run at more than 10× the base rate.

This is a textbook compromised-merchant pattern, and it is a genuine two-hop signal:
`card → merchant → other cards compromised after shopping there`. It is not reachable
from the scored card's own history, and it is not a row feature.

### 3.3 Device rings — real but secondary

3,922 of 142,542 devices carry fraud; 2,361 run at >10× base. Distinct compromised
cards per fraud-carrying device:

| distinct fraud cards on the device | devices |
|---|---:|
| 1 | 3,093 (78.9%) |
| 2–5 | 596 |
| 6–20 | 201 |
| 21–100 | 32 (max 91) |
| 100+ | 0 |

829 devices (21%) bridge two or more compromised cards. Present, useful, an order of
magnitude weaker than the merchant channel.

### 3.4 Party-level shared-identity rings carry essentially nothing

Fraud rate on transactions whose owning Party shares an identity attribute with at
least one other Party, against the 0.1198% base:

| shared attribute | transactions | fraud | rate | lift |
|---|---:|---:|---:|---:|
| Device | 4,467,494 | 5,286 | 0.1183% | **0.99×** |
| Identity_Document | 2,426,545 | 3,301 | 0.1360% | **1.14×** |
| IP_Address | 3,313,449 | 4,107 | 0.1239% | **1.03×** |
| Address | 29,237,768 | 34,554 | 0.1182% | **0.99×** |
| *(no shared device)* | 39,331,425 | 47,180 | 0.1200% | 1.00× |

**Three of the four are indistinguishable from base rate.** The strongest, shared
identity document, is 1.14× — and 44.8% of addresses are shared by 2+ parties, which
is ordinary co-residence, not a ring.

The underlying sharing structure is thin: of 103,075 party-attached devices only 2,260
are shared by 2+ parties (max 20); of 536,996 IPs only 1,797 (max 17, and just 2 IPs
exceed 10 parties); 1,627 of 58,311 documents (max 3); 17 emails and 23 phones.

**Design consequence.** The r4 architecture put three static Card↔Card PII relations
(`same_holder`, `same_entity`, `shares_pii`) at the center of the model. On this data
those relations would carry ~1.0× lift. They must be built as **ablatable, off by
default**, not as the load-bearing structure. The relations that carry signal are the
**event participation** edges — card↔merchant, card↔device, card↔IP.

---

## 4. Feature reality check

Three declared attributes are **constant** across all 43,798,919 rows and carry zero
information:

- `transaction_type` — `"purchase"` only
- `is_recurring` — `FALSE` only
- `is_cross_border` — `FALSE` only

Three more are **the same binary variable** under different names:

| | POS | e-commerce |
|---|---:|---:|
| `channel` | 24,608,172 | 19,190,747 |
| `card_present` | TRUE: 24,608,172 | FALSE: 19,190,747 |
| `Transaction_At_Location` present | 24,608,172 | 0 |
| fraud rate | 0.0681% | **0.1861%** |

Card-not-present is **2.73×** the fraud rate of card-present — a real and useful
signal, but it is *one* bit, not four features. `entry_mode` splits POS into `chip`
(21,549,495 rows, 0.0681%) and `magstripe` (3,058,677 rows, 0.0677%) — **statistically
identical**, which is not how real magstripe risk behaves and is one of several
indications that this corpus is synthetic.

`amount` is present on 100% of rows, max 7,862.37, mean 113.02.

`device_risk_score` and `ip_risk_score` default to −1; coverage is unprofiled and must
be checked before either is used.

---

## 5. Data-quality defects that block the documented gates

| defect | measured | consequence |
|---|---|---|
| **2,174 of 3,692 merchants have no `Party_Operates_Merchant` edge** (58.9%) | 1,518 operator edges, 0 merchants with >1 | `tfgnn_validate_graph`'s "exactly one cutoff-visible operating Party per Merchant" gate **fails as loaded**. Either the gate is wrong or the load is incomplete. Must be resolved before the gate can be honored. |
| `fraud_label` written on immature rows | 5,014,402 rows | `label_known` is mandatory; see "`fraud_label` is populated on rows whose label is not yet known" |
| Label latency separates classes perfectly | see "Label latency is a perfect label proxy" | `label_available_*` is a leak channel |
| `Transaction_At_Location` on POS rows only | 24,608,172 / 43,798,919 | The location relation is not missing data; it is deterministic from `channel`. Treating its absence as a feature re-encodes `channel`. |

---

## 6. What the profile implies for the model

1. **The TGN half has a real target.** Per-card fraud bursts (93.2% within 7 days) are
   exactly per-entity temporal state. Memory on `Card`, `Merchant` and `Device` is
   justified by measurement, not by analogy.
2. **The R-GCN half has one strong channel and several weak ones.** The merchant
   breach cohort (27 merchants over 100 compromised cards, one at 1,809) is the
   two-hop signal worth building for. Device rings are a real but smaller second.
   Party-PII rings are not worth load-bearing weight.
3. **The first baseline to clear is a counter, not a tree.** Given "Per-card fraud is bursty", a
   point-in-time "days since this card's last confirmed fraud" feature will be very
   strong on its own. Any claim for the fused model has to clear that, and the
   ablation matrix must include it. This is cheap and it is the comparison a reviewer
   will make first. The tabular reference model (`train/tabular.py`) is the second.
4. **Constant and duplicated columns must be dropped at the schema-contract level**
   ("Feature reality check"), not silently carried as dead input width. The pre-pivot era measured that
   dead input slots actively cost accuracy: 44 of 96 memory slots carrying nothing
   scored 0.1888 against memory-only's 0.3964.
5. **The evaluation window is 120 days shorter than the corpus.** Splits must be laid
   out on the mature stream, not the raw one.

---

## 7. Splits implied by the measurements

Mature stream: 2022-01-01 → ~2024-09-02, 38,784,517 labeled rows.

| phase | window | purpose |
|---|---|---|
| warm-up | 2022-01-01 → 2022-06-30 | memory only, no loss |
| train | 2022-07-01 → 2024-02-29 | loss + gradient |
| validation | 2024-03-01 → 2024-05-31 | every selection decision |
| test | 2024-06-01 → 2024-09-02 | read once |

Boundaries are proposals, not gates — they must be confirmed against
`tfgnn_profile_temporal_splits` once that query is installed, which will also verify
both evaluation windows are fully mature and contain both classes.

---

## 8. Query-surface status

**All 33 queries in `gsql/` are installed and in sync with the repository**,
verified against the live instance on 2026-08-12:

```
graph: TransactionFraud_GNN
installed: 33/33
```

An instance-side listing confirms there are **no extra queries** beyond the
registry and none missing — the pre-pivot query surface is fully gone, not
merely superseded. Re-check with:

```
PYTHONPATH=src .venv/bin/python -m tfgnn.tigergraph.install --check
```

Note that `--check` intersects the instance against the repo registry, so it
reports coverage rather than drift: it cannot see a stale query the registry no
longer names. The zero-extras result above came from comparing
`Client.installed_queries()` against `queries.BY_NAME` directly.

One query is installed but cannot run at full scale:
`tfgnn_validate_point_in_time_topology` OOMs the instance at 43.8M transactions
(`System Memory in Critical state`). It needs to page. It is a validation query,
not an export dependency.

## 9. Reproducing this file

Every figure came from interpreted GSQL run through `pyTigerGraph` 2.0.4 with
`SYNTAX v2`, in six passes:

| section | pass | cost |
|---|---|---|
| 1 | `getVertexCount("*")`, `getEdgeCount("*")` | instant |
| 2 | full scan: min/max `event_ts_ms`/`event_seq`, label cross-tab, delay buckets | 32s + 44s |
| 3.2, 3.3 | `Transaction_At_Merchant` / `Transaction_Used_Device` degree + fraud | 23s |
| 3.1 | `Transaction_Used_Card` degree + fraud, categorical cross-tabs | 50s |
| 3.4 | `Party_Has_*` sharing degrees → account → transaction fraud rate | 41s |
| 3.2–3.3 | fraud-only subgraph, distinct compromised cards per merchant/device | 7s |

A full-corpus scan of 43.8M vertices costs **20–50 seconds**. That is the single most
useful operational number in this file: profiling is cheap, so no design question
below this level needs to be answered by assumption.
