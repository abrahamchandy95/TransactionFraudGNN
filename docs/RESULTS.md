# Results — and the four claims that did not survive audit

> ## READ THIS BEFORE QUOTING A NUMBER
>
> **This repository contains two headline numbers, from two different runs, and
> they have never been reconciled. Quote 0.4279.**
>
> | | 0.4279 | 0.8532 ± 0.0054 |
> |---|---|---|
> | artifact | `artifacts/run2m_long/` | `artifacts/tuned/` |
> | arm | `event_relational` | `fused` |
> | test eval | final epoch | best-validation checkpoint |
> | seeds | 1 | 2 |
> | `amount` encoding | z-score | z-score + log + PLE bins |
> | dead columns | present | dropped |
> | audited | **yes, three adversarial passes** | **no** |
>
> 0.8532 is the better *methodology* — it is what the post-audit runner produces
> — and it is the number `README.md` and the `Makefile` currently cite. It is
> also the number that must not go in front of a client, for one specific
> reason:
>
> **The leak argument in "The honest statement" inverts at 0.8532.** That argument is "the model scored
> 0.4279 while a *non-causal* device fraud counter — one that consumes test
> labels — scores 0.8428 on the identical rows, so a model consuming test labels
> would have scored far higher than observed." At 0.8532 the model scores
> **above** the label-consuming control, and the sentence stops being evidence
> of anything. This project's standing threshold is explicit: *above ~0.70,
> audit for leakage before celebrating.* That audit has not been run on
> this arm.
>
> Evidence that points the other way, and is real: `--drop-columns amount`
> collapses the same configuration to **0.3686** (`artifacts/control/`). The
> score therefore rides on the low-amount probe signature, which is legitimate
> corpus structure, rather than on device-identity label knowledge. That is
> suggestive, not sufficient — it rules out one leak, not the class.
>
> One more reason not to quote `artifacts/tuned/` as-is: its null baselines are
> **stale**. It was produced before the baseline fix and computed them from
> test-window history only. The metrics JSON carries a `WARNING` field saying
> so. The model's own AUC-PR is unaffected; every *delta* in that file is
> inflated. It also scores against a structural fan-out null that has since
> been removed from the codebase, so its deltas have no counterpart in any
> current run.
>
> To resolve this properly: re-run the `fused` arm under the current runner with
> `--seeds 0,1,2`, then re-run the three-pass leak audit against it. Until then
> the defensible statement is 0.4279 with the audit behind it.

First measured result for this architecture, on real data. It was audited by
three independent adversarial passes before being written down, and **the audit
killed most of the framing while leaving the number intact.** Both halves of that
sentence matter.

### A note on names, because the artifacts predate them

The per-event attribute tensor was called `raw` when the runs on this page were
produced. That name said "unprocessed, straight from the database" about the
single most processed tensor in the pipeline, so it was retired. Nothing about
any configuration or any number changed; only labels did.

| in an artifact written before the rename | in this document, and in the code now |
|---|---|
| `raw_only` · `raw_memory` · `raw_relational` | `event_only` · `event_memory` · `event_relational` |
| `reference_models.hgb_raw` | `reference_models.hgb_event_features` |
| `delta_vs_hgb_raw` | `delta_vs_hgb` |
| `use_raw` · `raw_dim` | `use_event_features` · `event_dim` |
| `Batch.raw` · buffer `pend_raw` | `Batch.event_features` · `pend_event_features` |

**Metrics files written before the rename are not translated on read.** No
compatibility layer exists, deliberately: no such file survives in this
repository, and carrying a translator for artifacts that may not exist anywhere
is worse than a reader consulting the table above. A pre-rename metrics JSON
will still load and plot, since both readers index by key and simply find
nothing under the new names; the affected panels go empty rather than wrong.
Checkpoints are the one exception, because `pend_raw` was a registered buffer
and its old name is inside the file: `FusedFraudModel` remaps it on load
(`model/fused.py:337`), so a pre-rename `.pt` still restores.

---

## 1. The honest statement

On a 2,000,001-row, 52.2-day window exported from the live instance (2,582 fraud,
0.129%; test = 300,001 rows / 377 fraud / 0.126%), a streaming TGN + relational
model reached **AUC-PR 0.4279** on a strictly forward-in-time test split
(row-bootstrap CI [0.381, 0.473]; ROC 0.864; recall 0.451 at 0.1% FPR).

**No temporal leak was found.** Three passes checked, by executing the code
rather than reading docstrings: the neighbor sampler is strictly `t < t_seed`,
memory is read before written, the encoder is fit on the train window only,
label-timing columns are refused by an enforced contract, and the test pass runs
under `no_grad`. A positive control — a *non-causal* device fraud count — scores
0.8428 on the same rows, so a model consuming test labels would have scored far
higher than observed.

**The number must not be read as evidence that a graph neural network is
required, or that this detection rate transfers.**

---

## 2. What the audit killed

### 2.1 "340× the baseline" was circular — deleted

Fraud is confirmed at exactly 30.0 days; the test window is 7.4 days. **Zero of
377 test frauds are ever confirmed inside it**, so `recency_7d`, `persistence`
and `edgebank_*` all return a *constant*. Their AUC-PR of 0.0012566 is the
prevalence to seven digits, and the published "+0.3706 to +0.4780 vs best
baseline" is arithmetically `model − prevalence`.

A degenerate null is not a control. `baselines.is_degenerate` now exists so a
caller can refuse to report one.

### 2.2 The honest null is a zero-parameter counter at 0.3083 — the real margin is 1.39×

*Distinct cards previously seen on this transaction's device.* No labels, no
training, no parameters. Independently reproduced:

| | AUC-PR | recall@0.1%FPR |
|---|---:|---:|
| best model arm (`event_relational`, 8 ep) | 0.4279 | 0.451 |
| **label-free device fan-out counter** | **0.3083** | 0.337 |

| counter threshold | rows | fraud | precision |
|---|---:|---:|---:|
| ≥ 3 | 2,632 | 127 | 0.048 |
| ≥ 4 | 154 | 121 | 0.786 |
| **≥ 5** | **96** | **96** | **1.000** |

96 of 96, 100% precision, from counting. This is a near-deterministic signature
of the synthetic generator, not a fact about payments — which is exactly why it
belongs here. It bounds what the model can claim beyond a counter, and it warns
that the number will not transfer to a corpus without that signature.

A *label-using* device fraud-rate aggregate scores **0.4680** — above the model.

### 2.3 "Row features are near-useless" was false

`event_only = 0.0031` (ROC 0.592) was reported as a property of the data. It is
not: a single monotone threshold on `amount` scores **0.1378** on the same rows
(44× the reported arm), and `amount < 2` is 24 of 25 fraud. The arm is
undertrained and the linear head cannot express the low-tail split. Every
inference of the form "row features carry nothing" is withdrawn.

Related, and separately confirmed: **three of the nine declared feature columns
are dead constants** corpus-wide — `device_risk_score ≡ −1`, `ip_risk_score ≡
−1`, `currency ≡ ""`. `CONSTANT_COLUMNS` did not catch them. The live feature set
is six columns, not nine.

### 2.4 The ablations do not support component attribution

- They are **3-epoch** measurements compared against an **8-epoch** headline.
  `structure_only`, `fused_no_mem_input`, `event_only`, `memory_only` and
  `event_memory` have never been run at the reported budget.
- They are **non-monotone**: `memory_only` 0.1054 → `fused_no_mem_input` 0.0685.
  Adding event features *and* a relational block *lost* 0.037. If adding information can
  cost 0.19 AUC-PR, then the 0.21 drop from `relational_only` → `structure_only`
  cannot be read as information content.
- There are **no seed replicates**. One run per arm.

So the earlier claim that "the R-GCN's contribution is propagating memory, not
topology" is **not established**. It remains the most plausible reading of the
matched pairs, and it is now a hypothesis with a stated test (see "What would
be required to trust this"), not a finding.

- The best arm is also mislabeled: **`event_relational` is not memory-free.** It
  sets `use_memory=False` but `relational_reads_memory=True`, routing the seed's
  own memory to the head through the relational block.

---

## 3. Bugs found and fixed

| bug | effect | status |
|---|---|---|
| `recall_at_fpr` not tie-safe | a constant scorer returned **recall 1.0 at 100% FPR**; three baselines shipped that way | **fixed** — ROC-interpolated |
| no label-free structural null | the falsification gate could only ever pass | **superseded** — a fan-out null was added, then removed (it keyed on an upstream generation artifact since corrected, and its score was a property of the window). The tabular reference model in `tabular.py` is the comparator that does not depend on label maturity. |
| `baselines` docstring asserted the label nulls were the hard bar | falsified by measurement | **fixed** |
| test metric taken from the **last** epoch, validation from the **best** | the two numbers are different models | open |
| row bootstrap on 377 frauds over **61 cards**, 86.5% repeats inside the window | CI ~2.5× too narrow | open — needs card-level block bootstrap |
| `SplitPlan.validate()` checks a maturity value it computed itself | the guard cannot fail | open |
| `commit` called twice per batch consumes its own pending message | docstring violated; **no score impact** (both inside `commit`) | open |

---

## 4. What would be required to trust this

Ranked.

1. **Re-run every arm at the same budget, with ≥3 seeds**, and report mean ± sd.
   No component claim is admissible until this exists.
2. **Report against the tabular reference model, never against a degenerate
   null.** On a window shorter than the confirmation delay every null in
   `baselines.py` collapses to prevalence, and a margin over one of those is
   `model - prevalence` — an identity, not a comparison. The gradient-boosted
   tree in `tabular.py` is fitted on the same columns under the same causal
   split and does not depend on label maturity, so it is the comparator that
   survives this window.
3. **Card-level block bootstrap** for every interval.
4. **A longer window** — one exceeding the 30-day confirmation delay, so the
   label-based nulls stop being constants and the evaluation resembles
   deployment. The current protocol is not deployable: under real latency, 0
   legitimate rows and only 797 frauds are adjudicated by test start.
5. **Take test from the best-validation checkpoint**, not the final epoch.
6. **Fix the encoder for `amount`** (quantile or log transform) and re-run
   `event_only`, before any claim about what the event features do or do not carry.

---

## 5. What does stand

- The pipeline runs end to end at 2M events against a live TigerGraph export,
  streaming, with bounded memory, and **no detectable temporal leak** across
  three independent audits. That was the hard part and it holds.
- 145 s/epoch at 2M events → ~47 min/epoch at the full 38.8M. Full-scale runs are
  practical; `SUMMARY.md` risk #2 is resolved.
- The model scores **0.4279 against a label-free counter's 0.3083**. That is a
  real but modest margin, on a synthetic corpus with a near-deterministic
  structural fraud signature, from a single unreplicated run.

---

## 4. Amendments — what later runs changed about how to read this file

### 4.1 `is_degenerate` was necessary but not sufficient

Section 2.1 records that the label-based nulls returned constants and that
`baselines.is_degenerate` was added so a caller could refuse to report one.
That guard tests **constancy**. It does not catch a null that varies across rows
while still carrying no ranking information, and a later run produced exactly
that: `recency_7d` was non-constant, passed the guard, was selected as "best
non-degenerate null" at an AUC-PR of 0.0010433298555671481 against a prevalence
of 0.0010433298555671481 — equal to sixteen digits, ROC-AUC 0.4995 — and the
runner printed a margin of +0.49 with the word BEATS attached.

`baselines.is_uninformative` closes it: a null must clear the prevalence to be a
competitor, because a constant scorer's average precision *is* the prevalence.
When nothing clears it, the runner emits no delta and prints a refusal, and
`make report` retitles the chart so the model bar reads as UNCOMPARED rather
than as a margin.

### 4.2 The fan-out number in section 2.2 is a property of the window

0.3083 was measured on the corpus at prevalence **0.12566%** and is reproducible
there. On a later window at prevalence **0.10433%** the same counter scored
**0.00096 at ROC-AUC 0.414** — below chance — and every other null was at or
below prevalence too. Both runs used the same `--start-after-seq` /
`--stop-after-seq` flags, so **identify the corpus by prevalence, not by the
sequence bounds.**

Two consequences for reading section 2.2:

- "the honest null is a zero-parameter counter" is not a general claim. It is
  what that corpus's generator happened to make true.
- the second measurement predates the endpoint-presence fix. `StreamBatcher`
  rewrites an absent endpoint from `-1` to the type's memory offset, which is a
  **real node**, so device-less rows were all accumulating into one bucket whose
  distinct-card count grows monotonically over the stream. Part of that collapse
  may be the bug rather than the corpus. Runs now print measured
  `endpoint_coverage`, which settles it per window.

### 4.3 There is now a reference model, and it is the comparison that bounds the claim

Because every null can degenerate at once, the nulls alone cannot bound what the
architecture adds. `reference_models.hgb_event_features` — a gradient-boosted tree on the
same encoder columns, the same causal split, the same label clock, no graph, no
memory, no sequence — is reported alongside them, with `delta_vs_hgb` as a
paired bootstrap on the same test rows. See `docs/DECISIONS.md` D-A1 for why
this is not `D-R4` returning.

**If the model does not clear the tree with an interval excluding zero, the
graph did not pay for itself on that window.**

### 4.4 Numbers in this file predate several defect fixes

Not comparable across the fix boundary, so do not diff them against a new run:

| fix | effect |
|---|---|
| endpoint presence masks | changes every structural null's value where coverage < 1 |
| trailing-mean checkpoint selection | selects a different epoch than strict argmax |
| `--max-epochs` 20 → 60, `--patience` 4 → 8 | runs that were ceiling-bound now continue |
| LR warmup + cosine decay | different optimization trajectory |
| time-encoder frequency ladder | the old default init aliased log-age (1 minute encoded as *less* similar to 1 day than to 30 days) |
| head age slot scaled to [0, 1] | three coordinates no longer enter the head at ~20× every other |
| output bias init at the prior | first-epoch score no longer starts at p ≈ 0.5 on a 0.1% stream |
| `use_event_features` now gates the memory message | changes `memory_only`, `relational_only`, `structure_only` only |
