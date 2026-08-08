"""Metrics for a 0.13%-prevalence blocking decision.

WHY NOT ROC-AUC
---------------
At 0.1353% positives (MEASURED) ROC-AUC is dominated by the negative class and
barely moves when precision halves. It is reported for continuity and is never
the number a decision is made on.

WHY THE INTERVAL IS PART OF THE METRIC
--------------------------------------
Every comparison this project makes is a single-point difference between two
arms at ~52k positives. A point estimate cannot support "B beat A", so the
bootstrap interval is built into the metric rather than bolted on afterwards,
and `paired_delta` is what turns a difference into a statement.

WHY recall@FPR AND precision@k
-------------------------------
AUC-PR summarizes the whole curve, but a blocking model operates at exactly one
threshold, chosen by how many authorizations an issuer is willing to decline in
error. Those are the numbers a payments team acts on:

* `recall_at_fpr` -- of all fraud, what share do we stop, if we are allowed to
  wrongly decline 1 in 1,000 good transactions?
* `precision_at_k` -- of the N we decline, what share were actually fraud?

THE FAST AVERAGE PRECISION
--------------------------
A bootstrap needs hundreds of evaluations over millions of rows. Sorting once
and grouping tied scores once turns each resample into a weighted pass over the
groups, because resampling with replacement is the same as reweighting by
multinomial counts. `verify_against_sklearn` checks the point estimate so the
speed-up cannot quietly change the reported number.
"""

from dataclasses import dataclass
from typing import TypedDict

import numpy as np
import numpy.typing as npt
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


class Interval(TypedDict):
    lower: float
    upper: float
    level: float
    resamples: int


class Report(TypedDict):
    rows: int
    positives: int
    prevalence: float
    aucpr: float
    aucpr_interval: Interval | None
    roc_auc: float
    recall_at_fpr: dict[str, float]
    precision_at_k: dict[str, float]


@dataclass(frozen=True, slots=True)
class _Grouped:
    labels: FloatArray
    group_starts: IntArray
    positives: float


def _group(labels: FloatArray, scores: FloatArray) -> _Grouped:
    order = np.argsort(-scores, kind="stable")
    s = scores[order]
    y = labels[order].astype("float64", copy=False)
    changed = np.ones(s.size, dtype=bool)
    if s.size > 1:
        # A group starts wherever the score changes: no threshold can split ties.
        changed[1:] = s[1:] != s[:-1]
    return _Grouped(y, np.flatnonzero(changed).astype("int64"), float(y.sum()))


def _average_precision(g: _Grouped, weights: FloatArray | None = None) -> float:
    if weights is None:
        pos, total = g.labels, np.ones_like(g.labels)
    else:
        pos, total = g.labels * weights, weights
    tp = np.add.reduceat(pos, g.group_starts).cumsum()
    seen = np.add.reduceat(total, g.group_starts).cumsum()
    positives = tp[-1] if tp.size else 0.0
    if positives <= 0:
        return float("nan")
    precision = tp / np.maximum(seen, 1e-12)
    recall = tp / positives
    return float(np.sum(precision * np.diff(np.concatenate([[0.0], recall]))))


def aucpr(labels: FloatArray, scores: FloatArray) -> float:
    return _average_precision(_group(labels, scores))


def aucpr_interval(
    labels: FloatArray,
    scores: FloatArray,
    resamples: int = 400,
    level: float = 0.95,
    seed: int = 0,
) -> Interval:
    g = _group(labels, scores)
    rng = np.random.default_rng(seed)
    n = g.labels.size
    draws = np.empty(resamples, dtype="float64")
    for i in range(resamples):
        # Multinomial counts ARE a bootstrap resample, and reweighting the
        # pre-sorted groups avoids re-sorting millions of rows per draw.
        w = rng.multinomial(n, np.full(n, 1.0 / n)).astype("float64")
        draws[i] = _average_precision(g, w)
    lo, hi = np.nanpercentile(draws, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return Interval(lower=float(lo), upper=float(hi), level=level, resamples=resamples)


def paired_delta(
    labels: FloatArray,
    scores_a: FloatArray,
    scores_b: FloatArray,
    resamples: int = 400,
    level: float = 0.95,
    seed: int = 0,
) -> Interval:
    """Interval for `AUCPR(b) - AUCPR(a)` on the SAME resampled rows.

    Paired, not two independent intervals. Overlapping marginal intervals do not
    imply the difference is indistinguishable from zero, and comparing them is
    the most common way a real improvement gets discarded -- or an imaginary one
    kept.
    """
    ga, gb = _group(labels, scores_a), _group(labels, scores_b)
    rng = np.random.default_rng(seed)
    n = labels.size
    order_a = np.argsort(-scores_a, kind="stable")
    order_b = np.argsort(-scores_b, kind="stable")
    draws = np.empty(resamples, dtype="float64")
    for i in range(resamples):
        counts = rng.multinomial(n, np.full(n, 1.0 / n)).astype("float64")
        draws[i] = _average_precision(gb, counts[order_b]) - _average_precision(
            ga, counts[order_a]
        )
    lo, hi = np.nanpercentile(draws, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return Interval(lower=float(lo), upper=float(hi), level=level, resamples=resamples)


def recall_at_fpr(labels: FloatArray, scores: FloatArray, fpr: float) -> float:
    """Fraud caught when the false-positive rate is held at `fpr`.

    This is the operating point a blocking model actually runs at: the issuer
    fixes how many good authorizations it will wrongly decline, and everything
    else follows.

    TIE-SAFE, and that is not a detail. The obvious implementation --
    `threshold = quantile(neg, 1-fpr)` then `(pos >= threshold).mean()` -- is
    wrong whenever the threshold lands inside a run of equal scores, because
    every tied negative is also admitted and the realized FPR is far above the
    requested one. A CONSTANT scorer is the extreme case: the threshold IS the
    constant, every positive passes, and the function returns **recall 1.0 at an
    actual FPR of 100%**. This repo shipped exactly that: the recency and
    EdgeBank baselines are constants on a short window and were published at
    `recall@0.1%FPR = 1.0`.

    Using the ROC curve instead makes ties explicit -- `roc_curve` collapses
    them into a single operating point -- and interpolating gives the recall
    genuinely achievable at the requested FPR.
    """
    neg_n = int((labels == 0).sum())
    pos_n = int((labels == 1).sum())
    if neg_n == 0 or pos_n == 0:
        return float("nan")
    false_pos, true_pos, _ = roc_curve(labels, scores)
    # A constant scorer has only the (0,0) and (1,1) endpoints, so the
    # interpolation correctly returns ~`fpr` rather than 1.0.
    return float(np.interp(fpr, false_pos, true_pos))


def precision_at_k(labels: FloatArray, scores: FloatArray, k: int) -> float:
    """Share of the top-`k` scored rows that are fraud -- the alert budget."""
    if k <= 0 or k > scores.size:
        return float("nan")
    idx = np.argpartition(-scores, k - 1)[:k]
    return float(labels[idx].mean())


def report(
    labels: npt.ArrayLike,
    scores: npt.ArrayLike,
    interval: bool = True,
    resamples: int = 400,
    seed: int = 0,
) -> Report:
    y = np.asarray(labels, dtype="float64").ravel()
    s = np.asarray(scores, dtype="float64").ravel()
    if y.shape != s.shape:
        raise ValueError(f"labels {y.shape} and scores {s.shape} disagree")

    positives = int(y.sum())
    # The guard runs HERE rather than being left for a caller to remember. It
    # existed but had no call site anywhere in the repo, so the hand-rolled
    # average precision -- the number every reported result is expressed in --
    # was unverified against the reference implementation on every real run.
    # One call here covers every reporting path, including the nulls.
    if positives:
        verify_against_sklearn(y, s)
    return Report(
        rows=int(y.size),
        positives=positives,
        prevalence=float(y.mean()) if y.size else float("nan"),
        aucpr=aucpr(y, s),
        aucpr_interval=aucpr_interval(y, s, resamples, seed=seed) if interval and positives else None,
        roc_auc=float(roc_auc_score(y, s)) if 0 < positives < y.size else float("nan"),
        recall_at_fpr={
            "0.1%": recall_at_fpr(y, s, 0.001),
            "0.5%": recall_at_fpr(y, s, 0.005),
            "1%": recall_at_fpr(y, s, 0.01),
        },
        precision_at_k={
            "1k": precision_at_k(y, s, 1_000),
            "10k": precision_at_k(y, s, 10_000),
        },
    )


def verify_against_sklearn(
    labels: FloatArray, scores: FloatArray, tolerance: float = 1e-9
) -> None:
    """Guard the fast path against the reference implementation."""
    ours, theirs = aucpr(labels, scores), float(average_precision_score(labels, scores))
    if abs(ours - theirs) > tolerance:
        raise AssertionError(
            f"fast AUC-PR {ours!r} disagrees with sklearn {theirs!r} "
            f"by {abs(ours - theirs):.3e}"
        )
