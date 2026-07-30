"""Rank-and-bin the per-entity dimension features, within each build.

======================================================================
WHY THIS EXISTS: TWO MEASURED FAILURES, ONE TRANSFORM
======================================================================
Every AGGREGATE_FEATURES and GRAPH_FEATURES column lives on a dimension
vertex and is joined onto the 27M-row fact table. Two things go wrong,
and they need opposite-looking fixes that turn out to be the same fix.

FAILURE 1 -- CROSS-SNAPSHOT SCALE DRIFT (train/serve mismatch).
Each split reads features from its own build snapshot, and the snapshots
do not agree on scale. Measured: ``cc_degree`` spans 371-14,347 in
b_train but 0-14,434 in b_test; ``pagerank`` 0.16-3.31 vs -1-3.53; the
card projection fragments into 629 components in b_train and 515 in
b_test. A model that learns "cc_degree 400 means X" from b_train
misapplies it to b_test. This DEPRESSES the test metric.
    FIX: percentile-rank WITHIN each build. A rank is comparable across
    snapshots by construction; a raw value is not.

FAILURE 2 -- ENTITY FINGERPRINTING (overfitting).
The effective sample size of a card feature is 14,363, not 24,384,422:
a card's feature vector is byte-identical across all ~1,880 of its
transactions. Measured on the real export, and this is the number that
matters: ``avg_txn_amount`` ALONE takes 14,363 distinct values over
14,363 cards -- a single continuous column is a PRIMARY KEY for the card
dimension. So XGBoost can isolate an individual card with range splits
and memorise that card's training-window fraud rate, which does not
transfer to a later window. Train ROC-AUC 0.904 -> 0.971 -> 0.983 as the
entity blocks are added, while test ROC-AUC FALLS 0.896 -> 0.868 -> 0.829.
    FIX: quantise into coarse bins, so no split can isolate an entity.

*** RANKING ALONE DOES NOT FIX FAILURE 2, AND THIS IS THE WHOLE POINT
    OF THE `bins` ARGUMENT. *** A percentile rank of 14,363 distinct
values has 14,363 distinct values. It is still a perfect card key. An
earlier plan called for rank-normalisation on its own; that would have
fixed the drift, left the fingerprint fully intact, and -- because
ranking makes the val snapshot agree with train -- would likely have
looked BETTER on validation while still failing on test. Rank for
comparability, bin for capacity. Neither half is optional.

======================================================================
WHY FITTED ON THE DIMENSION TABLE, NOT ON THE FACT ROWS
======================================================================
Each entity is counted ONCE. Ranking over joined fact rows would weight
each entity by its transaction volume, so a card with 20,000
transactions would drag the quantiles toward itself and the "percentile"
would mean percentile-of-activity, not percentile-of-cards.

This is also why it is not leakage. The dimension table for a build is
already fitted strictly below that build's cutoff -- that guarantee is
``build_interaction_edges``' and the export's, established upstream. The
transform reads no label, no fact row and nothing outside the table it
is given, so it cannot import anything the build did not already have.
It is a monotone reparameterisation of quantities that already existed.

======================================================================
NaN IS PRESERVED, DELIBERATELY
======================================================================
Sentinels are converted to NaN BEFORE ranking, not after. A -1 means
"this build did not compute it"; ranked as a number it would become the
bottom bin and read as a legitimately small value, which is exactly the
silent corruption the -1 convention exists to prevent. Missing stays
missing, so XGBoost keeps learning a default direction per split and an
entity a build never saw still arrives as unknown.

======================================================================
WHAT BINNING COSTS, AND WHERE IT CANNOT HELP
======================================================================
Resolution. With bins=32 a card's amount percentile is known to ~3
points instead of exactly. The transferable part of the signal ("this
card spends more than most") survives; the untransferable part ("this is
card #8,213") does not. That trade is the intent.

Binning CANNOT de-fingerprint a dimension smaller than `bins`. The
category table has 10 rows, so 10 categories stay 10 distinct values at
any bin count. That is acceptable and is not the problem being solved:
10 levels is a legitimately low-cardinality feature, memorising 10
categories is not the 14,363-way memorisation measured above, and
``te_mer_cat`` already carries the category signal under forward-chaining.
Approximate entities-per-bin at bins=32: cards 449, resolved entities
247, communities ~20, merchants 20, categories 1.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from tfgnn.features_meta import (
    AGGREGATE_FEATURES,
    GRAPH_FEATURES,
    PAIR_FEATURES,
    SENTINEL_AT_MINUS_ONE,
    SENTINEL_GROUPS,
)

#: The per-entity columns. Two deliberate exclusions.
#:
#: FACT_FEATURES: a transaction's own ``amount`` is a row-level
#: observation, not an entity summary. It does not replicate, drift
#: between snapshots or identify anything. Transforming it would destroy
#: real signal.
#:
#: PAIR_FEATURES: ``pair_home_distance_km`` is a property of a (card,
#: merchant) pair, so NEITHER justification for this transform applies --
#: it cannot key a dimension, and it does not drift between snapshots
#: because geography does not move. It is also derived downstream of the
#: dimension tables, so it is not present here anyway; the exclusion is
#: belt and braces against a future refactor.
ENTITY_FEATURE_COLUMNS: frozenset[str] = (
    frozenset(AGGREGATE_FEATURES + GRAPH_FEATURES) - PAIR_FEATURES
)

_MINUS_ONE: frozenset[str] = frozenset(SENTINEL_AT_MINUS_ONE)


@dataclass(frozen=True)
class ColumnReport:
    column: str
    distinct_before: int
    distinct_after: int
    missing: int
    rows: int

    @property
    def fingerprints(self) -> bool:
        """True when this column alone could still key the table.

        The check that caught the problem in the first place: 14,363
        distinct values over 14,363 cards is a primary key.
        """
        return self.rows > 0 and self.distinct_after >= self.rows


def _sentinel_to_nan(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """The -1 -> NaN conversion, on one dimension table, before ranking.

    Mirrors ``assemble.apply_sentinels`` and must stay consistent with it.
    Two rules because they are not equally safe: counts and scores may be
    tested directly, amounts may not -- an amount of -1.00 is a legal
    refund, so each amount block is gated on the sibling count its
    producing query wrote in the same ``IF count > 0`` branch.
    """
    present = set(columns)

    for column in columns:
        if column in _MINUS_ONE:
            values = pd.to_numeric(frame[column], errors="coerce")
            frame[column] = values.mask(values <= -1)

    # Guards are already NaN-ed above, so a null guard is exactly "this
    # block was never computed". Order matters: this pass must follow the
    # one above, never precede it.
    for guard, dependents in SENTINEL_GROUPS:
        if guard not in present:
            continue
        unset = frame[guard].isna()
        for column in dependents:
            if column in present:
                frame[column] = pd.to_numeric(
                    frame[column], errors="coerce"
                ).mask(unset)
    return frame


def rank_bin_table(
    frame: pd.DataFrame,
    bins: int,
    *,
    table: str,
) -> tuple[pd.DataFrame, list[ColumnReport]]:
    """Rank-and-bin every per-entity column of one build's dimension table.

    ``frame`` must already carry the FINAL prefixed feature names, so the
    sentinel rules in features_meta apply verbatim.
    """
    if bins < 2:
        raise ValueError(f"bins must be at least 2, got {bins}")

    columns = [name for name in frame.columns if name in ENTITY_FEATURE_COLUMNS]
    if not columns:
        return frame, []

    out = frame.copy()
    for column in columns:
        out[column] = pd.to_numeric(out[column], errors="coerce")
    out = _sentinel_to_nan(out, columns)

    rows = len(out)
    reports: list[ColumnReport] = []
    for column in columns:
        values = out[column]
        before = int(values.nunique(dropna=True))

        # pct rank in (0, 1]. `average` ties so equal values share a bin,
        # which is what makes the bin a property of the value rather than
        # of the row order.
        ranked = values.rank(method="average", pct=True)
        binned = np.floor(ranked.to_numpy(dtype="float64") * bins)
        # rank == 1.0 lands on `bins`; clip it back into the top bin.
        binned = np.clip(binned, 0.0, float(bins - 1))
        binned[np.isnan(ranked.to_numpy(dtype="float64"))] = np.nan

        out[column] = pd.Series(binned, index=out.index, dtype="float64")
        reports.append(
            ColumnReport(
                column=column,
                distinct_before=before,
                distinct_after=int(out[column].nunique(dropna=True)),
                missing=int(values.isna().sum()),
                rows=rows,
            )
        )

    _ = table
    return out, reports


def describe(table: str, reports: list[ColumnReport]) -> list[str]:
    """Human-readable proof that the fingerprint is gone."""
    if not reports:
        return []
    lines = [f"  {table}: {reports[0].rows:,} entities"]
    for item in reports:
        flag = "  <-- STILL KEYS THE TABLE" if item.fingerprints else ""
        lines.append(
            f"    {item.column:<34s} {item.distinct_before:>7,} -> "
            f"{item.distinct_after:>4,} distinct"
            f"  ({item.missing:,} missing){flag}"
        )
    return lines
