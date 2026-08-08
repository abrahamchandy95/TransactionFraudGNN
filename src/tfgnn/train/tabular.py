"""A gradient-boosted tree on the same encoder columns. The missing control.

WHY THIS FILE EXISTS
--------------------
Until now the only competitors this project scored against were the label-based
and structural heuristics in `baselines.py`. On a test window shorter than the
30-day confirmation delay every one of them can land at or below prevalence, and
when that happens `is_uninformative` correctly refuses to report a margin -- but
refusing leaves the model's AUC-PR standing entirely alone, compared to nothing.

That is the real gap, and it is not fixed by adding more heuristics. The
question a reader actually has is:

    how much of this number comes from the temporal memory and the R-GCN, and
    how much would a tree on the same 33 columns have got for free?

Nothing in the repo answered it. `README.md` argued that a tabular baseline was
unnecessary because the label-based nulls were "harder to beat"; `baselines.py`
has since recorded that that premise was measured wrong. A GBDT is the honest
lower bound: same rows, same causal split, same label clock, no graph, no
memory, no sequence.

WHAT IT IS NOT
--------------
Not an arm. It never appears in `ARMS`, is never fed a GNN embedding, and never
competes for the checkpoint. It is filed under `reference_models` in the metrics
JSON precisely so nobody can mistake it for one.

CAUSALITY
---------
The fit predicate is `_step`'s supervision mask, re-derived per row rather than
per batch. Per-row is deliberately the more conservative direction: a batch that
straddles the train/validation cut is trained on wholesale by the GNN, while
this predicate gives the tree only the rows genuinely inside the train window.
The tree therefore never sees rows the GNN did not.

ALIGNMENT
---------
`fit_hgb` returns one score per stream row in page order, and the caller subsets
it with the SAME `test_mask` the nulls use. That matters: `metrics.paired_delta`
does no shape checking and indexes `labels[order]` directly, so a mask re-derived
independently would silently compare misaligned vectors. Page order is the order
`_epoch_pass` collects context in, because `StreamBatcher.batches` yields
contiguous `[lo:hi]` slices of each page.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from tfgnn.data.splits import supervised_mask

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class TabularFit:
    """A fitted reference model, plus everything needed to audit the fit."""

    #: One score per stream row, in page/row order. Subset with the caller's own
    #: split mask; never re-derive one here.
    scores: FloatArray
    best_iter: int
    grid: tuple[int, ...]
    validation_aucpr: float
    n_fit_rows: int
    n_fit_positives: int
    n_features: int
    random_state: int
    fit_predicate: str


def _row_split(
    ts_ms: npt.NDArray[np.int64], plan
) -> npt.NDArray[np.str_]:
    """Per-row split name. Vectorized `_split_of`."""
    out = np.full(ts_ms.size, "", dtype="<U10")
    for window in plan.windows():
        inside = (ts_ms >= window.start_ts_ms) & (ts_ms < window.end_ts_ms)
        out[inside] = window.name
    return out


def fit_hgb(
    source,
    plan,
    training_as_of_ts_ms: int | None,
    *,
    keep: npt.NDArray[np.bool_] | None = None,
    random_state: int = 0,
    stride: int = 10,
    max_iter: int = 500,
    learning_rate: float = 0.05,
) -> TabularFit:
    """Fit a HistGradientBoostingClassifier on the encoded row features.

    `keep` is the column mask an ablation control is running under, so a
    control compares an ablated GNN against an equally ablated tree. Fitting
    once globally on all columns and reusing it would score every control
    against a full-column reference -- which can turn a HELD UP verdict into a
    COLLAPSED one purely by making the comparator stronger.

    `random_state` is NOT inert even though early stopping is off: sklearn's
    `_BinMapper` subsamples 200,000 rows to choose bin thresholds, and the fit
    window here is far larger than that, so the bin edges depend on it. It is
    fixed and recorded rather than left implicit.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier

    from tfgnn.train import metrics

    raw_pages: list[np.ndarray] = []
    ts_pages: list[np.ndarray] = []
    label_pages: list[np.ndarray] = []
    avail_pages: list[np.ndarray] = []

    for page in source.pages():
        block = page.raw if keep is None else page.raw[:, keep]
        raw_pages.append(np.asarray(block, dtype=np.float32))
        ts_pages.append(np.asarray(page.ts_ms, dtype=np.int64))
        label_pages.append(np.asarray(page.label, dtype=bool))
        avail_pages.append(np.asarray(page.label_available_ts_ms, dtype=np.int64))

    features = np.concatenate(raw_pages)
    ts_ms = np.concatenate(ts_pages)
    labels = np.concatenate(label_pages)
    available = np.concatenate(avail_pages)
    del raw_pages, ts_pages, label_pages, avail_pages

    split = _row_split(ts_ms, plan)

    # `_step`'s supervision rule, expressed through the same function that
    # defines it, so the tree and the GNN cannot drift onto different notions
    # of "this label was knowable".
    # The cutoff is passed IN, not re-derived. Deriving it here from the plan
    # was a real defect: the runner resolves it from --supervision, so a tree
    # that consulted `plan.labels_pre_filtered` instead trained on a more
    # generous label rule than the model it is the control for.
    fit_mask = (split == "train") & supervised_mask(
        ts_ms, available, training_as_of_ts_ms
    )
    predicate = "split=='train' & " + (
        "label_available_ts_ms>0"
        if training_as_of_ts_ms is None
        else "label_available_ts_ms>0 & event_ts_ms+MATURITY_MS<=training_as_of"
    )

    validation_mask = split == "validation"
    n_positives = int(labels[fit_mask].sum())

    if n_positives == 0 or not validation_mask.any():
        # Nothing to fit or nothing to select on. Return a constant rather than
        # raising: the informativeness gate downstream will correctly classify a
        # constant reference model as carrying no information, which is the
        # honest outcome and keeps the GNN run alive.
        return TabularFit(
            scores=np.zeros(labels.size, dtype=np.float64),
            best_iter=0,
            grid=(),
            validation_aucpr=float("nan"),
            n_fit_rows=int(fit_mask.sum()),
            n_fit_positives=n_positives,
            n_features=int(features.shape[1]),
            random_state=random_state,
            fit_predicate=predicate + "  [DEGENERATE: no positives to fit]",
        )

    model = HistGradientBoostingClassifier(
        max_iter=max_iter,
        learning_rate=learning_rate,
        early_stopping=False,
        random_state=random_state,
        # The GNN carries the same imbalance through `pos_weight`; leaving the
        # tree unbalanced would compare a tuned model against an untuned one.
        class_weight="balanced",
    )
    model.fit(features[fit_mask], labels[fit_mask])

    # Select the boosting stage on validation, on a coarse grid. A 500-way
    # argmax would hand the tree a far larger selection search than the <=60
    # epoch candidates the GNN chooses among, and the winner's curse scales
    # with the size of that search.
    y_validation = labels[validation_mask].astype("float64")
    grid: list[int] = []
    best_score, best_iter = -1.0, 0
    for i, staged in enumerate(model.staged_predict_proba(features[validation_mask])):
        if (i + 1) % stride and i + 1 != max_iter:
            continue
        grid.append(i + 1)
        score = metrics.aucpr(y_validation, staged[:, 1])
        if score > best_score:
            best_score, best_iter = score, i + 1

    # Re-run the same staged walk over the full stream and stop at the chosen
    # index, so the emitted scores come from exactly the selected stage.
    scores = np.zeros(labels.size, dtype=np.float64)
    for i, staged in enumerate(model.staged_predict_proba(features)):
        if i + 1 == best_iter:
            scores = staged[:, 1].astype("float64")
            break

    return TabularFit(
        scores=scores,
        best_iter=best_iter,
        grid=tuple(grid),
        validation_aucpr=float(best_score),
        n_fit_rows=int(fit_mask.sum()),
        n_fit_positives=n_positives,
        n_features=int(features.shape[1]),
        random_state=random_state,
        fit_predicate=predicate,
    )
