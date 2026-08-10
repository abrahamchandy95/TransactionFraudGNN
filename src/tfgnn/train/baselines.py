"""Null baselines. The GNN has to beat these or it has earned nothing.

READ THIS FIRST: THE LABEL-BASED NULLS BELOW ARE DEGENERATE ON A SHORT WINDOW
-----------------------------------------------------------------------------
An earlier revision of this file asserted that `recency_7d`, `persistence` and
`edgebank_*` were "harder to beat" than a tabular model and that clearing them
would be the honest test. **Measured, that was wrong**, and the error mattered:
it let the project publish "the model beats the baseline by 340x".

Fraud in this corpus is confirmed at exactly 30.0 days. On a 7.4-day test window
NOT ONE of 377 test frauds is ever confirmed inside it, so all three scorers
return a single constant, their AUC-PR equals the prevalence to seven digits,
and "model beats baseline" reduces algebraically to `model - prevalence`. A
degenerate null is not a control. `is_degenerate` exists so a caller can refuse
to report one as if it were.

Keep the three label-based nulls anyway: on a window longer than the 30-day
confirmation delay they stop being constants and become meaningful again, and
their degeneracy here is itself a reportable property of the evaluation window.

THERE IS NO LABEL-FREE NULL HERE, AND THAT IS A DELIBERATE REMOVAL
-------------------------------------------------------------------
A structural counter over shared endpoints ("how many distinct cards has this
device already been used by?") lived here and was, for a while, promoted as the
null that actually competes. It is gone. Two reasons, and the second is the one
that settles it:

 1. It never generalized. Measured AUC-PR 0.3083 on one window and 0.00096 --
    below chance -- on another, from the same generator. A null whose score is
    a property of the window rather than of the method cannot function as a
    control.
 2. The signal it keyed on was an artifact of upstream data generation, and
    that generator defect has since been corrected. So the baseline was
    measuring a bug that no longer exists.

The consequence is stated plainly rather than discovered: on any window whose
test period is shorter than the confirmation delay, EVERY null in this module
is degenerate, so no margin against a null can be reported at all. That is what
`is_uninformative` and the runner's NO_INFORMATIVE_NULL branch are for. It is
the correct outcome -- a margin against a scorer sitting at prevalence is
`model - prevalence`, an identity wearing a comparison's clothes. The real
comparator on such a window is the tabular reference model in `tabular.py`,
which is trained on the same columns and is not affected by label maturity.

CAUSALITY
---------
Every baseline is strictly causal in the same way the model is: it consumes
events in stream order and scores row `i` using only rows `< i`. They all
additionally gate on `label_available_ts_ms`, so a fraud confirmed 30 days
later is not knowable at the next transaction.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from tfgnn.data.splits import MS_PER_DAY

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
BoolArray = npt.NDArray[np.bool_]


@dataclass(frozen=True, slots=True)
class Stream:
    """The minimum a baseline needs, in non-decreasing time order."""

    entity: IntArray          # dense id of the entity being tracked (e.g. card)
    ts_ms: IntArray
    label: BoolArray          # the eventual outcome
    label_available_ts_ms: IntArray
    n_entities: int
    #: Which rows actually HAVE the entity endpoint. Load-bearing, and the
    #: reason is not obvious: `StreamBatcher._globals` rewrites an absent
    #: endpoint from -1 to `layout.offsets[node_type]`, which is a REAL node
    #: (local id 0 of that type). A `d < 0` guard downstream is therefore dead
    #: code, and every endpoint-less row silently accumulates into one
    #: mega-bucket. The mask travels beside the ids rather than being folded
    #: back into them, because `entity` is used as a raw index
    #: (`last[entity[i]]`) where -1 wraps to the last table row instead of
    #: raising.
    entity_present: BoolArray | None = None

    def __post_init__(self) -> None:
        if np.any(np.diff(self.ts_ms) < 0):
            raise ValueError("Stream must be sorted by ts_ms")

        for ids, mask, n, name in (
            (self.entity, self.entity_present, self.n_entities, "entity"),
        ):
            if ids is None:
                continue
            selected = ids[mask if mask is not None else (ids >= 0)]
            if selected.size and (
                int(selected.min()) < 0 or int(selected.max()) >= n
            ):
                raise ValueError(
                    f"Stream.{name} ids must lie in [0,{n}) wherever present; got "
                    f"[{selected.min()},{selected.max()}]. An absent endpoint "
                    f"belongs in {name}_present, NOT encoded as -1 in the ids -- "
                    "StreamBatcher._globals rewrites -1 to the type's memory "
                    "offset, which is a real node."
                )

    def present(self, which: str) -> BoolArray:
        """The presence mask for `entity`, defaulted.

        Falling back to `ids >= 0` keeps a caller that predates the masks
        working, while a caller that passes globals gets an all-true mask --
        which is exactly the silent failure the masks exist to make visible, so
        the runner prints measured coverage rather than trusting this default.
        """
        ids = getattr(self, which)
        mask = getattr(self, f"{which}_present")
        if mask is not None:
            return mask
        return np.ones(self.ts_ms.size, dtype=bool) if ids is None else (ids >= 0)


def _causal_last_fraud(stream: Stream) -> IntArray:
    """For each row, the ts of the most recent fraud on its entity KNOWN by then.

    One forward pass. An event's own outcome is never used for its own score,
    and a fraud only becomes usable once `label_available_ts_ms` has passed --
    which is why this is a baseline and not a leak.
    """
    last = np.full(stream.n_entities, -1, dtype=np.int64)
    out = np.full(stream.ts_ms.size, -1, dtype=np.int64)
    present = stream.present("entity")

    # Confirmations become knowable at label_available_ts_ms, not at event time,
    # so they are replayed as their own ordered queue.
    confirmed = np.flatnonzero(stream.label & (stream.label_available_ts_ms > 0))
    order = confirmed[np.argsort(stream.label_available_ts_ms[confirmed], kind="stable")]
    avail = stream.label_available_ts_ms[order]
    cursor = 0

    for i in range(stream.ts_ms.size):
        now = stream.ts_ms[i]
        while cursor < order.size and avail[cursor] <= now:
            j = order[cursor]
            # An absent entity parks on local id 0 of its type. Crediting that
            # row's fraud to a real card would hand the counter a history the
            # card never had.
            if present[j]:
                e = stream.entity[j]
                if stream.ts_ms[j] > last[e]:
                    last[e] = stream.ts_ms[j]
            cursor += 1
        out[i] = last[stream.entity[i]] if present[i] else -1
    return out


def recency_score(stream: Stream, halflife_days: float = 7.0) -> FloatArray:
    """"Has this entity had a confirmed fraud recently?", decayed.

    The direct operationalization of section 3.1's measurement. Half-life of 7
    days because 93.2% of compromised cards finish their run inside 7 days.
    """
    last = _causal_last_fraud(stream)
    age_days = np.where(
        last >= 0, (stream.ts_ms - last) / MS_PER_DAY, np.inf
    ).astype("float64")
    return np.exp(-age_days / halflife_days)


def persistence_score(stream: Stream) -> FloatArray:
    """TGB's "moving average of the node's own past": the entity's known fraud rate.

    Laplace-smoothed so an entity with one transaction and one fraud does not
    outrank an entity with a hundred of each.
    """
    seen = np.zeros(stream.n_entities, dtype=np.float64)
    bad = np.zeros(stream.n_entities, dtype=np.float64)
    out = np.empty(stream.ts_ms.size, dtype=np.float64)
    present = stream.present("entity")
    prior = 0.5 / 1.0

    confirmed = np.flatnonzero(stream.label & (stream.label_available_ts_ms > 0))
    order = confirmed[np.argsort(stream.label_available_ts_ms[confirmed], kind="stable")]
    avail = stream.label_available_ts_ms[order]
    cursor = 0

    for i in range(stream.ts_ms.size):
        now = stream.ts_ms[i]
        while cursor < order.size and avail[cursor] <= now:
            j = order[cursor]
            if present[j]:
                bad[stream.entity[j]] += 1.0
            cursor += 1
        if not present[i]:
            # No entity, no history: emit the untouched prior and do not let
            # this row inflate some real card's denominator.
            out[i] = prior
            continue
        e = stream.entity[i]
        out[i] = (bad[e] + 0.5) / (seen[e] + 1.0)
        seen[e] += 1.0
    return out


def edgebank_score(stream: Stream, window_days: float | None = 30.0) -> FloatArray:
    """Pure memorization: 1.0 if this entity is in the "known bad" set, else 0.0.

    Poursafaei et al. (NeurIPS 2022) showed this parameter-free heuristic matches
    or beats trained temporal GNNs on standard benchmarks. `window_days=None` is
    the unbounded variant, which never forgets.
    """
    last = _causal_last_fraud(stream)
    if window_days is None:
        return (last >= 0).astype("float64")
    horizon = int(window_days * MS_PER_DAY)
    return ((last >= 0) & ((stream.ts_ms - last) <= horizon)).astype("float64")


def all_baselines(stream: Stream) -> dict[str, FloatArray]:
    """Every null baseline, keyed by the name a report should use.

    All four read labels, so all four go degenerate on a test window shorter
    than the confirmation delay. That is a property of the window, not a
    defect here, and the runner is what refuses to report a margin when it
    happens -- see the module header on why the structural null that used to
    sit beside these was removed rather than kept as a fallback.
    """
    return {
        "recency_7d": recency_score(stream, halflife_days=7.0),
        "persistence": persistence_score(stream),
        "edgebank_30d": edgebank_score(stream, window_days=30.0),
        "edgebank_unbounded": edgebank_score(stream, window_days=None),
    }


def is_degenerate(scores: FloatArray) -> bool:
    """True if a scorer returns one value for every row.

    A degenerate null is not a control. Any comparison against it reduces to
    `model - prevalence`, and reporting that as a margin is circular. The runner
    flags these rather than printing them beside a real number as if they were
    comparable.

    NOT SUFFICIENT ON ITS OWN -- see `is_uninformative`.
    """
    return bool(np.unique(scores).size <= 1)


def is_uninformative(aucpr: float, prevalence: float) -> bool:
    """True if a null ranks no better than the constant scorer.

    THE HOLE `is_degenerate` LEFT, AND IT WAS LOAD-BEARING
    ------------------------------------------------------
    `is_degenerate` tests *constancy*. What actually disqualifies a null is
    *uninformativeness*, and the two are not the same set. A scorer can vary
    across rows -- passing the constancy test -- while carrying no ranking
    information at all, and then the margin computed against it is once again
    `model - prevalence` with a different name on it.

    This is not hypothetical. On the 7.4-day window that motivated this
    function, `recency_7d` varied across rows, so `is_degenerate` waved it
    through, and its AUC-PR was 0.0010433298555671481 against a prevalence of
    0.0010433298555671481 -- equal to sixteen digits, ROC-AUC 0.4995. It was
    then selected as "best non-degenerate null" and the runner printed a margin
    of +0.49 with the word BEATS attached to it.

    The test is exact rather than statistical, because a constant scorer's
    average precision is EXACTLY the prevalence: with one score group,
    precision = positives/n = prevalence and recall = 1, so
    `_average_precision` returns the prevalence identically. A null at or below
    that number is the constant scorer wearing a hat.

    WHY NOT ALSO DISQUALIFY ROC-AUC <= 0.5. Tempting -- a null measured here
    once scored 0.414 -- and wrong. The reported delta is in AUC-PR, and a null
    can rank a handful of positives at the very top (AUC-PR above prevalence)
    while being anti-correlated through the bulk (ROC below 0.5).
    Disqualifying it would remove the STRONGEST competitor, and a smaller
    competitor set makes the model's margin look bigger. That is the wrong
    direction of error for a guard whose whole purpose is to stop the margin
    from flattering the model. Sub-chance ROC is recorded as a flag, never as
    a veto.

    NaN (no positives on the window) counts as uninformative.
    """
    return not (aucpr > prevalence)
