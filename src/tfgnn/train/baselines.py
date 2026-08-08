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

AND THE STRUCTURAL NULL IS NOT RELIABLY A COMPETITOR EITHER
-----------------------------------------------------------
An earlier revision of this header promoted `fanout_score` to "the null that
actually competes" on a measurement of **AUC-PR 0.3083** with 96/96 precision at
`score >= 5`. That is one window's number and it does not generalize -- both
statements below were measured with the same `--start-after-seq/--stop-after-seq`
flags, so identify the corpus by PREVALENCE, never by the sequence bounds:

  prevalence 0.12566%  ->  device_fanout AUC-PR 0.3083, ROC 0.608
  prevalence 0.10433%  ->  device_fanout AUC-PR 0.00096, ROC 0.414 (BELOW chance)

On the second, every null in this module landed at or below prevalence. Note
also that the second measurement predates the presence-mask fix in `Stream`: it
was taken while absent endpoints were silently aliased onto local id 0, so part
of that collapse may be the bug rather than the corpus. Do not quote either
number as a property of payments data. `is_uninformative` exists so the runner
decides per window, from that window's own numbers, whether any null here is a
control at all -- and refuses to report a margin when none is.

CAUSALITY
---------
Every baseline is strictly causal in the same way the model is: it consumes
events in stream order and scores row `i` using only rows `< i`. The label-based
ones additionally gate on `label_available_ts_ms`, so a fraud confirmed 30 days
later is not knowable at the next transaction. `fanout_score` needs no such gate
because it never reads a label at all.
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
    #: Optional, and load-bearing for the only baseline that actually competes:
    #: the SHARED entity (device) and the COUNTERPARTY (card) per row. Together
    #: they support a structural fan-out counter that uses no labels at all.
    shared: IntArray | None = None
    counterpart: IntArray | None = None
    n_shared: int = 0
    #: Which rows actually HAVE each endpoint. Load-bearing, and the reason is
    #: not obvious: `StreamBatcher._globals` rewrites an absent endpoint from
    #: -1 to `layout.offsets[node_type]`, which is a REAL node (local id 0 of
    #: that type). A `d < 0` guard downstream is therefore dead code, and every
    #: endpoint-less row silently accumulates into one mega-bucket whose
    #: distinct-counterparty count grows monotonically over the whole prefix --
    #: a time trend wearing a structural counter's clothes. The masks travel
    #: beside the ids rather than being folded back into them, because `entity`
    #: is used as a raw index (`last[entity[i]]`) where -1 wraps to the last
    #: table row instead of raising.
    entity_present: BoolArray | None = None
    shared_present: BoolArray | None = None
    counterpart_present: BoolArray | None = None

    def __post_init__(self) -> None:
        if np.any(np.diff(self.ts_ms) < 0):
            raise ValueError("Stream must be sorted by ts_ms")

        for ids, mask, n, name in (
            (self.entity, self.entity_present, self.n_entities, "entity"),
            (self.shared, self.shared_present, self.n_shared, "shared"),
            (self.counterpart, self.counterpart_present, self.n_entities, "counterpart"),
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
        """The presence mask for `entity`/`shared`/`counterpart`, defaulted.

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


def fanout_score(stream: Stream) -> FloatArray:
    """Distinct counterparties previously seen on this row's shared entity.

    "How many different cards has this device already been used by?" -- zero
    parameters, no training, and **no labels at all**, so it is causal by
    construction rather than by a maturity argument. That last property is why
    it is worth keeping: it is the only null here that cannot be killed by a
    test window shorter than the 30-day confirmation delay, which is what
    flattens recency, persistence and EdgeBank into constants.

    ITS SCORE IS A PROPERTY OF THE WINDOW, NOT OF THE METHOD. See the module
    header: 0.3083 on one window and 0.00096 on another. Do not carry a number
    for it in prose -- read it from the run.

    THE ABSENT-DEVICE TRAP. `shared` arrives as a GLOBAL memory id, and
    `StreamBatcher._globals` maps an absent endpoint to `layout.offsets[type]`,
    a real node. Without `shared_present` every device-less row lands in one
    bucket whose distinct-card count only ever grows, so the counter smuggles in
    a monotone function of stream position. That is why the guard here is the
    mask and not `d < 0`, which cannot fire on data from this pipeline.
    """
    if stream.shared is None or stream.counterpart is None:
        raise ValueError(
            "fanout_score needs Stream.shared and Stream.counterpart; without "
            "them the only nulls available are the degenerate label-based ones"
        )
    shared_present = stream.present("shared")
    counterpart_present = stream.present("counterpart")
    seen: list[set[int]] = [set() for _ in range(max(stream.n_shared, 1))]
    out = np.zeros(stream.ts_ms.size, dtype=np.float64)
    for i in range(stream.ts_ms.size):
        if not shared_present[i]:
            # No device edge is no evidence. Scoring it 0 is right; folding it
            # into local id 0's set would make one bucket's count a proxy for
            # elapsed time.
            continue
        d = int(stream.shared[i])
        out[i] = len(seen[d])
        if counterpart_present[i]:
            seen[d].add(int(stream.counterpart[i]))
    return out


def all_baselines(stream: Stream) -> dict[str, FloatArray]:
    """Every null baseline, keyed by the name a report should use."""
    out = {
        "recency_7d": recency_score(stream, halflife_days=7.0),
        "persistence": persistence_score(stream),
        "edgebank_30d": edgebank_score(stream, window_days=30.0),
        "edgebank_unbounded": edgebank_score(stream, window_days=None),
    }
    if stream.shared is not None and stream.counterpart is not None:
        out["device_fanout"] = fanout_score(stream)
    return out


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

    WHY NOT ALSO DISQUALIFY ROC-AUC <= 0.5. Tempting -- `device_fanout` scored
    0.414 -- and wrong. The reported delta is in AUC-PR, and a null can rank a
    handful of positives at the very top (AUC-PR above prevalence) while being
    anti-correlated through the bulk (ROC below 0.5). Disqualifying it would
    remove the STRONGEST competitor, and a smaller competitor set makes the
    model's margin look bigger. That is the wrong direction of error for a
    guard whose whole purpose is to stop the margin from flattering the model.
    Sub-chance ROC is recorded as a flag, never as a veto.

    NaN (no positives on the window) counts as uninformative.
    """
    return not (aucpr > prevalence)
