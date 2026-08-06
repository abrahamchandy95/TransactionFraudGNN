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

`fanout_score` is the null that actually competes: zero parameters, zero labels,
**AUC-PR 0.3083** against the best model arm's 0.4279 -- a real margin of 1.39x.
Keep the three label-based nulls anyway: on a window longer than the 30-day
confirmation delay they stop being constants and become meaningful again, and
their degeneracy here is itself a reportable property of the evaluation window.

CAUSALITY
---------
Every baseline is strictly causal in the same way the model is: it consumes
events in stream order and scores row `i` using only rows `< i`. The label-based
ones additionally gate on `label_available_ts_ms`, so a fraud confirmed 30 days
later is not knowable at the next transaction. `fanout_score` needs no such gate
because it never reads a label at all.
"""

from __future__ import annotations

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

    def __post_init__(self) -> None:
        if np.any(np.diff(self.ts_ms) < 0):
            raise ValueError("Stream must be sorted by ts_ms")


def _causal_last_fraud(stream: Stream) -> IntArray:
    """For each row, the ts of the most recent fraud on its entity KNOWN by then.

    One forward pass. An event's own outcome is never used for its own score,
    and a fraud only becomes usable once `label_available_ts_ms` has passed --
    which is why this is a baseline and not a leak.
    """
    last = np.full(stream.n_entities, -1, dtype=np.int64)
    out = np.full(stream.ts_ms.size, -1, dtype=np.int64)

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
            e = stream.entity[j]
            if stream.ts_ms[j] > last[e]:
                last[e] = stream.ts_ms[j]
            cursor += 1
        out[i] = last[stream.entity[i]]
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

    confirmed = np.flatnonzero(stream.label & (stream.label_available_ts_ms > 0))
    order = confirmed[np.argsort(stream.label_available_ts_ms[confirmed], kind="stable")]
    avail = stream.label_available_ts_ms[order]
    cursor = 0

    for i in range(stream.ts_ms.size):
        now = stream.ts_ms[i]
        while cursor < order.size and avail[cursor] <= now:
            bad[stream.entity[order[cursor]]] += 1.0
            cursor += 1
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
    construction rather than by a maturity argument.

    THIS IS THE BASELINE THAT MATTERS, and it was missing. The label-based nulls
    above (recency, persistence, EdgeBank) are degenerate on any window shorter
    than the confirmation delay: fraud is confirmed at exactly 30 days, so on a
    7.4-day test window not one of 377 test frauds is ever confirmed inside it
    and all three return a CONSTANT. Their AUC-PR equals the prevalence to seven
    digits, which makes "model beats baseline by 340x" arithmetically
    `model - prevalence` -- a circular statement, not a comparison.

    Measured on the 2M window: this counter scores **AUC-PR 0.3083** against the
    best model arm's 0.4279. The real margin is **1.39x**. At `score >= 5` it is
    96/96 fraud -- 100% precision, zero parameters.

    That is a property of this corpus's generator (device fan-out is close to a
    deterministic fraud signature), not a general fact about payments. It is
    exactly why it belongs in the report: it bounds what the model can claim to
    have learned beyond a counter, and it warns that the number will not
    transfer to a corpus without that signature.
    """
    if stream.shared is None or stream.counterpart is None:
        raise ValueError(
            "fanout_score needs Stream.shared and Stream.counterpart; without "
            "them the only nulls available are the degenerate label-based ones"
        )
    seen: list[set[int]] = [set() for _ in range(max(stream.n_shared, 1))]
    out = np.zeros(stream.ts_ms.size, dtype=np.float64)
    for i in range(stream.ts_ms.size):
        d = int(stream.shared[i])
        if d < 0:
            continue
        out[i] = len(seen[d])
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
    """
    return bool(np.unique(scores).size <= 1)
