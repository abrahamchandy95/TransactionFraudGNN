"""Temporal splits, label maturity, and batch boundaries.

Three things this module owns, each of which the previous pipeline got wrong in
a way that produced a good-looking number rather than an error.

**1. Splits are calendar windows, not a stored flag.** `gsql/README.md` is
explicit: "no split flag is stored on a vertex". The r3 code required a
`split_id` column and built its splits as `== 0 / 1 / 2`, so warm-up rows
(`split_id 3`) were dropped with no error *and* miscounted in the reported total.
Here a split is a half-open `[start_ts_ms, end_ts_ms)` interval and membership is
derived, so a row cannot fall through.

**2. Label maturity is a separate axis from the split.** MEASURED
(`docs/CORPUS_PROFILE.md` section 2.1): 5,014,402 rows carry a concrete
`fraud_label = 0` while `label_known = FALSE`. The schema's `-1` "unknown"
default was never used by the loader. So `fraud_label` alone asserts
"legitimate" on 11.4% of the corpus using evidence that does not exist yet.
`label_known` is the only correct filter, and it is NOT a prefix cut: mature and
immature rows interleave from `event_seq` 38,779,424 onward.

Training and evaluation use *different* as-of clocks. A training row is
supervised only if its label was available at the model-fit cutoff; validation
and test are judged at the later evaluation cutoff. Using one clock for both
either starves training of recent labels or hands the model outcomes it could
not have known -- and the second failure is invisible in every metric.

**3. Batches never split an equal-millisecond group.** `gsql/README.md`: "the
downstream TGN scores the entire timestamp group against pre-group memory and
only then applies every update". A fixed-size batch cut through the middle of a
group would let the first half's memory update inform the second half's score --
same millisecond, so there is no causal ordering between them to justify it.
`batch_boundaries` extends each batch to the end of its group.
"""

from dataclasses import dataclass
from typing import Final

import numpy as np
import numpy.typing as npt

MS_PER_DAY: Final = 86_400_000

#: MEASURED (section 2.2): every legitimate row is adjudicated at exactly 120.0
#: days and every fraudulent row strictly before 90. A window is fully mature
#: only once this much time has passed since its last event.
MATURITY_MS: Final = 120 * MS_PER_DAY


class SplitError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Window:
    name: str
    start_ts_ms: int
    end_ts_ms: int  # exclusive

    def contains(self, ts_ms: npt.NDArray[np.int64]) -> npt.NDArray[np.bool_]:
        return (ts_ms >= self.start_ts_ms) & (ts_ms < self.end_ts_ms)

    @property
    def days(self) -> float:
        return (self.end_ts_ms - self.start_ts_ms) / MS_PER_DAY


@dataclass(frozen=True, slots=True)
class SplitPlan:
    """Four contiguous calendar windows and the two label as-of clocks."""

    warmup: Window
    train: Window
    validation: Window
    test: Window
    #: Labels usable while fitting: everything adjudicated by this instant.
    training_labels_as_of_ts_ms: int
    #: Labels usable when scoring val/test. Later, and never used for training.
    evaluation_labels_as_of_ts_ms: int
    #: True when the EXPORT already applied both as-of clocks server-side, so
    #: `training_labels_as_of_ts_ms` is not a usable filter and must not be
    #: applied a second time.
    #:
    #: This is the difference between the two plan shapes, and getting it wrong
    #: silently destroys training. `default_plan` spans three years, so a label
    #: maturing 120 days after its event is genuinely available before the fit
    #: cutoff and the comparison selects rows. A WINDOWED plan spans ~52 days
    #: and every cut lies inside it, while `label_available_ts_ms` is always
    #: `event_ts_ms + 30..120 days` -- i.e. always past the end of the window.
    #: Comparing the two selects NOTHING: measured, 0 of 4,464 training rows,
    #: every gradient exactly 0.0, and `_bce`'s empty-mask guard turns that into
    #: a silent no-op rather than an error. For a windowed export the maturity
    #: filter is `tfgnn_export_labels_page` itself, which emits a row only when
    #: both clocks have passed; `label_available_ts_ms == 0` marks the rest.
    labels_pre_filtered: bool = False

    def windows(self) -> tuple[Window, ...]:
        return (self.warmup, self.train, self.validation, self.test)

    # -- causal supervision ------------------------------------------------

    def supervised_days(self) -> float:
        """Training days whose outcomes were FULLY adjudicated by the fit clock.

        The number that decides whether a causal run is possible at all, and it
        is arithmetic rather than a modelling choice.

        A row is safely supervisable only when its whole maturity horizon has
        elapsed by the fit cutoff. Testing `label_available_ts_ms <= cutoff`
        alone is not enough and fails in the most dangerous direction: outcomes
        in this corpus arrive at two CONSTANTS -- fraud at 30 days, legitimate
        at 120 (`docs/CORPUS_PROFILE.md` section 2.2). So on a training window
        between 30 and 120 days long, that weaker test admits every fraud and
        NO legitimate row. The supervised set becomes 100% positive, `_bce`
        sees only y=1, and the model collapses to predicting fraud everywhere
        while the loss curve looks perfectly healthy. Requiring the full
        horizon keeps the supervised subsample class-unbiased at every event
        time, at the cost of dropping the last `MATURITY_MS` of training.

        Negative means no causal run is possible on this geometry: widen the
        export window, do not weaken the predicate.
        """
        span = self.training_labels_as_of_ts_ms - MATURITY_MS - self.train.start_ts_ms
        return span / MS_PER_DAY

    def supervised_cutoff(self, causal: bool) -> int | None:
        """The fit clock `_step` should apply, or None for no client-side gate.

        `causal=False` reproduces the historical behaviour on a windowed
        export: the server-side export clock is the only maturity gate, and it
        sits at the corpus end, so training sees outcomes adjudicated 30-120
        days AFTER the training window closed. Not a leak into test -- but not
        a model any live system could have fitted at that instant either.
        """
        if not causal:
            return None
        return self.training_labels_as_of_ts_ms

    def validate(self) -> None:
        ws = self.windows()
        for a, b in zip(ws, ws[1:]):
            if a.end_ts_ms != b.start_ts_ms:
                raise SplitError(
                    f"{a.name} ends at {a.end_ts_ms} but {b.name} starts at "
                    f"{b.start_ts_ms}; windows must be contiguous and half-open"
                )
            if a.start_ts_ms >= a.end_ts_ms:
                raise SplitError(f"{a.name} is empty or inverted")

        if self.training_labels_as_of_ts_ms > self.evaluation_labels_as_of_ts_ms:
            raise SplitError(
                "the training as-of clock must not be later than the evaluation "
                "clock; training may only ever know less than evaluation."
            )
        # The fit cutoff must not reach into the validation window, or training
        # labels would be adjudicated using outcomes observed during the period
        # the model is selected on.
        if self.training_labels_as_of_ts_ms > self.validation.start_ts_ms:
            raise SplitError(
                f"training_labels_as_of_ts_ms ({self.training_labels_as_of_ts_ms}) "
                f"is inside or past the validation window "
                f"(starts {self.validation.start_ts_ms})."
            )
        # Every evaluated row must be old enough to have been adjudicated.
        needed = self.test.end_ts_ms + MATURITY_MS
        if self.evaluation_labels_as_of_ts_ms < needed:
            raise SplitError(
                f"the test window ends at {self.test.end_ts_ms} and labels take "
                f"up to {MATURITY_MS // MS_PER_DAY} days, so the evaluation "
                f"clock must be at least {needed}; it is "
                f"{self.evaluation_labels_as_of_ts_ms}. Move the test window "
                "earlier -- a partially-adjudicated test set reports a fraud "
                "rate that is wrong by construction."
            )

    def describe(self) -> str:
        rows = "\n".join(
            f"  {w.name:<11} {w.start_ts_ms} .. {w.end_ts_ms}  {w.days:6.1f} days"
            for w in self.windows()
        )
        return (
            f"{rows}\n"
            f"  fit labels as of  {self.training_labels_as_of_ts_ms}\n"
            f"  eval labels as of {self.evaluation_labels_as_of_ts_ms}"
        )


def default_plan(
    corpus_start_ts_ms: int = 1_640_995_200_000,  # 2022-01-01T00:00:00Z, MEASURED
    corpus_end_ts_ms: int = 1_735_689_593_000,  # 2024-12-31T23:59:53Z, MEASURED
) -> SplitPlan:
    """The proposed geometry from `docs/CORPUS_PROFILE.md` section 7.

    The usable stream ends `MATURITY_MS` before the corpus does, because a test
    window whose labels are not yet adjudicated cannot be scored. That costs the
    last ~120 days, which is where the 5,014,402 immature rows live.
    """
    usable_end = corpus_end_ts_ms - MATURITY_MS

    warmup_end = corpus_start_ts_ms + 181 * MS_PER_DAY  # 2022-07-01
    test_start = usable_end - 93 * MS_PER_DAY
    val_start = test_start - 92 * MS_PER_DAY

    plan = SplitPlan(
        warmup=Window("warmup", corpus_start_ts_ms, warmup_end),
        train=Window("train", warmup_end, val_start),
        validation=Window("validation", val_start, test_start),
        test=Window("test", test_start, usable_end),
        # Training may know only what was adjudicated by the moment fitting
        # stops -- i.e. the start of validation.
        training_labels_as_of_ts_ms=val_start,
        # Evaluation may know everything the corpus contains.
        evaluation_labels_as_of_ts_ms=corpus_end_ts_ms,
    )
    plan.validate()
    return plan


def windowed_plan(
    ts_ms: npt.NDArray[np.int64],
    fractions: tuple[float, float, float, float] = (0.15, 0.55, 0.15, 0.15),
) -> SplitPlan:
    """A four-window plan fitted to a WINDOWED export, by time quantile.

    `default_plan` is the real geometry: fixed calendar windows over the full
    three-year stream, with the maturity horizon subtracted. It cannot be used
    on a slice, because a slice spanning fifty days has no 181-day warm-up.

    Maturity is handled differently here, and the difference must be understood
    before trusting a number from it. `default_plan` proves maturity by leaving
    120 days of slack after the test window. A windowed export instead inherits
    it from `tfgnn_export_labels_page`, which emits a row ONLY when
    `label_known` is true and both as-of clocks have passed. So every label in a
    windowed snapshot is mature by construction, and rows with no mature label
    arrive with `label_available_ts_ms == 0` and are masked out of the loss.

    What a windowed plan CANNOT do is tell you how the model ages: the windows
    are days apart rather than months, so the test window is far closer to
    training than a deployed model's would be. Read a windowed result as
    "the pipeline runs and this is roughly the signal", never as the number.
    """
    if not np.isclose(sum(fractions), 1.0):
        raise SplitError(f"fractions must sum to 1.0, got {sum(fractions)}")
    if ts_ms.size == 0:
        raise SplitError("cannot fit a plan to an empty stream")

    # Cut by ROW POSITION, not by elapsed time, and then read the timestamp at
    # each cut. Transaction volume is strongly diurnal, so equal time spans hold
    # wildly unequal row counts: a 15% time slice of a one-day window put 77% of
    # the rows in warm-up on the first pilot. Row quantiles keep the windows
    # temporally ordered AND comparably sized, which is what a split needs to be.
    # (`default_plan` cuts by calendar deliberately -- over three years the
    # diurnal effect averages out and the seasonal placement is the point.)
    n = int(ts_ms.size)
    lo, hi = int(ts_ms[0]), int(ts_ms[-1]) + 1
    cuts = [lo]
    acc = 0.0
    for f in fractions[:-1]:
        acc += f
        cuts.append(int(ts_ms[min(int(n * acc), n - 1)]))
    cuts.append(hi)
    # Equal-millisecond groups can collapse two cuts onto the same instant.
    for i in range(1, len(cuts)):
        if cuts[i] <= cuts[i - 1]:
            cuts[i] = cuts[i - 1] + 1

    return windowed_plan_from_cuts(cuts)


def windowed_plan_from_cuts(
    cuts: list[int] | tuple[int, int, int, int, int],
) -> SplitPlan:
    """Build the same windowed plan from five already-measured timestamp cuts.

    The remote bootstrap records only the timestamps at the required row
    quantiles; it does not retain the stream merely to call :func:`windowed_plan`.
    """
    if len(cuts) != 5:
        raise SplitError(f"expected five window cuts, got {len(cuts)}")
    normalized = [int(v) for v in cuts]
    for i in range(1, len(normalized)):
        if normalized[i] <= normalized[i - 1]:
            normalized[i] = normalized[i - 1] + 1

    plan = SplitPlan(
        warmup=Window("warmup", normalized[0], normalized[1]),
        train=Window("train", normalized[1], normalized[2]),
        validation=Window("validation", normalized[2], normalized[3]),
        test=Window("test", normalized[3], normalized[4]),
        training_labels_as_of_ts_ms=normalized[2],
        evaluation_labels_as_of_ts_ms=normalized[4] + MATURITY_MS,
        # The labels QUERY already applied both as-of clocks server-side, so
        # the in-window fit cutoff above must not be applied a second time.
        # See SplitPlan.labels_pre_filtered.
        labels_pre_filtered=True,
    )
    plan.validate()
    return plan


def supervised_mask(
    ts_ms: npt.NDArray[np.int64],
    label_available_ts_ms: npt.NDArray[np.int64],
    as_of_ts_ms: int | None,
) -> npt.NDArray[np.bool_]:
    """Rows whose outcome was FULLY adjudicated by `as_of_ts_ms`.

    THE ONE DEFINITION. `stream_run._step` applies this rule to torch tensors
    and this function applies it to numpy, and `train/tabular.py` calls it so
    the reference model and the GNN cannot end up training on different rows.
    They must not: the entire claim is a paired comparison on identical data,
    and a tree quietly given a more generous label rule than the model is not
    a control, it is a different experiment.

    `as_of_ts_ms=None` keeps only the existence test -- the stream was filtered
    server-side and no client-side clock applies.

    Otherwise the test is `ts_ms + MATURITY_MS <= as_of_ts_ms`, NOT
    `label_available_ts_ms <= as_of_ts_ms`. The distinction is the whole
    correctness argument and it is easy to get backwards. Outcomes here arrive
    at two constants -- fraud at 30 days, legitimate at 120 -- so the weaker
    test admits every fraud and no legitimate row on any window between them,
    yielding a 100%-positive supervised set and a model that predicts fraud
    everywhere while the loss curve looks healthy. Requiring the full horizon
    costs the trailing `MATURITY_MS` of the window and keeps the surviving
    sample class-unbiased at every event time.
    """
    exists = label_available_ts_ms > 0
    if as_of_ts_ms is None:
        return exists
    return exists & ((ts_ms + MATURITY_MS) <= as_of_ts_ms)


def batch_boundaries(
    ts_ms: npt.NDArray[np.int64],
    batch_size: int,
    first_batch_size: int | None = None,
) -> npt.NDArray[np.int64]:
    """Batch end offsets that never split an equal-millisecond group.

    `ts_ms` must be non-decreasing. Returns the exclusive end index of each
    batch. A batch is at least `batch_size` long and is then extended to the end
    of whatever timestamp group it landed in, so two events sharing a
    millisecond are always scored against the same pre-batch memory.

    `first_batch_size` shortens only the FIRST batch, which shifts every
    subsequent boundary. That is the hook for TGL-style random chunk
    scheduling: see `StreamBatcher.reschedule`. It defaults to `batch_size`,
    i.e. the fixed grid.
    """
    n = int(ts_ms.size)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    if np.any(np.diff(ts_ms) < 0):
        raise SplitError(
            "ts_ms is not non-decreasing; the stream must be sorted by "
            "(event_ts_ms, transaction_id) before batching."
        )
    if batch_size < 1:
        raise SplitError(f"batch_size must be >= 1, got {batch_size}")

    ends: list[int] = []
    start = 0
    step = batch_size if first_batch_size is None else max(1, first_batch_size)
    while start < n:
        end = min(start + step, n)
        if end < n:
            # np.searchsorted on the 'right' side of the boundary value is the
            # index just past the last event sharing that millisecond.
            end = int(np.searchsorted(ts_ms, ts_ms[end - 1], side="right"))
        ends.append(end)
        start = end
        step = batch_size
    return np.asarray(ends, dtype=np.int64)


def assign_splits(
    ts_ms: npt.NDArray[np.int64], plan: SplitPlan
) -> dict[str, npt.NDArray[np.bool_]]:
    """One boolean mask per window. Rows outside every window are reported."""
    masks = {w.name: w.contains(ts_ms) for w in plan.windows()}
    covered = np.zeros_like(ts_ms, dtype=bool)
    for m in masks.values():
        covered |= m
    dropped = int((~covered).sum())
    if dropped:
        print(
            f"  note: {dropped:,} rows fall outside every window "
            f"(before warm-up or after the maturity horizon) and are excluded"
        )
    return masks
