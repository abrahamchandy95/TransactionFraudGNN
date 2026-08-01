"""What the hand-tuned constants were tuned AGAINST, as data rather than prose.

THE PROBLEM THIS SOLVES
-----------------------
Two of the most consequential numbers in the repo are hand-picked against a
measured degree distribution:

    stage1_pipeline.structure.min_weight = 10
        config.yaml records the histogram it was chosen from: weights 1..39,
        mean 3.26, and 10 keeping 91.8% of cards attached while removing 69x
        the edges.

    every ``Merchant ->`` fan-out cap in tfgnn.stage2.fanout = 8
        chosen because one merchant reaches 49.0% of all cards and
        S = sum over merchants of (reach share)^2 = 2.72.

Both provenances lived only in comments, so NOTHING COULD TELL THAT THE GRAPH
HAD MOVED OUT FROM UNDER THEM. Merchant churn in a regenerated load is expected
to take S to about 0.10 -- a 27x change -- at which point min_weight = 10 is
likely far too aggressive on a sparser projection and the fan-out caps are
needlessly tight. The failure is silent in both directions: too tight and the
sampler starves, too loose and a batch becomes most of the graph.

WHAT THIS MODULE IS AND IS NOT
------------------------------
It is a record of MEASURED FACTS with a date on them, plus the tolerance
outside which those facts no longer support the constants. It does NOT tune
anything and it does not re-derive the constants: picking min_weight is a
judgement about what the projection should mean, and this cannot make it.

``projection_density_check`` now reports ``hub_concentration_S`` and
``max_merchant_reach_share``, and ``projection_weight_histogram`` reports the
attachment share at the CONFIGURED threshold. The pipeline compares those live
numbers against the record below and says, in the run output, which constants
no longer rest on a current measurement. That is the whole mechanism: it
converts "remember to re-measure" into something the run says out loud.

WHEN YOU RE-TUNE, EDIT THIS FILE IN THE SAME COMMIT. A stale record is worse
than none, because it reads as a passing check.

BIPARTITE MODE (graph_features.source: bipartite)
-------------------------------------------------
``cards_attached_share_at_min_weight`` and ``card_card_max_weight`` describe
the MATERIALIZED projection and die with it after the A/B. Their bipartite
analogs -- ``cards_attached_share_at_min_txn_count`` and
``interaction_max_txn_count``, reported by ``interaction_strength_histogram``
-- have NO Observation yet, on this module's own rule: record measured facts
only. Read both off the run rather than recomputing them: the pipeline prints
them and records them under ``tuning_inputs`` on the
``interaction_strength_histogram`` record in the feature-pipeline manifest,
the attachment share already divided by ``cards_seen`` at the CONFIGURED
threshold. The Observations get added in the same commit that reads the
histogram on the regenerated load and picks ``structure.min_txn_count``. Until
then ``drift_notes`` ignores them, which is silence-by-design, not a wired-up
check.

``hub_concentration_S`` and ``max_merchant_reach_share`` survive both modes
unchanged: projection_density_check still produces them and the Stage-2
fan-out caps still depend on them.
"""

from __future__ import annotations

from dataclasses import dataclass


#: The load every number below was measured on.
MEASURED_ON = "2026-07-30"

#: Graph the measurements come from: schema r3, 27,019,580 transactions.
MEASURED_TRANSACTIONS = 27_019_580

#: Which build the structural numbers were read off. It matters: a build's
#: cutoff decides how much of the graph exists, so S and the reach share are
#: properties of (load, cutoff), not of the load alone. b_test is the widest
#: Stage-1 build, so these are the largest values the pipeline sees.
MEASURED_BUILD = "b_test"


@dataclass(frozen=True, slots=True)
class Observation:
    """One measured quantity, and how far it may move before it stops holding.

    ``tolerance`` is a RELATIVE band, so 0.5 means "within a factor of 1.5
    either way". It is deliberately wide: the point is to catch a regenerated
    dataset that changed the graph's shape, not to flag ordinary noise between
    two builds of the same load.
    """

    key: str
    value: float
    tolerance: float
    depends_on: str
    note: str

    def drifted(self, observed: float) -> bool:
        if self.value == 0.0:
            return observed != 0.0
        return abs(observed - self.value) > self.tolerance * abs(self.value)

    def describe(self, observed: float) -> str:
        return (
            f"{self.key} is {observed:,.4g}, but {self.depends_on} was tuned "
            f"against {self.value:,.4g} (measured {MEASURED_ON}). {self.note}"
        )


#: Keyed by the PRINT key the producing query reports, so the pipeline can look
#: an observation up by the name it already has in hand.
OBSERVATIONS: dict[str, Observation] = {
    # MEASURED 2026-07-30 by running projection_density_check on b_test, not
    # copied from the fanout docstring. The docstring's 2.72 and 49.0% came from
    # an 8M-TRANSACTION SUBSAMPLE; the full 27M b_test build gives 3.507 and
    # 51.5%. Both were inside the tolerance band, so nothing fired -- which is
    # exactly why the record has to hold the real numbers. A band wide enough to
    # absorb a stale value is a band that also absorbs a real change of the same
    # size. fanout.py's docstring keeps the 8M figures with their provenance,
    # because that is what those caps were actually chosen against.
    "hub_concentration_S": Observation(
        key="hub_concentration_S",
        value=3.507,
        tolerance=0.5,
        depends_on="the Stage 2 fan-out caps in tfgnn/stage2/fanout.py",
        note=(
            "Every `Merchant ->` direction is capped at 8 because one merchant "
            "reaches over half of all cards. A much SMALLER S means the caps are "
            "needlessly tight and HUB_WARN_ABOVE=16 will refuse to raise them "
            "without strict=False; a LARGER one means a batch is bigger than "
            "the caps were sized for. Re-read the fanout docstring before "
            "trusting worst_case_nodes. NOTE that S tracks "
            "card_card_saturation_hint closely -- 3.5069 vs 3.5054 on b_test, "
            "0.04% apart -- because sum(deg^2)/n^2 and sum(deg(deg-1))/n(n-1) "
            "converge once degrees are large. They are not independent "
            "evidence; S is reported because it is the quantity the fan-out "
            "caps were named against."
        ),
    ),
    "max_merchant_reach_share": Observation(
        key="max_merchant_reach_share",
        value=0.5153,
        tolerance=0.5,
        depends_on="the Stage 2 hub fan-out caps and projection.max_merchant_degree",
        note=(
            "This is the single number the asymmetric caps exist for: on b_test "
            "one merchant touches 7,448 of 14,453 seen cards. It is also what "
            "makes the uncapped two-hop expansion reach half the graph from one "
            "seed."
        ),
    ),
    # MEASURED 2026-07-30: projection_weight_histogram on b_test attaches 13,262
    # of 14,453 seen cards at threshold 10. Confirms config.yaml's recorded
    # 91.8% to three figures, and its whole surviving-edge table exactly
    # (73,275,959 / 12,533,787 / 1,340,618 / 15,181 at 2 / 6 / 10 / 20).
    "cards_attached_share_at_min_weight": Observation(
        key="cards_attached_share_at_min_weight",
        value=0.9176,
        tolerance=0.1,
        depends_on="stage1_pipeline.structure.min_weight",
        note=(
            "min_weight=10 was chosen to remove 69x the edges while keeping "
            "91.8% of cards attached. A threshold that isolates most cards "
            "leaves them exporting c_size as NaN, which is not an improvement "
            "over a constant -- see weight_histogram's header. Read the "
            "surviving-edge and attachment columns together and re-pick."
        ),
    ),
    "card_card_max_weight": Observation(
        key="card_card_max_weight",
        value=39.0,
        tolerance=0.5,
        depends_on="stage1_pipeline.structure.min_weight",
        note=(
            "The weight range bounds what any threshold can do: at max 39 "
            "there was no room above 20, which is why no threshold could "
            "fragment the projection without isolating 57% of cards."
        ),
    ),
}


def drift_notes(observed: dict[str, float]) -> list[str]:
    """One note per constant that no longer rests on a current measurement.

    Only keys present in ``observed`` are checked, so a query that did not run
    contributes nothing rather than a false alarm.
    """
    notes: list[str] = []
    for key, value in observed.items():
        record = OBSERVATIONS.get(key)
        if record is not None and record.drifted(value):
            notes.append(record.describe(value))
    return notes
