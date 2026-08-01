"""Per-relation, per-hop neighbor caps for the Stage 2 sampler.

Same shape as MulePatternLearner's ``NeighborFanout``: a small typed validated
parameter object, one source of truth, with the backend-specific spelling
confined to a converter method. Differences here are forced by measurement, not
taste.

======================================================================
*** THE CAPS ARE A CORRECTNESS REQUIREMENT, NOT A TUNING KNOB ***
======================================================================
Measured on 8M transactions of this dataset:

    merchant  #1 reaches  6,359 of 12,975 cards = 49.0%
    merchant  #2          4,838                 = 37.3%
    merchant #10          3,350                 = 25.8%
    sum over merchants of (reach share)^2 = 2.72

So an UNCAPPED expansion from a single seed reaches, in two hops:
    Card -> ~25 merchants -> up to half of every card in the graph
and from a hub merchant's transaction side it is worse still, because a
merchant with 49% reach has on the order of a million incident
Card_Merchant_Transaction edges (27,019,580 edges over 639 merchants, heavily
skewed).

A "batch" without caps is therefore most of the graph, and no amount of freeing
memory afterwards helps: the peak allocation is the problem. This holds under
every backend, GPU-resident or not.

======================================================================
THE CAPS ARE ASYMMETRIC BY DIRECTION, AND THAT IS THE POINT
======================================================================
Fanout must be set per DIRECTED triple, not per relation, because the two
directions have wildly different degree distributions:

    Card -> Merchant          bounded by ~25 distinct merchants per card
    Merchant -> Card          up to 6,359 cards for the hub
    Card -> Payment_Transaction   ~1,881 transactions per card
    Merchant -> Payment_Transaction   up to ~1M for the hub

A single scalar fanout applied to a relation would either starve the
card-side expansion or explode the merchant-side one. The defaults below are
tight on every ``Merchant ->`` and ``Payment_Transaction ->`` direction for
exactly this reason.

Hop 2 counts are smaller than hop 1 throughout -- standard decreasing fanout,
and load-bearing here: the product of the two is what bounds the batch.

======================================================================
THE MEASUREMENT IS NOW CHECKABLE, NOT JUST QUOTED
======================================================================
The two numbers above -- 49.0% reach and S = 2.72 -- are recorded in
``tfgnn.tuning_provenance`` with the date they were measured and the band
outside which they stop supporting these caps. ``projection_density_check``
reports both as ``max_merchant_reach_share`` and ``hub_concentration_S``, and
the Stage 1 pipeline compares the live values against that record and says
which constants have gone stale.

Merchant churn is PREDICTED to take S to about 0.10. At that point these caps
are needlessly tight rather than wrong, and ``HUB_WARN_ABOVE`` will refuse to
raise them without ``strict=False`` -- which is the correct default, because the
alternative failure is an out-of-memory kill minutes into a run. Re-measure
before raising anything; do not carry these numbers across a regeneration.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from tfgnn.stage2.schema_spec import EdgeTriple, message_passing_specs, pyg_metadata
from tfgnn.tuning_provenance import MEASURED_ON, OBSERVATIONS


class FanoutError(ValueError):
    pass


# Measured-degree-aware defaults, per (triple, hop). Read the module docstring
# before raising any ``Merchant ->`` or ``Payment_Transaction ->`` value.
_DEFAULTS: dict[str, tuple[int, int]] = {
    # ---- the target relation and its reverse ----
    # Card -> Merchant is naturally narrow (~25 distinct merchants per card).
    "Card_Merchant_Transaction": (20, 10),
    # Merchant -> Card is the HUB DIRECTION. 8 is deliberate: the hub has
    # ~6,359 distinct cards and ~1M incident edges, so this is the single most
    # important number in the file.
    "Merchant_Transaction_From_Card": (8, 4),
    # ---- transaction-as-vertex path ----
    # A card has ~1,881 transactions; sample a recent window, not all of them.
    "Card_Send_Transaction": (25, 10),
    # A transaction has exactly ONE card, so anything >1 is wasted work. The
    # exactly-one invariant is assert_cardinality's, not ours, but the cap
    # costs nothing if it ever breaks.
    "Transaction_From_Card": (1, 1),
    # A transaction has exactly ONE merchant. Same reasoning.
    "Transaction_To_Merchant": (1, 1),
    # HUB DIRECTION: a hub merchant has ~1M transactions.
    "Merchant_Received_Transaction": (8, 4),
    # ---- deduplicated pair relation ----
    # This single name-keyed entry applies to BOTH orientations of the
    # undirected edge -- an undirected relation has no reverse_name to key an
    # asymmetric cap on. The Card -> Merchant orientation is naturally narrow
    # (~25 distinct merchants per card); the Merchant -> Card orientation is a
    # HUB (the hub merchant has 7,448 distinct interacting cards), so it is
    # overridden per TRIPLE in _TRIPLE_DEFAULTS below, exactly as tight as the
    # other Merchant -> directions. This value therefore governs only the
    # card-side orientation.
    "Has_Interaction_With_Merchant": (20, 10),
    # ---- ownership / category: narrow by construction ----
    # A party holds ~1.8 cards; a card belongs to exactly one party.
    "Party_Has_Card": (5, 3),
    "Card_Belongs_To_Party": (1, 1),
    "Party_Is_Merchant": (5, 3),
    "Merchant_Owned_By_Party": (1, 1),
    # 10 categories total, and a merchant has one. The CATEGORY -> MERCHANT
    # direction is a hub by construction: 639 merchants over 10 categories is
    # ~64 merchants per category, and category nodes carry almost no
    # information, so keep it tiny.
    "Merchant_Assigned": (4, 2),
    # ---- derived co-use relations (Party-Party via a shared Device/IP) ----
    # The ring signal. Upstream clamps rings at 150 members joining the
    # shared endpoint with p=0.70 (device) / 0.60 (IP), so a party's co-user
    # degree tops out around ~105 and is usually far smaller; 10 samples a
    # ring without letting one own the batch. The export additionally
    # excludes endpoints shared by 1000+ parties as pathological hubs.
    "Party_Shares_Device": (10, 5),
    "Party_Shares_IP": (10, 5),
}

#: Per-TRIPLE overrides for orientations a name-keyed entry cannot express.
#: The only current case: the undirected pair relation's hub orientation.
#: (8, 4) matches every other ``Merchant ->`` direction; the measured basis is
#: the same hub (7,448 distinct interacting cards on the archived b_test, and
#: worse after regeneration).
_TRIPLE_DEFAULTS: dict[EdgeTriple, tuple[int, int]] = {
    ("Merchant", "Has_Interaction_With_Merchant", "Card"): (8, 4),
}

#: Directions where the DESTINATION side is a measured hub. Raising a cap on
#: any of these is the fastest way to turn a batch into the whole graph, so
#: ``validate`` treats them specially.
HUB_DIRECTIONS: frozenset[str] = frozenset(
    {
        "Merchant_Transaction_From_Card",
        "Merchant_Received_Transaction",
        "Merchant_Assigned",
    }
)

#: Hub orientations that share a name with a non-hub orientation and can only
#: be identified by the full triple. ``validate`` checks these against the
#: EFFECTIVE cap (per_triple override, else the name-keyed entry) -- which is
#: exactly the check that was missing while this orientation rode the shared
#: (20, 10) unguarded.
HUB_TRIPLES: frozenset[EdgeTriple] = frozenset(
    {
        ("Merchant", "Has_Interaction_With_Merchant", "Card"),
    }
)

#: Above this, a hub direction is almost certainly a mistake. Not a hard cap --
#: `strict=False` lets a deliberate experiment through -- but the default path
#: refuses, because the failure mode is an out-of-memory kill several minutes
#: into a run rather than an error at setup.
HUB_WARN_ABOVE = 16


@dataclass(frozen=True, slots=True)
class NeighborFanout:
    """Per-triple, per-hop neighbor counts.

    ``per_relation`` maps a RELATION NAME to ``(hop1, hop2)``. Keying on the
    name rather than the full triple keeps the literal readable; ``as_pyg()``
    expands it to the ``dict[EdgeType, list[int]]`` PyG wants, which needs the
    triple.

    ``hops`` is fixed at 2. A third hop from a hub reaches essentially every
    node no matter how tight the caps are, so the depth is a structural
    decision about this dataset, not a hyperparameter to sweep.
    """

    per_relation: dict[str, tuple[int, int]] = field(
        default_factory=lambda: dict(_DEFAULTS)
    )
    # Overrides keyed by FULL TRIPLE, for orientations the name cannot
    # distinguish (an undirected relation's two directions share one name).
    per_triple: dict[EdgeTriple, tuple[int, int]] = field(
        default_factory=lambda: dict(_TRIPLE_DEFAULTS)
    )
    hops: int = 2
    strict: bool = True

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        known = {item.name for item in message_passing_specs()}
        # Every reverse name is also a valid key, since fanout is per DIRECTION.
        for item in message_passing_specs():
            if item.reverse_name is not None:
                known.add(item.reverse_name)

        unknown = sorted(set(self.per_relation) - known)
        if unknown:
            raise FanoutError(
                f"fanout given for relations that are not in the "
                f"message-passing set: {unknown}. Known: {sorted(known)}"
            )

        _, triples = pyg_metadata()
        missing = sorted(
            {name for _, name, _ in triples} - set(self.per_relation)
        )
        if missing:
            raise FanoutError(
                f"no fanout for {missing}. An unset relation would be sampled "
                "with NO cap, which on this dataset means the batch is most of "
                "the graph -- see the module docstring."
            )

        _, triples = pyg_metadata()
        unknown_triples = sorted(
            str(t) for t in set(self.per_triple) - set(triples)
        )
        if unknown_triples:
            raise FanoutError(
                f"per_triple fanout given for triples that are not in the "
                f"message-passing metadata: {unknown_triples}"
            )

        shaped: list[tuple[str, tuple[int, int]]] = [
            *sorted(self.per_relation.items()),
            *sorted((str(t), c) for t, c in self.per_triple.items()),
        ]
        for name, counts in shaped:
            if len(counts) != self.hops:
                raise FanoutError(
                    f"{name}: expected {self.hops} hop counts, got {len(counts)}"
                )
            for hop, value in enumerate(counts, start=1):
                if isinstance(value, bool) or value < 1:
                    raise FanoutError(
                        f"{name} hop {hop}: fanout must be an int >= 1, got "
                        f"{value!r}"
                    )
            if counts[1] > counts[0]:
                raise FanoutError(
                    f"{name}: hop-2 fanout {counts[1]} exceeds hop-1 "
                    f"{counts[0]}. Increasing fanout with depth multiplies the "
                    "batch instead of bounding it."
                )

        for name, counts in sorted(self.per_relation.items()):
            if self.strict and name in HUB_DIRECTIONS and counts[0] > HUB_WARN_ABOVE:
                raise FanoutError(
                    f"{name} hop-1 fanout is {counts[0]}, above "
                    f"{HUB_WARN_ABOVE}. This direction points AT a measured hub "
                    "(one merchant reaches 49% of all cards), so the batch "
                    "grows with it. Pass strict=False if this is deliberate."
                )

        # Hub orientations that share a NAME with a non-hub orientation are
        # checked on their EFFECTIVE cap: the per-triple override if present,
        # else the shared name-keyed entry. Without this, the hub orientation
        # of an undirected relation rides whatever the narrow side was given.
        for triple in sorted(HUB_TRIPLES):
            effective = self.per_triple.get(
                triple, self.per_relation.get(triple[1], (0, 0))
            )
            if self.strict and effective[0] > HUB_WARN_ABOVE:
                raise FanoutError(
                    f"{triple} hop-1 fanout is {effective[0]}, above "
                    f"{HUB_WARN_ABOVE}. This orientation points AT a measured "
                    "hub and shares its relation name with the narrow "
                    "orientation, so cap it via per_triple. Pass strict=False "
                    "if this is deliberate."
                )

    def as_pyg(self) -> dict[EdgeTriple, list[int]]:
        """The ``num_neighbors`` mapping PyG's loaders and samplers expect.

        Per-triple overrides win over the name-keyed entry, which is what lets
        an undirected relation's two orientations carry asymmetric caps.
        """
        _, triples = pyg_metadata()
        out: dict[EdgeTriple, list[int]] = {}
        for triple in triples:
            counts = self.per_triple.get(triple, self.per_relation[triple[1]])
            out[triple] = list(counts)
        return out

    def worst_case_nodes(self, seeds: int) -> int:
        """Upper bound on nodes touched by one batch. Print this before running.

        Deliberately pessimistic: it assumes every relation expands fully at
        every hop, which no real batch does. The point is that even the
        pessimistic bound must fit in memory -- if it does not, the run is one
        unlucky batch away from an out-of-memory kill, and finding that out at
        setup is much cheaper than finding it out 20 minutes in.

        Sums over TRIPLES (via as_pyg), not over name-keyed entries: a
        name-keyed sum counted an undirected relation once when it expands in
        both orientations, which made the bound optimistic -- the wrong
        direction for a bound to be wrong in.
        """
        caps = self.as_pyg()
        total = seeds
        frontier = seeds
        for hop in range(self.hops):
            per_seed = sum(counts[hop] for counts in caps.values())
            frontier = frontier * per_seed
            total += frontier
        return total


def describe(fanout: NeighborFanout, seeds: int = 1024) -> str:
    lines = [
        f"fanout: {fanout.hops} hops, "
        f"{len(fanout.per_relation)} directed relations",
    ]
    for name, counts in sorted(fanout.per_relation.items()):
        hub = "  <-- HUB DIRECTION" if name in HUB_DIRECTIONS else ""
        lines.append(f"  {name:<32s} hop1={counts[0]:>3d} hop2={counts[1]:>3d}{hub}")
    for triple, counts in sorted(fanout.per_triple.items()):
        hub = "  <-- HUB DIRECTION" if triple in HUB_TRIPLES else ""
        label = f"{triple[0]}->{triple[1]}->{triple[2]}"
        lines.append(
            f"  {label:<32s} hop1={counts[0]:>3d} hop2={counts[1]:>3d}"
            f"{hub}  (per-triple override)"
        )
    lines.append(
        f"  worst-case nodes for {seeds:,} seeds: "
        f"{fanout.worst_case_nodes(seeds):,} (pessimistic bound)"
    )
    # The bound above is only meaningful against the degree distribution the
    # caps were sized for, so print that distribution next to it rather than
    # leaving a reader to find it in a docstring.
    hub_s = OBSERVATIONS["hub_concentration_S"]
    reach = OBSERVATIONS["max_merchant_reach_share"]
    lines.append(
        f"  tuned against hub_concentration_S={hub_s.value:.2f} and "
        f"max_merchant_reach_share={reach.value:.3f}, measured {MEASURED_ON}."
    )
    lines.append(
        "  projection_density_check reports both per build; the Stage 1 "
        "pipeline flags drift."
    )
    return "\n".join(lines)
