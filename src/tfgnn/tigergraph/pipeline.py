"""Run the Stage-1 TigerGraph feature build, one snapshot per split.

WHAT THIS REPLACED
------------------
The previous pipeline called forty queries named ``*_train`` / ``*_val`` /
``*_test`` (``card_card_with_weights_train``, ``tg_wcc_card_weight_based_val``,
``stage1_base_audit``, ...). None of them exist. The GSQL was rewritten into
unsuffixed queries parameterised on ``(build_id, cutoff_event_seq)``, which
means the per-split separation moved out of the query names and into this
file: the same query is run once per snapshot with a different cutoff.

THE ORDER IS NOT NEGOTIABLE, AND FOUR STEPS ARE LOAD-BEARING
------------------------------------------------------------
Each of these is a documented silent failure, not a style preference.

``card_merchant_degree_stats`` IMMEDIATELY AFTER ``build_interaction_edges``.
    It is the only query that sets ``Card.seen`` and ``Merchant.seen``, and
    fourteen queries open with ``WHERE seen == TRUE``. Run any of them first
    and they complete, print zeros, leave every attribute at -1, and report
    success.

``stamp_same_as_provenance`` BETWEEN ``match_parties`` AND ``unify_parties``.
    ``resolved_at_event_seq`` defaults to 0 and ``unify_parties`` excludes any
    edge at 0. Skip the stamp and you get a full set of plausible-looking
    singletons with no error.

``assert_resolved_entity`` BEFORE ``resolved_entity_stats``.
    The stats query builds a SetAccum per entity, so it experiences a
    collapsed component as an out-of-memory rather than as a diagnosis.

``community_stats`` AFTER BOTH ``wcc_card`` AND ``wcc_merchant``.
    Those two create the Community vertices. Vertices INSERTed inside a query
    are not reliably visible to a later SELECT in the same query, which is
    why this is a separate pass rather than a block at the end of the WCC.

ONE min_weight, SHARED
----------------------
``wcc_card``, ``pagerank_card``, ``louvain_card`` and ``kcore_card`` all carry
a ``min_weight`` parameter and every one of their headers says it MUST equal
the others'. Different values mean ``c_size`` and ``pagerank`` describe
different graphs and no reader can tell. It is therefore a single config key,
``structure.min_weight``, read once and passed to all of them; there is no
way to set them apart.

DIMENSION EXPORT RUNS INSIDE THE BUILD LOOP
-------------------------------------------
One topology build exists in the graph at a time, so build N+1 opens with
``reset_build`` and destroys build N's features. The dimension tables are
therefore exported at the end of each build, not as a later stage. See
``tfgnn.tigergraph.export``.

GATES
-----
Every query names its own invariants in its output keys, and
``tfgnn.tigergraph.gates`` enforces them generically. A failing gate stops
the run, per ``assert_cardinality``'s header: ``Do not proceed to
build_interaction_edges with a failing count and plan to look at it later.``
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypedDict, cast

from pydantic import TypeAdapter

from common.config import load_raw_config, project_root
from tfgnn.tigergraph import gates as gate_module
from tfgnn.tigergraph.client import Client
from tfgnn.tigergraph.export import (
    EXPORT_PLAN_ADAPTER,
    ExportPlan,
    export_dimensions,
    prune_stale_builds,
    resolve as resolve_output,
)
from tfgnn.tigergraph.plan import (
    FOLD_SOURCES,
    Build,
    LoadFacts,
    build_plan,
    deduplicate,
    describe,
    load_facts,
    offline_plan,
)
from tfgnn.tigergraph.settings import Settings
from tfgnn.tuning_provenance import drift_notes


# ======================================================================
# configuration
# ======================================================================


class BuildSpec(TypedDict):
    build_id: str
    cutoff: str | int
    serves_splits: list[int]


class IdentityPlan(TypedDict):
    enabled: bool
    threshold: float
    pii_low_connections_limit: int
    pii_high_connections_limit: int
    birthdate_weight: float
    street_address_weight: float
    email_weight: float
    name_weight: float
    phone_weight: float
    identity_document_weight: float
    device_weight: float
    ip_weight: float
    num_of_source_batches: int
    max_member_count: int
    max_component_fraction: float
    drop_conflicts: bool


class TopologyPlan(TypedDict):
    interaction_batches: int


class ProjectionPlan(TypedDict):
    min_edge_weight: int
    max_merchant_degree: int
    max_card_degree: int
    min_interaction_txn_count: int
    num_of_source_batches: int
    density_top_k: int


class StructurePlan(TypedDict):
    # Shared by wcc_*, pagerank_*, louvain_* and kcore_*. See the module note.
    min_weight: float


class PagerankPlan(TypedDict):
    max_change: float
    maximum_iteration: int
    damping: float


class OptionalPlan(TypedDict):
    louvain: bool
    louvain_max_iteration: int
    kcore: bool
    kcore_max_core: int
    card_interval_max: bool
    card_interval_minutes: int
    card_interval_heap_capacity: int
    card_interval_batches: int


class PipelinePlan(TypedDict):
    builds: list[BuildSpec]
    identity: IdentityPlan
    topology: TopologyPlan
    projection: ProjectionPlan
    structure: StructurePlan
    pagerank: PagerankPlan
    optional: OptionalPlan
    enforce_gates: bool
    export_dimensions: bool
    merge_identical_cutoffs: bool
    # 1 keeps one training snapshot. >1 replaces any build serving only split 0
    # with that many forward-chaining snapshots, so every training row reads
    # features fitted strictly below its own fold instead of over a window
    # containing itself. See tfgnn.tigergraph.plan.Build for the measurement
    # that motivates it. Costs `train_folds - 1` builds and drops fold 0 as
    # warm-up.
    train_folds: int
    # Which authority places the fold boundaries: auto | causal_fold |
    # event_seq. See tfgnn.tigergraph.plan.fold_boundaries. Only read when
    # train_folds > 1.
    fold_source: str


PIPELINE_ADAPTER = TypeAdapter(PipelinePlan)


# ======================================================================
# call plan
# ======================================================================


@dataclass(frozen=True)
class QueryCall:
    name: str
    params: dict[str, object]
    phase: str
    build_id: str
    detached: bool = True
    # Extra keys that must be zero but are not named *_MUST_BE_ZERO in the
    # GSQL. reset_identity's verification pass is the only current user.
    expect_zero: tuple[str, ...] = field(default_factory=tuple)
    note: str = ""


def _identity_calls(plan: PipelinePlan, build: Build) -> list[QueryCall]:
    """The eight-step identity chain. Order is load-bearing; see the module note."""
    identity = plan["identity"]
    cutoff = build.cutoff_event_seq
    bid = build.build_id

    return [
        # Read-only. Tells you what the two degree caps should be on YOUR
        # data rather than the kit's 100 and 25000.
        QueryCall(
            "measure_pii_degrees",
            {
                "cutoff_event_seq": cutoff,
                "candidate_low_limit": identity["pii_low_connections_limit"],
                "candidate_high_limit": identity["pii_high_connections_limit"],
            },
            "identity",
            bid,
            detached=False,
            note="read degree_one_per_relation: a relation that is almost all "
            "degree 1 has a weight parameter that does nothing",
        ),
        QueryCall(
            "match_parties",
            {
                "cutoff_event_seq": cutoff,
                "birthdate_weight": identity["birthdate_weight"],
                "street_address_weight": identity["street_address_weight"],
                "email_weight": identity["email_weight"],
                "name_weight": identity["name_weight"],
                "phone_weight": identity["phone_weight"],
                "identity_document_weight": identity["identity_document_weight"],
                "device_weight": identity["device_weight"],
                "ip_weight": identity["ip_weight"],
                "num_of_source_batches": identity["num_of_source_batches"],
                "threshold": identity["threshold"],
                "pii_low_connections_limit": identity["pii_low_connections_limit"],
                "pii_high_connections_limit": identity["pii_high_connections_limit"],
            },
            "identity",
            bid,
        ),
        # MUST run between match_parties and unify_parties.
        QueryCall(
            "stamp_same_as_provenance",
            {
                "build_id": bid,
                "cutoff_event_seq": cutoff,
                "pii_high_connections_limit": identity["pii_high_connections_limit"],
            },
            "identity",
            bid,
        ),
        QueryCall(
            "unify_parties",
            {"build_id": bid, "cutoff_event_seq": cutoff, "print_results": False},
            "identity",
            bid,
        ),
        # Abort gate. MUST precede resolved_entity_stats.
        QueryCall(
            "assert_resolved_entity",
            {
                "cutoff_event_seq": cutoff,
                "max_member_count": identity["max_member_count"],
                "max_component_fraction": identity["max_component_fraction"],
            },
            "identity",
            bid,
            detached=False,
        ),
        QueryCall(
            "resolved_entity_stats",
            {"build_id": bid, "cutoff_event_seq": cutoff},
            "identity",
            bid,
        ),
        # The only reason the identity chain can reach a model.
        QueryCall(
            "stamp_resolved_entity_keys",
            {
                "build_id": bid,
                "cutoff_event_seq": cutoff,
                "drop_conflicts": identity["drop_conflicts"],
            },
            "identity",
            bid,
        ),
    ]


def build_calls(plan: PipelinePlan, build: Build) -> list[QueryCall]:
    """The whole call sequence for one snapshot."""
    cutoff = build.cutoff_event_seq
    bid = build.build_id
    projection = plan["projection"]
    structure = plan["structure"]
    pagerank = plan["pagerank"]
    optional = plan["optional"]
    min_weight = structure["min_weight"]

    calls: list[QueryCall] = [
        # ---- phase 1: clear derived state ----
        QueryCall("reset_build", {}, "reset", bid, detached=False),
        QueryCall(
            "reset_identity", {"dry_run": False}, "reset", bid, detached=False
        ),
        # Deletes commit at the end of a query, so reset_identity cannot
        # verify its own work. The second call is the only proof.
        QueryCall(
            "reset_identity",
            {"dry_run": True},
            "reset",
            bid,
            detached=False,
            expect_zero=(
                "same_as_edges",
                "resolved_entity_vertices",
                "parties_with_stale_re_id",
                "cards_with_stale_re_id",
                "merchants_with_stale_re_id",
            ),
            note="verification pass; every count must be 0",
        ),
    ]

    # ---- phase 2: entity resolution ----
    if plan["identity"]["enabled"]:
        calls.extend(_identity_calls(plan, build))
    else:
        print(
            "  identity disabled: Card.re_id and Merchant.re_id stay at -1, so "
            "every cre_* / mre_* column exports as NaN"
        )

    # ---- phase 3: topology. The degree stats set `seen`. ----
    calls.extend(
        [
            QueryCall(
                "build_interaction_edges",
                {
                    "build_id": bid,
                    "cutoff_event_seq": cutoff,
                    "num_of_source_batches": plan["topology"]["interaction_batches"],
                },
                "topology",
                bid,
            ),
            QueryCall(
                "card_merchant_degree_stats",
                {"build_id": bid},
                "topology",
                bid,
                note="the only query that sets Card.seen / Merchant.seen",
            ),
            # Geography onto the interaction edge. It writes only edges
            # build_interaction_edges created, which is what makes it
            # cutoff-correct while taking no cutoff of its own.
            QueryCall(
                "card_home_distance",
                {"build_id": bid, "cutoff_event_seq": cutoff},
                "topology",
                bid,
                note="fills home_distance_km. TAKES A CUTOFF NOW: cardholders "
                "relocate, so the home is the tenure live at this rank",
            ),
            # Read-only, and it can cancel the whole community stage.
            QueryCall(
                "projection_density_check",
                {"build_id": bid, "top_k": projection["density_top_k"]},
                "topology",
                bid,
                detached=False,
                note="set max_merchant_degree / max_card_degree from "
                "top_merchants_by_degree, not from a guess",
            ),
            # ---- phase 4: projections ----
            QueryCall(
                "card_card_with_weights",
                {
                    "build_id": bid,
                    "min_edge_weight": projection["min_edge_weight"],
                    "max_merchant_degree": projection["max_merchant_degree"],
                    "min_interaction_txn_count": projection[
                        "min_interaction_txn_count"
                    ],
                    "num_of_source_batches": projection["num_of_source_batches"],
                },
                "projection",
                bid,
            ),
            QueryCall(
                "merchant_merchant_with_weights",
                {
                    "build_id": bid,
                    "min_edge_weight": projection["min_edge_weight"],
                    "max_card_degree": projection["max_card_degree"],
                    "min_interaction_txn_count": projection[
                        "min_interaction_txn_count"
                    ],
                    "num_of_source_batches": projection["num_of_source_batches"],
                },
                "projection",
                bid,
            ),
            # Read-only, and it runs HERE because it is the only query that can
            # tell whether structure.min_weight still means what config.yaml
            # says it means. It used to be installed but never called, so
            # re-measuring after a regeneration was a manual step someone had to
            # remember -- the failure mode §0b TODO-3 was written about. probe_e
            # carries the CONFIGURED threshold so the attachment column has a
            # row for the value actually in force.
            QueryCall(
                "projection_weight_histogram",
                {"probe_e": min_weight},
                "projection",
                bid,
                detached=False,
                note="attachment and surviving edges at the configured "
                "min_weight; the stale-tuning check reads both",
            ),
            # ---- phase 5: community. community_stats needs both WCCs. ----
            QueryCall(
                "wcc_card",
                {"build_id": bid, "min_weight": min_weight, "print_results": False},
                "community",
                bid,
            ),
            QueryCall(
                "wcc_merchant",
                {"build_id": bid, "min_weight": min_weight, "print_results": False},
                "community",
                bid,
            ),
            QueryCall(
                "community_stats",
                {"build_id": bid, "cutoff_event_seq": cutoff},
                "community",
                bid,
            ),
            # ---- phase 6: centrality ----
            QueryCall(
                "pagerank_card",
                {
                    "build_id": bid,
                    "min_weight": min_weight,
                    "max_change": pagerank["max_change"],
                    "maximum_iteration": pagerank["maximum_iteration"],
                    "damping": pagerank["damping"],
                    "print_results": False,
                },
                "centrality",
                bid,
            ),
            QueryCall(
                "pagerank_merchant",
                {
                    "build_id": bid,
                    "min_weight": min_weight,
                    "max_change": pagerank["max_change"],
                    "maximum_iteration": pagerank["maximum_iteration"],
                    "damping": pagerank["damping"],
                    "print_results": False,
                },
                "centrality",
                bid,
            ),
        ]
    )

    if optional["louvain"]:
        for side in ("card", "merchant"):
            calls.append(
                QueryCall(
                    f"louvain_{side}",
                    {
                        "build_id": bid,
                        "min_weight": int(min_weight),
                        "max_iteration": optional["louvain_max_iteration"],
                    },
                    "community",
                    bid,
                )
            )
    if optional["kcore"]:
        for side in ("card", "merchant"):
            calls.append(
                QueryCall(
                    f"kcore_{side}",
                    {
                        "build_id": bid,
                        "min_weight": int(min_weight),
                        "max_core": optional["kcore_max_core"],
                    },
                    "structure",
                    bid,
                )
            )

    # ---- phase 6b: one-hop aggregates. NOT graph features. ----
    calls.extend(
        [
            QueryCall(
                "card_transaction_stats",
                {"build_id": bid, "cutoff_event_seq": cutoff},
                "aggregates",
                bid,
            ),
            QueryCall(
                "merchant_transaction_stats",
                {"build_id": bid, "cutoff_event_seq": cutoff},
                "aggregates",
                bid,
            ),
            QueryCall(
                "merchant_category_stats",
                {"build_id": bid, "cutoff_event_seq": cutoff},
                "aggregates",
                bid,
            ),
        ]
    )

    if optional["card_interval_max"]:
        calls.append(
            QueryCall(
                "card_interval_max",
                {
                    "build_id": bid,
                    "cutoff_event_seq": cutoff,
                    "interval_minutes": optional["card_interval_minutes"],
                    "heap_capacity": optional["card_interval_heap_capacity"],
                    "num_of_source_batches": optional["card_interval_batches"],
                },
                "aggregates",
                bid,
                note="the heaviest query in the repo; its own header "
                "recommends skipping it for a first Stage-1 number",
            )
        )

    return calls


# ======================================================================
# advisories: numbers whose headers say READ THIS, but which are not gates
# ======================================================================


def _scalar(value: object) -> float | None:
    """One numeric value out of a query result, or None if it is not one.

    Split out of ``_num`` because MapAccum outputs arrive as nested mappings,
    and their VALUES need the same coercion without a key to look up.
    """
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _num(record: Mapping[str, object], key: str) -> float | None:
    return _scalar(record.get(key))


def advise(
    query: str,
    record: Mapping[str, object],
    build: Build | None = None,
    min_weight: float | None = None,
) -> list[str]:
    """Surface the findings the query headers tell you to read first.

    ``min_weight`` is the CONFIGURED structure threshold. It is passed in rather
    than read from a module constant because the stale-tuning check has to score
    the threshold actually in use, not the one this file was written against.
    """
    notes: list[str] = []

    def value(key: str) -> float | None:
        return _num(record, key)

    if query == "match_parties":
        matched = value("parties_with_at_least_one_match")
        if matched is not None and matched == 0:
            notes.append(
                "parties_with_at_least_one_match is 0. Every Party becomes a "
                "singleton Resolved_Entity and every identity feature is a "
                "constant. That is an answer, not a failure: it says the "
                "identity branch does not earn its keep on this data."
            )
        # A WEIGHT WITH NO EVIDENCE BEHIND IT DOES NOTHING, whatever it is set
        # to, and match_parties' own comment says to cross-read these two maps
        # against measure_pii_degrees' degree_one_per_relation before tuning.
        #
        # This replaces a check on parties_with_multiple_email / _name / _phone,
        # which match_parties STOPPED PRINTING when the SumAccum<STRING> that
        # concatenated raw values was deleted. `value()` returned None for all
        # three, the guard never fired, and the advice it would have given named
        # an accumulator that no longer exists -- a check that is structurally
        # always silent, which is the failure pagerank_card's header is about.
        weights = record.get("weights_used")
        evidence = record.get("scored_relations")
        if isinstance(weights, Mapping) and isinstance(evidence, Mapping):
            scored = {
                str(name): _scalar(count)
                for name, count in cast(Mapping[object, object], evidence).items()
            }
            inert = sorted(
                str(name)
                for name, weight in cast(Mapping[object, object], weights).items()
                if (_scalar(weight) or 0.0) > 0.0
                and not (scored.get(str(name)) or 0.0)
            )
            if inert:
                notes.append(
                    f"{len(inert)} PII relation(s) carry a non-zero weight but "
                    f"contributed no evidence: {inert}. Those weights are inert "
                    "-- setting them higher changes nothing. Read "
                    "measure_pii_degrees' degree_one_per_relation: a relation "
                    "that is almost all degree 1 can never produce a match."
                )

    if query == "unify_parties":
        resolved = value("parties_resolved")
        singles = value("singleton_resolved_entities")
        if resolved and singles is not None and resolved == singles:
            notes.append(
                "every resolved entity is a singleton: no Same_As edge was in "
                "scope at this cutoff, so identity features are constant for "
                "this build"
            )
        largest = value("largest_component_size")
        if resolved and largest is not None and largest > 0.05 * resolved:
            notes.append(
                f"largest resolved entity holds {largest:,.0f} of "
                f"{resolved:,.0f} parties. Check assert_resolved_entity's "
                "worst_hub_per_relation before trusting identity features."
            )

    if query == "card_merchant_degree_stats":
        unseen = value("cards_unseen")
        if unseen is not None and unseen == 0:
            source = build.cutoff_source if build is not None else "the cutoff"
            notes.append(
                "cards_unseen is 0. On a cutoff that is not the end of the "
                "data this is the failure, not the success: it means "
                f"{source} did not bind."
            )

    if query in {"projection_density_check", "projection_weight_histogram"}:
        # The stale-tuning check. structure.min_weight and the Stage 2 fan-out
        # caps are hand-picked against a degree distribution these two queries
        # measure, and until now nothing compared the two: the provenance was a
        # docstring and the measurement was a number a human was supposed to
        # re-read. tuning_provenance holds the measured facts with a date, and
        # these notes say which constants no longer rest on a current one.
        observed: dict[str, float] = {}
        for key in ("hub_concentration_S", "max_merchant_reach_share",
                    "card_card_max_weight"):
            live = value(key)
            if live is not None:
                observed[key] = live
        # Attachment at the CONFIGURED threshold, not at whichever probe
        # happens to be nearest it. weight_histogram takes min_weight as a
        # probe for exactly this reason.
        attached = record.get("cards_with_degree_by_threshold")
        seen = value("cards_seen")
        if isinstance(attached, Mapping) and seen and min_weight is not None:
            bucket = cast(Mapping[object, object], attached)
            probe = f"{min_weight:g}"
            share = _num({str(k): v for k, v in bucket.items()}, probe)
            if share is not None:
                observed["cards_attached_share_at_min_weight"] = share / seen
        notes.extend(drift_notes(observed))

    if query == "projection_density_check":
        for side in ("card_card", "merchant_merchant"):
            hint = value(f"{side}_saturation_hint")
            if hint is not None and hint > 0.3:
                notes.append(
                    f"{side}_saturation_hint is {hint:.3f}. Above 0.3 the "
                    "projection may be near-complete, which would make c_size "
                    "a constant and the whole community family a global mean "
                    "on every row. Measure the real edge count before "
                    "committing to these columns."
                )
        candidates = value("card_card_candidate_pairs")
        if candidates is not None and candidates > 1e9:
            notes.append(
                f"card_card_candidate_pairs is {candidates:,.0f}. Do not run "
                "card_card_with_weights with max_merchant_degree unset."
            )

    if query in {"card_card_with_weights", "merchant_merchant_with_weights"}:
        key = (
            "card_card_edges_inserted"
            if query.startswith("card")
            else "merchant_merchant_edges_inserted"
        )
        inserted = value(key)
        if inserted is not None and inserted == 0:
            notes.append(
                f"{key} is 0. Every downstream structural feature will be a "
                "sentinel. Check the degree caps and min_interaction_txn_count."
            )

    if query in {"wcc_card", "wcc_merchant"}:
        members = value("cards_in_components") or value("merchants_in_components")
        largest = value("largest_component_size")
        if members and largest is not None and largest > 0.9 * members:
            notes.append(
                f"one component holds {largest:,.0f} of {members:,.0f} members. "
                "The projection saturated, c_size is effectively a constant, "
                "and a constant feature is a column of noise that absorbs "
                "regularisation budget. Raise structure.min_weight or "
                "projection.min_interaction_txn_count, or enable louvain."
            )
        isolated = value("cards_isolated_in_projection") or value(
            "merchants_isolated_in_projection"
        )
        if members and isolated is not None and isolated > members:
            notes.append(
                f"{isolated:,.0f} members are isolated in the projection "
                f"against {members:,.0f} in components. The degree caps are "
                "cutting deeper than intended."
            )

    if query in {"pagerank_card", "pagerank_merchant"}:
        ran = value("iterations_run")
        limit = value("iteration_limit")
        if ran is not None and limit is not None and ran >= limit:
            notes.append(
                f"PageRank did not converge ({ran:.0f} of {limit:.0f} "
                "iterations). Scores are whatever that iteration produced and "
                "are not comparable across builds. Raise "
                "pagerank.maximum_iteration or report it next to the metric."
            )

    if query in {"louvain_card", "louvain_merchant"}:
        modularity = value("modularity_Q")
        if modularity is not None and modularity < 0.3:
            notes.append(
                f"modularity Q = {modularity:.3f}. Below ~0.3 there is no real "
                "community structure to find and louvain_size is close to noise."
            )
        ran = value("iterations_run")
        limit = value("iteration_limit")
        if ran is not None and limit is not None and ran >= limit:
            notes.append("Louvain did not settle; the partition is not comparable")

    if query in {"kcore_card", "kcore_merchant"}:
        at_cap = value("vertices_at_cap")
        if at_cap is not None and at_cap > 0:
            notes.append(
                f"{at_cap:,.0f} vertices sit at max_core, so core_number is "
                "censored for them. Raise optional.kcore_max_core."
            )

    if query == "community_stats":
        empty = value("communities_with_no_txns_under_cutoff")
        if empty is not None and empty > 0:
            notes.append(
                f"{empty:,.0f} communities have no transactions under the "
                "cutoff. Expected: they keep -1 and export as NaN."
            )

    if query == "stamp_resolved_entity_keys":
        conflicting = value("cards_with_conflicting_re_id")
        if conflicting is not None and conflicting > 0:
            notes.append(
                f"{conflicting:,.0f} cards are held by parties resolved to "
                "different entities. With drop_conflicts false the lower re_id "
                "wins arbitrarily. If this number is large, set "
                "identity.drop_conflicts true so those rows export as NaN "
                "instead of a coin flip."
            )

    return notes


# ======================================================================
# runner
# ======================================================================


@dataclass
class Runner:
    client: Client
    plan: PipelinePlan
    export_plan: ExportPlan
    facts: LoadFacts
    output_root: Path
    records: list[dict[str, object]] = field(default_factory=list)
    manifest_path: Path = Path("artifacts/stage1/feature_pipeline_manifest.json")

    def write_manifest(self) -> None:
        path = self.manifest_path
        if not path.is_absolute():
            path = project_root() / path
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "graph": self.client.graphname,
            "total_transactions": self.facts.total_transactions,
            "split_rows": {str(k): v for k, v in sorted(self.facts.split_rows.items())},
            "split_frauds": {
                str(k): v for k, v in sorted(self.facts.split_frauds.items())
            },
            "split_first_event_seq": {
                str(k): v for k, v in sorted(self.facts.split_first_event_seq.items())
            },
            "records": self.records,
        }
        _ = path.write_text(
            json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8"
        )

    def run_call(self, index: int, call: QueryCall, build: Build | None) -> None:
        started = time.time()
        mode = "async" if call.detached else "sync "
        print(f"[{index:03d}] {mode} {call.phase:11s} {call.name}")
        if call.params:
            rendered = ", ".join(f"{k}={v}" for k, v in call.params.items())
            print(f"      params  {rendered}")
        if call.note:
            print(f"      note    {call.note}")

        try:
            if call.detached:
                result = self.client.run_installed_detached(call.name, call.params)
            else:
                result = self.client.run_installed_with_timeout(call.name, call.params)
        except Exception as exc:
            self.records.append(
                {
                    "index": index,
                    "build_id": call.build_id,
                    "phase": call.phase,
                    "query": call.name,
                    "params": call.params,
                    "elapsed_s": time.time() - started,
                    "status": "failed",
                    "error": repr(exc),
                }
            )
            self.write_manifest()
            raise

        record = gate_module.flatten(result)
        strict = self.plan["enforce_gates"]
        checked = gate_module.enforce(
            call.name,
            result,
            {"total_transactions": self.facts.total_transactions},
            strict=strict,
        )

        # Explicit zero expectations that the GSQL does not name as gates.
        explicit_failures: list[str] = []
        for key in call.expect_zero:
            observed = _num(record, key)
            if observed is None:
                explicit_failures.append(f"{key} is missing or non-numeric")
            elif observed != 0:
                explicit_failures.append(f"{key}={observed:,.0f}, expected 0")
        for message in explicit_failures:
            print(f"    check FAIL {message}")
        if explicit_failures and strict:
            raise gate_module.GateFailure(
                f"{call.name} failed its explicit checks:\n  "
                + "\n  ".join(explicit_failures)
            )

        for message in advise(
            call.name,
            record,
            build,
            min_weight=self.plan["structure"]["min_weight"],
        ):
            print(f"    ADVISORY {message}")

        self.records.append(
            {
                "index": index,
                "build_id": call.build_id,
                "phase": call.phase,
                "query": call.name,
                "params": call.params,
                "elapsed_s": time.time() - started,
                "status": "ok",
                "gates": [
                    {"key": g.key, "passed": g.passed, "detail": g.detail}
                    for g in checked
                ],
                "output": record,
            }
        )
        self.write_manifest()
        print(f"      done in {time.time() - started:,.1f}s")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Stage-1 TigerGraph feature build"
    )
    _ = parser.add_argument(
        "--list", action="store_true", dest="list_calls", help="print the plan and exit"
    )
    _ = parser.add_argument(
        "--offline",
        action="store_true",
        help=(
            "with --list, print the call order without connecting. Cutoffs show "
            "as their config tokens rather than resolved ranks, because the "
            "ranks come from derive_build_plan."
        ),
    )
    _ = parser.add_argument(
        "--skip-validate",
        action="store_true",
        help="skip assert_cardinality. Only after it has passed once on this load.",
    )
    _ = parser.add_argument(
        "--builds",
        default="",
        help="comma-separated build_ids to run; defaults to all",
    )
    _ = parser.add_argument(
        "--from-index", type=int, default=0, help="resume within the selected builds"
    )
    _ = parser.add_argument("--through-index", type=int)
    _ = parser.add_argument(
        "--no-export", action="store_true", help="skip the per-build dimension export"
    )
    _ = parser.add_argument(
        "--manifest", default="artifacts/stage1/feature_pipeline_manifest.json"
    )
    return parser.parse_args()


# The ordering constraints that are documented silent failures rather than
# preferences. Printed next to the call so the plan explains itself.
_WHY_HERE: dict[str, str] = {
    "assert_cardinality": "gate on the load; community_stats and "
    "merchant_category_stats depend on exactly-one-Card / one-Merchant",
    "reset_identity": "unconditional: a partial reset is how stale "
    "provenance stamps survive into the next build",
    "stamp_same_as_provenance": "<-- MUST be between match_parties and "
    "unify_parties, or every Same_As is silently discarded",
    "unify_parties": "collapses Same_As groups into Resolved_Entity",
    "assert_resolved_entity": "<-- MUST precede resolved_entity_stats, which "
    "meets a collapsed component as an OOM rather than a diagnosis",
    "stamp_resolved_entity_keys": "writes Card.re_id: the only path from the "
    "identity chain to a model",
    "build_interaction_edges": "the cutoff guard; both projections derive "
    "from this edge",
    "card_merchant_degree_stats": "<-- MUST be immediately after; the only "
    "query that sets seen, which 14 queries filter on",
    "card_home_distance": "the only geographic feature; writes onto the edge "
    "build_interaction_edges just created, so it must follow it",
    "projection_density_check": "read-only, and it can cancel the community "
    "stage; set the degree caps from its output",
    "projection_weight_histogram": "<-- MUST be after both projections, since "
    "it reads their weights; the only check that structure.min_weight still "
    "means what config.yaml says it means",
    "wcc_card": "creates the Community vertices",
    "wcc_merchant": "creates the Community vertices",
    "community_stats": "<-- MUST be after BOTH wcc queries; inserted "
    "vertices are not visible to a later SELECT in the same query",
}


def _print_plan(
    flat: Sequence[tuple[QueryCall, Build | None]],
    builds: Sequence[Build],
    plan: PipelinePlan,
    *,
    no_export: bool,
) -> None:
    """Print the call order, grouped by build and phase."""
    current_build = "\0"
    current_phase = "\0"

    for index, (call, build) in enumerate(flat):
        if call.build_id != current_build:
            current_build = call.build_id
            current_phase = "\0"
            if build is None:
                print("\n" + "=" * 78)
                print("ONCE PER LOAD")
                print("=" * 78)
            else:
                print("\n" + "=" * 78)
                print(
                    f"BUILD {build.build_id}   cutoff={build.cutoff_source}   "
                    f"serves split_id {list(build.serves_splits)}"
                )
                print("=" * 78)
        if call.phase != current_phase:
            current_phase = call.phase
            print(f"\n  -- {call.phase} --")

        mode = "async" if call.detached else "sync "
        reason = _WHY_HERE.get(call.name, "")
        print(f"  {index:03d} {mode} {call.name}")
        if reason:
            print(f"          {reason}")

    if builds and plan["export_dimensions"] and not no_export:
        print("\n  -- export (at the end of EACH build) --")
        print("      export_card_features, export_merchant_features,")
        print("      export_category_features, export_community_features,")
        print("      export_resolved_entity_features")
        print(
            "          <-- MUST run inside the build: the next build's "
            "reset_build\n              sets every attribute back to -1 and "
            "deletes the Communities"
        )

    print("\n" + "=" * 78)
    print(f"{len(flat)} queries across {len(builds)} build(s)")
    print("=" * 78)
    print(
        "\nAfter the build, in this order and outside it:\n"
        "  python -m tfgnn.tigergraph.export     export_transaction_rows, paged.\n"
        "                                        No build dependency: "
        "Payment_Transaction\n"
        "                                        is read-only after load.\n"
        "  python -m tfgnn.tigergraph.assemble   join the star schema in pandas\n"
        "  python -m baseline.train_xgboost      three arms"
    )


def _resolve_plan(client: Client, plan: PipelinePlan) -> tuple[LoadFacts, list[Build]]:
    print("reading the build plan from derive_build_plan (read-only)")
    facts = load_facts(client.run_installed_with_timeout("derive_build_plan", {}))
    builds = build_plan(
        cast(Sequence[Mapping[str, object]], plan["builds"]),
        facts,
        train_folds=plan["train_folds"],
        fold_source=plan["fold_source"],
    )
    if plan["merge_identical_cutoffs"]:
        builds = deduplicate(builds)
    print(describe(facts, builds))
    return facts, builds


def main() -> None:
    args = _parse_args()
    config = load_raw_config()
    if "stage1_pipeline" not in config:
        raise KeyError("config.yaml is missing the stage1_pipeline section")
    plan = PIPELINE_ADAPTER.validate_python(config["stage1_pipeline"])
    export_plan = EXPORT_PLAN_ADAPTER.validate_python(config["tigergraph_export"])

    if plan["fold_source"] not in FOLD_SOURCES:
        raise ValueError(
            f"stage1_pipeline.fold_source={plan['fold_source']!r} is not one of "
            f"{list(FOLD_SOURCES)}. A typo here would silently fall back to a "
            "different set of fold boundaries than the one asked for."
        )

    structure = plan["structure"]
    if plan["optional"]["louvain"] or plan["optional"]["kcore"]:
        if float(structure["min_weight"]) != int(structure["min_weight"]):
            raise ValueError(
                f"structure.min_weight={structure['min_weight']} is fractional, "
                "but louvain_* and kcore_* declare min_weight as INT while "
                "wcc_* and pagerank_* declare it FLOAT. A fractional value "
                "would give them different edge sets, so c_size, pagerank, "
                "louvain_size and core_number would describe different graphs. "
                "Use an integer or disable louvain and kcore."
            )

    offline = bool(args.offline)
    if offline and not args.list_calls:
        raise SystemExit("--offline only makes sense with --list")

    client: Client | None = None
    if offline:
        print(
            "OFFLINE: showing the call ORDER only. Cutoffs are config tokens, "
            "not resolved ranks -- those come from derive_build_plan."
        )
        if plan["merge_identical_cutoffs"]:
            print(
                "Every configured build is listed separately. At run time, "
                "builds whose cutoffs\nresolve to the SAME rank are merged "
                "into one pass, so the real run is usually\nshorter than this "
                "listing. Connect and drop --offline to see the merge.\n"
            )
            folds = plan["train_folds"]
            if folds > 1:
                # Fold boundaries are event_seq quantiles, and offline there is
                # no derive_build_plan to supply the ranks, so the expansion
                # CANNOT be shown here. Say so rather than print a build count
                # the real run will not match.
                print(
                    f"train_folds={folds}: the build serving split 0 will "
                    f"expand into {folds - 1} forward-chaining\nsnapshots at "
                    "run time, so the real run has MORE builds and more calls "
                    "than this\nlisting shows. The boundaries are event_seq "
                    "quantiles and need a connection to\nresolve. Fold 0 "
                    "becomes warm-up and is withheld from training.\n"
                )
        facts = LoadFacts(0, {}, {}, {}, {}, {}, {}, {})
        builds = offline_plan(cast(Sequence[Mapping[str, object]], plan["builds"]))
    else:
        settings = Settings()
        client = Client(settings)
        facts, builds = _resolve_plan(client, plan)

    selected_ids = {name.strip() for name in args.builds.split(",") if name.strip()}
    if selected_ids:
        unknown = selected_ids - {item.build_id for item in builds}
        if unknown:
            raise SystemExit(f"unknown build_ids: {sorted(unknown)}")
        builds = [item for item in builds if item.build_id in selected_ids]

    output_root = resolve_output(export_plan["output_dir"])

    # Prune build exports from a PREVIOUS plan before writing this one's.
    # assemble globs dimensions/ and cannot tell a leftover from a current
    # build, so a stale directory silently collides -- and it is only caught
    # after the whole feature build has run. Done here because the pipeline
    # owns dimensions/; the exports are moved to _stale/, not deleted.
    if plan["export_dimensions"] and not args.no_export:
        _ = prune_stale_builds(output_root, [item.build_id for item in builds])

    validate_calls: list[QueryCall] = []
    if not args.skip_validate:
        validate_calls.append(
            QueryCall(
                "assert_cardinality",
                {},
                "validate",
                "-",
                detached=False,
                note="run once per load. Any failing gate stops the pipeline.",
            )
        )

    # (call, owning build). The validate call belongs to no build, so its
    # slot is None; that is also what tells the loop below not to treat it as
    # the last call of a build and trigger an export.
    flat: list[tuple[QueryCall, Build | None]] = [
        (call, None) for call in validate_calls
    ]
    for item in builds:
        flat.extend((call, item) for call in build_calls(plan, item))

    if args.list_calls:
        _print_plan(flat, builds, plan, no_export=bool(args.no_export))
        return

    stop = args.through_index + 1 if args.through_index is not None else len(flat)
    if args.from_index < 0 or args.from_index >= len(flat):
        raise ValueError(f"--from-index must be between 0 and {len(flat) - 1}")

    if client is None:
        raise SystemExit("no connection: --offline is only valid with --list")

    runner = Runner(
        client=client,
        plan=plan,
        export_plan=export_plan,
        facts=facts,
        output_root=output_root,
        manifest_path=Path(args.manifest),
    )

    exported: set[str] = set()
    last_index = min(stop, len(flat)) - 1
    for index in range(args.from_index, min(stop, len(flat))):
        call, build = flat[index]
        runner.run_call(index, call, build)

        if build is None:
            continue

        # Export this build's dimension tables as soon as its last compute
        # call lands. The next build opens with reset_build, which sets every
        # build-scoped attribute back to -1 and deletes the Community
        # vertices, so there is no later chance to read them.
        is_last_for_build = (
            index == last_index or flat[index + 1][1] is not build
        )
        if (
            is_last_for_build
            and plan["export_dimensions"]
            and not args.no_export
            and build.build_id not in exported
        ):
            print(f"  exporting dimension tables for build {build.build_id}")
            counts = export_dimensions(client, build, output_root, export_plan)
            exported.add(build.build_id)
            runner.records.append(
                {
                    "index": index,
                    "build_id": build.build_id,
                    "phase": "export",
                    "query": "export_dimensions",
                    "status": "ok",
                    "output": counts,
                }
            )
            runner.write_manifest()

    print(f"\ncompleted {min(stop, len(flat)) - args.from_index} calls")
    print(f"manifest: {runner.manifest_path}")
    if exported:
        print(f"dimension tables exported for: {', '.join(sorted(exported))}")
        print(
            "next: python -m tfgnn.tigergraph.export   (fact table)\n"
            "then: python -m tfgnn.tigergraph.assemble (join into the matrix)"
        )


if __name__ == "__main__":
    main()
