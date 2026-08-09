"""Prove that a server-side bootstrap reproduces `bootstrap_remote`, or refuse it.

WHY THIS FILE EXISTS
--------------------
`fast_bootstrap` moves the pre-pass into GSQL: the entity index comes from the
node pages, the split cuts from five point lookups, and the encoder from
aggregate queries. It replaces ~10 hours of REST transport with minutes. It was
also written against an instance nobody could reach, so not one line of its GSQL
has ever executed. Adopting it on the strength of "it looks right" would put an
unexecuted aggregation between the corpus and every number this project reports.

So the flag is not the deliverable; THIS is. It runs both implementations
against the same live window and diffs all three products field by field. Until
this prints AGREE on the window a result was produced from, the fast path is a
hypothesis.

WHAT "AGREE" HAS TO MEAN
------------------------
Not "the numbers look close". The only question that matters is whether the two
paths hand the trainer the same input, and that decomposes into exactly three
claims:

  1. the same feature matrix for the same rows -- same width, same column
     ORDER, same values;
  2. the same four windows and two clocks, so the same rows are train/val/test;
  3. an entity index that maps every entity the stream will actually reference.

Equal statistics do NOT imply claim 1. Two encoders can hold identical means and
identical vocabularies and still emit columns in a different order, which
produces a differently-encoded matrix that no summary statistic distinguishes
and no exception reports. That is why the transform comparison on real rows is
the authority here and the per-statistic comparison is corroboration.

TOLERANCES, AND WHY EACH ONE IS WHAT IT IS
------------------------------------------
Exact equality, no tolerance at all, for everything discrete: row counts, split
timestamps, dense entity ids, vocabulary codes, dropped-column sets, PLE edge
COUNTS, output width, and the output column-name sequence. These are integers,
strings and orderings. A tolerance on them would only ever hide a bug.

Floats get a two-band rule:

  * `RTOL_NOISE = 1e-9` -- below this, the difference is float64 reassociation
    and nothing else. `EncoderFitter` merges Welford moments chunk by chunk; a
    `SumAccum<DOUBLE>` sums in whatever order the segments finish. Over ~10M
    train rows, naive-summation error is bounded by n*eps ~ 2e-9 and is
    typically sqrt(n)*eps ~ 7e-13. Agreement to 1e-9 is agreement to the limit
    of what double precision can promise about the same computation.

  * `RTOL_MATERIAL = 1e-6` -- above this, the difference can reach the model.
    `Encoder.transform` casts to float32 (eps ~ 1.19e-7), so a relative
    perturbation below ~1e-7 in a mean or a std usually lands on the same
    float32 bits. 1e-6 is roughly ten float32 ulps: the first magnitude at
    which a statistic difference is reliably observable in the tensor.

  Between the two bands the difference is reported as DRIFT and is not fatal on
  its own -- the transform comparison decides, because it measures the thing
  the bands are a proxy for.

  * `FEATURE_ATOL = 1e-5` on transform output. Model inputs are float32
    z-scores of order 1; a first-layer weight is order 0.1, so a 1e-5 input
    perturbation moves a pre-activation by ~1e-6, three orders below the
    run-to-run nondeterminism of the training itself. One-hot and `_present`
    columns are exempt: they carry exactly 0.0 or 1.0, both exactly
    representable, so they are compared BITWISE. A one-hot that differs at all
    is a vocabulary difference wearing a rounding costume.

THE ONE PRODUCT WHERE DISAGREEMENT MAY BE LEGITIMATE
----------------------------------------------------
`ple_edges`. The reference computes `amount` quantiles from a seeded reservoir
of at most 250,000 rows. A server-side implementation may compute them from the
full train population -- which is *better*, and therefore *different*. With
250k samples the 0.1% edge rests on ~250 observations, so the reference's own
edges carry several percent of sampling noise; demanding that the server
reproduce them to 1e-9 would be demanding that it reproduce noise.

`--ple-mode strict` (the default) requires bitwise-equal edges, i.e. the fast
path deliberately reproduces the reservoir. `--ple-mode tolerant` accepts a
different grid and says so loudly in the verdict, because under that mode the
two paths genuinely produce different feature matrices and somebody has to own
that. Edge COUNT and edge ORDERING stay exact in both modes -- the count sets
`Encoder.width()`.

Tolerant mode does not test whether the PLE features moved; it tests whether
they moved for many ROWS. Two honest estimates of the same quantile can differ
in value by more than a dense tail bin is wide, which flips a straddling row's
feature by the full 1.0 -- so a per-value tolerance on the PLE block is not a
statement about anything. What is bounded is RANK: the share of the population
lying between the two estimates is the estimator's error, which is small. So
tolerant mode measures the fraction of sampled rows that cross a moved edge and
fails above `PLE_RANK_DRIFT_MAX`. Its resolution is 1/`--sample-rows`, which is
why the default sample is 64 rather than a handful.

WHAT THIS CANNOT PROVE
----------------------
The statistic comparison covers every row in the window, because a statistic is
a function of all of them. The transform comparison covers only the sampled
rows, so it proves layout and application rather than luck. To keep that honest
the report prints the sample's COVERAGE -- whether it exercised an unseen
category, a sentinel-absent reading, and the tails of `amount` -- and a verdict
reached without exercising a path says so.
"""

import argparse
from dataclasses import dataclass
import importlib
import json
import math
from pathlib import Path
import time
from typing import Any, Callable

import numpy as np
import pyarrow as pa

from tfgnn import contract
from tfgnn.data.load import SENTINEL_NUMERIC, Encoder
from tfgnn.data.splits import MS_PER_DAY, SplitPlan
from tfgnn.export.pager import _rows, sort_page
from tfgnn.stream import bootstrap_cache
from tfgnn.stream.source import bootstrap_remote
from tfgnn.tigergraph import queries
from tfgnn.tigergraph.client import Client

# -- tolerances (every one of these is argued in the module docstring) ------

#: Below this relative difference, two float64 statistics differ only by the
#: order in which their addends were summed.
RTOL_NOISE = 1e-9

#: At or above this relative difference, a statistic difference is observable
#: after the float32 cast in `Encoder.transform` and therefore reaches the model.
RTOL_MATERIAL = 1e-6

#: Absolute agreement required of a continuous output column.
FEATURE_ATOL = 1e-5

#: Relative agreement required of a continuous output column, on top of the
#: absolute floor, for columns whose values are large.
FEATURE_RTOL = 1e-6

#: `--ple-mode tolerant` only: how far a quantile edge may move, relative to the
#: larger of the two values. A SANITY bound, not a proof -- it is the order of
#: the reference reservoir's own value error at the extreme quantiles, and its
#: job is to catch a different quantile DEFINITION (quantiles of the log values,
#: or of the whole window instead of train) rather than a different sample. The
#: load-bearing tolerant-mode test is the rank-drift one below.
PLE_EDGE_RTOL = 0.02

#: `--ple-mode tolerant` only: how far a PLE feature may move before that row is
#: counted as having CROSSED a moved edge rather than merely shifted inside a
#: bin. PLE features live in [0, 1].
PLE_FEATURE_ATOL = 0.02

#: `--ple-mode tolerant` only: the fraction of sampled rows that may cross a
#: moved edge. This is the test that actually distinguishes "the same quantile
#: estimated from a different sample" from "a different quantile". Two estimates
#: of the same population quantile differ in VALUE by however sparse the density
#: is there -- which in a dense tail bin can exceed the bin width and move a
#: row's feature by the full 1.0 -- but they differ in RANK by the estimator's
#: error, which is small. So the honest question is not "did any feature move"
#: but "how many rows changed side", and 5% is already generous for a 250k
#: reservoir.
PLE_RANK_DRIFT_MAX = 0.05

#: Where `fast_bootstrap` is looked for, in order. The verifier does not care
#: which module the implementation lands in; it cares that exactly one exists.
FAST_CANDIDATES: tuple[str, ...] = (
    "tfgnn.stream.fast_bootstrap",
    "tfgnn.stream.server_bootstrap",
    "tfgnn.stream.source",
)

#: The signature the fast implementation must accept. Printed when it does not,
#: because "TypeError: unexpected keyword argument" is not an instruction.
FAST_SIGNATURE = (
    "fast_bootstrap(client, *, cutoff_seq, start_after_seq, stop_after_seq, "
    "page_size, drop_columns=(), quantile_sample_size=250_000) -> RemoteBootstrap"
)

MATERIAL = "MATERIAL"
DRIFT = "DRIFT"
NOTE = "NOTE"


class VerificationUnavailable(RuntimeError):
    """The comparison could not be MADE. Never confuse this with a pass."""


@dataclass(frozen=True, slots=True)
class Finding:
    """One field-level result. `severity` decides the exit code, not the prose."""

    product: str
    field: str
    severity: str
    detail: str

    def line(self) -> str:
        return f"  [{self.severity:8}] {self.product}.{self.field}: {self.detail}"


# ----------------------------------------------------------------------
# resolving the implementation under test
# ----------------------------------------------------------------------


def resolve_fast(spec: str | None) -> tuple[Callable[..., Any], str]:
    """Find `fast_bootstrap`, or explain precisely what is missing.

    `spec` is either "module", "module:function", or None to search
    `FAST_CANDIDATES`. Resolution failure raises `VerificationUnavailable`, which
    exits 2 -- "not verified" must never share an exit code with "verified".
    """
    if spec:
        module_name, _, attr = spec.partition(":")
        attr = attr or "fast_bootstrap"
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:
            raise VerificationUnavailable(
                f"--fast-module {spec}: cannot import {module_name!r} ({exc})"
            ) from exc
        func = getattr(module, attr, None)
        if func is None:
            raise VerificationUnavailable(
                f"--fast-module {spec}: {module_name!r} has no attribute {attr!r}"
            )
        return func, f"{module_name}:{attr}"

    for module_name in FAST_CANDIDATES:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            continue
        func = getattr(module, "fast_bootstrap", None)
        if func is not None:
            return func, f"{module_name}:fast_bootstrap"

    raise VerificationUnavailable(
        "no `fast_bootstrap` found. Looked for it in:\n    "
        + "\n    ".join(FAST_CANDIDATES)
        + "\n\nThe implementation under test must expose:\n    "
        + FAST_SIGNATURE
        + "\nand return an object with .index, .plan, .encoder and .rows -- the "
        "same\n`RemoteBootstrap` shape `bootstrap_remote` returns. Point at it "
        "explicitly with\n--fast-module tfgnn.stream.some_module:some_function."
    )


def _check_shape(bootstrap: Any, label: str) -> None:
    for attr, kind in (
        ("index", dict),
        ("plan", SplitPlan),
        ("encoder", Encoder),
        ("rows", int),
    ):
        if not hasattr(bootstrap, attr):
            raise VerificationUnavailable(
                f"{label} returned {type(bootstrap).__name__}, which has no "
                f".{attr}. Expected the RemoteBootstrap shape."
            )
        value = getattr(bootstrap, attr)
        if not isinstance(value, kind):
            raise VerificationUnavailable(
                f"{label}.{attr} is {type(value).__name__}, expected "
                f"{kind.__name__}. The two products cannot be compared."
            )


# ----------------------------------------------------------------------
# float helpers
# ----------------------------------------------------------------------


def _rel(a: float, b: float) -> float:
    """Relative difference, scaled by the larger magnitude.

    Scaling by max(|a|, |b|) rather than by |a| keeps the measure symmetric, so
    the verdict does not depend on which implementation is called the reference.
    """
    if a == b:
        return 0.0
    if not (math.isfinite(a) and math.isfinite(b)):
        return math.inf
    scale = max(abs(a), abs(b))
    return math.inf if scale == 0.0 else abs(a - b) / scale


def _band(rel: float) -> str:
    if rel <= RTOL_NOISE:
        return ""
    return DRIFT if rel < RTOL_MATERIAL else MATERIAL


def _compare_float_map(
    product: str,
    name: str,
    ref: dict[str, float],
    fast: dict[str, float],
) -> list[Finding]:
    out: list[Finding] = []
    if set(ref) != set(fast):
        only_ref = sorted(set(ref) - set(fast))
        only_fast = sorted(set(fast) - set(ref))
        out.append(
            Finding(
                product,
                name,
                MATERIAL,
                f"different key sets: only in reference {only_ref}, "
                f"only in fast {only_fast}",
            )
        )
    worst = 0.0
    worst_key = ""
    shared = sorted(set(ref) & set(fast))
    for key in shared:
        rel = _rel(float(ref[key]), float(fast[key]))
        if rel > worst:
            worst, worst_key = rel, key
        severity = _band(rel)
        if severity:
            out.append(
                Finding(
                    product,
                    f"{name}[{key}]",
                    severity,
                    f"reference {ref[key]!r} vs fast {fast[key]!r} "
                    f"(relative {rel:.3e})",
                )
            )
    out.append(
        Finding(
            product,
            name,
            NOTE,
            f"{len(shared)} shared value(s); worst relative difference "
            f"{worst:.3e}" + (f" on {worst_key!r}" if worst_key else ""),
        )
    )
    return out


# ----------------------------------------------------------------------
# product 1: the entity index
# ----------------------------------------------------------------------


def compare_index(
    ref: dict[str, dict[str, int]],
    fast: dict[str, dict[str, int]],
    *,
    allow_permutation: bool,
) -> list[Finding]:
    """Diff the two entity indexes, and reason about the superset.

    THE EXPECTED DIFFERENCE. `bootstrap_remote` collects only the entities that
    appear as an endpoint inside the window; a node-page implementation collects
    every Card/Merchant/Device the graph holds. The fast index is therefore a
    SUPERSET, and since both assign dense ids by `enumerate(sorted(keys))`, one
    extra key shifts the id of every key that sorts after it. Byte-identical
    indexes are not the expectation.

    Three separate questions fall out of that, and they have different answers:

    1. **Is any reference key MISSING from fast?** Always fatal. The stream will
       hand `RemoteStreamSource` an external id that the index cannot map, and
       the endpoint silently becomes -1 -- an edge dropped from the graph with
       no error anywhere.

    2. **Are the extra keys harmful?** No, but not free: each one is a memory
       row that is allocated, never updated, and never read. Reported as a count
       so the cost is visible.

    3. **Is a shifted dense id harmful?** Only through persistence. Within one
       run the index is used consistently for the memory table and the stream,
       so a permutation of memory rows is just a relabelling. It becomes a
       corruption the moment an index from one path meets a checkpoint or a
       `--reuse-bootstrap` cache written by the other -- and `bootstrap_cache`'s
       window key does NOT record which implementation produced it, so that
       collision is currently possible and silent. Default: fatal.
       `--allow-index-permutation` downgrades it once that hazard is closed.

    Question 3 is only answerable at all if both indexes are the sorted-rank
    mapping. If either assigns ids in some other order -- a server returning
    vertices in partition order, say -- then the ids are not reproducible run to
    run and the difference is fatal under every flag.
    """
    out: list[Finding] = []
    if set(ref) != set(fast):
        out.append(
            Finding(
                "index",
                "node_types",
                MATERIAL,
                f"reference covers {sorted(ref)}, fast covers {sorted(fast)}",
            )
        )

    for node_type in sorted(set(ref) & set(fast)):
        ref_map, fast_map = ref[node_type], fast[node_type]

        for label, mapping in (("reference", ref_map), ("fast", fast_map)):
            ids = sorted(mapping.values())
            if ids != list(range(len(mapping))):
                out.append(
                    Finding(
                        "index",
                        f"{node_type}.{label}.dense_ids",
                        MATERIAL,
                        f"dense ids are not 0..{len(mapping) - 1} without gaps "
                        f"or duplicates; a gap indexes a memory row that was "
                        f"never allocated",
                    )
                )
            expected = {key: i for i, key in enumerate(sorted(mapping))}
            if mapping != expected:
                wrong = sum(1 for k, v in mapping.items() if expected.get(k) != v)
                out.append(
                    Finding(
                        "index",
                        f"{node_type}.{label}.ordering",
                        MATERIAL,
                        f"{wrong:,} key(s) do not hold their sorted rank, so "
                        f"dense ids depend on arrival order and are not "
                        f"reproducible between runs",
                    )
                )

        missing = sorted(set(ref_map) - set(fast_map))
        if missing:
            out.append(
                Finding(
                    "index",
                    f"{node_type}.missing_keys",
                    MATERIAL,
                    f"{len(missing):,} entity id(s) the reference found are "
                    f"absent from fast, e.g. {missing[:5]}; their endpoints "
                    f"would resolve to -1 and vanish from the graph",
                )
            )

        extra = set(fast_map) - set(ref_map)
        if extra:
            pct = 100.0 * len(extra) / max(len(fast_map), 1)
            out.append(
                Finding(
                    "index",
                    f"{node_type}.extra_keys",
                    NOTE,
                    f"fast holds {len(extra):,} entity id(s) the window never "
                    f"references ({pct:.1f}% of {len(fast_map):,}); each is one "
                    f"memory row allocated and never touched",
                )
            )

        shared = sorted(set(ref_map) & set(fast_map))
        mismatched = [k for k in shared if ref_map[k] != fast_map[k]]
        if not mismatched:
            out.append(
                Finding(
                    "index",
                    f"{node_type}.dense_ids",
                    NOTE,
                    f"all {len(shared):,} shared key(s) hold the same dense id",
                )
            )
            continue

        # Order-consistent means: for shared keys, ref order == fast order. That
        # is exactly what a pure superset insertion produces, and it separates
        # "more entities" from "scrambled entities".
        by_ref = sorted(shared, key=lambda k: ref_map[k])
        fast_ranks = [fast_map[k] for k in by_ref]
        order_consistent = all(
            a < b for a, b in zip(fast_ranks, fast_ranks[1:])
        )
        severity = NOTE if (order_consistent and allow_permutation) else MATERIAL
        explanation = (
            "order-consistent: the shared keys keep their relative order, so "
            "the difference is entirely the extra keys shifting ranks"
            if order_consistent
            else "NOT order-consistent: the shared keys are in a different "
            "relative order, which no superset can explain"
        )
        out.append(
            Finding(
                "index",
                f"{node_type}.dense_ids",
                severity,
                f"{len(mismatched):,} of {len(shared):,} shared key(s) map to a "
                f"different dense id. {explanation}."
                + (
                    ""
                    if severity == NOTE
                    else " Harmless within a single run; corrupting the moment a "
                    "checkpoint or a --reuse-bootstrap cache from one path is "
                    "loaded by the other. Pass --allow-index-permutation to "
                    "accept it."
                ),
            )
        )
    return out


# ----------------------------------------------------------------------
# product 2: the split plan
# ----------------------------------------------------------------------


def compare_plan(ref: SplitPlan, fast: SplitPlan) -> list[Finding]:
    """Every timestamp exact. No tolerance, and the reason is not fastidiousness.

    A cut is the `event_ts_ms` of the row at a row-quantile position. The two
    paths must select the SAME ROW, and a row is a discrete thing. A one-row
    disagreement means the position arithmetic disagrees -- most likely about
    the window's first sequence, which the reference LEARNS from the first row
    rather than deriving from `start_after_seq`. That error does not stay small:
    it slides every window, moves the training fit clock, and changes which rows
    are supervised.
    """
    out: list[Finding] = []
    ref_windows = {w.name: w for w in ref.windows()}
    fast_windows = {w.name: w for w in fast.windows()}
    for name in ("warmup", "train", "validation", "test"):
        a, b = ref_windows[name], fast_windows[name]
        for edge in ("start_ts_ms", "end_ts_ms"):
            x, y = getattr(a, edge), getattr(b, edge)
            if x == y:
                continue
            out.append(
                Finding(
                    "plan",
                    f"{name}.{edge}",
                    MATERIAL,
                    f"reference {x} vs fast {y} "
                    f"(delta {y - x:+,} ms = {(y - x) / MS_PER_DAY:+.4f} days)",
                )
            )

    for clock in (
        "training_labels_as_of_ts_ms",
        "evaluation_labels_as_of_ts_ms",
    ):
        x, y = getattr(ref, clock), getattr(fast, clock)
        if x != y:
            out.append(
                Finding(
                    "plan",
                    clock,
                    MATERIAL,
                    f"reference {x} vs fast {y} "
                    f"(delta {y - x:+,} ms = {(y - x) / MS_PER_DAY:+.4f} days). "
                    f"This clock decides which rows the loss may see.",
                )
            )

    if ref.labels_pre_filtered != fast.labels_pre_filtered:
        out.append(
            Finding(
                "plan",
                "labels_pre_filtered",
                MATERIAL,
                f"reference {ref.labels_pre_filtered} vs fast "
                f"{fast.labels_pre_filtered}; getting this wrong applies the "
                f"maturity clock twice and selects no training rows at all",
            )
        )

    if not out:
        out.append(
            Finding(
                "plan",
                "all",
                NOTE,
                "four windows and both clocks are identical to the millisecond; "
                f"train spans {ref.train.days:.2f} days, "
                f"supervised {ref.supervised_days():.2f} days",
            )
        )
    return out


# ----------------------------------------------------------------------
# product 3: the encoder, by statistic
# ----------------------------------------------------------------------


def compare_encoder(
    ref: Encoder,
    fast: Encoder,
    *,
    ple_mode: str,
) -> list[Finding]:
    """Diff every field `transform` and `width` read."""
    out: list[Finding] = []

    # -- column layout. Order is load-bearing: `transform` emits blocks in
    #    exactly the order of these tuples.
    for name in ("numeric", "categorical"):
        a, b = getattr(ref, name), getattr(fast, name)
        if a == b:
            out.append(Finding("encoder", name, NOTE, f"identical order: {list(a)}"))
        elif set(a) == set(b):
            out.append(
                Finding(
                    "encoder",
                    name,
                    MATERIAL,
                    f"same columns in a DIFFERENT ORDER: reference {list(a)} vs "
                    f"fast {list(b)}. Every summary statistic would still match "
                    f"and the feature matrix would still be silently permuted.",
                )
            )
        else:
            out.append(
                Finding(
                    "encoder",
                    name,
                    MATERIAL,
                    f"different live columns: reference {list(a)} vs fast {list(b)}",
                )
            )

    if set(ref.dropped) != set(fast.dropped):
        out.append(
            Finding(
                "encoder",
                "dropped",
                MATERIAL,
                f"reference dropped {sorted(ref.dropped)}, fast dropped "
                f"{sorted(fast.dropped)}. A column dead on train under one rule "
                f"and live under the other changes both the width and what the "
                f"model sees.",
            )
        )
    else:
        out.append(
            Finding(
                "encoder",
                "dropped",
                NOTE,
                f"both dropped {sorted(ref.dropped)}"
                + (
                    ""
                    if tuple(ref.dropped) == tuple(fast.dropped)
                    else " (same set, different listing order; `dropped` is "
                    "never read positionally, so this is cosmetic)"
                ),
            )
        )

    # -- vocabularies. `transform` puts a value at position vocab[value] and
    #    names position i as sorted(vocab)[i-1]. Those two agree only while the
    #    codes ARE the sorted rank, so each side is checked against that rule
    #    before the sides are checked against each other.
    if set(ref.vocab) != set(fast.vocab):
        out.append(
            Finding(
                "encoder",
                "vocab.columns",
                MATERIAL,
                f"reference has vocabularies for {sorted(ref.vocab)}, fast for "
                f"{sorted(fast.vocab)}",
            )
        )
    for column in sorted(set(ref.vocab) & set(fast.vocab)):
        ref_v, fast_v = ref.vocab[column], fast.vocab[column]
        for label, vocabulary in (("reference", ref_v), ("fast", fast_v)):
            expected = {v: i + 1 for i, v in enumerate(sorted(vocabulary))}
            if vocabulary != expected:
                out.append(
                    Finding(
                        "encoder",
                        f"vocab[{column}].{label}",
                        MATERIAL,
                        "codes are not the sorted rank (+1 for <unk>), so "
                        "`transform` files a value under one column position "
                        "and labels that position with a different category",
                    )
                )
        if set(ref_v) != set(fast_v):
            only_ref = sorted(set(ref_v) - set(fast_v))
            only_fast = sorted(set(fast_v) - set(ref_v))
            out.append(
                Finding(
                    "encoder",
                    f"vocab[{column}]",
                    MATERIAL,
                    f"reference has {len(ref_v)} categories, fast has "
                    f"{len(fast_v)}; only in reference {only_ref[:8]}, only in "
                    f"fast {only_fast[:8]}. A category the fast path knows and "
                    f"the reference does not is the signature of a vocabulary "
                    f"fitted past the train cut -- i.e. a leak.",
                )
            )
        elif ref_v != fast_v:
            differing = sorted(k for k in ref_v if ref_v[k] != fast_v[k])
            out.append(
                Finding(
                    "encoder",
                    f"vocab[{column}].codes",
                    MATERIAL,
                    f"same {len(ref_v)} categories, {len(differing)} different "
                    f"code(s), e.g. {differing[:5]}",
                )
            )
        else:
            out.append(
                Finding(
                    "encoder",
                    f"vocab[{column}]",
                    NOTE,
                    f"{len(ref_v)} categories, identical codes",
                )
            )

    # -- moments
    out += _compare_float_map("encoder", "mean", ref.mean, fast.mean)
    out += _compare_float_map("encoder", "std", ref.std, fast.std)
    out += _compare_float_map("encoder", "log_mean", ref.log_mean, fast.log_mean)
    out += _compare_float_map("encoder", "log_std", ref.log_std, fast.log_std)

    # -- PLE edges
    out += _compare_ple(ref, fast, ple_mode=ple_mode)

    # -- width, which is a pure function of the above and therefore the cheapest
    #    single number that catches most of it.
    ref_w, fast_w = ref.width(), fast.width()
    if ref_w != fast_w:
        out.append(
            Finding(
                "encoder",
                "width",
                MATERIAL,
                f"reference {ref_w} vs fast {fast_w}; the model's input layer "
                f"is built from this",
            )
        )
    else:
        out.append(Finding("encoder", "width", NOTE, f"both {ref_w} columns"))

    for label, encoder in (("reference", ref), ("fast", fast)):
        declared = encoder.output_columns()
        if len(declared) != encoder.width():
            out.append(
                Finding(
                    "encoder",
                    f"{label}.output_columns",
                    MATERIAL,
                    f"output_columns() lists {len(declared)} names but width() "
                    f"says {encoder.width()}; this encoder is internally "
                    f"inconsistent and a column ablation over it would mask the "
                    f"wrong positions",
                )
            )
    return out


def _compare_ple(ref: Encoder, fast: Encoder, *, ple_mode: str) -> list[Finding]:
    out: list[Finding] = []
    if set(ref.ple_edges) != set(fast.ple_edges):
        out.append(
            Finding(
                "encoder",
                "ple_edges.columns",
                MATERIAL,
                f"reference {sorted(ref.ple_edges)} vs fast "
                f"{sorted(fast.ple_edges)}",
            )
        )
    for column in sorted(set(ref.ple_edges) & set(fast.ple_edges)):
        a = np.asarray(ref.ple_edges[column], dtype=np.float64)
        b = np.asarray(fast.ple_edges[column], dtype=np.float64)
        if a.size != b.size:
            out.append(
                Finding(
                    "encoder",
                    f"ple_edges[{column}].count",
                    MATERIAL,
                    f"reference has {a.size} edge(s), fast has {b.size}. "
                    f"`width()` counts 1 + len(edges) for this column, so the "
                    f"feature matrix is a different shape. Deduplication of "
                    f"tied quantiles is the usual cause.",
                )
            )
            continue
        for label, edges in (("reference", a), ("fast", b)):
            if np.any(np.diff(edges) <= 0):
                out.append(
                    Finding(
                        "encoder",
                        f"ple_edges[{column}].{label}.order",
                        MATERIAL,
                        "edges are not strictly increasing; `transform` builds "
                        "bins from consecutive pairs and a non-increasing pair "
                        "produces a zero- or negative-width bin",
                    )
                )
        if np.array_equal(a, b):
            out.append(
                Finding(
                    "encoder",
                    f"ple_edges[{column}]",
                    NOTE,
                    f"{a.size} edge(s), bitwise identical",
                )
            )
            continue

        # Scaled by the edge's own magnitude, NOT by the column's std. Scaling
        # by std would make the low tail unfalsifiable -- edges of 0.5 and 0.51
        # would read as agreeing to 1e-4 against an std of 115 -- and the low
        # tail is exactly where this column's signal was measured to live
        # (`amount < 2` is 24/25 fraud). The floor only avoids dividing by zero.
        scale = np.maximum(np.maximum(np.abs(a), np.abs(b)), 1e-12)
        rel = np.abs(a - b) / scale
        worst = float(rel.max())
        if ple_mode == "strict":
            out.append(
                Finding(
                    "encoder",
                    f"ple_edges[{column}]",
                    MATERIAL,
                    f"edges differ (worst relative {worst:.3e}). Under "
                    f"--ple-mode strict the fast path is expected to reproduce "
                    f"the seeded 250k reservoir exactly. If it computes exact "
                    f"population quantiles instead, that is a better estimate "
                    f"and a different feature matrix: re-run with --ple-mode "
                    f"tolerant and own the difference.",
                )
            )
        elif worst > PLE_EDGE_RTOL:
            out.append(
                Finding(
                    "encoder",
                    f"ple_edges[{column}]",
                    MATERIAL,
                    f"edges differ by more than the tolerant band "
                    f"(worst relative {worst:.3e} > {PLE_EDGE_RTOL:.3e}); that "
                    f"is larger than the reference reservoir's own sampling "
                    f"error and points at a different quantile definition, not "
                    f"a different sample",
                )
            )
        else:
            out.append(
                Finding(
                    "encoder",
                    f"ple_edges[{column}]",
                    NOTE,
                    f"edges differ within the tolerant band (worst relative "
                    f"{worst:.3e} <= {PLE_EDGE_RTOL:.3e}); accepted as reservoir "
                    f"sampling noise, NOT as equality",
                )
            )
    return out


# ----------------------------------------------------------------------
# the authority: transform() on real rows
# ----------------------------------------------------------------------


def _row_at_seq(
    client: Client,
    query: Any,
    seq: int,
    effective_stop: int,
) -> dict[str, Any] | None:
    """One transaction row by `event_seq`, via the paged export as a point lookup.

    `event_seq` is measured dense and gap-free over this corpus, so one sequence
    is one row and a keyset page of size 2 anchored just below it must contain
    it. Size 2 rather than 1 on purpose: the export's keyset predicate is
    `event_seq > after_event_seq OR (== AND transaction_id > after_transaction_id)`
    with the cursor's `after_transaction_id` starting at "", which makes the
    bound INCLUSIVE of the `after_event_seq` group. Asking for two rows from
    `seq - 1` returns `{seq-1, seq}` under that reading and `{seq, seq+1}` under
    the exclusive one, and the row is selected by its own `event_seq` either
    way. The verifier must not be the place where that off-by-one is re-derived.
    """
    page = client.run(
        query.name,
        query.bind(
            after_event_seq=max(seq - 1, 0),
            after_transaction_id="",
            export_through_event_seq=effective_stop,
            page_size=2,
        ),
    )
    rows = sort_page(_rows(page, query.rows_key or "transaction_rows"), query.sort_keys)
    for row in rows:
        if int(row["event_seq"]) == seq:
            return row
    return None


def sample_positions(rows: int, budget: int) -> list[int]:
    """Row positions to fetch, chosen to exercise the paths that break.

    Three sources, in priority order:

    * the five split cut positions and their immediate neighbours -- a
      boundary row is where an off-by-one in the position arithmetic shows;
    * an over-weighted draw from the TEST window, because a category or an
      `amount` value that appears only after the train cut is precisely what a
      whole-window encoder would have absorbed and a train-only encoder would
      map to `<unk>`;
    * an even spread over the rest, so the sample is not all edges.

    Deterministic: the same window yields the same positions, so two runs of
    this verifier are comparable.
    """
    last = rows - 1
    cuts = [0, int(rows * 0.15), int(rows * 0.70), int(rows * 0.85), last]
    wanted: list[int] = []
    for cut in cuts:
        wanted += [cut - 1, cut, cut + 1]

    remaining = max(budget - len(wanted), 0)
    test_budget = remaining // 2
    if test_budget:
        start = int(rows * 0.85)
        wanted += list(np.linspace(start, last, num=test_budget, dtype=np.int64))
    spread = remaining - test_budget
    if spread:
        wanted += list(np.linspace(0, last, num=spread, dtype=np.int64))

    seen = sorted({int(min(max(p, 0), last)) for p in wanted})
    return seen[:budget] if len(seen) > budget else seen


def fetch_sample(
    client: Client,
    *,
    first_seq: int,
    rows: int,
    effective_stop: int,
    keep: tuple[str, ...],
    budget: int,
) -> tuple[Any, list[int]]:
    """Build one Arrow table of real rows. BOTH encoders transform this table.

    One table, not two: a difference must come from the encoders, and refetching
    would let a difference come from the graph moving underneath the comparison.
    """
    query = queries.get("tfgnn_export_transactions_page")
    positions = sample_positions(rows, budget)
    fetched: list[dict[str, Any]] = []
    seqs: list[int] = []
    for position in positions:
        row = _row_at_seq(client, query, first_seq + position, effective_stop)
        if row is None:
            continue
        missing = [column for column in keep if column not in row]
        if missing:
            raise VerificationUnavailable(
                f"the transaction page does not carry {missing}; the sample "
                f"cannot be encoded"
            )
        fetched.append({column: row[column] for column in keep})
        seqs.append(int(row["event_seq"]))

    if len(fetched) < 8:
        raise VerificationUnavailable(
            f"only {len(fetched)} sample row(s) came back from "
            f"{len(positions)} point lookups. The transform comparison is the "
            f"authority in this check and cannot run on that; verify the window "
            f"bounds against the graph."
        )
    return pa.Table.from_pylist(fetched), seqs


def _column_kind(name: str) -> str:
    """Classify one output column by the tolerance it is owed."""
    if "=" in name:
        return "onehot"
    if name.endswith("_present"):
        return "mask"
    if "_ple" in name:
        return "ple"
    return "continuous"


def compare_transform(
    ref: Encoder,
    fast: Encoder,
    table: Any,
    *,
    ple_mode: str,
) -> list[Finding]:
    """THE test. Equal statistics with a different column order fail here.

    Column ORDER is checked before any value is, because a permutation makes
    every per-column value comparison meaningless while every summary statistic
    still matches.
    """
    out: list[Finding] = []
    ref_matrix, ref_names = ref.transform(table)
    fast_matrix, fast_names = fast.transform(table)

    for label, encoder, matrix, names in (
        ("reference", ref, ref_matrix, ref_names),
        ("fast", fast, fast_matrix, fast_names),
    ):
        if matrix.shape[1] != encoder.width():
            out.append(
                Finding(
                    "transform",
                    f"{label}.width",
                    MATERIAL,
                    f"transform emitted {matrix.shape[1]} columns but width() "
                    f"promises {encoder.width()}",
                )
            )
        if tuple(names) != encoder.output_columns():
            out.append(
                Finding(
                    "transform",
                    f"{label}.output_columns",
                    MATERIAL,
                    "transform's names disagree with output_columns(); an "
                    "ablation mask built from the latter would blank the wrong "
                    "positions",
                )
            )

    if tuple(ref_names) != tuple(fast_names):
        if set(ref_names) == set(fast_names):
            first = next(
                i for i, (a, b) in enumerate(zip(ref_names, fast_names)) if a != b
            )
            out.append(
                Finding(
                    "transform",
                    "column_order",
                    MATERIAL,
                    f"the same {len(ref_names)} columns in a DIFFERENT ORDER; "
                    f"first divergence at position {first}: reference "
                    f"{ref_names[first]!r} vs fast {fast_names[first]!r}. This "
                    f"is the failure that no statistic comparison can see.",
                )
            )
        else:
            only_ref = [n for n in ref_names if n not in set(fast_names)]
            only_fast = [n for n in fast_names if n not in set(ref_names)]
            out.append(
                Finding(
                    "transform",
                    "columns",
                    MATERIAL,
                    f"different column sets: {len(ref_names)} vs "
                    f"{len(fast_names)}; only in reference {only_ref[:8]}, only "
                    f"in fast {only_fast[:8]}",
                )
            )
        return out

    worst_by_kind: dict[str, tuple[float, str]] = {}
    for i, name in enumerate(ref_names):
        a = ref_matrix[:, i].astype(np.float64)
        b = fast_matrix[:, i].astype(np.float64)
        kind = _column_kind(name)
        delta = float(np.max(np.abs(a - b))) if a.size else 0.0
        if delta > worst_by_kind.get(kind, (-1.0, ""))[0]:
            worst_by_kind[kind] = (delta, name)

        if kind in ("onehot", "mask"):
            # Exactly 0.0 or 1.0 on both sides. Bitwise, no tolerance: a
            # difference here is a vocabulary or sentinel difference.
            if not np.array_equal(a, b):
                rows_differing = int(np.count_nonzero(a != b))
                out.append(
                    Finding(
                        "transform",
                        name,
                        MATERIAL,
                        f"{rows_differing} sampled row(s) differ in a "
                        f"{kind} column, which carries only 0.0 and 1.0; this "
                        f"is a categorical or sentinel disagreement, not "
                        f"rounding",
                    )
                )
            continue

        if kind == "ple" and ple_mode == "tolerant":
            # Under tolerant mode the grids are KNOWINGLY different, so failing
            # on the difference just opted into would be incoherent -- and
            # hiding its size would be worse. Measure it, and fail only when
            # too many rows change SIDE, which is the difference between "the
            # same quantile from a different sample" and "a different quantile".
            crossed = int(np.count_nonzero(np.abs(a - b) > PLE_FEATURE_ATOL))
            fraction = crossed / max(a.size, 1)
            if fraction > PLE_RANK_DRIFT_MAX:
                out.append(
                    Finding(
                        "transform",
                        name,
                        MATERIAL,
                        f"{crossed} of {a.size} sampled row(s) ({fraction:.1%}) "
                        f"crossed the moved edge, above the "
                        f"{PLE_RANK_DRIFT_MAX:.0%} allowance. The edges moved in "
                        f"RANK, not merely in value: this is a different "
                        f"quantile, not a different sample of the same one.",
                    )
                )
            elif crossed:
                out.append(
                    Finding(
                        "transform",
                        name,
                        NOTE,
                        f"{crossed} of {a.size} sampled row(s) ({fraction:.1%}) "
                        f"sit between the two edges and take a different value; "
                        f"max |difference| {delta:.3e}. Accepted under "
                        f"--ple-mode tolerant, not equal.",
                    )
                )
            continue

        if np.allclose(a, b, rtol=FEATURE_RTOL, atol=FEATURE_ATOL, equal_nan=True):
            continue
        worst_row = int(np.argmax(np.abs(a - b)))
        out.append(
            Finding(
                "transform",
                name,
                MATERIAL,
                f"max |difference| {delta:.6e} over {a.size} sampled row(s) "
                f"exceeds atol {FEATURE_ATOL:.1e}; worst at sample row "
                f"{worst_row} "
                f"(reference {a[worst_row]:.8g} vs fast {b[worst_row]:.8g})",
            )
        )

    for kind, (delta, name) in sorted(worst_by_kind.items()):
        out.append(
            Finding(
                "transform",
                f"worst.{kind}",
                NOTE,
                f"largest absolute difference {delta:.3e} on {name!r}",
            )
        )
    if not any(f.severity == MATERIAL for f in out):
        out.append(
            Finding(
                "transform",
                "matrix",
                NOTE,
                f"both encoders produced identical {ref_matrix.shape[0]}x"
                f"{ref_matrix.shape[1]} matrices on the sampled rows",
            )
        )
    return out


def coverage(encoder: Encoder, table: Any) -> list[Finding]:
    """What the sample DID and did not exercise. A verdict must state its reach.

    A transform comparison that never fed an unseen category has not tested the
    `<unk>` path; one that never fed a sentinel has not tested the mask. Saying
    so is the difference between a verification and a ritual.
    """
    out: list[Finding] = []
    for column in encoder.categorical:
        values = {str(v) for v in table.column(column).to_pylist()}
        unseen = values - set(encoder.vocab.get(column, {}))
        out.append(
            Finding(
                "coverage",
                f"vocab[{column}]",
                NOTE,
                f"{len(values)} distinct value(s) in the sample, "
                + (
                    f"{len(unseen)} of them unseen at fit time -- the <unk> "
                    "column was exercised"
                    if unseen
                    else "none unseen -- the <unk> column was NOT exercised by "
                    "this sample"
                ),
            )
        )
    for column in encoder.numeric:
        values = np.asarray(table.column(column).to_pylist(), dtype="float64")
        if column in SENTINEL_NUMERIC:
            absent = int(np.count_nonzero(values == contract.RISK_SENTINEL))
            out.append(
                Finding(
                    "coverage",
                    f"sentinel[{column}]",
                    NOTE,
                    f"{absent} of {values.size} sampled row(s) carry the "
                    f"UNAVAILABLE sentinel"
                    + ("" if absent else " -- the mask path was NOT exercised"),
                )
            )
        if column in encoder.ple_edges:
            edges = np.asarray(encoder.ple_edges[column], dtype=np.float64)
            below = int(np.count_nonzero(values < edges[0]))
            above = int(np.count_nonzero(values > edges[-1]))
            out.append(
                Finding(
                    "coverage",
                    f"ple[{column}]",
                    NOTE,
                    f"sample spans [{values.min():.4g}, {values.max():.4g}]; "
                    f"{below} row(s) below the lowest edge and {above} above "
                    f"the highest, so both saturating bins were "
                    + ("exercised" if below and above else "NOT fully exercised"),
                )
            )
    return out


# ----------------------------------------------------------------------
# driver
# ----------------------------------------------------------------------


def _run_reference(
    client: Client,
    *,
    window: dict[str, Any],
    page_size: int,
    drop_columns: tuple[str, ...],
    quantile_sample_size: int,
    cache_path: Path | None,
    save_cache: bool,
    labels_as_of_seq: int,
    labels_as_of_ts_ms: int,
) -> tuple[Any, float, str]:
    """The slow side, optionally loaded from a cache a previous run paid for.

    The reference pass is ~10 hours on the 17.4M-row window. Requiring it every
    time would make this verifier something nobody runs, which is worse than a
    slightly weaker verifier that gets run. The cache is refused unless its
    window key matches exactly -- `bootstrap_cache.load` already enforces that.
    """
    cache_key = dict(
        cutoff_seq=window["cutoff_seq"],
        start_after_seq=window["start_after_seq"],
        stop_after_seq=window["stop_after_seq"],
        labels_as_of_seq=labels_as_of_seq,
        labels_as_of_ts_ms=labels_as_of_ts_ms,
        drop_columns=drop_columns,
    )
    if cache_path is not None and cache_path.is_file():
        cached = bootstrap_cache.load(cache_path, **cache_key)
        if cached is not None:
            return cached, 0.0, f"cache {cache_path}"

    started = time.monotonic()
    try:
        bootstrap = bootstrap_remote(
            client,
            cutoff_seq=window["cutoff_seq"],
            start_after_seq=window["start_after_seq"],
            stop_after_seq=window["stop_after_seq"],
            page_size=page_size,
            drop_columns=drop_columns,
            quantile_sample_size=quantile_sample_size,
        )
    except Exception as exc:  # noqa: BLE001 -- classified, then re-raised
        # The REFERENCE failed. That says nothing about the fast path, and
        # letting it surface as a traceback would exit 1 -- the code this tool
        # reserves for "the products differ".
        raise VerificationUnavailable(
            f"bootstrap_remote itself failed ({type(exc).__name__}: {exc}).\n"
            "Nothing was compared. Check the window bounds and the connection "
            "before reading anything into the fast path."
        ) from exc
    elapsed = time.monotonic() - started
    if cache_path is not None and save_cache:
        bootstrap_cache.save(cache_path, bootstrap, **cache_key)
    return bootstrap, elapsed, "live pass"


def _run_fast(
    func: Callable[..., Any],
    label: str,
    client: Client,
    *,
    window: dict[str, Any],
    page_size: int,
    drop_columns: tuple[str, ...],
    quantile_sample_size: int,
) -> tuple[Any, float]:
    started = time.monotonic()
    try:
        bootstrap = func(
            client,
            cutoff_seq=window["cutoff_seq"],
            start_after_seq=window["start_after_seq"],
            stop_after_seq=window["stop_after_seq"],
            page_size=page_size,
            drop_columns=drop_columns,
            quantile_sample_size=quantile_sample_size,
        )
    except TypeError as exc:
        raise VerificationUnavailable(
            f"{label} rejected the bootstrap call signature ({exc}).\n"
            f"It must accept:\n    {FAST_SIGNATURE}\n"
            "The two paths cannot be compared under different parameters -- "
            "notably `quantile_sample_size`, which decides the PLE grid."
        ) from exc
    except Exception as exc:  # noqa: BLE001 -- classified, then re-raised
        # A RAISE IS NOT A DIFFERENCE. The commonest first run of this tool ends
        # here, with the fast path reporting that its GSQL is not installed yet.
        # That must exit 2 (nothing was compared), never 1 (compared, differed):
        # the two demand completely different actions and a traceback would
        # deliver the wrong one.
        raise VerificationUnavailable(
            f"{label} raised {type(exc).__name__}: {exc}\n\n"
            "The fast path did not produce a bootstrap, so there was nothing to "
            "diff. If this says a query is missing, install the GSQL first."
        ) from exc
    return bootstrap, time.monotonic() - started


def _report(findings: list[Finding], title: str) -> None:
    print(f"\n{title}")
    print("-" * len(title))
    for severity in (MATERIAL, DRIFT, NOTE):
        for finding in findings:
            if finding.severity == severity:
                print(finding.line())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run bootstrap_remote and fast_bootstrap against the same live "
            "window and diff the entity index, the split plan and the encoder. "
            "Exit 0 only when nothing that reaches a model differs."
        )
    )
    parser.add_argument("--cutoff-seq", type=int, default=38779423)
    parser.add_argument("--start-after-seq", type=int, default=38749422)
    parser.add_argument("--stop-after-seq", type=int, default=38779423)
    parser.add_argument("--page-size", type=int, default=10_000)
    parser.add_argument("--labels-as-of-seq", type=int, default=43798919)
    parser.add_argument("--labels-as-of-ts-ms", type=int, default=1735689593000)
    parser.add_argument(
        "--quantile-sample-size",
        type=int,
        default=250_000,
        help="passed to BOTH implementations; it decides the PLE grid",
    )
    parser.add_argument(
        "--drop-columns",
        default="",
        help=(
            "comma-separated ablation control columns, passed to both. The "
            "control fits a DIFFERENT encoder, so verify it separately from "
            "the full-column run"
        ),
    )
    parser.add_argument(
        "--fast-module",
        default=None,
        help=(
            "module or module:function holding the implementation under test. "
            f"Default: search {', '.join(FAST_CANDIDATES)} for `fast_bootstrap`"
        ),
    )
    parser.add_argument(
        "--sample-rows",
        type=int,
        default=64,
        help=(
            "how many real rows to encode through BOTH encoders. Each is one "
            "point lookup against the paged export, so this is seconds, not "
            "hours"
        ),
    )
    parser.add_argument(
        "--ple-mode",
        choices=("strict", "tolerant"),
        default="strict",
        help=(
            "strict: the quantile grid must be bitwise identical, i.e. the fast "
            f"path reproduces the seeded reservoir. tolerant: accept edges "
            f"within {PLE_EDGE_RTOL * 100:.0f}%% of each other provided no more "
            f"than {PLE_RANK_DRIFT_MAX * 100:.0f}%% of the sampled rows cross a "
            "moved edge -- "
            "for an implementation that computes exact population quantiles "
            "instead. Tolerant means the feature matrices genuinely differ and "
            "the verdict says so"
        ),
    )
    parser.add_argument(
        "--allow-index-permutation",
        action="store_true",
        help=(
            "accept different dense entity ids when the fast index is a strict "
            "order-consistent superset of the reference's. Safe within one run; "
            "read compare_index's docstring about checkpoints and "
            "--reuse-bootstrap before passing it"
        ),
    )
    parser.add_argument(
        "--reference-cache",
        default=None,
        help=(
            "reuse a bootstrap_cache.json for the SLOW side instead of paying "
            "the full pass again. Refused unless its window key matches this "
            "run exactly"
        ),
    )
    parser.add_argument(
        "--save-reference",
        action="store_true",
        help="write the slow side to --reference-cache after it succeeds",
    )
    parser.add_argument(
        "--json",
        default=None,
        help="write the full field-by-field report here as JSON",
    )
    args = parser.parse_args(argv)

    drop_columns = tuple(
        c.strip() for c in args.drop_columns.split(",") if c.strip()
    )
    window = dict(
        cutoff_seq=args.cutoff_seq,
        start_after_seq=args.start_after_seq,
        stop_after_seq=args.stop_after_seq,
    )
    effective_stop = min(args.cutoff_seq, args.stop_after_seq)
    cache_path = Path(args.reference_cache) if args.reference_cache else None

    print("VERIFY BOOTSTRAP -- bootstrap_remote (reference) vs fast_bootstrap")
    print(
        f"  window: seq ({args.start_after_seq:,}, {effective_stop:,}], "
        f"page_size {args.page_size:,}, "
        f"drop_columns {list(drop_columns) or 'none'}"
    )

    try:
        fast_func, fast_label = resolve_fast(args.fast_module)
        print(f"  under test: {fast_label}")

        client = Client()

        # THE FAST SIDE RUNS FIRST, and the order is not cosmetic. It is the
        # cheap one -- minutes against the reference's hours -- and it is the
        # one that fails for boring reasons, the commonest being that its GSQL
        # was never installed. Running the reference first means paying a
        # ten-hour walk before being told the other side could not start.
        fast, fast_seconds = _run_fast(
            fast_func,
            fast_label,
            client,
            window=window,
            page_size=args.page_size,
            drop_columns=drop_columns,
            quantile_sample_size=args.quantile_sample_size,
        )
        _check_shape(fast, fast_label)

        reference, ref_seconds, ref_origin = _run_reference(
            client,
            window=window,
            page_size=args.page_size,
            drop_columns=drop_columns,
            quantile_sample_size=args.quantile_sample_size,
            cache_path=cache_path,
            save_cache=args.save_reference,
            labels_as_of_seq=args.labels_as_of_seq,
            labels_as_of_ts_ms=args.labels_as_of_ts_ms,
        )
        _check_shape(reference, "bootstrap_remote")
    except VerificationUnavailable as exc:
        print(f"\nCANNOT VERIFY\n{exc}")
        print(
            "\nVERDICT: UNVERIFIED -- the comparison did not run. This is not a "
            "pass. Do not adopt the fast path on the strength of it."
        )
        return 2
    except Exception as exc:  # noqa: BLE001 -- any failure here is "unverified"
        print(f"\nCANNOT VERIFY\n{type(exc).__name__}: {exc}")
        print(
            "\nVERDICT: UNVERIFIED -- the comparison did not run. This is not a "
            "pass. Do not adopt the fast path on the strength of it."
        )
        return 2

    findings: list[Finding] = []

    # rows first: everything downstream is positioned off this number.
    if reference.rows != fast.rows:
        findings.append(
            Finding(
                "window",
                "rows",
                MATERIAL,
                f"reference walked {reference.rows:,} rows, fast reports "
                f"{fast.rows:,}. Every split cut is a row-quantile POSITION, so "
                f"a different row count moves every window.",
            )
        )
    else:
        findings.append(
            Finding("window", "rows", NOTE, f"both report {reference.rows:,} rows")
        )

    findings += compare_index(
        reference.index,
        fast.index,
        allow_permutation=args.allow_index_permutation,
    )
    findings += compare_plan(reference.plan, fast.plan)
    findings += compare_encoder(reference.encoder, fast.encoder, ple_mode=args.ple_mode)

    sample_note = ""
    try:
        keep = tuple(
            c for c in contract.model_feature_columns() if c not in drop_columns
        )
        first_seq = effective_stop - reference.rows + 1
        table, seqs = fetch_sample(
            client,
            first_seq=first_seq,
            rows=reference.rows,
            effective_stop=effective_stop,
            keep=keep,
            budget=args.sample_rows,
        )
        sample_note = (
            f"{table.num_rows} row(s), event_seq {min(seqs):,}..{max(seqs):,}"
        )
        findings += compare_transform(
            reference.encoder, fast.encoder, table, ple_mode=args.ple_mode
        )
        findings += coverage(reference.encoder, table)
    except Exception as exc:  # noqa: BLE001 -- any failure here is "unverified"
        detail = (
            str(exc)
            if isinstance(exc, VerificationUnavailable)
            else f"{type(exc).__name__}: {exc}"
        )
        print(f"\nCANNOT VERIFY THE FEATURE MATRIX\n{detail}")
        _report(findings, "FIELD BY FIELD (statistics only -- INCOMPLETE)")
        print(
            "\nVERDICT: UNVERIFIED -- the statistics were compared but the "
            "encoded rows were not,\n         and the encoded rows are the test "
            "that matters. This is not a pass."
        )
        return 2

    _report(findings, "FIELD BY FIELD")

    material = [f for f in findings if f.severity == MATERIAL]
    drift = [f for f in findings if f.severity == DRIFT]

    print("\nCOST")
    print(f"  reference  {ref_seconds / 60:8.2f} min  ({ref_origin})")
    print(f"  fast       {fast_seconds / 60:8.2f} min  ({fast_label})")
    if fast_seconds > 0 and ref_seconds > 0:
        print(f"  speedup    {ref_seconds / fast_seconds:8.1f}x")
    elif ref_seconds == 0:
        print("  speedup    n/a -- the reference came from a cache, not a pass")

    print("\nSAMPLE")
    print(f"  encoded through both encoders: {sample_note}")
    print(
        f"  tolerances: exact for ids/orderings/widths, "
        f"rtol {RTOL_MATERIAL:.0e} for statistics, atol {FEATURE_ATOL:.0e} for "
        f"continuous features, bitwise for one-hot and mask columns"
    )
    print(f"  ple-mode: {args.ple_mode}")

    if args.json:
        path = Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "window": {**window, "effective_stop": effective_stop},
                    "drop_columns": list(drop_columns),
                    "fast_implementation": fast_label,
                    "reference_origin": ref_origin,
                    "reference_seconds": ref_seconds,
                    "fast_seconds": fast_seconds,
                    "ple_mode": args.ple_mode,
                    "allow_index_permutation": args.allow_index_permutation,
                    "tolerances": {
                        "rtol_noise": RTOL_NOISE,
                        "rtol_material": RTOL_MATERIAL,
                        "feature_atol": FEATURE_ATOL,
                        "feature_rtol": FEATURE_RTOL,
                        "ple_edge_rtol": PLE_EDGE_RTOL,
                        "ple_feature_atol": PLE_FEATURE_ATOL,
                    },
                    "sample": sample_note,
                    "material": len(material),
                    "drift": len(drift),
                    "findings": [
                        {
                            "product": f.product,
                            "field": f.field,
                            "severity": f.severity,
                            "detail": f.detail,
                        }
                        for f in findings
                    ],
                },
                indent=2,
            )
        )
        print(f"\n  report -> {path}")

    print()
    if material:
        print(
            f"VERDICT: DIFFER -- {len(material)} material difference(s). The "
            f"fast path would hand the model different input on this window.\n"
            f"         Do not adopt it. The listing above names every field."
        )
        return 1

    if drift:
        print(
            f"VERDICT: AGREE (with {len(drift)} float drift(s) below "
            f"{RTOL_MATERIAL:.0e}). Every statistic that survives the float32\n"
            f"         cast matches, the split plan is identical to the "
            f"millisecond, and both encoders\n"
            f"         produced the same feature matrix on the sampled rows."
        )
    else:
        print(
            "VERDICT: AGREE -- identical split plan, identical encoder, and an "
            "identical feature\n         matrix on the sampled rows."
        )
    if args.ple_mode == "tolerant":
        print(
            "         NOTE: --ple-mode tolerant was used. The quantile grids are "
            "NOT identical;\n         they agree within a band justified by the "
            "reference reservoir's own sampling error.\n         The two paths "
            "produce genuinely different `amount` PLE features."
        )
    if args.allow_index_permutation:
        print(
            "         NOTE: --allow-index-permutation was used. Dense entity ids "
            "differ. Do not\n         mix checkpoints or --reuse-bootstrap caches "
            "across the two paths."
        )
    if ref_seconds == 0:
        print(
            "         NOTE: the reference side came from a cache. It was still a "
            "real pass, but\n         not one made against the graph as it "
            "stands right now."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
