"""The bootstrap products, computed IN TigerGraph instead of walked over REST.

WHAT THIS REPLACES
------------------
`bootstrap_remote` walks the entire event window once so the training stream can
walk it a second time. On the 17.4M-row window that is ~10.4 h + ~13.4 h -- about
a day of pure transport -- and the first pass exists only to learn three things:

    entity index   external id -> dense int, for Card/Merchant/Device
    split cuts     the `event_ts_ms` at row-quantile positions 0/15%/70%/85%/end
    encoder        per-column mean/std, categorical vocabularies, dead-column
                   detection, and a quantile grid for the heavy-tailed `amount`

None of that needs the rows shipped to Python. It needs AGGREGATES. This module
gets the same three products from:

    ~56 node pages    275,774 Card+Merchant+Device vertices against 17.4M
                      transactions -- 63x less data, through
                      `tfgnn_export_cards_page` / `_merchants_page` /
                      `_devices_page`, which already exist and are reused here
                      rather than replaced.
    5 point lookups   `event_seq` is measured dense and gap-free, so the row at
                      window position k is `first_seq + k`.
                      `tfgnn_export_transactions_page` with `page_size=1` is a
                      point lookup.
    1 aggregate query `tfgnn_bootstrap_stats`
                      (`gsql/validate/bootstrap_stats.gsql`), two server-side
                      scans, a few MB back.

The two data passes then collapse into one, because the encoder exists before
the first training row ships.

THIS IS OPT-IN AND `bootstrap_remote` REMAINS THE DEFAULT
----------------------------------------------------------
`--fast-bootstrap` selects this path; without it `stream_run` calls
`bootstrap_remote` exactly as before, and nothing here is on that path. The GSQL
has never executed anywhere, so `python -m tfgnn.stream.verify_bootstrap` runs
both implementations over one small window and diffs every product. Until that
prints agreement on a given instance, this is a hypothesis rather than a
speedup.

LEAK CONTROL
------------
The encoder must be fitted on TRAINING rows only. Statistics computed over the
whole window would let test-period data decide how training rows are encoded --
a leak that shows up as a better number and never as an error. Three bounds go
to the server and all three are required:

  * `after_event_seq` (EXCLUSIVE) and `through_event_seq` bound the aggregate to
    THIS window. The graph holds 43.8M transactions and a windowed run uses a
    slice of them; without the lower bound every mean would silently fold in
    rows from before the window.
  * `train_end_ts_ms` is EXCLUSIVE and is the timestamp at row-quantile position
    70% -- the raw `cuts[2]` measured by point lookup, NOT
    `plan.train.end_ts_ms`, which `windowed_plan_from_cuts` may have nudged by a
    millisecond while separating collapsed cuts.

That last bound is `bootstrap_remote`'s rule exactly, not an approximation of
it. `bootstrap_remote` accumulates a timestamp group at a time and calls
`finish_group(end_position)`; a group is fitted only when `end_position <=
train_cut_position`, i.e. only when the group's LAST position is strictly below
`train_cut_position`, and the first group to fail sets `fit_finished` for good.
So the group holding the boundary is dropped whole and every later group with
it. `gsql/schema/schema.gsql` guarantees `event_seq` is "ordered by
(event_ts_ms, transaction_id)", so the timestamp is non-decreasing along the
stream and that set is precisely

    {rows in the window with event_ts_ms < cut_ts[train_cut_position]}

which is what `event_ts_ms < train_end_ts_ms` selects server-side.
`bootstrap_remote`'s own comment says the same thing from the other side: it
matches `Encoder.fit(ts < train_end_ts_ms)`. The query does not take that on
trust either -- `train_prefix_violation_MUST_BE_ZERO` fires if any admitted row
outranks any rejected one, which is exactly the condition under which the
argument would fail.

WHAT IS NOT BIT-IDENTICAL, STATED RATHER THAN DISCOVERED
--------------------------------------------------------
1. **Dense entity ids differ.** The node pages return every Card/Merchant/Device
   with `first_seen_seq <= through_event_seq`, not only those active inside the
   window, so the id set is a SUPERSET and `sorted(ids)` therefore lands the
   shared entities on different dense positions. `_entity_index` argues why that
   is safe and what it costs. It also means a bootstrap cache written by one
   path must never be loaded by the other -- `stream_run` puts the mode into the
   cache's window key so a mismatched cache is refused, not adapted.
2. **The `amount` PLE sample is drawn differently.** `EncoderFitter` keeps a
   NumPy reservoir seeded at 42; the query returns a same-sized deterministic
   Weyl sample keyed on `event_seq`. Both are 250k-row samples of the same
   population, so the 13 quantile edges are statistically equivalent and not
   identical, and `verify_bootstrap` compares them with a tolerance while
   comparing moments and vocabularies exactly. The `np.unique(np.quantile(...))`
   call itself is shared: same function, same grid, different sample.

Everything else -- counts, means, standard deviations, vocabularies, and the
dead-column rule -- is exact. The dead-column rule in particular is applied HERE
by re-reading `EncoderFitter.finish`'s thresholds; the query deliberately
returns the inputs to that rule and not its verdict, so there is only ever one
implementation of it.
"""

from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import numpy.typing as npt

from tfgnn import contract
from tfgnn.data.build import BuildError
from tfgnn.data.load import HEAVY_TAILED, SENTINEL_NUMERIC, Encoder
from tfgnn.data.splits import windowed_plan_from_cuts
from tfgnn.export.pager import _control, _rows, initial_cursor, iter_pages, sort_page
from tfgnn.stream.source import (
    ENDPOINT_RELATIONS,
    RemoteBootstrap,
    StreamError,
    _effective_stop,
    _Progress,
)
from tfgnn.tigergraph import queries
from tfgnn.tigergraph.client import Client

#: The aggregate query. Lives in `gsql/validate/bootstrap_stats.gsql` and is
#: created and installed by `make install-queries` like everything else.
STATS_QUERY: Final = "tfgnn_bootstrap_stats"

#: The row-quantile split fractions. MUST equal `bootstrap_remote`'s local
#: `fractions`; a different split geometry is a different experiment, and the
#: two paths are only interchangeable if they cut in the same places.
FRACTIONS: Final[tuple[float, float, float, float]] = (0.15, 0.55, 0.15, 0.15)

#: `amount_sample_max` as a multiple of the target. The server-side sample size
#: is binomial about the target, so it needs headroom; the query's own default
#: pair is 250,000/600,000 and this preserves that 2.4x ratio at any target.
#: Exceeding it does not truncate the sample -- it raises
#: `amount_sample_over_cap_MUST_BE_ZERO`, which this module refuses on.
SAMPLE_CAP_RATIO: Final = 2.4

#: Passed straight through to the query. Measured cardinalities are tiny
#: (`currency` constant "", `entry_mode` 3, `merchant_category_code` a few
#: hundred), so 4,096 is a tripwire rather than a limit.
MAX_DISTINCT_PER_CATEGORICAL: Final = 4_096

#: Response fields the query publishes as hard refusals. Every one of them is a
#: condition under which the aggregate does not mean what this module would read
#: it to mean, so all of them are fatal rather than warnings.
REFUSAL_FIELDS: Final[tuple[tuple[str, str], ...]] = (
    (
        "invalid_parameters_MUST_BE_ZERO",
        "the query rejected its own parameters",
    ),
    (
        "empty_range_MUST_BE_ZERO",
        "the bounded range admitted no rows at all. With a train ceiling in "
        "force the admitted set IS the training set, so this is the same "
        "condition EncoderFitter.finish reports as 'the remote training window "
        "is empty' -- it simply surfaces here first, as a refusal from the "
        "query rather than from the fitter",
    ),
    (
        "range_not_dense_MUST_BE_ZERO",
        "the admitted rows do not form a gap-free event_seq run -- the same "
        "condition bootstrap_remote asserts row by row",
    ),
    (
        "train_prefix_violation_MUST_BE_ZERO",
        "an admitted row outranks a rejected one, so the timestamp bound and "
        "the sequence bound do NOT select the same set and the leak-control "
        "argument does not hold on this data",
    ),
    (
        "categorical_vocabulary_overflow_MUST_BE_ZERO",
        "a categorical column exceeded max_distinct_per_categorical; building "
        "a vocabulary from it could silently map real categories to <unk>",
    ),
    (
        "amount_sample_over_cap_MUST_BE_ZERO",
        "the PLE sample came back larger than its cap",
    ),
)

#: The columns `tfgnn_bootstrap_stats` aggregates. GSQL cannot introspect a
#: vertex type, so the query names them literally -- which means a new feature
#: column in `contract.TRANSACTION_COLUMNS` would reach `bootstrap_remote`
#: automatically and reach this path not at all. `_assert_columns_are_covered`
#: is the tripwire for that.
AGGREGATED_NUMERIC: Final[tuple[str, ...]] = (
    "amount",
    "has_event_location",
    "event_latitude",
    "event_longitude",
    "device_risk_score",
    "ip_risk_score",
)
AGGREGATED_CATEGORICAL: Final[tuple[str, ...]] = (
    "currency",
    "entry_mode",
    "merchant_category_code",
)


class FastBootstrapError(StreamError):
    """The fast path cannot reproduce what `bootstrap_remote` would have learned.

    A subclass of `StreamError`, so every existing `except StreamError` keeps
    working and the operator's fallback is always the same sentence: drop
    `--fast-bootstrap`.
    """


# ---------------------------------------------------------------------------
# 1. entity index -- from the node pages, not the event stream
# ---------------------------------------------------------------------------


def _entity_index(
    client: Client,
    *,
    export_through_event_seq: int,
    page_size: int,
) -> dict[str, dict[str, int]]:
    """Dense ids for Card/Merchant/Device, paged from the NODE exports.

    WHY THIS IS A SUPERSET, AND WHY THAT IS SAFE
    --------------------------------------------
    `bootstrap_remote` learns the index from the event relations INSIDE the
    window, so it holds exactly the entities that transacted there. The node
    pages filter on `first_seen_seq <= export_through_event_seq` and nothing
    else, so they additionally return entities that existed before the window
    and never appear in it. The result is a superset.

    It is safe because a dense id is only ever LOOKED UP, never ENUMERATED:

      * `MemoryLayout.build` sizes the flat memory table from
        `len(index[node_type])` and `EventMemory` allocates `layout.total` rows
        of `memory`, `last_update`, `seen` and the pending-message tensors. A
        row nothing indexes stays at its zero initialisation: `seen` stays
        False, `memory` stays zero, no scatter writes it, no gather reads it,
        and it enters no loss and no gradient.
      * `RemoteStreamSource._assemble` maps each endpoint through
        `self.index[node_type]`, so only ids that actually appear in a page are
        converted. An id in the index and absent from the stream is never
        mentioned again.

    IT COSTS two things, both small and both worth naming:

      * RAM. The measured corpus holds 129,540 cards + 3,692 merchants +
        142,542 devices = 275,774 entities in total, and a 17.4M-row window
        touches very nearly all of them, so the superset is a few percent larger
        than the active set rather than a different order. At `memory_dim` d the
        extra cost is `4 * d` bytes per inert row plus small integer buffers --
        single-digit MB.
      * One tripwire. `_assemble` raises when an id "appeared after remote
        bootstrap", which catches the graph changing between passes. Against a
        superset that check can essentially no longer fire. The window census
        below covers the same failure for transactions, which is where it
        matters; entity drift would now surface only as an inert memory row.

    The `export_through_event_seq` passed here is the SAME effective stop the
    training stream uses, which is what makes "superset" true rather than hoped
    for: any entity referenced by a transaction with `event_seq <= stop` has
    `first_seen_seq <= that seq <= stop`, so no active entity can be missing.
    """
    index: dict[str, dict[str, int]] = {}

    for node_type in ENDPOINT_RELATIONS.values():
        query = queries.get(queries.NODE_PAGES[node_type])
        id_column = contract.NODE_TYPES[node_type]

        ids: set[str] = set()
        progress = _Progress(f"{node_type} index")
        for rows, _cursor in iter_pages(
            client,
            query,
            page_size,
            {"export_through_event_seq": export_through_event_seq},
        ):
            ids.update(str(row[id_column]) for row in rows)
            progress.tick(len(rows))
        progress.done()

        if not ids:
            raise FastBootstrapError(
                f"{query.name} returned no {node_type} vertices at or before "
                f"event_seq {export_through_event_seq:,}. The memory table "
                "would be empty and every endpoint lookup would fail."
            )

        # `sorted(ids)` then `enumerate` -- byte for byte the rule
        # `bootstrap_remote` uses. The node pages already arrive ordered by
        # primary id, but re-sorting in Python is what makes the assignment a
        # function of the ID SET alone rather than of server page order, which
        # `gsql/README.md` explicitly refuses to guarantee.
        index[node_type] = {
            external_id: dense for dense, external_id in enumerate(sorted(ids))
        }

    return index


# ---------------------------------------------------------------------------
# 2. split cuts -- five point lookups instead of a walk
# ---------------------------------------------------------------------------


def _row_at(
    client: Client,
    *,
    after_event_seq: int,
    effective_stop: int,
) -> dict[str, Any] | None:
    """The first transaction at or after `after_event_seq`, as one point lookup.

    `gsql/export/exports_transactions.gsql` selects on the composite keyset

        event_seq > after_event_seq
        OR (event_seq == after_event_seq AND transaction_id > after_transaction_id)

    and `initial_cursor` starts `after_transaction_id` at "", which every real
    id sorts after. So the whole `event_seq == after_event_seq` group qualifies,
    the query's own `ORDER BY (event_seq, transaction_id)` puts it first, and
    `page_size=1` returns exactly the row AT that sequence -- not the row after
    it. That off-by-one is the entire subtlety here, and it is the same property
    `bootstrap_remote`'s long comment documents from the other side.
    """
    query = queries.get("tfgnn_export_transactions_page")
    cursor = initial_cursor(query)
    cursor.values["after_event_seq"] = after_event_seq

    response = client.run(
        query.name,
        query.bind(
            **cursor.values,
            export_through_event_seq=effective_stop,
            page_size=1,
        ),
    )
    if int(_control(response, "rows_returned")) == 0:
        return None
    rows = sort_page(
        _rows(response, query.rows_key or "transaction_rows"),
        query.sort_keys,
    )
    return rows[0] if rows else None


@dataclass(frozen=True, slots=True)
class _Cuts:
    first_seq: int
    expected_rows: int
    positions: list[int]
    #: The five raw timestamps, the last already carrying `bootstrap_remote`'s
    #: `+ 1`. Feed straight to `windowed_plan_from_cuts`.
    cuts: list[int]
    #: `cuts[2]` BEFORE `windowed_plan_from_cuts` separates collapsed cuts. This,
    #: not `plan.train.end_ts_ms`, is the encoder's fit boundary:
    #: `bootstrap_remote` fits against the raw measured timestamp, and the
    #: normalisation can move the plan's copy by a millisecond.
    train_end_ts_ms: int


def _split_cuts(
    client: Client,
    *,
    start_after_seq: int,
    effective_stop: int,
) -> _Cuts:
    """Reproduce `bootstrap_remote`'s cut arithmetic without reading the stream.

    The arithmetic is copied deliberately and must stay copied: the fractions,
    the `min(int(expected_rows * acc), expected_rows - 1)` clamp, the
    `expected_rows - 1` final position and the `+ 1` on the final cut are each
    load-bearing for where the four windows land.
    """
    first_row = _row_at(
        client,
        after_event_seq=start_after_seq,
        effective_stop=effective_stop,
    )
    if first_row is None:
        # The same sentence `bootstrap_remote` raises, so the two paths fail
        # alike and a runbook written for one applies to the other.
        raise FastBootstrapError(
            f"remote window ({start_after_seq:,}, {effective_stop:,}] returned "
            "no rows at all; check the sequence bounds against the graph"
        )

    first_seq = int(first_row["event_seq"])
    expected_rows = effective_stop - first_seq + 1
    if expected_rows < 4:
        raise FastBootstrapError(
            f"remote window holds only {expected_rows} row(s) "
            f"(first event_seq {first_seq:,}, stop {effective_stop:,}); "
            "need at least four to cut four windows"
        )

    positions = [0]
    acc = 0.0
    for fraction in FRACTIONS[:-1]:
        acc += fraction
        positions.append(
            min(
                int(expected_rows * acc),
                expected_rows - 1,
            )
        )
    positions.append(expected_rows - 1)

    cut_ts: dict[int, int] = {0: int(first_row["event_ts_ms"])}
    for position in positions:
        if position in cut_ts:
            continue
        wanted_seq = first_seq + position
        row = _row_at(
            client,
            after_event_seq=wanted_seq,
            effective_stop=effective_stop,
        )
        if row is None:
            raise FastBootstrapError(
                f"no transaction at event_seq {wanted_seq:,} (row position "
                f"{position:,} of the window). The window is shorter than "
                f"[{first_seq:,}, {effective_stop:,}] implies."
            )
        got = int(row["event_seq"])
        if got != wanted_seq:
            raise FastBootstrapError(
                f"event_seq is not dense at position {position:,}: asked for "
                f"{wanted_seq:,} and the graph returned {got:,}. The fast "
                "bootstrap relies on the measured gap-free sequence to turn a "
                "row position into a sequence."
            )
        cut_ts[position] = int(row["event_ts_ms"])

    cuts = [
        cut_ts[positions[0]],
        cut_ts[positions[1]],
        cut_ts[positions[2]],
        cut_ts[positions[3]],
        cut_ts[positions[4]] + 1,
    ]
    return _Cuts(
        first_seq=first_seq,
        expected_rows=expected_rows,
        positions=positions,
        cuts=cuts,
        train_end_ts_ms=cut_ts[positions[2]],
    )


# ---------------------------------------------------------------------------
# 3. encoder -- from one aggregate query
# ---------------------------------------------------------------------------


def _assert_columns_are_covered(
    categorical: tuple[str, ...],
    numeric: tuple[str, ...],
) -> None:
    """Refuse if the contract has grown past what the GSQL aggregates.

    A new feature column would reach `bootstrap_remote` automatically and reach
    this path not at all -- two encoders of different width from one run,
    surfacing as a shape error somewhere in the model if at all. Fail here
    instead, with the fix in the message.
    """
    missing = [c for c in numeric if c not in AGGREGATED_NUMERIC]
    missing += [c for c in categorical if c not in AGGREGATED_CATEGORICAL]
    if missing:
        raise FastBootstrapError(
            f"{STATS_QUERY} does not aggregate {sorted(missing)}. The GSQL "
            "names its columns literally; add them to "
            "gsql/validate/bootstrap_stats.gsql and to "
            "AGGREGATED_NUMERIC/AGGREGATED_CATEGORICAL, or run without "
            "--fast-bootstrap."
        )

    unsupported_tails = sorted(set(HEAVY_TAILED) - {"amount"})
    if unsupported_tails:
        raise FastBootstrapError(
            f"{STATS_QUERY} returns log moments and a PLE sample for 'amount' "
            f"only, but HEAVY_TAILED now also holds {unsupported_tails}. Those "
            "columns would silently lose their PLE block -- the encoding the "
            "measured event_only = 0.0031 failure was traced to. Extend the "
            "query or run without --fast-bootstrap."
        )

    unsupported_sentinels = sorted(
        set(SENTINEL_NUMERIC) - {"device_risk_score", "ip_risk_score"}
    )
    if unsupported_sentinels:
        raise FastBootstrapError(
            f"{STATS_QUERY} drops the -1 sentinel for 'device_risk_score' and "
            f"'ip_risk_score' only, but SENTINEL_NUMERIC now also holds "
            f"{unsupported_sentinels}. Their moments would be computed over the "
            "sentinel and would not match bootstrap_remote."
        )


def _population_std(row: dict[str, Any]) -> float:
    """`sqrt(m2 / count)` -- the same population std `_RunningMoments` returns.

    Read from `centered_sum_of_squares`, never from `value_sum_of_squares`. The
    uncentered form would need `E[x^2] - E[x]^2`, which cancels exactly where it
    matters most: the encoder DROPS a column at `std < 1e-9`, so a cancellation
    error there does not make a scale slightly wrong, it changes which columns
    exist.
    """
    count = int(row["value_count"])
    if count == 0:
        return 0.0
    m2 = float(row["centered_sum_of_squares"])
    if m2 <= 0.0:
        return 0.0
    return float(np.sqrt(m2 / count))


def _encoder_from_stats(
    stats: dict[str, Any],
    *,
    categorical: tuple[str, ...],
    numeric: tuple[str, ...],
) -> Encoder:
    """Rebuild the exact `Encoder` `EncoderFitter.finish()` would have produced.

    Every rule below is `EncoderFitter.finish`'s, in `EncoderFitter.finish`'s
    order -- including the order `dropped` is appended in (categoricals first,
    then numerics, each in contract order). `Encoder.dropped` is a tuple, and a
    reordering would read as a different encoder to anything comparing the two.
    """
    train_rows = int(stats["train_rows"])
    if train_rows == 0:
        # Same exception and same sentence as EncoderFitter.finish, so the two
        # paths are indistinguishable in the one case that matters most.
        raise BuildError("cannot fit the encoder: the remote training window is empty")

    numeric_stats: dict[str, dict[str, Any]] = stats["numeric_stats"]
    log_stats: dict[str, dict[str, Any]] = stats["log_stats"]
    vocabularies: dict[str, dict[str, int]] = stats["vocabularies"]

    dropped: list[str] = []
    vocab: dict[str, dict[str, int]] = {}
    live_cat: list[str] = []
    for col in categorical:
        observed = vocabularies.get(col)
        if observed is None:
            raise FastBootstrapError(f"{STATS_QUERY} returned no vocabulary for {col!r}")
        distinct = sorted(observed)
        if len(distinct) <= 1:
            dropped.append(col)
            continue
        # index 0 stays reserved for <unk>, exactly as in Encoder.fit: a
        # category first seen after the train window is a novelty signal, not a
        # missing value.
        vocab[col] = {value: i + 1 for i, value in enumerate(distinct)}
        live_cat.append(col)

    mean: dict[str, float] = {}
    std: dict[str, float] = {}
    ple_edges: dict[str, npt.NDArray[np.float64]] = {}
    log_mean: dict[str, float] = {}
    log_std: dict[str, float] = {}
    live_num: list[str] = []
    for col in numeric:
        row = numeric_stats.get(col)
        if row is None:
            raise FastBootstrapError(f"{STATS_QUERY} returned no moments for {col!r}")
        count = int(row["value_count"])
        deviation = _population_std(row)
        if count == 0 or deviation < 1e-9:
            dropped.append(col)
            continue
        mean[col] = float(row["mean"])
        std[col] = deviation
        live_num.append(col)

        if col in HEAVY_TAILED:
            logged = log_stats.get(col)
            if logged is None:
                raise FastBootstrapError(
                    f"{STATS_QUERY} returned no log_stats row for {col!r}, so "
                    "the PLE block cannot be built"
                )
            log_mean[col] = float(logged["mean"])
            logged_std = _population_std(logged)
            log_std[col] = logged_std if logged_std > 1e-9 else 1.0

            sample = np.asarray(stats["amount_sample"], dtype=np.float64)
            if sample.size == 0:
                raise FastBootstrapError(
                    f"{STATS_QUERY} returned an empty amount sample while "
                    f"{col!r} is live. The PLE grid is what makes any "
                    "train-quantile threshold linearly readable; refusing "
                    "rather than encoding without it."
                )
            # The SAME call EncoderFitter.finish makes -- same function, same
            # grid, a differently drawn sample. `np.unique` is not cosmetic:
            # `Encoder.width()` counts `1 + len(ple_edges[col])`, so a
            # duplicate edge that collapses on one path and not the other would
            # build a different model.
            ple_edges[col] = np.unique(np.quantile(sample, Encoder.PLE_QUANTILES))

    if dropped:
        print(f"  encoder: dropped {len(dropped)} dead column(s): {sorted(dropped)}")
    print(
        f"  encoder: fitted server-side on {train_rows:,} train rows "
        f"(exact moments and vocabularies; PLE quantiles from a "
        f"{len(stats['amount_sample']):,}-row deterministic sample)"
    )

    return Encoder(
        vocab=vocab,
        mean=mean,
        std=std,
        numeric=tuple(live_num),
        categorical=tuple(live_cat),
        dropped=tuple(dropped),
        ple_edges=ple_edges,
        log_mean=log_mean,
        log_std=log_std,
    )


def _read_stats(response: list[Any]) -> dict[str, Any]:
    """Flatten the query envelope, refusing on every sentinel it publishes."""
    for field, why in REFUSAL_FIELDS:
        value = int(_control(response, field))
        if value:
            raise FastBootstrapError(
                f"{STATS_QUERY} reported {field} = {value}: {why}. "
                "Refusing to build an encoder from this response; re-run "
                "without --fast-bootstrap."
            )

    # If this instance's log() were base 10, every log-space statistic would be
    # off by ln(10) and nothing else in the response would say so.
    probe = float(_control(response, "natural_log_probe_MUST_BE_ONE"))
    if not np.isclose(probe, 1.0, rtol=1e-9, atol=1e-9):
        raise FastBootstrapError(
            f"{STATS_QUERY} reported natural_log_probe = {probe!r}, expected "
            "1.0. This instance's log() is not the natural logarithm, so "
            "log_mean/log_std and the amount_log block would be wrong by a "
            "constant factor."
        )

    numeric_rows = _rows(response, "numeric_stats")
    if not numeric_rows:
        raise FastBootstrapError(f"{STATS_QUERY} returned no numeric_stats rows")
    log_rows = _rows(response, "log_stats")

    return {
        "train_rows": int(_control(response, "rows_in_range")),
        "rejected_rows": int(_control(response, "rows_after_ts_ceiling")),
        "min_event_seq": int(_control(response, "min_event_seq")),
        "max_event_seq": int(_control(response, "max_event_seq")),
        "min_rejected_event_seq": int(_control(response, "min_rejected_event_seq")),
        "max_rejected_event_seq": int(_control(response, "max_rejected_event_seq")),
        "max_event_ts_ms": int(_control(response, "max_event_ts_ms")),
        "amount_negative_count": int(_control(response, "amount_negative_count")),
        "amount_sample": [float(v) for v in _rows(response, "amount_sample")],
        "numeric_stats": {str(row["column_name"]): row for row in numeric_rows},
        "log_stats": {str(row["column_name"]): row for row in log_rows},
        "vocabularies": {
            column: {
                str(k): int(v)
                for k, v in dict(
                    _control(response, f"{column}_value_counts") or {}
                ).items()
            }
            for column in AGGREGATED_CATEGORICAL
        },
    }


def _assert_window_is_dense(stats: dict[str, Any], measured: _Cuts, stop: int) -> None:
    """The density proof, from the census the same scans already produced.

    `bootstrap_remote` asserts `seq == previous_seq + 1` on all 17.4M rows. The
    same fact follows here from three numbers, because `event_seq` is unique
    (`gsql/schema/schema.gsql`: "event_seq is unique, deterministic, dense"): a
    set of DISTINCT integers inside `[first, stop]` whose cardinality is
    `stop - first + 1`, and whose minimum and maximum are exactly the endpoints,
    IS the whole interval. Nothing weaker is claimed and nothing stronger is
    needed.

    The census covers the whole window even though the query's own
    `range_not_dense` check only sees the admitted (train) prefix: the rejected
    rows are counted and their sequence extent reported separately, so the two
    halves reconstruct the whole.
    """
    window_rows = stats["train_rows"] + stats["rejected_rows"]
    if window_rows != measured.expected_rows:
        raise FastBootstrapError(
            f"{STATS_QUERY} counted {window_rows:,} rows in "
            f"[{measured.first_seq:,}, {stop:,}] "
            f"({stats['train_rows']:,} train + {stats['rejected_rows']:,} "
            f"after the train cut) but the window implies "
            f"{measured.expected_rows:,}. Either the stop sequence is past the "
            "end of the graph, or writes occurred during the pass, or the "
            "sequence is not dense."
        )

    seen_min = stats["min_event_seq"]
    seen_max = max(stats["max_event_seq"], stats["max_rejected_event_seq"])
    if stats["train_rows"] == 0:
        seen_min = stats["min_rejected_event_seq"]
    if seen_min != measured.first_seq or seen_max != stop:
        raise FastBootstrapError(
            f"{STATS_QUERY} saw event_seq in [{seen_min:,}, {seen_max:,}] but "
            f"the point lookups measured [{measured.first_seq:,}, {stop:,}]. A "
            "row count alone cannot prove density without matching endpoints."
        )

    if stats["train_rows"] and stats["max_event_ts_ms"] >= measured.train_end_ts_ms:
        raise FastBootstrapError(
            f"{STATS_QUERY} admitted a row at event_ts_ms "
            f"{stats['max_event_ts_ms']:,}, at or past the exclusive train "
            f"boundary {measured.train_end_ts_ms:,}. The server-side bound is "
            "the whole leak-control argument; refusing rather than fitting on "
            "it."
        )


# ---------------------------------------------------------------------------
# the whole pre-pass
# ---------------------------------------------------------------------------


def fast_bootstrap(
    client: Client,
    *,
    cutoff_seq: int,
    start_after_seq: int,
    stop_after_seq: int | None,
    page_size: int,
    drop_columns: tuple[str, ...] = (),
    quantile_sample_size: int = 250_000,
) -> RemoteBootstrap:
    """Learn the entity index, split cuts, and train-only encoder WITHOUT a walk.

    Signature-compatible with `bootstrap_remote` and returns the same
    `RemoteBootstrap`, so it is a drop-in at the one call site in `stream_run`.
    """
    effective_stop = _effective_stop(cutoff_seq, stop_after_seq)

    if quantile_sample_size < 1:
        raise FastBootstrapError("quantile_sample_size must be >= 1")

    if STATS_QUERY not in client.installed_queries():
        raise FastBootstrapError(
            f"--fast-bootstrap needs {STATS_QUERY}, which is not installed on "
            "this graph. Run `make install-queries` (it creates "
            "gsql/validate/bootstrap_stats.gsql), or drop --fast-bootstrap to "
            "use the walking bootstrap_remote."
        )

    keep = [c for c in contract.model_feature_columns() if c not in drop_columns]
    if drop_columns:
        print(f"  feature-ablation control: dropping {sorted(drop_columns)}")
    categorical = tuple(c for c in keep if c in set(AGGREGATED_CATEGORICAL))
    numeric = tuple(c for c in keep if c not in categorical)
    _assert_columns_are_covered(categorical, numeric)

    print("fast bootstrap (server-side aggregates, no stream walk):", flush=True)

    # -- 1. entity index, from the node pages ------------------------------
    index = _entity_index(
        client,
        export_through_event_seq=effective_stop,
        page_size=page_size,
    )

    # -- 2. split cuts, from five point lookups ----------------------------
    measured = _split_cuts(
        client,
        start_after_seq=start_after_seq,
        effective_stop=effective_stop,
    )
    plan = windowed_plan_from_cuts(measured.cuts)

    # -- 3. encoder, from one aggregate query ------------------------------
    #
    # `after_event_seq` is EXCLUSIVE in this query and `bootstrap_remote`'s
    # window is INCLUSIVE of `first_seq`, so the bound is `first_seq - 1`.
    # Passing `start_after_seq` instead would work by accident whenever a row
    # exists at exactly that sequence and would silently drop the window's first
    # row whenever `first_seq > start_after_seq + 1`.
    #
    # `amount_sample_target` is 0 when `amount` was ablated away: there is no
    # PLE block to build, and shipping 250k doubles for nothing is the exact
    # waste this change exists to remove.
    sample_target = quantile_sample_size if "amount" in numeric else 0
    stats_query = queries.get(STATS_QUERY)
    response = client.run_detached(
        stats_query.name,
        stats_query.bind(
            after_event_seq=measured.first_seq - 1,
            through_event_seq=effective_stop,
            train_end_ts_ms=measured.train_end_ts_ms,
            amount_sample_target=sample_target,
            amount_sample_max=int(sample_target * SAMPLE_CAP_RATIO),
            max_distinct_per_categorical=MAX_DISTINCT_PER_CATEGORICAL,
        ),
    )
    stats = _read_stats(response)
    _assert_window_is_dense(stats, measured, effective_stop)

    if stats["amount_negative_count"]:
        print(
            f"  note: {stats['amount_negative_count']:,} train rows carry a "
            "negative amount. log1p(clip(amount, 0, None)) sends those to 0.0 "
            "on both paths, so the log block agrees, but the corpus was "
            "measured without them -- check the PLE edges in verify_bootstrap."
        )

    encoder = _encoder_from_stats(
        stats,
        categorical=categorical,
        numeric=numeric,
    )

    for node_type, ids in index.items():
        print(
            f"  {node_type}: {len(ids):,} entities (superset -- every vertex "
            f"first seen at or before event_seq {effective_stop:,})"
        )
    print(f"  window: {measured.expected_rows:,} rows")
    print(
        f"  train bound: event_ts_ms < {measured.train_end_ts_ms:,} "
        f"-> {stats['train_rows']:,} rows fitted, "
        f"{stats['rejected_rows']:,} held out "
        f"({100 * stats['train_rows'] / max(measured.expected_rows, 1):.1f}% "
        "of the window)"
    )

    return RemoteBootstrap(
        index=index,
        plan=plan,
        encoder=encoder,
        rows=measured.expected_rows,
    )
