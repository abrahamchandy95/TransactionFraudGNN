"""The event stream, delivered a page at a time over the API.

THE ARCHITECTURAL POINT
-----------------------
Nothing here downloads the graph. A `StreamSource` holds one keyset cursor and
one page of rows, and yields batches as they arrive. Resident cost is
`O(page_size)`, not `O(events)`, so a 43.8M-event stream and a 43.8-billion-event
stream cost the same to iterate.

That matters for more than tidiness. A TGN's memory at event *n* depends on
event *n-1*, so **every event must be visited, in order** -- but "visited in
order" is a *streaming* requirement, not a *download* requirement. Those two
were conflated in the previous design, which materialized the corpus to Parquet
before the first batch could run.

LOCKSTEP PAGING, AND WHY NO NEW GSQL IS NEEDED
-----------------------------------------------
The event export is deliberately normalized: `tfgnn_export_transactions_page`
carries the row features and `tfgnn_export_event_relations_page` carries the
endpoints. Both take the SAME `(after_event_seq, after_transaction_id)` cursor,
both order by `(event_seq, transaction_id)`, and both advance the cursor by
*transaction*. So page *k* of one covers exactly the transactions of page *k* of
the other, and the join is positional rather than a hash join over the corpus.

That is what makes a streaming loader possible against the query surface as it
already exists -- two REST calls per page, no new query, no join table.

WHAT IS AND IS NOT CACHED
-------------------------
A TGN needs several epochs, and re-paging 43.8M events from REST every epoch
would be absurd. `CachedStreamSource` replays Parquet written by a previous pass.
The cache is an **optimization, not the architecture**: `StreamSource` alone is
sufficient, and at serving time there is no cache at all -- one authorization is
one `tfgnn_get_temporal_context` call.
"""

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
import time

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from tfgnn import contract
from tfgnn.data.load import Encoder, EncoderFitter
from tfgnn.data.splits import SplitPlan, windowed_plan_from_cuts
from tfgnn.export.pager import (
    Cursor,
    _control,
    _rows,
    initial_cursor,
    sort_page,
)
from tfgnn.tigergraph import queries
from tfgnn.tigergraph.client import Client

IntArray = npt.NDArray[np.int64]

#: Endpoint relation -> the node type it resolves to.
ENDPOINT_RELATIONS: dict[str, str] = {
    "Transaction_Used_Card": "Card",
    "Transaction_At_Merchant": "Merchant",
    "Transaction_Used_Device": "Device",
}


class _Progress:
    """Rate-limited page counter, so a long pass is never silent.

    A 2M-row window is 201 pages at ~15-25 s each: 45-120 minutes during which
    the previous code printed nothing between its header and its summary. That
    is indistinguishable from a hang, and the natural reaction -- kill it and
    check the server -- costs the whole pass. Printing every `every_s` seconds
    is enough to show liveness without turning a log into a scroll.
    """

    def __init__(self, label: str, every_s: float = 30.0) -> None:
        self.label = label
        self.every_s = every_s
        self.started = time.monotonic()
        self.last = self.started
        self.pages = 0
        self.rows = 0

    def tick(self, rows: int, expected_rows: int | None = None) -> None:
        self.pages += 1
        self.rows += rows
        now = time.monotonic()
        if now - self.last < self.every_s:
            return
        self.last = now
        elapsed = now - self.started
        rate = self.rows / elapsed if elapsed > 0 else 0.0
        eta = ""
        if expected_rows and rate > 0 and expected_rows > self.rows:
            eta = f", ~{(expected_rows - self.rows) / rate / 60:.0f} min left"
        print(
            f"    {self.label}: {self.pages} pages, {self.rows:,} rows, "
            f"{rate:,.0f} rows/s, {elapsed / 60:.1f} min elapsed{eta}",
            flush=True,
        )

    def done(self) -> None:
        elapsed = time.monotonic() - self.started
        rate = self.rows / elapsed if elapsed > 0 else 0.0
        print(
            f"    {self.label}: done -- {self.pages} pages, {self.rows:,} rows "
            f"in {elapsed / 60:.1f} min ({rate:,.0f} rows/s)",
            flush=True,
        )


class StreamError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class RemoteBootstrap:
    """Small, reusable metadata learned from one bounded remote pre-pass."""

    index: dict[str, dict[str, int]]
    plan: SplitPlan
    encoder: Encoder
    rows: int


def _effective_stop(
    cutoff_seq: int,
    stop_after_seq: int | None,
) -> int:
    stop = cutoff_seq if stop_after_seq is None else min(cutoff_seq, stop_after_seq)
    if stop < 1:
        raise StreamError(f"effective stop sequence must be positive, got {stop}")
    return stop


def _topology_pages(
    client: Client,
    *,
    cutoff_seq: int,
    start_after_seq: int,
    stop_after_seq: int | None,
    page_size: int,
) -> Iterator[tuple[list[dict], list[dict]]]:
    """Yield aligned transaction/relation pages without labels or disk writes."""
    tx_q = queries.get("tfgnn_export_transactions_page")
    rel_q = queries.get("tfgnn_export_event_relations_page")
    effective_stop = _effective_stop(
        cutoff_seq,
        stop_after_seq,
    )
    size = min(
        page_size,
        tx_q.max_page_size,
        rel_q.max_page_size,
    )
    if size < 1:
        raise StreamError(f"page_size must be >= 1, got {page_size}")

    tx_cur = initial_cursor(tx_q)
    tx_cur.values["after_event_seq"] = start_after_seq
    rel_cur = Cursor(dict(tx_cur.values))

    while True:
        tx = client.run(
            tx_q.name,
            tx_q.bind(
                **tx_cur.values,
                export_through_event_seq=effective_stop,
                page_size=size,
            ),
        )
        if int(_control(tx, "rows_returned")) == 0:
            return
        rows = sort_page(
            _rows(tx, "transaction_rows"),
            tx_q.sort_keys,
        )

        rel = client.run(
            rel_q.name,
            rel_q.bind(
                **rel_cur.values,
                export_through_event_seq=effective_stop,
                page_size=size,
            ),
        )
        rel_rows = sort_page(
            _rows(rel, "event_relation_rows"),
            rel_q.sort_keys,
        )
        yield rows, rel_rows

        tx_cur = tx_cur.advance(tx, tx_q.cursor)
        rel_cur = rel_cur.advance(rel, rel_q.cursor)


def bootstrap_remote(
    client: Client,
    *,
    cutoff_seq: int,
    start_after_seq: int,
    stop_after_seq: int | None,
    page_size: int,
    drop_columns: tuple[str, ...] = (),
    quantile_sample_size: int = 250_000,
) -> RemoteBootstrap:
    """Learn the entity index, split cuts, and train-only encoder remotely.

    This is one read-only pre-pass over the selected event window. It writes no
    Parquet and retains only the active entity ids, one timestamp group, exact
    running moments/vocabularies, and a bounded ``amount`` quantile reservoir.
    """
    effective_stop = _effective_stop(
        cutoff_seq,
        stop_after_seq,
    )

    # THE WINDOW IS INCLUSIVE OF ITS FIRST ROW, AND THAT ROW IS NOT
    # `start_after_seq + 1`.
    #
    # The keyset predicate is composite (`gsql/export/exports_transactions.gsql`):
    #     event_seq > after_event_seq
    #     OR (event_seq == after_event_seq AND transaction_id > after_transaction_id)
    # and `initial_cursor` starts `after_transaction_id` at "", which every real
    # id sorts after. So the whole `event_seq == start_after_seq` group comes
    # back and the window is [start_after_seq, effective_stop] -- one row more
    # than the subtraction suggests. Measured: the 2M export run with
    # start 36,779,423 / stop 38,779,423 holds 2,000,001 rows, min seq exactly
    # 36,779,423.
    #
    # The first sequence is therefore LEARNED from the first row rather than
    # derived. At `start_after_seq = 0` no row 0 exists and the stream simply
    # begins at the lowest sequence the graph holds, so arithmetic on the
    # parameter is wrong in that direction too.
    fractions = (0.15, 0.55, 0.15, 0.15)
    expected_rows = 0
    positions: list[int] = []
    wanted: set[int] = set()
    train_cut_position = 0
    first_seq: int | None = None

    def plan_positions(first: int) -> None:
        """Fix the row-quantile cut positions once the window's start is known."""
        nonlocal expected_rows, positions, wanted, train_cut_position

        expected_rows = effective_stop - first + 1
        if expected_rows < 4:
            raise StreamError(
                f"remote window holds only {expected_rows} row(s) "
                f"(first event_seq {first:,}, stop {effective_stop:,}); "
                "need at least four to cut four windows"
            )

        positions = [0]
        acc = 0.0
        for fraction in fractions[:-1]:
            acc += fraction
            positions.append(
                min(
                    int(expected_rows * acc),
                    expected_rows - 1,
                )
            )
        positions.append(expected_rows - 1)

        wanted = set(positions)
        train_cut_position = positions[2]

    cut_ts: dict[int, int] = {}

    keep = [c for c in contract.model_feature_columns() if c not in drop_columns]
    if drop_columns:
        print(f"  feature-ablation control: dropping {sorted(drop_columns)}")

    categorical = tuple(
        c
        for c in keep
        if c
        in {
            "currency",
            "entry_mode",
            "merchant_category_code",
        }
    )
    numeric = tuple(c for c in keep if c not in categorical)
    fitter = EncoderFitter(
        categorical=categorical,
        numeric=numeric,
        quantile_sample_size=quantile_sample_size,
    )

    entity_ids: dict[str, set[str]] = {
        node_type: set() for node_type in ENDPOINT_RELATIONS.values()
    }
    fit_buffer: list[dict] = []
    pending_group: list[dict] = []
    pending_ts: int | None = None
    fit_finished = False
    count = 0
    previous_seq = start_after_seq

    def flush_fit_buffer() -> None:
        nonlocal fit_buffer
        if fit_buffer:
            fitter.update(pa.Table.from_pylist(fit_buffer))
            fit_buffer = []

    def finish_group(end_position: int) -> None:
        nonlocal pending_group, fit_finished
        if not pending_group or fit_finished:
            pending_group = []
            return

        if end_position <= train_cut_position:
            fit_buffer.extend(pending_group)
            if len(fit_buffer) >= 50_000:
                flush_fit_buffer()
        else:
            # The group containing the row-quantile boundary is deliberately
            # excluded in full, matching Encoder.fit(ts < train_end_ts_ms).
            flush_fit_buffer()
            fit_finished = True

        pending_group = []

    print("remote bootstrap (no local snapshot):", flush=True)
    progress = _Progress("bootstrap")
    for rows, rel_rows in _topology_pages(
        client,
        cutoff_seq=cutoff_seq,
        start_after_seq=start_after_seq,
        stop_after_seq=stop_after_seq,
        page_size=page_size,
    ):
        for relation in rel_rows:
            node_type = ENDPOINT_RELATIONS.get(str(relation["relation_type"]))
            if node_type is not None:
                entity_ids[node_type].add(str(relation["target_id"]))

        for row in rows:
            seq = int(row["event_seq"])
            if first_seq is None:
                first_seq = seq
                plan_positions(seq)
                previous_seq = seq - 1
            if seq != previous_seq + 1:
                raise StreamError(
                    f"event_seq is not dense at {seq:,}; "
                    f"expected {previous_seq + 1:,}. "
                    "The remote bootstrap relies on the measured "
                    "gap-free sequence."
                )
            previous_seq = seq

            ts = int(row["event_ts_ms"])
            if count in wanted:
                cut_ts[count] = ts

            if pending_ts is None:
                pending_ts = ts
            elif ts != pending_ts:
                finish_group(count)
                pending_ts = ts

            if not fit_finished:
                pending_group.append({column: row[column] for column in keep})

            count += 1

        progress.tick(len(rows), expected_rows or None)

    progress.done()
    finish_group(count)
    flush_fit_buffer()

    if first_seq is None:
        raise StreamError(
            f"remote window ({start_after_seq:,}, {effective_stop:,}] returned "
            "no rows at all; check the sequence bounds against the graph"
        )

    if count != expected_rows:
        raise StreamError(
            f"remote bootstrap read {count:,} rows but the window "
            f"[{first_seq:,}, {effective_stop:,}] implies {expected_rows:,}. "
            "Either the stop sequence is past the end of the graph, or writes "
            "occurred during the pass, or the sequence is not dense."
        )

    missing = [position for position in positions if position not in cut_ts]
    if missing:
        raise StreamError(f"failed to observe split positions {missing}")

    cuts = [
        cut_ts[positions[0]],
        cut_ts[positions[1]],
        cut_ts[positions[2]],
        cut_ts[positions[3]],
        cut_ts[positions[4]] + 1,
    ]
    plan = windowed_plan_from_cuts(cuts)
    encoder = fitter.finish()

    index = {
        node_type: {external_id: dense for dense, external_id in enumerate(sorted(ids))}
        for node_type, ids in entity_ids.items()
    }

    for node_type, ids in index.items():
        print(f"  {node_type}: {len(ids):,} active entities")
    print(f"  window: {count:,} rows")

    return RemoteBootstrap(
        index=index,
        plan=plan,
        encoder=encoder,
        rows=count,
    )


@dataclass(slots=True)
class EventPage:
    """One page of the stream: rows, endpoints, labels, all positionally aligned."""

    transaction_id: list[str]
    event_seq: IntArray
    ts_ms: IntArray
    event_features: npt.NDArray[np.float32]
    label: npt.NDArray[np.bool_]
    label_available_ts_ms: IntArray
    #: node type -> dense entity index per row (-1 where absent)
    endpoints: dict[str, IntArray]

    def __len__(self) -> int:
        return int(self.event_seq.size)


class StreamSource(ABC):
    """Yields `EventPage`s in non-decreasing `event_seq` order."""

    @abstractmethod
    def pages(self) -> Iterator[EventPage]: ...

    @abstractmethod
    def reset(self) -> None: ...


@dataclass(slots=True)
class RemoteStreamSource(StreamSource):
    """Pages the live instance. O(page_size) resident, whatever the stream size."""

    client: Client
    encoder: Encoder
    index: dict[str, dict[str, int]]
    cutoff_seq: int
    labels_as_of_seq: int
    labels_as_of_ts_ms: int
    start_after_seq: int = 0
    stop_after_seq: int | None = None
    page_size: int = 10_000
    #: Optional legacy cache. Remote training passes None and writes nothing.
    cache_dir: Path | None = None
    categorical: tuple[str, ...] = ()
    numeric: tuple[str, ...] = ()
    _shard: int = field(default=0, init=False)

    def reset(self) -> None:
        self._shard = 0

    def pages(self) -> Iterator[EventPage]:
        tx_q = queries.get("tfgnn_export_transactions_page")
        rel_q = queries.get("tfgnn_export_event_relations_page")
        lab_q = queries.get("tfgnn_export_labels_page")

        effective_stop = _effective_stop(
            self.cutoff_seq,
            self.stop_after_seq,
        )
        size = min(
            self.page_size,
            tx_q.max_page_size,
            rel_q.max_page_size,
            lab_q.max_page_size,
        )
        if size < 1:
            raise StreamError(f"page_size must be >= 1, got {self.page_size}")

        tx_cur = initial_cursor(tx_q)
        tx_cur.values["after_event_seq"] = self.start_after_seq
        rel_cur = Cursor(dict(tx_cur.values))
        lab_cur = Cursor(dict(tx_cur.values))
        progress = _Progress("stream")

        while True:
            tx = self.client.run(
                tx_q.name,
                tx_q.bind(
                    **tx_cur.values,
                    export_through_event_seq=effective_stop,
                    page_size=size,
                ),
            )
            if int(_control(tx, "rows_returned")) == 0:
                return
            rows = sort_page(
                _rows(tx, "transaction_rows"),
                tx_q.sort_keys,
            )

            rel = self.client.run(
                rel_q.name,
                rel_q.bind(
                    **rel_cur.values,
                    export_through_event_seq=effective_stop,
                    page_size=size,
                ),
            )
            rel_rows = sort_page(
                _rows(rel, "event_relation_rows"),
                rel_q.sort_keys,
            )

            lab = self.client.run(
                lab_q.name,
                lab_q.bind(
                    **lab_cur.values,
                    export_through_event_seq=effective_stop,
                    labels_as_of_event_seq=self.labels_as_of_seq,
                    labels_as_of_ts_ms=self.labels_as_of_ts_ms,
                    page_size=size,
                ),
            )
            lab_rows = sort_page(
                _rows(lab, "label_rows"),
                lab_q.sort_keys,
            )

            page = self._assemble(
                rows,
                rel_rows,
                lab_rows,
            )
            progress.tick(len(rows))

            if self.cache_dir is not None:
                self._write_cache(
                    rows,
                    rel_rows,
                    lab_rows,
                )

            yield page

            tx_cur = tx_cur.advance(
                tx,
                tx_q.cursor,
            )
            rel_cur = rel_cur.advance(
                rel,
                rel_q.cursor,
            )
            # The labels page filters to mature rows server-side, so it may
            # return fewer rows than the transactions page and its OWN next
            # cursor would run ahead into transactions this page never covered.
            # Realigning it to the transaction cursor every page is what keeps
            # the three walks over one window; advancing it by its own cursor
            # first would be dead work whose only possible effect is to raise
            # from _control() when a control field is absent.
            lab_cur = Cursor(dict(tx_cur.values))

            if (
                self.stop_after_seq is not None
                and int(tx_cur.values["after_event_seq"]) >= self.stop_after_seq
            ):
                return

    def _assemble(
        self,
        rows: list[dict],
        rel_rows: list[dict],
        lab_rows: list[dict],
    ) -> EventPage:
        n = len(rows)
        transaction_ids = [str(row["transaction_id"]) for row in rows]
        row_of = {
            transaction_id: position
            for position, transaction_id in enumerate(transaction_ids)
        }

        endpoints = {
            node_type: np.full(
                n,
                -1,
                dtype=np.int64,
            )
            for node_type in ENDPOINT_RELATIONS.values()
        }

        for relation in rel_rows:
            node_type = ENDPOINT_RELATIONS.get(str(relation["relation_type"]))
            if node_type is None:
                continue

            position = row_of.get(str(relation["source_id"]))
            if position is None:
                continue

            external_id = str(relation["target_id"])
            dense = self.index[node_type].get(external_id)
            if dense is None:
                raise StreamError(
                    f"{node_type} id {external_id!r} appeared after "
                    "remote bootstrap; the graph changed between passes"
                )

            endpoints[node_type][position] = dense

        label = np.zeros(n, dtype=bool)
        available = np.zeros(
            n,
            dtype=np.int64,
        )
        for row in lab_rows:
            position = row_of.get(str(row["transaction_id"]))
            if position is not None:
                label[position] = bool(int(row[contract.LABEL]))
                available[position] = int(row["label_available_ts_ms"])

        return self._encode_page(
            rows,
            transaction_ids,
            endpoints,
            label,
            available,
        )

    def _assemble_fused(
        self,
        rows: list[dict],
        endpoint_rows: list[dict],
        label_rows: list[dict],
    ) -> EventPage:
        """Assemble one `tfgnn_export_fill_page_range` page: joins by event_seq.

        The fused query's endpoint and label rows carry NO transaction_id --
        `event_seq` is unique (schema contract, enforced at delivery by the
        parallel reader's density check), so it is the join key and the string
        `row_of` dict of `_assemble` becomes an int-keyed position map. Both
        side lists are order-independent (each (row, relation) slot is written
        at most once under the cardinality contract), so unlike the transaction
        rows they arrive unsorted and need no `sort_page` repair.
        """
        n = len(rows)
        transaction_ids = [str(row["transaction_id"]) for row in rows]
        position_of = {
            int(row["event_seq"]): position for position, row in enumerate(rows)
        }

        endpoints = {
            node_type: np.full(
                n,
                -1,
                dtype=np.int64,
            )
            for node_type in ENDPOINT_RELATIONS.values()
        }

        for relation in endpoint_rows:
            node_type = ENDPOINT_RELATIONS.get(str(relation["relation_type"]))
            if node_type is None:
                continue

            position = position_of.get(int(relation["event_seq"]))
            if position is None:
                continue

            external_id = str(relation["target_id"])
            dense = self.index[node_type].get(external_id)
            if dense is None:
                raise StreamError(
                    f"{node_type} id {external_id!r} appeared after "
                    "remote bootstrap; the graph changed between passes"
                )

            endpoints[node_type][position] = dense

        label = np.zeros(n, dtype=bool)
        available = np.zeros(
            n,
            dtype=np.int64,
        )
        for row in label_rows:
            position = position_of.get(int(row["event_seq"]))
            if position is not None:
                label[position] = bool(int(row[contract.LABEL]))
                available[position] = int(row["label_available_ts_ms"])

        return self._encode_page(
            rows,
            transaction_ids,
            endpoints,
            label,
            available,
        )

    def _encode_page(
        self,
        rows: list[dict],
        transaction_ids: list[str],
        endpoints: dict[str, IntArray],
        label: npt.NDArray[np.bool_],
        available: IntArray,
    ) -> EventPage:
        """The shared tail of `_assemble` and `_assemble_fused`: encode and box.

        One implementation on purpose: the fused and split paths must produce
        byte-identical pages, and the encode + contract assertions are where a
        drifted copy would hide.
        """
        table = pa.Table.from_pylist(rows)
        event_features, feature_names = self.encoder.transform(table)
        contract.assert_no_forbidden(
            feature_names,
            "EventPage.event_features",
        )
        contract.assert_no_raw_clocks(
            feature_names,
            "EventPage.event_features",
        )

        return EventPage(
            transaction_id=transaction_ids,
            event_seq=np.array(
                [int(row["event_seq"]) for row in rows],
                dtype=np.int64,
            ),
            ts_ms=np.array(
                [int(row["event_ts_ms"]) for row in rows],
                dtype=np.int64,
            ),
            event_features=event_features,
            label=label,
            label_available_ts_ms=available,
            endpoints=endpoints,
        )

    def _write_cache(
        self,
        rows: list[dict],
        rel_rows: list[dict],
        lab_rows: list[dict],
    ) -> None:
        assert self.cache_dir is not None

        payloads = (
            ("transactions", rows),
            ("event_relations", rel_rows),
            ("labels", lab_rows),
        )
        for name, payload in payloads:
            if not payload:
                continue

            directory = self.cache_dir / name
            directory.mkdir(
                parents=True,
                exist_ok=True,
            )
            pq.write_table(
                pa.Table.from_pylist(payload),
                directory / f"part-{self._shard:05d}.parquet",
                compression="zstd",
            )

        self._shard += 1


@dataclass(slots=True)
class CachedStreamSource(StreamSource):
    """Replays a Parquet cache in stream order, one page at a time.

    This remains available only for explicit compatibility/debug runs.
    The Makefile and the default command use `RemoteStreamSource`.
    """

    snapshot: Path
    encoder: Encoder
    index: dict[str, dict[str, int]]
    page_size: int = 10_000
    categorical: tuple[str, ...] = ()
    numeric: tuple[str, ...] = ()
    _endpoints: dict[str, dict[str, int]] = field(
        default_factory=dict,
        init=False,
    )
    _labels: dict[str, tuple[bool, int]] = field(
        default_factory=dict,
        init=False,
    )

    def reset(self) -> None:
        pass

    def _load_sidecars(self) -> None:
        """Load the compatibility cache's relation and label sidecars."""
        if self._endpoints:
            return

        rel = ds.dataset(
            self.snapshot / "event_relations",
            format="parquet",
        ).to_table(
            columns=[
                "source_id",
                "relation_type",
                "target_id",
            ]
        )
        sources = rel.column("source_id").to_pylist()
        relation_types = rel.column("relation_type").to_pylist()
        targets = rel.column("target_id").to_pylist()

        for node_type in ENDPOINT_RELATIONS.values():
            self._endpoints[node_type] = {}

        for source, relation_type, target in zip(
            sources,
            relation_types,
            targets,
        ):
            node_type = ENDPOINT_RELATIONS.get(str(relation_type))
            if node_type is None:
                continue

            dense = self.index[node_type].get(str(target))
            if dense is not None:
                self._endpoints[node_type][str(source)] = dense

        lab = ds.dataset(
            self.snapshot / "labels",
            format="parquet",
        ).to_table(
            columns=[
                "transaction_id",
                contract.LABEL,
                "label_available_ts_ms",
            ]
        )

        for transaction_id, target, available in zip(
            lab.column("transaction_id").to_pylist(),
            lab.column(contract.LABEL).to_pylist(),
            lab.column("label_available_ts_ms").to_pylist(),
        ):
            self._labels[str(transaction_id)] = (
                bool(int(target)),
                int(available),
            )

    def pages(self) -> Iterator[EventPage]:
        """Yield cached pages in stream order."""
        self._load_sidecars()
        keep = [
            column for column in contract.TRANSACTION_COLUMNS if column != "event_time"
        ]
        table = ds.dataset(
            self.snapshot / "transactions",
            format="parquet",
        ).to_table(columns=keep)

        seq = np.asarray(
            table.column("event_seq").to_pylist(),
            dtype=np.int64,
        )
        if seq.size > 1 and not bool((np.diff(seq) > 0).all()):
            print(
                f"  cache is not in stream order; sorting {table.num_rows:,} rows once"
            )
            order = pa.compute.sort_indices(
                table,
                sort_keys=[
                    ("event_ts_ms", "ascending"),
                    ("transaction_id", "ascending"),
                ],
            )
            table = table.take(order)

        for lower in range(
            0,
            table.num_rows,
            self.page_size,
        ):
            yield self._assemble(
                table.slice(
                    lower,
                    self.page_size,
                )
            )

    def _assemble(
        self,
        table: pa.Table,
    ) -> EventPage:
        n = table.num_rows
        transaction_ids = [
            str(transaction_id)
            for transaction_id in table.column("transaction_id").to_pylist()
        ]

        endpoints: dict[str, IntArray] = {}
        for node_type in ENDPOINT_RELATIONS.values():
            lookup = self._endpoints.get(
                node_type,
                {},
            )
            endpoints[node_type] = np.fromiter(
                (lookup.get(transaction_id, -1) for transaction_id in transaction_ids),
                dtype=np.int64,
                count=n,
            )

        label = np.fromiter(
            (
                self._labels.get(
                    transaction_id,
                    (False, 0),
                )[0]
                for transaction_id in transaction_ids
            ),
            dtype=bool,
            count=n,
        )
        available = np.fromiter(
            (
                self._labels.get(
                    transaction_id,
                    (False, 0),
                )[1]
                for transaction_id in transaction_ids
            ),
            dtype=np.int64,
            count=n,
        )

        event_features, feature_names = self.encoder.transform(table)
        contract.assert_no_forbidden(
            feature_names,
            "EventPage.event_features",
        )
        contract.assert_no_raw_clocks(
            feature_names,
            "EventPage.event_features",
        )

        return EventPage(
            transaction_id=transaction_ids,
            event_seq=np.asarray(
                table.column("event_seq").to_pylist(),
                dtype=np.int64,
            ),
            ts_ms=np.asarray(
                table.column("event_ts_ms").to_pylist(),
                dtype=np.int64,
            ),
            event_features=event_features,
            label=label,
            label_available_ts_ms=available,
            endpoints=endpoints,
        )


@dataclass(slots=True)
class ReplayStreamSource(StreamSource):
    """Page once from the API, then replay the ENCODED pages from RAM.

    WHY THIS EXISTS, AND WHY IT IS NOT A CACHE
    -------------------------------------------
    A TGN's memory at event *n* depends on event *n-1*, so an epoch is one
    ordered pass over the stream -- and it needs several epochs. With no reuse
    at all, every epoch re-pages the whole window over REST: measured, ~50 min
    per pass for a 2M-event window, so 20 epochs plus the evaluation pass is
    ~18 hours of pure transport for one seed.

    This holds the pages after the first pass and yields them again. It writes
    NOTHING to disk -- that is the entire point, and it is why this is not
    `CachedStreamSource`, which persists Parquet. Resident cost is bounded and
    reported, and when the window does not fit the retained copy is dropped and
    the inner source is re-paged, loudly, rather than silently exhausting RAM.

    What is retained is the ENCODED page -- float32 features and int64 ids, not
    JSON. `transaction_id` is dropped because nothing downstream of assembly
    reads it (the label join already happened) and a list of 2M Python strings
    would cost more than every tensor combined.
    """

    inner: StreamSource
    #: Refuse to retain more than this many events. 4M events of encoded
    #: features is roughly 1 GB at the current width; past that, re-paging is
    #: the lesser evil and the user is told which one they got.
    max_rows: int = 4_000_000
    _pages: list[EventPage] = field(default_factory=list, init=False)
    _complete: bool = field(default=False, init=False)
    _rows: int = field(default=0, init=False)

    def reset(self) -> None:
        self.inner.reset()

    def _bytes(self) -> int:
        total = 0
        for page in self._pages:
            total += page.event_features.nbytes + page.event_seq.nbytes + page.ts_ms.nbytes
            total += page.label.nbytes + page.label_available_ts_ms.nbytes
            total += sum(v.nbytes for v in page.endpoints.values())
        return total

    def pages(self) -> Iterator[EventPage]:
        if self._complete:
            yield from self._pages
            return

        # First pass: stream from the inner source and retain as we go.
        self._pages = []
        self._rows = 0
        retaining = True

        for page in self.inner.pages():
            if retaining:
                self._rows += len(page)
                if self._rows > self.max_rows:
                    print(
                        f"  replay: window exceeds --max-replay-rows "
                        f"({self.max_rows:,}); dropping the retained copy and "
                        "re-paging every epoch instead"
                    )
                    self._pages = []
                    retaining = False
                else:
                    # transaction_id is assembly-local; dropping it is what
                    # keeps this tensors-only.
                    self._pages.append(
                        EventPage(
                            transaction_id=[],
                            event_seq=page.event_seq,
                            ts_ms=page.ts_ms,
                            event_features=page.event_features,
                            label=page.label,
                            label_available_ts_ms=page.label_available_ts_ms,
                            endpoints=page.endpoints,
                        )
                    )
            yield page

        self._complete = retaining
        if self._complete:
            print(
                f"  replay: holding {self._rows:,} encoded events in RAM "
                f"({self._bytes() / 2**20:.0f} MB); later epochs make no REST "
                "calls and write nothing to disk"
            )


@dataclass(slots=True)
class MaskedStreamSource(StreamSource):
    """One column-ablation view of another source, sharing its pages.

    WHY THIS IS EXACT, NOT AN APPROXIMATION
    ----------------------------------------
    `EncoderFitter` computes every column's statistics independently -- its own
    moments, its own vocabulary, its own PLE reservoir. So "fit an encoder
    without `amount`" and "fit with everything, then delete `amount`'s output
    columns" produce bit-identical matrices for the surviving columns. Verified:
    max absolute difference 0.0 across every column and row.

    That equivalence is what lets one bootstrap and one REST pass serve the main
    run AND its ablation controls. Before this, `make control` was a separate
    process: it re-paged the whole window to re-fit an encoder that differed
    from the original only by a column it was going to drop anyway -- about
    three hours of transport to answer a question that takes 22 seconds of
    compute once the stream is in RAM.
    """

    inner: StreamSource
    #: Column positions to KEEP, as indices into `EventPage.event_features`.
    keep: npt.NDArray[np.int64]

    def reset(self) -> None:
        self.inner.reset()

    def pages(self) -> Iterator[EventPage]:
        for page in self.inner.pages():
            yield EventPage(
                transaction_id=page.transaction_id,
                event_seq=page.event_seq,
                ts_ms=page.ts_ms,
                event_features=page.event_features[:, self.keep],
                label=page.label,
                label_available_ts_ms=page.label_available_ts_ms,
                endpoints=page.endpoints,
            )


def column_mask(encoder: Encoder, drop: tuple[str, ...]) -> tuple[npt.NDArray[np.int64], tuple[str, ...]]:
    """Indices of the encoder's output columns that survive dropping `drop`.

    A source column expands to several output columns -- `amount` becomes
    `amount`, `amount_log` and thirteen `amount_pleN` blocks -- so the match is
    on the name prefix, exactly as `Encoder.transform` names them.
    """
    names = encoder.output_columns()
    keep = [
        i
        for i, name in enumerate(names)
        if not any(
            name == d or name.startswith(f"{d}_") or name.startswith(f"{d}=")
            for d in drop
        )
    ]
    if len(keep) == len(names):
        raise StreamError(
            f"dropping {sorted(drop)} removed no encoder column; the names are "
            f"{names}. A control that changes nothing is not a control."
        )
    return np.asarray(keep, dtype=np.int64), tuple(names[i] for i in keep)
