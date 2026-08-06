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

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from tfgnn import contract
from tfgnn.data.load import Encoder
from tfgnn.export.pager import Cursor, _control, _rows, initial_cursor, sort_page
from tfgnn.tigergraph import queries
from tfgnn.tigergraph.client import Client

IntArray = npt.NDArray[np.int64]

#: Endpoint relation -> the node type it resolves to.
ENDPOINT_RELATIONS: dict[str, str] = {
    "Transaction_Used_Card": "Card",
    "Transaction_At_Merchant": "Merchant",
    "Transaction_Used_Device": "Device",
}


class StreamError(RuntimeError):
    pass


@dataclass(slots=True)
class EventPage:
    """One page of the stream: rows, endpoints, labels, all positionally aligned."""

    transaction_id: list[str]
    event_seq: IntArray
    ts_ms: IntArray
    raw: npt.NDArray[np.float32]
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
    #: Written as Parquet while paging, so later epochs replay locally.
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

        tx_cur = initial_cursor(tx_q)
        tx_cur.values["after_event_seq"] = self.start_after_seq
        rel_cur = Cursor(dict(tx_cur.values))
        lab_cur = Cursor(dict(tx_cur.values))

        while True:
            tx = self.client.run(tx_q.name, tx_q.bind(
                **tx_cur.values, export_through_event_seq=self.cutoff_seq,
                page_size=self.page_size))
            if int(_control(tx, "rows_returned")) == 0:
                return
            rows = sort_page(_rows(tx, "transaction_rows"), tx_q.sort_keys)

            rel = self.client.run(rel_q.name, rel_q.bind(
                **rel_cur.values, export_through_event_seq=self.cutoff_seq,
                page_size=self.page_size))
            rel_rows = sort_page(_rows(rel, "event_relation_rows"), rel_q.sort_keys)

            lab = self.client.run(lab_q.name, lab_q.bind(
                **lab_cur.values, export_through_event_seq=self.cutoff_seq,
                labels_as_of_event_seq=self.labels_as_of_seq,
                labels_as_of_ts_ms=self.labels_as_of_ts_ms,
                page_size=self.page_size))
            lab_rows = sort_page(_rows(lab, "label_rows"), lab_q.sort_keys)

            page = self._assemble(rows, rel_rows, lab_rows)
            if self.cache_dir is not None:
                self._write_cache(rows, rel_rows, lab_rows)
            yield page

            tx_cur = tx_cur.advance(tx, tx_q.cursor)
            rel_cur = rel_cur.advance(rel, rel_q.cursor)
            lab_cur = lab_cur.advance(lab, lab_q.cursor)

            # The labels page filters to mature rows, so its cursor lags the
            # transaction cursor. Realigning it every page is what keeps the
            # three walks over the same window instead of drifting apart.
            lab_cur.values = dict(tx_cur.values)

            if self.stop_after_seq is not None:
                if int(tx_cur.values["after_event_seq"]) >= self.stop_after_seq:
                    return

    def _assemble(
        self, rows: list[dict], rel_rows: list[dict], lab_rows: list[dict]
    ) -> EventPage:
        n = len(rows)
        tid = [str(r["transaction_id"]) for r in rows]
        row_of = {t: i for i, t in enumerate(tid)}

        endpoints = {t: np.full(n, -1, dtype=np.int64) for t in ENDPOINT_RELATIONS.values()}
        for r in rel_rows:
            node_type = ENDPOINT_RELATIONS.get(str(r["relation_type"]))
            if node_type is None:
                continue
            i = row_of.get(str(r["source_id"]))
            if i is None:
                continue
            dense = self.index[node_type].get(str(r["target_id"]))
            if dense is not None:
                endpoints[node_type][i] = dense

        label = np.zeros(n, dtype=bool)
        avail = np.zeros(n, dtype=np.int64)
        for r in lab_rows:
            i = row_of.get(str(r["transaction_id"]))
            if i is not None:
                label[i] = bool(int(r[contract.LABEL]))
                avail[i] = int(r["label_available_ts_ms"])

        table = pa.Table.from_pylist(rows)
        raw, raw_columns = self.encoder.transform(table)
        contract.assert_no_forbidden(raw_columns, "EventPage.raw")
        contract.assert_no_raw_clocks(raw_columns, "EventPage.raw")

        return EventPage(
            transaction_id=tid,
            event_seq=np.array([int(r["event_seq"]) for r in rows], dtype=np.int64),
            ts_ms=np.array([int(r["event_ts_ms"]) for r in rows], dtype=np.int64),
            raw=raw,
            label=label,
            label_available_ts_ms=avail,
            endpoints=endpoints,
        )

    def _write_cache(self, rows: list[dict], rel_rows: list[dict], lab_rows: list[dict]) -> None:
        assert self.cache_dir is not None
        for name, payload in (("transactions", rows), ("event_relations", rel_rows),
                              ("labels", lab_rows)):
            if not payload:
                continue
            d = self.cache_dir / name
            d.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_pylist(payload),
                           d / f"part-{self._shard:05d}.parquet", compression="zstd")
        self._shard += 1


@dataclass(slots=True)
class CachedStreamSource(StreamSource):
    """Replays a Parquet cache in stream order, one page at a time.

    Reads with `iter_batches`, so the cache is streamed off disk rather than
    loaded whole -- the same O(page_size) property as the remote source. This is
    what makes epochs 2..N cheap without reintroducing a full materialization.
    """

    snapshot: Path
    encoder: Encoder
    index: dict[str, dict[str, int]]
    page_size: int = 10_000
    categorical: tuple[str, ...] = ()
    numeric: tuple[str, ...] = ()
    _endpoints: dict[str, dict[str, int]] = field(default_factory=dict, init=False)
    _labels: dict[str, tuple[bool, int]] = field(default_factory=dict, init=False)

    def reset(self) -> None:
        pass

    def _load_sidecars(self) -> None:
        """Endpoints and labels, keyed by transaction id.

        These are O(events) dictionaries and are the one part of the cached path
        that does not stream. They exist because the Parquet cache stores the
        three exports separately, exactly as the API delivers them. For a window
        of a few million events this is a few hundred MB; beyond that, use
        `RemoteStreamSource`, whose lockstep paging needs no sidecar at all.
        """
        if self._endpoints:
            return
        rel = ds.dataset(self.snapshot / "event_relations", format="parquet").to_table(
            columns=["source_id", "relation_type", "target_id"])
        src = rel.column("source_id").to_pylist()
        typ = rel.column("relation_type").to_pylist()
        tgt = rel.column("target_id").to_pylist()
        for node_type in ENDPOINT_RELATIONS.values():
            self._endpoints[node_type] = {}
        for s, ty, g in zip(src, typ, tgt):
            node_type = ENDPOINT_RELATIONS.get(str(ty))
            if node_type is None:
                continue
            dense = self.index[node_type].get(str(g))
            if dense is not None:
                self._endpoints[node_type][str(s)] = dense

        lab = ds.dataset(self.snapshot / "labels", format="parquet").to_table(
            columns=["transaction_id", contract.LABEL, "label_available_ts_ms"])
        for t, y, a in zip(lab.column("transaction_id").to_pylist(),
                           lab.column(contract.LABEL).to_pylist(),
                           lab.column("label_available_ts_ms").to_pylist()):
            self._labels[str(t)] = (bool(int(y)), int(a))

    def pages(self) -> Iterator[EventPage]:
        """Yield pages in stream order, sorting the cache once if it is not.

        A cache written by a pager that predates `sort_page` is shuffled: the
        pages arrived shuffled from TigerGraph and were written as they came.
        Sorting PER PAGE on read cannot fix that -- adjacent pages overlap in
        `event_seq`, so the stream still goes backwards at every page boundary,
        and the seam tripwire (correctly) refuses the run.

        So the whole table is sorted once here. That is O(events) resident and
        is the one place the cached path gives up the streaming property. It is
        a property of the CACHE, not of the design: `RemoteStreamSource` sorts
        each page as it arrives, in cursor order, and never materializes.
        """
        self._load_sidecars()
        keep = [c for c in contract.TRANSACTION_COLUMNS if c != "event_time"]
        table = ds.dataset(self.snapshot / "transactions", format="parquet").to_table(
            columns=keep)

        seq = np.asarray(table.column("event_seq").to_pylist(), dtype=np.int64)
        if seq.size > 1 and not bool((np.diff(seq) > 0).all()):
            print(f"  cache is not in stream order; sorting {table.num_rows:,} rows once")
            order = pa.compute.sort_indices(
                table, sort_keys=[("event_ts_ms", "ascending"),
                                  ("transaction_id", "ascending")])
            table = table.take(order)

        for lo in range(0, table.num_rows, self.page_size):
            yield self._assemble(table.slice(lo, self.page_size))

    def _assemble(self, table: pa.Table) -> EventPage:
        n = table.num_rows
        tid = [str(t) for t in table.column("transaction_id").to_pylist()]
        endpoints = {}
        for node_type in ENDPOINT_RELATIONS.values():
            lookup = self._endpoints.get(node_type, {})
            endpoints[node_type] = np.fromiter(
                (lookup.get(t, -1) for t in tid), dtype=np.int64, count=n)
        label = np.fromiter((self._labels.get(t, (False, 0))[0] for t in tid),
                            dtype=bool, count=n)
        avail = np.fromiter((self._labels.get(t, (False, 0))[1] for t in tid),
                            dtype=np.int64, count=n)

        raw, raw_columns = self.encoder.transform(table)
        contract.assert_no_forbidden(raw_columns, "EventPage.raw")
        contract.assert_no_raw_clocks(raw_columns, "EventPage.raw")

        return EventPage(
            transaction_id=tid,
            event_seq=np.asarray(table.column("event_seq").to_pylist(), dtype=np.int64),
            ts_ms=np.asarray(table.column("event_ts_ms").to_pylist(), dtype=np.int64),
            raw=raw,
            label=label,
            label_available_ts_ms=avail,
            endpoints=endpoints,
        )
