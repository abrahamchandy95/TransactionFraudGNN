"""Exported Parquet -> an ordered event stream and a temporal neighbor store.

The export gives us string primary ids and one row per participation edge. The
model needs dense integer indices, a time-sorted stream, and a way to answer
"which merchants did this card use *before* time t" in constant time. This
module is that translation, and it happens exactly once, offline.

THE SAMPLER IS NOT PyG's NeighborLoader, AND THE REASON IS A MEASURED LEAK
---------------------------------------------------------------------------
`NeighborLoader(time_attr=...)` was verified against the installed
`torch-geometric 2.8.0.post1`: its temporal cutoff is `<=`, INCLUSIVE, not the
strict `<` this task needs. The docstring says so ("an earlier **or equal**
timestamp") and it reproduces -- a seed at t=100 samples neighbors at
t ∈ {98, 99, 100}. We score an authorization *before it completes*, so an edge
at exactly the seed's own timestamp is the seed's own event, and admitting it
means the transaction is in its own neighborhood.

It also requires `pyg_lib`, which is absent from this environment
(`WITH_PYG_LIB=False`), so `NeighborLoader` cannot do temporal sampling here at
all.

The CSR built below sorts each node's adjacency by time, so a strict cutoff is a
`searchsorted` with `side="left"` -- the cutoff is *structure*, not a predicate
someone can forget. `temporal_strategy="last"` is the only strategy offered,
because recency dominates in fraud and taking the tail of a sorted run is free.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pyarrow.dataset as ds
import torch
from torch import Tensor

from tfgnn import contract
from tfgnn.data.ids import BatchIdMap
from tfgnn.model.fused import Batch
from tfgnn.model.memory import MemoryLayout

IntArray = npt.NDArray[np.int64]


class BuildError(RuntimeError):
    pass


@dataclass(slots=True)
class StableIndex:
    """External string id -> dense global index, per node type.

    Minted once from the node export pages and written beside the tensors. It
    must be stable across runs or a checkpointed memory table silently refers to
    different entities, so it is derived from a SORT of the exported ids rather
    than from first-seen order in whatever sequence the pages happened to arrive.
    """

    tables: dict[str, dict[str, int]] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)

    @classmethod
    def from_export(cls, snapshot: Path, node_types: tuple[str, ...]) -> "StableIndex":
        index = cls()
        for node_type in node_types:
            id_column = contract.NODE_TYPES[node_type]
            path = snapshot / "nodes" / node_type
            if not path.is_dir():
                raise BuildError(f"missing node export for {node_type}: {path}")
            table = ds.dataset(path, format="parquet").to_table(columns=[id_column])
            ids = sorted(set(table.column(id_column).to_pylist()))
            index.tables[node_type] = {key: i for i, key in enumerate(ids)}
            index.counts[node_type] = len(ids)
        return index

    def map(self, node_type: str, ids: list[str]) -> IntArray:
        table = self.tables[node_type]
        missing = {i for i in ids if i not in table}
        if missing:
            raise BuildError(
                f"{node_type}: {len(missing)} ids in the relation export are absent "
                f"from the node export (e.g. {sorted(missing)[:3]}). The two pages "
                "were taken at different cutoffs."
            )
        return np.fromiter((table[i] for i in ids), dtype=np.int64, count=len(ids))

    def layout(self, memory_types: tuple[str, ...]) -> MemoryLayout:
        return MemoryLayout.build({t: self.counts[t] for t in memory_types})


@dataclass(slots=True)
class TimedCSR:
    """Per-node adjacency, sorted by time, for one relation.

    `indptr[i]:indptr[i+1]` is node `i`'s neighbor run, and within a run
    `ts_ms` is non-decreasing. That single invariant is what makes the strict
    temporal cutoff a `searchsorted` rather than a filter.
    """

    indptr: IntArray
    neighbor: IntArray
    ts_ms: IntArray

    @classmethod
    def build(cls, src: IntArray, dst: IntArray, ts_ms: IntArray, n_src: int) -> "TimedCSR":
        if not (src.size == dst.size == ts_ms.size):
            raise BuildError("src, dst and ts_ms must be the same length")
        order = np.lexsort((ts_ms, src))
        src_s, dst_s, ts_s = src[order], dst[order], ts_ms[order]
        counts = np.bincount(src_s, minlength=n_src)
        indptr = np.zeros(n_src + 1, dtype=np.int64)
        np.cumsum(counts, out=indptr[1:])
        return cls(indptr=indptr, neighbor=dst_s, ts_ms=ts_s)

    def sample_last(
        self, nodes: IntArray, before_ts_ms: IntArray, fanout: int
    ) -> tuple[IntArray, IntArray, IntArray]:
        """The `fanout` most recent neighbors STRICTLY before each cutoff.

        Returns `(seed_position, neighbor, edge_ts_ms)` as flat arrays.
        `side="left"` is the strict `<`: it returns the first index whose
        timestamp is >= the cutoff, so everything kept is strictly earlier. This
        is the one line that PyG's `<=` cutoff gets wrong.
        """
        pos_out: list[IntArray] = []
        nb_out: list[IntArray] = []
        ts_out: list[IntArray] = []
        for i, (node, cutoff) in enumerate(zip(nodes, before_ts_ms)):
            lo, hi = self.indptr[node], self.indptr[node + 1]
            if lo == hi:
                continue
            end = lo + np.searchsorted(self.ts_ms[lo:hi], cutoff, side="left")
            start = max(lo, end - fanout)
            if start >= end:
                continue
            k = end - start
            pos_out.append(np.full(k, i, dtype=np.int64))
            nb_out.append(self.neighbor[start:end])
            ts_out.append(self.ts_ms[start:end])
        if not pos_out:
            empty = np.empty(0, dtype=np.int64)
            return empty, empty, empty
        return (
            np.concatenate(pos_out),
            np.concatenate(nb_out),
            np.concatenate(ts_out),
        )


@dataclass(slots=True)
class EventStream:
    """The whole ordered stream, in memory, as dense arrays.

    `transaction_id` is deliberately NOT held here. At 43.8M rows a NumPy object
    array of Python strings costs 3-5 GB -- more than every numeric column
    combined -- for a value the model never reads. `event_seq` is a dense,
    gap-free 1..N on this corpus (MEASURED), so it is the join key back to the
    Parquet when a score needs to be attributed to a transaction.
    """

    event_seq: IntArray
    ts_ms: IntArray
    event_features: npt.NDArray[np.float32]
    label: npt.NDArray[np.bool_]
    label_available_ts_ms: IntArray
    endpoints: dict[str, IntArray]
    present: dict[str, npt.NDArray[np.bool_]]
    feature_names: tuple[str, ...]

    def __post_init__(self) -> None:
        contract.assert_no_forbidden(self.feature_names, "EventStream.event_features")
        contract.assert_no_raw_clocks(self.feature_names, "EventStream.event_features")
        if np.any(np.diff(self.ts_ms) < 0):
            raise BuildError(
                "the stream is not sorted by event_ts_ms. Every temporal "
                "guarantee downstream assumes it is."
            )
        if np.any(np.diff(self.event_seq) <= 0):
            raise BuildError("event_seq is not strictly increasing")

    def __len__(self) -> int:
        return int(self.event_seq.size)


@dataclass(slots=True)
class BatchBuilder:
    """Turns a slice of the stream plus the CSRs into a model `Batch`."""

    stream: EventStream
    layout: MemoryLayout
    csr: dict[tuple[str, str, str], TimedCSR]
    fanout: dict[tuple[str, str, str], int]
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))

    def build(self, start: int, end: int) -> Batch:
        sl = slice(start, end)
        b = end - start
        t_ms = torch.as_tensor(self.stream.ts_ms[sl], device=self.device)

        endpoints: dict[str, Tensor] = {}
        present: dict[str, Tensor] = {}
        for node_type in self.layout.counts:
            local = self.stream.endpoints[node_type][sl]
            endpoints[node_type] = torch.as_tensor(
                local + self.layout.offsets[node_type], device=self.device
            )
            present[node_type] = torch.as_tensor(
                self.stream.present[node_type][sl], device=self.device
            )

        # Sample each relation, then renumber into one contiguous local space
        # per node type with the SEEDS FIRST -- the model relies on the seed's
        # row being row i of its type.
        id_map = BatchIdMap(device=self.device)
        sampled: dict[tuple[str, str, str], tuple[IntArray, IntArray, IntArray]] = {}
        extra: dict[str, list[IntArray]] = {t: [] for t in self.layout.counts}
        for key, csr in self.csr.items():
            src_t, _, dst_t = key
            seeds = self.stream.endpoints[dst_t][sl]
            pos, nb, ets = csr.sample_last(
                seeds, self.stream.ts_ms[sl], self.fanout.get(key, 16)
            )
            sampled[key] = (pos, nb, ets)
            extra[src_t].append(nb)

        n_id: dict[str, Tensor] = {}
        local_of: dict[str, dict[int, int]] = {}
        for node_type in self.layout.counts:
            seed_ids = self.stream.endpoints[node_type][sl]
            pool = np.concatenate([seed_ids, *extra[node_type]]) if extra[node_type] else seed_ids
            # unique() would sort and destroy "seeds first", so the seed block is
            # kept verbatim and only genuinely new neighbors are appended.
            seen = set(seed_ids.tolist())
            new = np.array(
                sorted({int(v) for v in pool.tolist()} - seen), dtype=np.int64
            )
            full = np.concatenate([seed_ids, new]) if new.size else seed_ids
            local_of[node_type] = {int(v): i for i, v in enumerate(full)}
            n_id[node_type] = torch.as_tensor(
                full + self.layout.offsets[node_type], device=self.device
            )

        edge_index: dict[tuple[str, str, str], Tensor] = {}
        edge_attr: dict[tuple[str, str, str], Tensor] = {}
        for key, (pos, nb, ets) in sampled.items():
            src_t, _, _ = key
            if pos.size == 0:
                edge_index[key] = torch.zeros((2, 0), dtype=torch.int64, device=self.device)
                edge_attr[key] = torch.zeros(0, dtype=torch.int64, device=self.device)
                continue
            src_local = np.fromiter(
                (local_of[src_t][int(v)] for v in nb), dtype=np.int64, count=nb.size
            )
            edge_index[key] = torch.as_tensor(
                np.stack([src_local, pos]), device=self.device
            )
            edge_attr[key] = torch.as_tensor(ets, device=self.device)

        return Batch(
            endpoints=endpoints,
            endpoint_present=present,
            t_ms=t_ms,
            event_seq=torch.as_tensor(self.stream.event_seq[sl], device=self.device),
            event_features=torch.as_tensor(self.stream.event_features[sl], device=self.device),
            y=torch.as_tensor(
                self.stream.label[sl].astype(np.float32), device=self.device
            ),
            y_known=torch.as_tensor(
                self.stream.label_available_ts_ms[sl] > 0, device=self.device
            ),
            label_available_ts_ms=torch.as_tensor(
                self.stream.label_available_ts_ms[sl], device=self.device
            ),
            n_id=n_id,
            edge_index=edge_index,
            edge_attr_ms=edge_attr,
        )
