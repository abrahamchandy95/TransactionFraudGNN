"""A bounded, time-stamped, per-entity neighbor buffer, built from the stream.

WHY THIS EXISTS RATHER THAN A FULL-GRAPH CSR
---------------------------------------------
`data.build.TimedCSR` materializes every edge for the whole window. That is fine
for a fixture and hopeless at scale: it is O(events) resident, so a 43.8M-event
stream needs the whole edge list in RAM before the first batch runs.

This structure is O(entities x size) instead -- **independent of how long the
stream is**. At 275,774 entities and 16 slots one store is 75 MB and stays 75 MB
whether the stream is one million events or one billion; the two stores the
model uses come to 150 MB.

AND WHY IT NEEDS NO SAMPLING API CALL AT ALL
---------------------------------------------
This is the part worth stating plainly, because it removes a whole tier of the
architecture. The relation keys this model passes messages over are

    card <-> merchant      card <-> device

and **those edges ARE the events**. A payment is simultaneously the thing being
scored, the thing that updates memory, and the edge that joins a card to a
merchant. So the neighborhood does not have to be fetched -- it accumulates
from the stream we are already reading, one insert per event.

A remote k-hop sampling call per mini-batch (the MulePatternLearner pattern) is
the right answer when the graph structure is *independent* of the event being
scored -- shared devices, entity-resolution rings, account ownership. It is the
wrong answer for the event relations, because it would re-fetch over REST the
same edges the stream just delivered. At ~10,700 batches per epoch and ~30s per
sampling call that is ~89 hours per epoch of pure network time, which is the
`tgn_window_neighbors` cost this project already measured and retired once.

`stream.backend` keeps the remote-sampling path for the static relations, where
it genuinely is the right tool.

WHAT PyG's `LastNeighborLoader` GETS WRONG, AND THIS FIXES
-----------------------------------------------------------
PyG holds exactly two tensors, `neighbors` and `e_id`, both `[num_nodes, size]`,
and evicts by `e_id.topk`. **There is no per-slot timestamp.** So it cannot
answer "neighbors strictly before t" -- only "the last `size` inserted", which
silently becomes a leak the moment a batch contains events out of order relative
to a seed, and makes a trailing-time-window policy impossible to express.

Every slot here carries its own `ts_ms`. That makes the strict
`<` cutoff a comparison on stored data rather than an assumption about insert
order, and it is what lets `INDUCTIVE` gating work: an entity first seen in the
test window has a valid, empty, correctly-timestamped buffer rather than a
stale one.
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor

IntArray = npt.NDArray[np.int64]


@dataclass(slots=True)
class TemporalNeighborStore:
    """Ring buffer of the last `size` neighbors per entity, with timestamps.

    Resident cost is `num_nodes * (16 * size + 16)` bytes and nothing else:
    int64 `neighbor[N, size]` + int64 `ts_ms[N, size]`, plus an int64 `cursor`
    and `filled` per entity. 272 B/entity at 16 slots. It does not grow with the
    stream.

    There is deliberately NO per-slot `event_seq` array: the cutoff is a
    comparison on `ts_ms`, so a sequence copy would be a second clock to keep
    consistent and 8 more bytes per slot for nothing.
    """

    num_nodes: int
    size: int
    #: `[num_nodes, size]` neighbor ids, -1 where the slot is empty.
    neighbor: IntArray
    #: `[num_nodes, size]` event time of the edge in that slot.
    ts_ms: IntArray
    #: `[num_nodes]` next write position, so insertion is O(1) per edge.
    cursor: IntArray
    #: `[num_nodes]` how many slots are filled (caps at `size`).
    filled: IntArray

    @classmethod
    def build(cls, num_nodes: int, size: int = 32) -> "TemporalNeighborStore":
        return cls(
            num_nodes=num_nodes,
            size=size,
            neighbor=np.full((num_nodes, size), -1, dtype=np.int64),
            ts_ms=np.zeros((num_nodes, size), dtype=np.int64),
            cursor=np.zeros(num_nodes, dtype=np.int64),
            filled=np.zeros(num_nodes, dtype=np.int64),
        )

    def reset(self) -> None:
        """Clear every buffer. Called at epoch start, alongside memory reset.

        Memory and neighbors must reset together: a neighbor buffer that
        survives into a fresh epoch would point at entity states that no longer
        exist, and the ages would be computed against a memory table that has
        been zeroed.
        """
        self.neighbor.fill(-1)
        self.ts_ms.fill(0)
        self.cursor.fill(0)
        self.filled.fill(0)

    def insert(self, src: IntArray, dst: IntArray, ts_ms: IntArray) -> None:
        """Record a batch of edges, both directions. Call AFTER scoring."""
        if src.size == 0:
            return
        # Both orientations, so a card finds its merchants and a merchant finds
        # its cards from one insert.
        nodes = np.concatenate([src, dst])
        others = np.concatenate([dst, src])
        times = np.concatenate([ts_ms, ts_ms])

        # np.add.at would be the naive way to advance cursors, but several edges
        # in one call can touch the same node and each needs its OWN slot. The
        # per-node ordinal within this call gives each one a distinct offset.
        order = np.argsort(nodes, kind="stable")
        n_sorted = nodes[order]
        starts = np.flatnonzero(
            np.concatenate([[True], n_sorted[1:] != n_sorted[:-1]])
        )
        run_id = np.zeros(n_sorted.size, dtype=np.int64)
        run_id[starts[1:]] = 1
        run_id = np.cumsum(run_id)
        within = np.arange(n_sorted.size, dtype=np.int64) - starts[run_id]

        slot = (self.cursor[n_sorted] + within) % self.size
        self.neighbor[n_sorted, slot] = others[order]
        self.ts_ms[n_sorted, slot] = times[order]

        # SCATTER TO THE TOUCHED NODES ONLY -- O(batch), not O(num_nodes).
        #
        # This was `np.bincount(nodes, minlength=self.num_nodes)` followed by two
        # whole-array updates, so every insert allocated and rewrote three
        # `num_nodes`-length arrays no matter how small the batch. At 275,774
        # entities that is invisible; at 150M it dominates the epoch.
        #
        # The rewrite is exactly equivalent, not an approximation: `counts` was
        # zero everywhere except the touched nodes, `cursor` is already kept
        # reduced mod `size` so `cursor % size` was a no-op for untouched rows,
        # and `filled` is already capped at `size` so `min(filled, size)` was
        # too. `starts` (computed above for the per-node ordinal) already gives
        # the run boundaries, so the touched ids and their counts are free.
        touched = n_sorted[starts]
        per_node = np.diff(np.append(starts, n_sorted.size))
        self.cursor[touched] = (self.cursor[touched] + per_node) % self.size
        self.filled[touched] = np.minimum(
            self.filled[touched] + per_node, self.size
        )

    def sample(
        self, seeds: IntArray, before_ts_ms: IntArray, fanout: int
    ) -> tuple[IntArray, IntArray, IntArray]:
        """The most recent neighbors STRICTLY earlier than each seed's cutoff.

        Returns `(seed_position, neighbor, edge_ts_ms)` as flat arrays.

        The strict `<` is the whole point and it is a comparison on the stored
        timestamp, not a guess from insertion order. PyG's `NeighborLoader`
        cutoff is `<=` (verified against 2.8.0), which would admit the seed's own
        authorization into its own neighborhood -- fatal for a model whose job
        is to decide that authorization before it completes.
        """
        rows = self.neighbor[seeds]                  # [S, size]
        times = self.ts_ms[seeds]                    # [S, size]
        valid = (rows >= 0) & (times < before_ts_ms[:, None])

        if not valid.any():
            empty = np.empty(0, dtype=np.int64)
            return empty, empty, empty

        # Keep the `fanout` most recent valid slots per seed. Sorting by time
        # descending with invalid slots pushed to -1 makes "most recent" a slice.
        keyed = np.where(valid, times, -1)
        order = np.argsort(-keyed, axis=1, kind="stable")[:, :fanout]
        take = np.take_along_axis(valid, order, axis=1)
        nb = np.take_along_axis(rows, order, axis=1)
        ts = np.take_along_axis(times, order, axis=1)

        pos = np.repeat(np.arange(seeds.size, dtype=np.int64), take.sum(axis=1))
        return pos, nb[take], ts[take]

    def bytes_held(self) -> int:
        return (
            self.neighbor.nbytes
            + self.ts_ms.nbytes
            + self.cursor.nbytes
            + self.filled.nbytes
        )

    def coverage(self) -> float:
        """Fraction of entities with at least one recorded neighbor."""
        return float((self.filled > 0).mean())


@dataclass(slots=True)
class RelationStores:
    """One `TemporalNeighborStore` per message-passing relation key.

    Keyed by the RECEIVER type: `stores[(src, rel, dst)]` is indexed by `dst`
    entities and holds `src` neighbors, which is the direction the conv needs.
    """

    stores: dict[tuple[str, str, str], TemporalNeighborStore]

    def reset(self) -> None:
        for store in self.stores.values():
            store.reset()

    def bytes_held(self) -> int:
        return sum(s.bytes_held() for s in self.stores.values())

    def to_edge_index(
        self,
        key: tuple[str, str, str],
        seeds: IntArray,
        before_ts_ms: IntArray,
        fanout: int,
        local_of: dict[int, int],
        device: torch.device,
    ) -> tuple[Tensor, Tensor]:
        """Sampled edges for one relation, as a PyG local `edge_index`."""
        store = self.stores[key]
        pos, nb, ts = store.sample(seeds, before_ts_ms, fanout)
        if pos.size == 0:
            return (
                torch.zeros((2, 0), dtype=torch.int64, device=device),
                torch.zeros(0, dtype=torch.int64, device=device),
            )
        src_local = np.fromiter(
            (local_of[int(v)] for v in nb), dtype=np.int64, count=nb.size
        )
        return (
            torch.as_tensor(np.stack([src_local, pos]), device=device),
            torch.as_tensor(ts, device=device),
        )
