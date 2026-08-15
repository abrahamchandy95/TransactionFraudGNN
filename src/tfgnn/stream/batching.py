"""Turn a streamed `EventPage` into model `Batch`es, with no global materialization.

This replaces `data.build.BatchBuilder`. The difference is not cosmetic:
`BatchBuilder` indexes a `TimedCSR` holding every edge in the window, so it
cannot start until the whole window is resident. `StreamBatcher` holds only the
bounded ring buffers, so it starts on the first page and its footprint never
grows.

ONE STORE PER UNDIRECTED RELATION
----------------------------------
`TemporalNeighborStore.insert` writes both orientations, and it is indexed in the
FLAT global memory space, so a single store serves both directions of a relation:

    ("Card", "transacted_at", "Merchant")      seeds = merchants, neighbors = cards
    ("Merchant", "rev_transacted_at", "Card")  seeds = cards,     neighbors = merchants

are the same buffer read from opposite ends. Two stores cover all four relation
keys: ~150 MB at 16 slots, constant in the length of the stream.

TWO-HOP SAMPLING, AND THE CUTOFF RULE THAT KEEPS IT LEAK-FREE
--------------------------------------------------------------
With `hops=2`, each hop-1 neighbor (say a merchant sampled for a card seed) is
itself expanded, giving paths like `seed card <- merchant <- other cards` --
the explicit breach-cohort path, as message-passing structure rather than only
as memory content. `ModelConfig.layers` must be >= 2 for the model to use it.

The subtlety is WHICH cutoff bounds the second hop. A merchant can be sampled
for several seeds in one batch, at different times t1 < t2. If its hop-2 edges
were cut at t2, an edge in (t1, t2) would enter the merchant's layer-1
representation and reach the t1 seed through layer 2 -- **a future leak**, one
conv hop removed from the obvious one. The rule here is:

    hop-2 cutoff for an intermediate node = MIN seed time over its hop-1
    occurrences in this batch.

Strictly conservative: it can under-sample by the width of one batch (~minutes),
never admit the future. The alternative -- per-seed disjoint subgraph copies --
is exact but multiplies node count by fanout, and the audit's E1 finding showed
this codebase cannot afford casual per-seed duplication.

THE ORDER, AGAIN, BECAUSE IT IS THE WHOLE CORRECTNESS ARGUMENT
---------------------------------------------------------------
`build()` samples strictly earlier than each seed. `commit()` inserts this
batch's edges, in the same hook that writes memory, so an event cannot enter the
neighborhood that scores it any more than it can enter the memory that scores it.
"""

from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor

from tfgnn.data.splits import batch_boundaries
from tfgnn.model.fused import Batch
from tfgnn.model.memory import MemoryLayout
from tfgnn.stream.neighbors import TemporalNeighborStore
from tfgnn.stream.source import EventPage

IntArray = npt.NDArray[np.int64]
RelationKey = tuple[str, str, str]

#: relation key -> (store name, the node type whose rows seed the sample)
RELATION_ROUTING: dict[RelationKey, tuple[str, str]] = {
    ("Card", "transacted_at", "Merchant"): ("card_merchant", "Merchant"),
    ("Merchant", "rev_transacted_at", "Card"): ("card_merchant", "Card"),
    ("Card", "used_device", "Device"): ("card_device", "Device"),
    ("Device", "rev_used_device", "Card"): ("card_device", "Card"),
}

#: store name -> the (a, b) endpoint types whose events populate it
STORE_EDGES: dict[str, tuple[str, str]] = {
    "card_merchant": ("Card", "Merchant"),
    "card_device": ("Card", "Device"),
}


@dataclass(slots=True)
class StreamBatcher:
    layout: MemoryLayout
    fanout: int = 16
    slots: int = 16
    #: 1 = neighbors of seeds only. 2 = also expand each hop-1 neighbor,
    #: under the min-cutoff rule in the module docstring. Pair with
    #: ModelConfig.layers >= 2 or the extra edges feed a conv that never runs.
    hops: int = 1
    fanout2: int = 8
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))
    #: TGL Algorithm 2 -- re-cut chunk boundaries each epoch. See `reschedule`.
    chunk_jitter: bool = True
    stores: dict[str, TemporalNeighborStore] = field(default_factory=dict)
    _first_batch: int | None = field(default=None, init=False)
    #: Persistent scratch over the flat global id space (~2 MB at 275k
    #: entities): global id -> this batch's local slot. See `build` for why a
    #: stamp array replaces the per-batch dict bit-identically.
    _lookup: IntArray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.hops not in (1, 2):
            raise ValueError(f"hops must be 1 or 2, got {self.hops}")
        # `--fanout` IS INERT AT OR ABOVE `--slots`, and silently so.
        # `TemporalNeighborStore.sample` takes `[:, :fanout]` out of a row that
        # is only `slots` wide, so at the shipped defaults (fanout=16,
        # slots=16) the knob caps nothing at all -- every sweep over it was
        # measuring the same configuration. Refuse the combination rather than
        # letting an experiment silently not run.
        if self.fanout > self.slots:
            raise ValueError(
                f"fanout ({self.fanout}) exceeds slots ({self.slots}), so it "
                "caps nothing: the sampler slices `fanout` entries out of a "
                "`slots`-wide ring. Raise --slots (the resident-memory knob) "
                "to make a larger --fanout meaningful."
            )
        if self.hops == 2 and self.fanout2 > self.slots:
            raise ValueError(
                f"fanout2 ({self.fanout2}) exceeds slots ({self.slots}); same "
                "reason as --fanout"
            )
        if not self.stores:
            total = self.layout.total
            self.stores = {
                name: TemporalNeighborStore.build(total, self.slots)
                for name in STORE_EDGES
            }
        self._lookup = np.empty(self.layout.total, dtype=np.int64)

    def reset(self) -> None:
        """Clear every buffer. Called at epoch start, with the memory reset."""
        for store in self.stores.values():
            store.reset()

    def bytes_held(self) -> int:
        return sum(s.bytes_held() for s in self.stores.values())

    # -- checkpointing the neighborhoods -----------------------------------
    #
    # THE MEMORY TABLE ALONE IS NOT RESUMABLE STATE.
    #
    # `FusedFraudModel.state_dict()` carries all seven EventMemory buffers,
    # because they are registered torch buffers. These ring buffers are numpy
    # arrays owned by the batcher, so they are NOT in that checkpoint. Restoring
    # memory without them yields a model with per-entity state but empty
    # neighborhoods -- every relational message zeroed, no error raised, and a
    # score that looks plausible. Warm-starting therefore has to move both, and
    # these two methods are what make that possible.

    def state_dict(self) -> dict[str, dict[str, np.ndarray]]:
        """The ring buffers, for a checkpoint that can actually be resumed."""
        return {
            name: {
                "neighbor": store.neighbor,
                "ts_ms": store.ts_ms,
                "cursor": store.cursor,
                "filled": store.filled,
            }
            for name, store in self.stores.items()
        }

    def load_state_dict(self, state: dict[str, dict[str, np.ndarray]]) -> None:
        """Restore ring buffers saved by `state_dict`.

        Shape is checked per store: a buffer built for a different entity count
        or slot width would otherwise index the wrong rows silently, which is
        the same class of failure `BatchIdMap.to_local` refuses.
        """
        missing = set(self.stores) - set(state)
        if missing:
            raise ValueError(
                f"neighbor state is missing store(s) {sorted(missing)}; "
                "restoring a partial neighborhood would zero those relations "
                "without raising"
            )
        for name, store in self.stores.items():
            saved = state[name]
            if saved["neighbor"].shape != store.neighbor.shape:
                raise ValueError(
                    f"{name}: checkpoint holds {saved['neighbor'].shape} but this "
                    f"run built {store.neighbor.shape}; the entity index or slot "
                    "count changed, so the rows do not mean the same thing"
                )
            store.neighbor[...] = saved["neighbor"]
            store.ts_ms[...] = saved["ts_ms"]
            store.cursor[...] = saved["cursor"]
            store.filled[...] = saved["filled"]

    # -- batching ----------------------------------------------------------

    def reschedule(
        self, epoch: int | None, seed: int = 0, batch_size: int = 4096
    ) -> None:
        """Re-draw the chunk boundaries for one epoch. TGL Algorithm 2.

        WHY THIS IS NOT COSMETIC. Every event inside a batch is scored against
        the SAME pre-batch memory, and all of that batch's updates land together
        at the commit. So when one entity appears several times in a batch, the
        model never sees its own state move -- and TGL (VLDB '22) measured that
        configuration failing to learn rather than merely learning slowly.

        This corpus is already in that regime on the merchant channel: 4,096
        events over 3,692 merchants is 1.109 events per merchant per batch,
        against the 1.040 of TGL's failing Wikipedia setup. Cards are fine
        (4,096 over 129,540) and devices are fine; merchants are the hub, and
        the hub is where the relational signal lives.

        A fixed grid means a given pair of events shares a batch in EVERY epoch,
        so the model can never observe the pair any other way. Shifting the
        first batch by a per-epoch random amount re-cuts every boundary after
        it, so across epochs each pair is sometimes together and sometimes
        split. The offset is derived from (seed, epoch) rather than global RNG
        state, so a run stays reproducible.

        `epoch=None` selects the fixed grid and is what the evaluation pass
        uses, so a reported number is never a function of which boundaries
        happened to be drawn.
        """
        if epoch is None or not self.chunk_jitter:
            self._first_batch = None
            return
        draw = np.random.default_rng((seed + 1) * 1_000_003 + epoch)
        # Never below a quarter batch: a tiny first chunk would make the first
        # commit unrepresentative without buying any additional regrouping.
        self._first_batch = int(
            draw.integers(max(1, batch_size // 4), batch_size + 1)
        )

    def batches(self, page: EventPage, batch_size: int) -> Iterator[Batch]:
        """Split one page into batches that never cut an equal-millisecond group."""
        if len(page) == 0:
            return
        ends = batch_boundaries(page.ts_ms, batch_size, self._first_batch)
        start = 0
        for end in ends:
            yield self.build(page, start, int(end))
            start = int(end)

    def _globals(
        self, page: EventPage, node_type: str, lo: int, hi: int
    ) -> tuple[IntArray, npt.NDArray[np.bool_]]:
        local = page.endpoints[node_type][lo:hi]
        present = local >= 0
        # -1 (absent) would index another type's block; park it at this type's
        # own offset and let the presence mask zero the contribution.
        return (
            np.where(present, local + self.layout.offsets[node_type],
                     self.layout.offsets[node_type]),
            present,
        )

    def build(self, page: EventPage, lo: int, hi: int) -> Batch:
        t_ms = page.ts_ms[lo:hi]
        dev = self.device

        endpoints_np: dict[str, IntArray] = {}
        present_np: dict[str, npt.NDArray[np.bool_]] = {}
        for node_type in self.layout.counts:
            g, p = self._globals(page, node_type, lo, hi)
            endpoints_np[node_type], present_np[node_type] = g, p

        # ---- hop 1: neighbors of the seeds --------------------------------
        # Per key: (src_globals, seed_positions, edge_ts). Destinations are
        # SEED POSITIONS, which equal seed locals because seeds come first.
        hop1: dict[RelationKey, tuple[IntArray, IntArray, IntArray]] = {}
        # Intermediate nodes per type, with the MIN seed time that sampled them
        # (the leak-safe hop-2 cutoff -- see module docstring).
        mid_cutoff: dict[str, dict[int, int]] = {t: {} for t in self.layout.counts}

        for key, (store_name, seed_type) in RELATION_ROUTING.items():
            src_type = key[0]
            seeds = endpoints_np[seed_type]
            pos, nb, ets = self.stores[store_name].sample(seeds, t_ms, self.fanout)
            if pos.size:
                keep = present_np[seed_type][pos]
                pos, nb, ets = pos[keep], nb[keep], ets[keep]
            hop1[key] = (nb, pos, ets)
            if self.hops >= 2 and nb.size:
                cut = mid_cutoff[src_type]
                seed_times = t_ms[pos]
                for g, st in zip(nb.tolist(), seed_times.tolist()):
                    prev = cut.get(g)
                    if prev is None or st < prev:
                        cut[g] = st

        # ---- hop 2: neighbors of the intermediates ------------------------
        # Per key: (src_globals, dst_globals, edge_ts). Destinations are GLOBAL
        # ids of intermediate nodes, resolved to locals after numbering.
        hop2: dict[RelationKey, tuple[IntArray, IntArray, IntArray]] = {}
        if self.hops >= 2:
            for key, (store_name, seed_type) in RELATION_ROUTING.items():
                mids = mid_cutoff[seed_type]
                if not mids:
                    continue
                mid_nodes = np.fromiter(mids.keys(), dtype=np.int64, count=len(mids))
                mid_times = np.fromiter(mids.values(), dtype=np.int64, count=len(mids))
                pos2, nb2, ets2 = self.stores[store_name].sample(
                    mid_nodes, mid_times, self.fanout2
                )
                if pos2.size == 0:
                    continue
                hop2[key] = (nb2, mid_nodes[pos2], ets2)

        # ---- one contiguous local space per type, SEEDS FIRST --------------
        #
        # VECTORIZED, BIT-IDENTICALLY. This block used to number nodes through
        # Python sets (`set.update(nb.tolist())`, `sorted(extras - set(...))`)
        # and map every sampled edge endpoint through a per-batch dict inside
        # an `np.fromiter` generator. Measured at the shipped defaults: ~15 ms
        # of a ~27 ms batch build was that per-edge Python bookkeeping, against
        # 4.3 ms of actual neighbor sampling -- run 5,220 times per epoch per
        # seed. The replacements are exact, not approximate:
        #
        #   sorted(set(cand) - set(seeds))   == np.setdiff1d(cand, seeds)
        #     (setdiff1d unique-sorts its result: same values, same order)
        #   {int(v): i for i, v in enumerate(full)}  ==  a stamp array
        #     `lookup[full] = arange(full.size)`: NumPy fancy assignment writes
        #     duplicate indices last-wins, the same rule dict insertion has, so
        #     a seed id duplicated within a batch resolves to the SAME local
        #     slot under both.
        #
        # `tfgnn.stream.verify_batcher` asserts per-field tensor equality
        # against the dict reference -- duplicated-seed stress included, at
        # hops=1 and hops=2 -- and `make verify-batcher` is the rehearsal.
        #
        # `_lookup` is one persistent scratch array over the FLAT global id
        # space. Staleness cannot leak: every id read back through it below is
        # by construction a member of `full` for its type in THIS batch (the
        # extras are collected from exactly those arrays), and type blocks
        # cannot collide because the layout offsets keep the global id spaces
        # disjoint.
        n_id: dict[str, Tensor] = {}
        lookup = self._lookup
        extras_parts: dict[str, list[IntArray]] = {t: [] for t in self.layout.counts}
        for key, (nb, _, _) in hop1.items():
            if nb.size:
                extras_parts[key[0]].append(nb)
        for key, (nb2, mids, _) in hop2.items():
            if nb2.size:
                extras_parts[key[0]].append(nb2)
            if mids.size:
                extras_parts[key[2]].append(mids)

        n_ref: dict[str, Tensor] = {}
        batch_end = int(t_ms[-1]) if t_ms.size else 0
        for node_type in self.layout.counts:
            seed_ids = endpoints_np[node_type]
            parts = extras_parts[node_type]
            new = (
                np.setdiff1d(np.concatenate(parts), seed_ids)
                if parts
                else np.empty(0, dtype=np.int64)
            )
            full = np.concatenate([seed_ids, new]) if new.size else seed_ids
            lookup[full] = np.arange(full.size, dtype=np.int64)
            n_id[node_type] = torch.as_tensor(full, device=dev)

            # Per-node reference time for edge ages: seeds use their own event
            # time; intermediates use their hop-2 cutoff; pure sources are never
            # an edge destination, so their entry (batch end) is inert.
            ref = np.full(full.size, batch_end, dtype=np.int64)
            ref[: seed_ids.size] = t_ms
            cut = mid_cutoff[node_type]
            if cut:
                for i in range(seed_ids.size, full.size):
                    c = cut.get(int(full[i]))
                    if c is not None:
                        ref[i] = c
            n_ref[node_type] = torch.as_tensor(ref, device=dev)

        # ---- materialize edge_index ---------------------------------------
        edge_index: dict[RelationKey, Tensor] = {}
        edge_attr: dict[RelationKey, Tensor] = {}
        for key in RELATION_ROUTING:
            src_parts: list[IntArray] = []
            dst_parts: list[IntArray] = []
            ts_parts: list[IntArray] = []

            nb, pos, ets = hop1[key]
            if nb.size:
                src_parts.append(lookup[nb])
                dst_parts.append(pos)  # seed position == seed local
                ts_parts.append(ets)

            if key in hop2:
                nb2, mids, ets2 = hop2[key]
                src_parts.append(lookup[nb2])
                dst_parts.append(lookup[mids])
                ts_parts.append(ets2)

            if not src_parts:
                edge_index[key] = torch.zeros((2, 0), dtype=torch.int64, device=dev)
                edge_attr[key] = torch.zeros(0, dtype=torch.int64, device=dev)
                continue
            src = np.concatenate(src_parts)
            dst = np.concatenate(dst_parts)
            edge_index[key] = torch.as_tensor(np.stack([src, dst]), device=dev)
            edge_attr[key] = torch.as_tensor(np.concatenate(ts_parts), device=dev)

        return Batch(
            endpoints={k: torch.as_tensor(v, device=dev) for k, v in endpoints_np.items()},
            endpoint_present={k: torch.as_tensor(v, device=dev) for k, v in present_np.items()},
            t_ms=torch.as_tensor(t_ms, device=dev),
            event_seq=torch.as_tensor(page.event_seq[lo:hi], device=dev),
            event_features=torch.as_tensor(page.event_features[lo:hi], device=dev),
            y=torch.as_tensor(page.label[lo:hi].astype(np.float32), device=dev),
            y_known=torch.as_tensor(page.label_available_ts_ms[lo:hi] > 0, device=dev),
            label_available_ts_ms=torch.as_tensor(
                page.label_available_ts_ms[lo:hi], device=dev),
            n_id=n_id,
            edge_index=edge_index,
            edge_attr_ms=edge_attr,
            n_ref_ms=n_ref,
        )

    # -- write, strictly after scoring -------------------------------------

    def commit(self, batch: Batch) -> None:
        """Insert this batch's edges. Called by the trainer AFTER `model.commit`."""
        for store_name, (a_type, b_type) in STORE_EDGES.items():
            if a_type not in batch.endpoints or b_type not in batch.endpoints:
                continue
            mask = batch.endpoint_present[a_type] & batch.endpoint_present[b_type]
            if not bool(mask.any()):
                continue
            self.stores[store_name].insert(
                src=batch.endpoints[a_type][mask].cpu().numpy(),
                dst=batch.endpoints[b_type][mask].cpu().numpy(),
                ts_ms=batch.t_ms[mask].cpu().numpy(),
            )

    def coverage(self) -> dict[str, float]:
        return {name: s.coverage() for name, s in self.stores.items()}
