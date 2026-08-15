"""Prove the vectorized batch numbering is BIT-IDENTICAL to the dict path. Offline.

WHY THIS EXISTS
---------------
`StreamBatcher.build` numbers each batch's nodes and maps sampled edge
endpoints from global to local ids. That used to run through Python sets and a
per-batch dict inside `np.fromiter` generators -- measured ~15 ms of a ~27 ms
build at the shipped defaults, 5,220 batches per epoch per seed. The
replacement is a stamp array (`lookup[full] = arange`) plus `np.setdiff1d`.

The replacement is only acceptable if it is EXACT: identical tensors in means
identical gradients, identical metrics, identical everything. Two subtle
equivalences carry that claim, and this module is where they are checked
rather than asserted:

  * `np.setdiff1d(cand, seeds)` == `sorted(set(cand) - set(seeds))`
  * NumPy fancy assignment writes duplicate indices LAST-WINS -- the same rule
    dict insertion follows -- so a seed id duplicated within a batch resolves
    to the same local slot under both. The duplicated-seed stress case below
    exists precisely for this.

The dict implementation is preserved VERBATIM here as `_ReferenceBatcher` and
every produced `Batch` is compared field by field, tensor by tensor, across
multiple epochs (jittered and fixed grids), at hops=1 and hops=2, with both
plentiful and heavily-duplicated entity regimes. Ring buffers evolve through
`commit` on both sides, so later batches test the mapping against genuinely
sampled neighborhoods, not empty stores.

    PYTHONPATH=src python -m tfgnn.stream.verify_batcher

Exit status 0 means every field of every batch matched exactly. Like
`verify_parallel_reader`, this touches no server and no artifacts.
"""

import sys

import numpy as np
import torch
from torch import Tensor

from tfgnn.model.fused import Batch
from tfgnn.model.memory import MemoryLayout
from tfgnn.stream.batching import RELATION_ROUTING, StreamBatcher
from tfgnn.stream.source import EventPage

IntArray = np.ndarray


class _ReferenceBatcher(StreamBatcher):
    """The shipped batcher with the ORIGINAL dict/set/sorted `build`, verbatim.

    Only `build` is overridden; stores, sampling, commit and boundaries are the
    inherited implementations, so any divergence isolated by this comparison is
    the numbering/mapping change and nothing else.
    """

    def build(self, page: EventPage, lo: int, hi: int) -> Batch:  # noqa: C901
        t_ms = page.ts_ms[lo:hi]
        dev = self.device

        endpoints_np: dict[str, IntArray] = {}
        present_np: dict[str, np.ndarray] = {}
        for node_type in self.layout.counts:
            g, p = self._globals(page, node_type, lo, hi)
            endpoints_np[node_type], present_np[node_type] = g, p

        hop1: dict[tuple, tuple[IntArray, IntArray, IntArray]] = {}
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

        hop2: dict[tuple, tuple[IntArray, IntArray, IntArray]] = {}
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

        n_id: dict[str, Tensor] = {}
        local_of: dict[str, dict[int, int]] = {}
        extras: dict[str, set[int]] = {t: set() for t in self.layout.counts}
        for key, (nb, _, _) in hop1.items():
            extras[key[0]].update(nb.tolist())
        for key, (nb2, mids, _) in hop2.items():
            extras[key[0]].update(nb2.tolist())
            extras[key[2]].update(mids.tolist())

        n_ref: dict[str, Tensor] = {}
        batch_end = int(t_ms[-1]) if t_ms.size else 0
        for node_type in self.layout.counts:
            seed_ids = endpoints_np[node_type]
            new = np.array(
                sorted(extras[node_type] - set(seed_ids.tolist())), dtype=np.int64
            )
            full = np.concatenate([seed_ids, new]) if new.size else seed_ids
            local_of[node_type] = {int(v): i for i, v in enumerate(full)}
            n_id[node_type] = torch.as_tensor(full, device=dev)

            ref = np.full(full.size, batch_end, dtype=np.int64)
            ref[: seed_ids.size] = t_ms
            cut = mid_cutoff[node_type]
            if cut:
                for i in range(seed_ids.size, full.size):
                    c = cut.get(int(full[i]))
                    if c is not None:
                        ref[i] = c
            n_ref[node_type] = torch.as_tensor(ref, device=dev)

        edge_index: dict[tuple, Tensor] = {}
        edge_attr: dict[tuple, Tensor] = {}
        for key in RELATION_ROUTING:
            src_type, _, dst_type = key
            src_parts: list[IntArray] = []
            dst_parts: list[IntArray] = []
            ts_parts: list[IntArray] = []

            nb, pos, ets = hop1[key]
            if nb.size:
                table = local_of[src_type]
                src_parts.append(np.fromiter(
                    (table[int(v)] for v in nb), dtype=np.int64, count=nb.size))
                dst_parts.append(pos)
                ts_parts.append(ets)

            if key in hop2:
                nb2, mids, ets2 = hop2[key]
                stab = local_of[src_type]
                dtab = local_of[dst_type]
                src_parts.append(np.fromiter(
                    (stab[int(v)] for v in nb2), dtype=np.int64, count=nb2.size))
                dst_parts.append(np.fromiter(
                    (dtab[int(v)] for v in mids), dtype=np.int64, count=mids.size))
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


def _pages(
    rng: np.random.Generator,
    counts: dict[str, int],
    n_pages: int,
    rows_per_page: int,
    event_dim: int = 7,
    absent: float = 0.15,
) -> list[EventPage]:
    """Synthetic pages: grouped timestamps, absent endpoints, dense event_seq."""
    pages = []
    seq = 1
    ts = 1_700_000_000_000
    for _ in range(n_pages):
        n = rows_per_page
        # Equal-millisecond groups, so batch_boundaries has seams to respect.
        steps = rng.choice([0, 0, 1, 3], size=n) * 1_000
        ts_ms = ts + np.cumsum(steps)
        ts = int(ts_ms[-1]) + 5_000

        endpoints = {}
        for node_type, count in counts.items():
            ids = rng.integers(0, count, size=n)
            gone = rng.random(n) < (absent if node_type != "Merchant" else 0.0)
            endpoints[node_type] = np.where(gone, -1, ids).astype(np.int64)

        pages.append(
            EventPage(
                transaction_id=[],
                event_seq=np.arange(seq, seq + n, dtype=np.int64),
                ts_ms=ts_ms.astype(np.int64),
                event_features=rng.random((n, event_dim), dtype=np.float32),
                label=rng.random(n) < 0.01,
                label_available_ts_ms=np.where(
                    rng.random(n) < 0.6, ts_ms + 86_400_000, 0
                ).astype(np.int64),
                endpoints=endpoints,
            )
        )
        seq += n
    return pages


def _tensors(batch: Batch) -> dict[str, Tensor]:
    """Flatten every tensor field of a Batch under a stable name."""
    out: dict[str, Tensor] = {
        "t_ms": batch.t_ms,
        "event_seq": batch.event_seq,
        "event_features": batch.event_features,
        "y": batch.y,
        "y_known": batch.y_known,
        "label_available_ts_ms": batch.label_available_ts_ms,
    }
    for k, v in batch.endpoints.items():
        out[f"endpoints[{k}]"] = v
    for k, v in batch.endpoint_present.items():
        out[f"present[{k}]"] = v
    for k, v in batch.n_id.items():
        out[f"n_id[{k}]"] = v
    for k, v in batch.n_ref_ms.items():
        out[f"n_ref_ms[{k}]"] = v
    for k, v in batch.edge_index.items():
        out[f"edge_index[{k}]"] = v
    for k, v in batch.edge_attr_ms.items():
        out[f"edge_attr_ms[{k}]"] = v
    return out


class _Result:
    def __init__(self) -> None:
        self.failures: list[str] = []
        self.batches = 0
        self.fields = 0

    def check(self, name: str, ok: bool, detail: str = "") -> None:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}{'' if ok else f' -- {detail}'}")
        if not ok:
            self.failures.append(name)


def _run_case(
    result: _Result,
    name: str,
    counts: dict[str, int],
    hops: int,
    epochs: tuple[int | None, ...],
    seed: int,
    batch_size: int = 512,
) -> None:
    layout = MemoryLayout.build(counts)
    make = lambda cls: cls(  # noqa: E731
        layout=layout, fanout=8, slots=8, hops=hops, fanout2=4
    )
    reference = make(_ReferenceBatcher)
    vectorized = make(StreamBatcher)

    rng = np.random.default_rng(20260809 + seed)
    pages = _pages(rng, counts, n_pages=3, rows_per_page=2_000)

    mismatched = 0
    for epoch in epochs:
        for batcher in (reference, vectorized):
            batcher.reset()
            batcher.reschedule(epoch=epoch, seed=seed, batch_size=batch_size)
        for page in pages:
            for ref_batch, new_batch in zip(
                reference.batches(page, batch_size),
                vectorized.batches(page, batch_size),
                strict=True,
            ):
                ref_t = _tensors(ref_batch)
                new_t = _tensors(new_batch)
                if set(ref_t) != set(new_t):
                    mismatched += 1
                    continue
                for field_name in ref_t:
                    result.fields += 1
                    if not torch.equal(ref_t[field_name], new_t[field_name]):
                        mismatched += 1
                        result.check(
                            f"{name}: {field_name} @ epoch {epoch}",
                            False,
                            "tensors differ",
                        )
                result.batches += 1
                # Both sides commit their own (identical) batch, so the ring
                # buffers evolve and later batches test REAL neighborhoods.
                reference.commit(ref_batch)
                vectorized.commit(new_batch)

    result.check(
        f"{name}: every field of every batch identical "
        f"(hops={hops}, epochs {list(epochs)})",
        mismatched == 0,
        f"{mismatched} mismatching field(s)",
    )


def main() -> int:
    result = _Result()

    plentiful = {"Card": 5_000, "Merchant": 300, "Device": 1_200}
    # Few entities over many rows: seeds duplicate heavily WITHIN a batch,
    # which is exactly where dict-insertion vs fancy-assignment could diverge.
    duplicated = {"Card": 40, "Merchant": 5, "Device": 8}

    # None = the evaluation pass's fixed grid; 1..3 exercise the jitter.
    epochs: tuple[int | None, ...] = (None, 1, 2, 3)

    _run_case(result, "plentiful entities", plentiful, hops=1, epochs=epochs, seed=0)
    _run_case(result, "duplicated seeds", duplicated, hops=1, epochs=epochs, seed=1)
    _run_case(result, "plentiful entities", plentiful, hops=2, epochs=epochs, seed=2)
    _run_case(result, "duplicated seeds", duplicated, hops=2, epochs=epochs, seed=3)

    print(f"\n  compared {result.batches:,} batches, {result.fields:,} tensor fields")
    if result.failures:
        print(f"FAILED: {len(result.failures)} check(s): {result.failures}")
        return 1
    print(
        "all checks passed -- the vectorized batcher is bit-identical to the "
        "dict reference"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
