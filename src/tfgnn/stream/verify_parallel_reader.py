"""Prove the parallel fill reader delivers EXACTLY the serial stream. Offline.

WHY THIS EXISTS AND WHY IT TOUCHES NO SERVER
---------------------------------------------
The parallel reader's only claim is that its output is indistinguishable from
`RemoteStreamSource.pages`. That is a claim about ordering, and ordering bugs
are precisely the ones that do not announce themselves: a reader that returns
pages fast and slightly out of order still trains, still converges, still prints
a metric. So the claim has to be checked by comparison against the serial path,
not by inspection -- and it has to be checkable without a live instance, because
a training job may be running against the only one there is.

`_FakeClient` implements ALL THREE fetch contracts in memory -- the keyset
queries (the composite `event_seq > after OR (== after AND transaction_id >
after_id)` predicate, the `export_through_event_seq` ceiling, the `next_*`
cursor fields), the range pair (EXCLUSIVE `after_event_seq`, width refusal),
and the fused fill page (one response carrying all three lists, endpoint and
label rows keyed by `event_seq` with no transaction_id). Its `installed`
parameter controls what the reader's catalog probe sees, so each mode is
exercised deliberately rather than by accident of environment. Every handler
returns -- deliberately -- SHUFFLED rows, because `gsql/README.md` states
accumulator merge order is not guaranteed and `sort_page` (or the
order-independent event_seq join) is what must cope. It also injects
randomized per-call latency, which is what makes workers finish out of order
and gives the reorder buffer something real to do.

    PYTHONPATH=src python -m tfgnn.stream.verify_parallel_reader

Exit status 0 means every check passed. This is the rehearsal that must pass
before `--readers` is pointed at the instance; it does not replace the rehearsal
on a SHORT live window, which is what tests server capacity rather than
correctness.
"""

from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass
import random
import sys
import threading
import time
from typing import Any

import numpy as np
import numpy.typing as npt

from tfgnn import contract
from tfgnn.stream.parallel_source import (
    FUSED_QUERY,
    RANGE_PAIR,
    ParallelRemoteStreamSource,
)
from tfgnn.stream.source import (
    ENDPOINT_RELATIONS,
    EventPage,
    RemoteStreamSource,
    StreamError,
)

RELATION_TYPES = tuple(ENDPOINT_RELATIONS)


@dataclass(slots=True)
class _StubEncoder:
    """Row-dependent: a reordering shows up in the features, not only in ids."""

    def output_columns(self) -> tuple[str, ...]:
        return ("amount",)

    def transform(self, table) -> tuple[npt.NDArray[np.float32], tuple[str, ...]]:
        values = np.asarray(table.column("amount").to_pylist(), dtype=np.float32)
        return values[:, None], ("amount",)


def _corpus(
    first_seq: int,
    rows: int,
    *,
    gap_at: int | None = None,
    duplicate_at: int | None = None,
) -> list[dict[str, Any]]:
    """A dense, gap-free synthetic window, optionally corrupted on purpose."""
    out: list[dict[str, Any]] = []
    for i in range(rows):
        seq = first_seq + i
        if seq == gap_at:
            continue
        out.append(
            {
                "event_seq": seq,
                "transaction_id": f"t{seq:010d}",
                "event_ts_ms": 1_700_000_000_000 + seq * 1_000,
                "amount": float(seq % 9973) + 0.5,
            }
        )
        if seq == duplicate_at:
            out.append(
                {
                    "event_seq": seq,
                    "transaction_id": f"t{seq:010d}b",
                    "event_ts_ms": 1_700_000_000_000 + seq * 1_000,
                    "amount": float(seq % 9973) + 0.5,
                }
            )
    return out


def _entity_index(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    ids: dict[str, set[str]] = {node: set() for node in ENDPOINT_RELATIONS.values()}
    for row in rows:
        for relation in RELATION_TYPES:
            ids[ENDPOINT_RELATIONS[relation]].add(_target(row["event_seq"], relation))
    return {
        node: {external: dense for dense, external in enumerate(sorted(values))}
        for node, values in ids.items()
    }


def _target(seq: int, relation: str) -> str:
    return f"{relation}-{seq % 97}"


class _FakeClient:
    """The keyset, range and fused query contracts, in memory, with jitter."""

    def __init__(
        self,
        rows: list[dict[str, Any]],
        jitter_s: float = 0.004,
        installed: frozenset[str] = frozenset(),
    ) -> None:
        self.rows = sorted(rows, key=lambda r: (r["event_seq"], r["transaction_id"]))
        self.keys = [(r["event_seq"], r["transaction_id"]) for r in self.rows]
        self.jitter_s = jitter_s
        self.installed = installed
        self.calls: dict[str, int] = {}
        self._lock = threading.Lock()
        self._rng = random.Random(20260809)

    @property
    def settings(self) -> Any:  # pragma: no cover -- client_factory is supplied
        raise AssertionError("the verifier supplies client_factory instead")

    def installed_queries(self) -> frozenset[str]:
        """What the reader's catalog probe sees. Empty means keyset mode."""
        return self.installed

    def _window(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        after = (
            int(params["after_event_seq"]),
            str(params["after_transaction_id"]),
        )
        through = int(params["export_through_event_seq"])
        size = int(params["page_size"])
        start = bisect_right(self.keys, after)
        picked: list[dict[str, Any]] = []
        for row in self.rows[start:]:
            if row["event_seq"] > through or len(picked) >= size:
                break
            picked.append(row)
        return picked

    def _range_window(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        """The range contract: EXCLUSIVE lower bound, refusal over clamping."""
        after = int(params["after_event_seq"])
        through = int(params["through_event_seq"])
        if through <= after or through - after > 10_000:
            return []  # refused: the real GSQL returns nothing, never clamps
        return [r for r in self.rows if after < r["event_seq"] <= through]

    def _shuffled(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        with self._lock:
            out = list(rows)
            self._rng.shuffle(out)
        return out

    def run(
        self,
        query_name: str,
        params: dict[str, Any] | None = None,
        timeout_s: float | None = None,
        size_limit: int | None = None,
    ) -> list[Any]:
        assert params is not None
        if self.jitter_s:
            time.sleep(self._rng.random() * self.jitter_s)
        with self._lock:
            self.calls[query_name] = self.calls.get(query_name, 0) + 1

        if query_name == "tfgnn_export_transactions_range":
            ranged = self._range_window(params)
            return [
                {"transaction_rows": self._shuffled(ranged), "rows_returned": len(ranged)}
            ]

        if query_name == "tfgnn_export_memory_relations_range":
            ranged = self._range_window(params)
            relations = [
                {
                    "source_id": row["transaction_id"],
                    "relation_type": relation,
                    "target_id": _target(row["event_seq"], relation),
                    "event_seq": row["event_seq"],
                }
                for row in ranged
                for relation in RELATION_TYPES
            ]
            return [
                {
                    "event_relation_rows": self._shuffled(relations),
                    "transactions_returned": len(ranged),
                    "relation_rows_returned": len(relations),
                }
            ]

        if query_name == FUSED_QUERY:
            ranged = self._range_window(params)
            endpoints = [
                # No source_id: the fused contract joins by event_seq.
                {
                    "event_seq": row["event_seq"],
                    "relation_type": relation,
                    "target_id": _target(row["event_seq"], relation),
                }
                for row in ranged
                for relation in RELATION_TYPES
            ]
            labels = [
                # No transaction_id, same maturity subset as the keyset labels
                # handler below -- the two paths must agree on WHICH rows are
                # labeled or equivalence would be vacuous.
                {
                    "event_seq": row["event_seq"],
                    contract.LABEL: int(row["event_seq"] % 7 == 0),
                    "label_available_ts_ms": row["event_ts_ms"] + 86_400_000,
                }
                for row in ranged
                if row["event_seq"] % 3 != 0
            ]
            return [
                {"transaction_rows": self._shuffled(ranged)},
                {"event_relation_rows": self._shuffled(endpoints)},
                {"label_rows": self._shuffled(labels)},
                {"rows_returned": len(ranged), "label_rows_returned": len(labels)},
            ]

        picked = self._window(params)
        last_seq = picked[-1]["event_seq"] if picked else int(params["after_event_seq"])
        last_tid = (
            picked[-1]["transaction_id"]
            if picked
            else str(params["after_transaction_id"])
        )
        cursor = {
            "next_after_event_seq": last_seq,
            "next_after_transaction_id": last_tid,
            "page_size_valid": True,
        }

        if query_name == "tfgnn_export_transactions_page":
            return [{"transaction_rows": self._shuffled(picked), "rows_returned": len(picked), **cursor}]

        if query_name == "tfgnn_export_event_relations_page":
            relations = [
                {
                    "event_seq": row["event_seq"],
                    "source_id": row["transaction_id"],
                    "relation_type": relation,
                    "target_id": _target(row["event_seq"], relation),
                }
                for row in picked
                for relation in RELATION_TYPES
            ]
            return [
                {
                    "event_relation_rows": self._shuffled(relations),
                    "transactions_returned": len(picked),
                    "relations_returned": len(relations),
                    **cursor,
                }
            ]

        if query_name == "tfgnn_export_labels_page":
            # Only some rows are mature, exactly as the real labels page filters
            # server-side -- so the positional join in `_assemble` is exercised
            # rather than trivially total.
            labels = [
                {
                    "event_seq": row["event_seq"],
                    "transaction_id": row["transaction_id"],
                    contract.LABEL: int(row["event_seq"] % 7 == 0),
                    "label_available_ts_ms": row["event_ts_ms"] + 86_400_000,
                }
                for row in picked
                if row["event_seq"] % 3 != 0
            ]
            return [{"label_rows": self._shuffled(labels), "rows_returned": len(labels), **cursor}]

        raise AssertionError(f"unexpected query {query_name!r}")


def _serial(rows: list[dict[str, Any]], **window: Any) -> RemoteStreamSource:
    return RemoteStreamSource(
        client=_FakeClient(rows, jitter_s=0.0),  # type: ignore[arg-type]
        encoder=_StubEncoder(),  # type: ignore[arg-type]
        index=_entity_index(rows),
        labels_as_of_seq=10**12,
        labels_as_of_ts_ms=10**15,
        cache_dir=None,
        **window,
    )


def _flatten(pages: Iterator[EventPage]) -> tuple[list[int], dict[str, Any]]:
    sizes: list[int] = []
    seq: list[int] = []
    ts: list[int] = []
    features: list[np.ndarray] = []
    label: list[np.ndarray] = []
    available: list[np.ndarray] = []
    ends: dict[str, list[np.ndarray]] = {n: [] for n in ENDPOINT_RELATIONS.values()}
    ids: list[str] = []
    for page in pages:
        sizes.append(len(page))
        seq.extend(int(v) for v in page.event_seq)
        ts.extend(int(v) for v in page.ts_ms)
        features.append(page.event_features)
        label.append(page.label)
        available.append(page.label_available_ts_ms)
        ids.extend(page.transaction_id)
        for node, values in page.endpoints.items():
            ends[node].append(values)
    return sizes, {
        "event_seq": seq,
        "ts_ms": ts,
        "transaction_id": ids,
        "event_features": (
            np.concatenate(features)
            if features
            else np.zeros((0, 1), dtype=np.float32)
        ),
        "label": np.concatenate(label) if label else np.zeros(0, dtype=bool),
        "available": np.concatenate(available) if available else np.zeros(0, dtype=np.int64),
        "endpoints": {n: np.concatenate(v) if v else np.zeros(0, dtype=np.int64) for n, v in ends.items()},
    }


class _Result:
    def __init__(self) -> None:
        self.failures: list[str] = []

    def check(self, name: str, ok: bool, detail: str = "") -> None:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}{'' if ok else f' -- {detail}'}")
        if not ok:
            self.failures.append(name)


def _compare(result: _Result, label: str, want: Any, got: Any) -> None:
    want_sizes, want_flat = want
    got_sizes, got_flat = got
    result.check(f"{label}: page boundaries", want_sizes == got_sizes, f"{want_sizes[:5]} vs {got_sizes[:5]}")
    result.check(f"{label}: event_seq", want_flat["event_seq"] == got_flat["event_seq"])
    result.check(f"{label}: event_ts_ms", want_flat["ts_ms"] == got_flat["ts_ms"])
    result.check(f"{label}: transaction_id", want_flat["transaction_id"] == got_flat["transaction_id"])
    result.check(
        f"{label}: event features",
        np.array_equal(want_flat["event_features"], got_flat["event_features"]),
    )
    result.check(f"{label}: labels", np.array_equal(want_flat["label"], got_flat["label"]))
    result.check(f"{label}: label clocks", np.array_equal(want_flat["available"], got_flat["available"]))
    for node in ENDPOINT_RELATIONS.values():
        result.check(
            f"{label}: {node} endpoints",
            np.array_equal(want_flat["endpoints"][node], got_flat["endpoints"][node]),
        )


def main() -> int:
    result = _Result()
    baseline_threads = threading.active_count()

    # ---- equivalence, across window shapes and reader counts --------------
    shapes = (
        ("aligned window, start on a real row", 21_379_423, 3_000, 21_379_423, 21_382_422, 500),
        ("ragged window (page_size does not divide it)", 100_001, 2_345, 100_001, 102_345, 500),
        ("start_after_seq 0, first row learned", 1, 1_200, 0, 1_200, 250),
    )
    for name, first, count, start_after, stop_after, page_size in shapes:
        rows = _corpus(first, count)
        window = {
            "cutoff_seq": stop_after,
            "start_after_seq": start_after,
            "stop_after_seq": stop_after,
            "page_size": page_size,
        }
        expected = _flatten(_serial(rows, **window).pages())
        result.check(
            f"{name}: serial read the whole window",
            len(expected[1]["event_seq"]) == count,
            f"{len(expected[1]['event_seq'])} rows, expected {count}",
        )
        # readers=1 is IN THIS LIST DELIBERATELY. It is the shipped default and
        # it routes through this reader (one worker, no concurrency) purely so
        # the installed fused query is reachable; if a single worker ever
        # delivered anything but the serial stream, the default configuration
        # would be the broken one.
        for readers in (1, 2, 3, 8):
            fake = _FakeClient(rows)
            source = ParallelRemoteStreamSource(
                inner=_serial(rows, **window),
                readers=readers,
                client_factory=lambda fake=fake: fake,  # type: ignore[misc]
            )
            got = _flatten(source.pages())
            _compare(result, f"{name}, {readers} readers", expected, got)
            ceiling = max(2 * min(readers, len(expected[0])), 1) * page_size
            result.check(
                f"{name}, {readers} readers: reorder buffer stayed under its ceiling",
                source.peak_buffered_rows <= ceiling,
                f"peak {source.peak_buffered_rows:,} rows > ceiling {ceiling:,}",
            )

        # The same window through the range and fused contracts. The expected
        # stream is STILL the serial keyset one: whatever the probe selects,
        # the delivered pages must be byte-identical.
        for mode, installed in (
            ("range", RANGE_PAIR),
            ("fused", frozenset({FUSED_QUERY})),
        ):
            fake = _FakeClient(rows, installed=installed)
            source = ParallelRemoteStreamSource(
                inner=_serial(rows, **window),
                readers=3,
                client_factory=lambda fake=fake: fake,  # type: ignore[misc]
            )
            got = _flatten(source.pages())
            result.check(
                f"{name}: the probe selected the {mode} contract",
                source._mode == mode,
                f"selected {source._mode!r}",
            )
            _compare(result, f"{name}, {mode} mode, 3 readers", expected, got)

    # ---- a stop past the end of the graph must not become a silent short read.
    # In ALL THREE modes. This is the regression test for the single-shot fix:
    # the original range fetch looped `while seen < wanted`, so a chunk ending
    # past the graph's last row re-issued the same bind, collected the same
    # partial rows again, and aborted the pass on a cursor that cannot advance.
    rows = _corpus(1, 1_000)
    window = {
        "cutoff_seq": 5_000,
        "start_after_seq": 0,
        "stop_after_seq": 5_000,
        "page_size": 300,
    }
    expected = _flatten(_serial(rows, **window).pages())
    for mode, installed in (
        ("keyset", frozenset()),
        ("range", RANGE_PAIR),
        ("fused", frozenset({FUSED_QUERY})),
    ):
        fake = _FakeClient(rows, installed=installed)
        got = _flatten(
            ParallelRemoteStreamSource(
                inner=_serial(rows, **window),
                readers=4,
                client_factory=lambda fake=fake: fake,  # type: ignore[misc]
            ).pages()
        )
        _compare(result, f"stop past the end of the graph, {mode} mode", expected, got)

    # ---- the check that makes the design safe -----------------------------
    rows = _corpus(1_000, 2_000, gap_at=1_600)
    window = {"cutoff_seq": 2_999, "start_after_seq": 1_000, "stop_after_seq": 2_999, "page_size": 400}
    fake = _FakeClient(rows)
    raised = ""
    try:
        _flatten(
            ParallelRemoteStreamSource(
                inner=_serial(rows, **window),
                readers=4,
                client_factory=lambda: fake,
            ).pages()
        )
    except StreamError as exc:
        raised = str(exc)
    result.check(
        "a gap in event_seq is refused, naming both sequences",
        "1,599" in raised and "1,601" in raised,
        f"raised {raised[:160]!r}",
    )

    rows = _corpus(1_000, 2_000, duplicate_at=1_600)
    fake = _FakeClient(rows)
    raised = ""
    try:
        _flatten(
            ParallelRemoteStreamSource(
                inner=_serial(rows, **window),
                readers=4,
                client_factory=lambda: fake,
            ).pages()
        )
    except StreamError as exc:
        raised = str(exc)
    result.check(
        "a duplicated event_seq is refused before it can truncate a range",
        "DENSITY VIOLATION" in raised,
        f"raised {raised[:160]!r}",
    )

    # ---- the density tripwire is mode-independent --------------------------
    # The fused path joins by event_seq inside `_assemble_fused`; a corrupted
    # sequence must still be refused at delivery, exactly as in keyset mode.
    for corruption, kwargs, marker in (
        ("gap", {"gap_at": 1_600}, "1,599"),
        ("duplicated event_seq", {"duplicate_at": 1_600}, "DENSITY VIOLATION"),
    ):
        rows = _corpus(1_000, 2_000, **kwargs)
        fake = _FakeClient(rows, installed=frozenset({FUSED_QUERY}))
        raised = ""
        try:
            _flatten(
                ParallelRemoteStreamSource(
                    inner=_serial(rows, **window),
                    readers=4,
                    client_factory=lambda fake=fake: fake,  # type: ignore[misc]
                ).pages()
            )
        except StreamError as exc:
            raised = str(exc)
        result.check(
            f"a {corruption} is refused in fused mode too",
            marker in raised,
            f"raised {raised[:160]!r}",
        )

    # ---- a failing reader aborts the pass, it does not shorten it ---------
    class _Breaking(_FakeClient):
        def run(self, query_name, params=None, timeout_s=None, size_limit=None):
            with self._lock:
                self.calls[query_name] = self.calls.get(query_name, 0) + 1
                if self.calls.get(query_name, 0) > 3:
                    raise RuntimeError("simulated transport failure")
            return super().run(query_name, params, timeout_s, size_limit)

    rows = _corpus(1, 4_000)
    window = {"cutoff_seq": 4_000, "start_after_seq": 1, "stop_after_seq": 4_000, "page_size": 200}
    broken = _Breaking(rows)
    raised = ""
    try:
        _flatten(
            ParallelRemoteStreamSource(
                inner=_serial(rows, **window),
                readers=3,
                client_factory=lambda: broken,
            ).pages()
        )
    except StreamError as exc:
        raised = str(exc)
    result.check(
        "a reader failure aborts the pass rather than truncating it",
        "simulated transport failure" in raised,
        f"raised {raised[:160]!r}",
    )

    # ---- abandoning the stream stops the readers --------------------------
    fake = _FakeClient(rows)
    source = ParallelRemoteStreamSource(
        inner=_serial(rows, **window),
        readers=3,
        client_factory=lambda: fake,
    )
    stream = source.pages()
    next(stream)
    stream.close()
    time.sleep(0.2)
    result.check(
        "abandoning the generator stops every reader thread",
        threading.active_count() <= baseline_threads,
        f"{threading.active_count()} threads, baseline {baseline_threads}",
    )

    # ---- the parallel path must not multiply server load ------------------
    rows = _corpus(1, 4_000)
    window = {"cutoff_seq": 4_000, "start_after_seq": 1, "stop_after_seq": 4_000, "page_size": 500}
    serial_client = _FakeClient(rows, jitter_s=0.0)
    serial_source = _serial(rows, **window)
    serial_source.client = serial_client  # type: ignore[assignment]
    _flatten(serial_source.pages())
    parallel_client = _FakeClient(rows)
    _flatten(
        ParallelRemoteStreamSource(
            inner=_serial(rows, **window),
            readers=4,
            client_factory=lambda: parallel_client,
        ).pages()
    )
    serial_calls = sum(serial_client.calls.values())
    parallel_calls = sum(parallel_client.calls.values())
    # Concurrency multiplies the server's PEAK working set; it must not also
    # multiply the total work. The parallel path's only surcharge is the single
    # page_size=1 alignment probe -- one query per pass, not per page.
    result.check(
        "the parallel path issues one query more than serial (the alignment probe)",
        parallel_calls == serial_calls + 1,
        f"{parallel_calls} parallel vs {serial_calls} serial",
    )

    # ---- the fused path issues ONE call per chunk --------------------------
    fused_client = _FakeClient(rows, installed=frozenset({FUSED_QUERY}))
    _flatten(
        ParallelRemoteStreamSource(
            inner=_serial(rows, **window),
            readers=4,
            client_factory=lambda: fused_client,
        ).pages()
    )
    chunk_count = -(-4_000 // 500)
    fused_calls = sum(fused_client.calls.values())
    result.check(
        "fused mode: one call per chunk, plus the alignment probe",
        fused_calls == chunk_count + 1,
        f"{fused_calls} calls for {chunk_count} chunks: {fused_client.calls}",
    )
    result.check(
        "fused mode: the labels and relation queries never run",
        fused_client.calls.get("tfgnn_export_labels_page", 0) == 0
        and fused_client.calls.get("tfgnn_export_event_relations_page", 0) == 0,
        f"{fused_client.calls}",
    )

    print()
    if result.failures:
        print(f"FAILED: {len(result.failures)} check(s): {result.failures}")
        return 1
    print(
        "all checks passed -- the parallel reader is byte-identical to the "
        "serial one, in keyset, range and fused mode"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
