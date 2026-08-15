"""N REST readers over disjoint sequence ranges, delivered in ONE stream order.

WHAT THIS IS FOR
----------------
`RemoteStreamSource.pages` walks the window serially: three queries per page,
measured ~27.6 s per 10,000-row page (~362 rows/s), of which ~3.2 s is a full
scan of `Payment_Transaction` because `event_seq` has no index. On the 17.4M-row
training window that is ~13.4 hours of pure transport for the fill pass. The
work is I/O-bound on REST and the encoding is numpy in milliseconds, so the
client is idle almost the whole time.

`event_seq` is MEASURED dense and gap-free (`bootstrap_remote` asserts it row by
row and raises otherwise). That single fact removes the need for any shared
cursor: a range `[lo, hi]` is addressable by arithmetic alone, and N workers can
walk disjoint ranges with no coordination beyond deciding who takes which range.

ORDER IS THE DELIVERABLE. SPEED IS SECONDARY.
---------------------------------------------
A TGN's memory at event *n* depends on event *n-1*. `train.loop.StreamGuard`
raises if any batch starts at or before the previous batch's end, and its
docstring is explicit that a shuffled stream "leaves an excellent loss curve
behind" while destroying every temporal guarantee. So parallel FETCH is fine and
parallel DELIVERY is not: pages must leave this source in strictly ascending,
dense, gap-free `event_seq` order, exactly as the serial path emits them. A
reader that is fast but slightly out of order produces a plausible number that
is silently worthless.

`_verify_dense` below is therefore always on and unconditional. It is two
comparisons per page against a scalar and a vectorized diff over 10,000 int64s
-- microseconds against a 27.6 s page -- and it catches every reordering, gap,
overlap and duplicate this design can produce.

WHY THE OBVIOUS SPLIT (N CONTIGUOUS RANGES, ONE PER WORKER) DOES NOT WORK
-------------------------------------------------------------------------
Give worker *i* the *i*-th contiguous 1/N of the window and the arithmetic is
brutal. Delivery must start with worker 0's first page, and worker 0 produces
its whole P/N pages at the serial rate *r*; nothing another worker fetched can
be delivered before that. Meanwhile workers 1..N-1 fill their buffers and stall.
With a per-worker buffer of *d* pages the whole pass takes

    (P - (N-1)*d) / r      pages P, workers N, buffer depth d

so at P = 1,740 pages (17.4M rows), N = 4 and d = 8 the speedup is 1740/1716 =
**1.4%**. To actually get N-fold you need (N-1)/N of the entire window resident
in the reorder buffer -- ~3 GB of `EventPage` on this window, held while the
consumer is still in the first quarter. Ordered delivery, bounded memory and
parallel fetch is a trilemma under a static split; you get two.

WHAT THIS DOES INSTEAD: ASCENDING CLAIM, BOUNDED IN-FLIGHT
-----------------------------------------------------------
The window is still split into contiguous disjoint ranges by pure arithmetic --
but into MANY of them, one per page, not N. Chunk *j* is

    [first_seq + j*size, first_seq + (j+1)*size - 1]

clipped to `effective_stop`, where `first_seq` is the window's first row, read
once with a `page_size=1` point lookup so the ranges land on exactly the
boundaries the serial path's pages would have had.

Workers claim chunks in ASCENDING index order from one counter, and a claim
blocks until `next_claim - frontier < capacity`. So the set of chunks that are
claimed-but-not-yet-delivered is always a window of at most `capacity` chunks
sitting at the delivery frontier, never a growing tail. Every worker is fetching
all the time, and nothing is ever fetched more than `capacity` chunks ahead of
what the consumer is about to receive.

THREE FETCH MODES, PROBED FROM THE INSTALLED CATALOG
-----------------------------------------------------
The reader asks the instance what is installed and picks the cheapest contract
available; the delivered stream is identical in all three, and
`verify_parallel_reader` proves it offline for each mode:

    fused    tfgnn_export_fill_page_range -- ONE call returns transactions,
             memory endpoints and mature labels for the whole range. One page
             selection instead of three, one round trip instead of three.
    range    tfgnn_export_transactions_range + tfgnn_export_memory_relations_
             range, labels still keyset -- three calls, two of them
             index-eligible conjunctions with the narrowed relation payload.
    keyset   the three unmodified page queries -- the serial path's contract.

A range-shaped fetch (fused included) is SINGLE-SHOT: the range IS the page,
so one call returns everything the range holds -- the whole chunk, or the
window's tail where the graph ends inside it -- and there is nothing to loop
over. The first version of this file looped `while seen < wanted` in every
mode; under a range predicate, a chunk ending past the graph's last row
re-issued the SAME bind, collected the SAME partial rows again, and aborted
the pass on a cursor that cannot advance -- for a stream that was complete and
correct. Range-shaped fetches therefore never loop and never touch the cursor
machinery.

THE MEMORY CEILING, EXACTLY
---------------------------
At most `capacity` chunks are alive at once and a chunk is one page, so

    reorder buffer <= capacity * page_bytes
    capacity        = --reader-buffer-pages, default 2 * readers

`page_bytes` is the assembled `EventPage`: at page_size 10,000 and the current
encoder width that is ~2.1 MB of float32 features, ~0.4 MB of int64 columns and
~0.8 MB of `transaction_id` strings, call it **~3.3 MB**. At the default
`--readers 4` that is capacity 8 -> **~26 MB**. Independent of window size: the
17.4M-row window and a 17.4B-row window cost the same to reorder.

Separately, each worker transiently holds one page of *undecoded JSON* while it
fetches and assembles -- ~10,000 transaction dicts, ~56,000 relation dicts and
~10,000 label dicts, empirically ~50 MB of Python objects. That is the same cost
the serial path already pays, multiplied by `readers`, and it is the larger of
the two terms: budget roughly `readers * 50 MB + capacity * 3.3 MB`.

WHAT THIS DELIBERATELY DOES NOT DO
-----------------------------------
* It does not touch `RemoteStreamSource.pages`. `--readers 1` takes that method,
  unchanged, and this module is never constructed.
* It does not reimplement retry, timeouts or token handling. Every request goes
  through `Client.run`, which owns the backoff.
* It does not write the legacy Parquet cache. Shard indices are assigned by the
  writer and N threads would interleave them; `pages()` refuses rather than
  producing a cache whose file order is not stream order.
* It does not use processes. This is I/O-bound on REST, `Client` holds a live
  `requests.Session` that is not picklable-friendly, and threads share the
  fitted `Encoder` and entity index for free.

THE OPERATIONAL RISK, STATED ONCE
----------------------------------
The instance is 64 GB holding ~40 GB of graph and has OOMed once under a single
heavy query. N readers multiply the server's concurrent working set by N: in
keyset mode each of the three page queries is a full scan of
`Payment_Transaction` and the peak is N of them at the same moment. The fused
and range modes shrink both terms -- one call per chunk instead of three, and
with `schema_v2_event_seq_index.gsql` applied, no scans at all -- which is what
makes a higher N *safer*, not what makes it safe. The default is `--readers 1`
-- the untouched serial path -- and 2-4 is the range this is written for.
Raising it further is a server-capacity decision, not a client one, and it
needs a rehearsal at the intended N on a short window before any long run
depends on it.
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
import threading

import numpy as np

from tfgnn.export.pager import (
    Cursor,
    _control,
    _rows,
    initial_cursor,
    sort_page,
)
from tfgnn.stream.source import (
    EventPage,
    RemoteStreamSource,
    StreamError,
    StreamSource,
    _effective_stop,
    _Progress,
)
from tfgnn.tigergraph import queries
from tfgnn.tigergraph.client import Client

#: Readers above this are allowed but warned about. Chosen from the operational
#: limit, not from a benchmark: the instance OOMed once under ONE heavy query.
SAFE_READERS = 4

#: Widest range `gsql/export/exports_range.gsql` will serve. Above this it
#: returns an EMPTY result rather than clamping, so the caller must not exceed
#: it. Mirrors the literal in that file; if one moves, both move.
RANGE_MAX_WIDTH = 10_000



#: The fused fill-page query. When installed it replaces all three per-chunk
#: calls with one; see `gsql/export/exports_fill_fused.gsql`.
FUSED_QUERY = "tfgnn_export_fill_page_range"

#: The index-eligible pair that replaces the two heavy keyset queries when
#: installed (labels stay keyset in this mode).
RANGE_PAIR = frozenset(
    {"tfgnn_export_transactions_range", "tfgnn_export_memory_relations_range"}
)


def _verify_dense(
    page: EventPage,
    expected_first: int | None,
    chunk: int,
) -> int | None:
    """Assert this page continues the delivered stream exactly, and return the next expected sequence.

    THIS IS THE WHOLE SAFETY ARGUMENT, so it is unconditional and it names both
    sequences when it fires. Under the measured dense, gap-free `event_seq`,
    correct delivery means every page's first row is the previous page's last
    row plus one, and every step inside a page is exactly one. A reordering, a
    gap, an overlap and a duplicated row all violate one of those two, and there
    is no fourth failure mode this design can produce.

    `expected_first is None` is the first delivered page. Its start is LEARNED,
    not derived -- `start_after_seq` is an inclusive-in-practice lower bound (the
    keyset predicate admits the whole `event_seq == start_after_seq` group
    because `after_transaction_id` starts at "") and at `--start-after-seq 0` no
    row 0 exists at all, so arithmetic on the parameter is wrong in both
    directions. `bootstrap_remote` learns its first sequence the same way.
    """
    seq = page.event_seq
    if seq.size == 0:
        # Unreachable through `_fetch`, which never appends an empty page. Kept
        # so the check stays total: an empty page advances nothing rather than
        # resetting the frontier to a number it did not observe.
        return expected_first

    first = int(seq[0])
    if expected_first is not None and first != expected_first:
        raise StreamError(
            f"ORDER VIOLATION in the parallel fill reader (chunk {chunk}): the "
            f"delivered page starts at event_seq {first:,} but the previous "
            f"page ended at {expected_first - 1:,}, so the next row must be "
            f"{expected_first:,}. The stream was reordered, or a range "
            "boundary left a gap or an overlap. Every temporal guarantee in "
            "this pipeline depends on this order; the pass is aborted rather "
            "than allowed to produce a number."
        )

    if seq.size > 1:
        steps = np.diff(seq)
        wrong = np.flatnonzero(steps != 1)
        if wrong.size:
            at = int(wrong[0])
            raise StreamError(
                f"DENSITY VIOLATION in the parallel fill reader (chunk "
                f"{chunk}): inside one page event_seq {int(seq[at]):,} is "
                f"followed by {int(seq[at + 1]):,}, not {int(seq[at]) + 1:,}. "
                "This reader splits the window by sequence arithmetic and is "
                "only correct while event_seq is dense and unique, which "
                "bootstrap_remote measured. Use --readers 1."
            )

    return int(seq[-1]) + 1


class _OrderedChunks:
    """Bounded, ordered handoff from N fetch threads to one consumer.

    The invariant that makes both the ordering and the memory bound trivial to
    audit: claims are handed out in ascending index order from a single counter,
    and a claim is refused while `next_claim - frontier >= capacity`. So the
    claimed-but-undelivered set is always the contiguous window
    `[frontier, next_claim)` of at most `capacity` chunks -- which is
    simultaneously the reorder buffer, the prefetch depth and the memory
    ceiling. There is no separate bookkeeping to get wrong.

    No deadlock: `take()` blocks only on `frontier`, and `frontier` is either
    already claimed (it is below `next_claim`) or claimable (`next_claim ==
    frontier` implies zero outstanding, which is below any capacity >= 1).
    """

    def __init__(self, total: int, capacity: int) -> None:
        if capacity < 1:
            raise StreamError(f"reorder capacity must be >= 1, got {capacity}")
        self._total = total
        self._capacity = capacity
        self._cv = threading.Condition()
        self._ready: dict[int, list[EventPage]] = {}
        self._next_claim = 0
        self._frontier = 0
        self._failure: BaseException | None = None
        self._stopped = False
        self.peak_buffered = 0

    def claim(self) -> int | None:
        """Next chunk index to fetch, or None when the pass is over or aborted."""
        with self._cv:
            while True:
                if self._stopped or self._failure is not None:
                    return None
                if self._next_claim >= self._total:
                    return None
                if self._next_claim - self._frontier < self._capacity:
                    index = self._next_claim
                    self._next_claim += 1
                    return index
                self._cv.wait()

    def publish(self, index: int, pages: list[EventPage]) -> None:
        with self._cv:
            self._ready[index] = pages
            # Rows sitting in the reorder buffer, not rows in flight. Recorded
            # so a completed run can REPORT the ceiling held instead of only
            # claiming it in a docstring.
            self.peak_buffered = max(
                self.peak_buffered,
                sum(len(page) for held in self._ready.values() for page in held),
            )
            self._cv.notify_all()

    def fail(self, exc: BaseException) -> None:
        with self._cv:
            if self._failure is None:
                self._failure = exc
            self._cv.notify_all()

    def stop(self) -> None:
        with self._cv:
            self._stopped = True
            self._cv.notify_all()

    def take(self) -> list[EventPage] | None:
        """Block until the frontier chunk is ready; None when the stream ends."""
        with self._cv:
            while True:
                if self._failure is not None:
                    failure = self._failure
                    raise StreamError(
                        f"a parallel fill reader failed with "
                        f"{type(failure).__name__}: {failure}. The pass is "
                        "aborted; a partially delivered stream is not a "
                        "shorter run, it is an invalid one."
                    ) from failure
                if self._frontier >= self._total:
                    return None
                pages = self._ready.pop(self._frontier, None)
                if pages is not None:
                    self._frontier += 1
                    self._cv.notify_all()
                    return pages
                if self._stopped:
                    return None
                self._cv.wait()


@dataclass(slots=True)
class ParallelRemoteStreamSource(StreamSource):
    """Fetches `inner`'s window with N threads; yields it in one stream order.

    Per-page semantics are `inner`'s, literally: the same three queries, the
    same cursor realignment, the same `RemoteStreamSource._assemble`. The only
    thing that changes is who issues the requests and in what order the answers
    are allowed to leave.
    """

    #: The serial source this parallelizes. Its window parameters, encoder and
    #: entity index are the single source of truth; nothing is duplicated here.
    inner: RemoteStreamSource
    readers: int = 2
    #: Reorder-buffer ceiling, in chunks (== pages). 0 selects 2 * readers, so
    #: each reader may hold one finished page while fetching the next.
    buffer_pages: int = 0
    #: Builds the per-thread `Client`. One connection per reader, because
    #: `requests.Session` is not documented thread-safe and pyTigerGraph may
    #: refresh a token mid-flight; sharing one would make that a race whose only
    #: symptom is an intermittent 401 hours into a pass.
    client_factory: Callable[[], Client] | None = None
    #: Highest number of buffered rows observed, so a run can report that the
    #: ceiling above was real rather than asserted.
    peak_buffered_rows: int = field(default=0, init=False)
    #: Which fetch contract the catalog probe selected: "fused", "range" or
    #: "keyset". Set by `pages()`; declared so the slots dataclass owns it.
    _mode: str = field(default="keyset", init=False)

    def reset(self) -> None:
        self.inner.reset()

    def _new_client(self) -> Client:
        if self.client_factory is not None:
            return self.client_factory()
        return Client(self.inner.client.settings)

    def pages(self) -> Iterator[EventPage]:
        inner = self.inner

        if inner.cache_dir is not None:
            raise StreamError(
                "the parallel fill reader cannot write the legacy Parquet "
                "cache: `_write_cache` numbers shards from a mutable counter "
                "and N threads would interleave them, producing a cache whose "
                "file order is not stream order. Use --readers 1, or drop the "
                "cache directory."
            )
        if self.readers < 1:
            raise StreamError(f"readers must be >= 1, got {self.readers}")

        lab_q = queries.get("tfgnn_export_labels_page")
        # THE CHEAPEST INSTALLED CONTRACT WINS: fused, then the range pair,
        # then the keyset queries. Probed, not flagged -- pulling this code
        # without running `make install-queries` changes nothing, and every
        # mode delivers the identical stream (verified offline per mode by
        # `verify_parallel_reader`).
        self._mode = "keyset"
        fused_q: queries.Query | None = None
        tx_q = queries.get("tfgnn_export_transactions_page")
        rel_q = queries.get("tfgnn_export_event_relations_page")

        effective_stop = _effective_stop(inner.cutoff_seq, inner.stop_after_seq)
        size = min(
            inner.page_size,
            tx_q.max_page_size,
            rel_q.max_page_size,
            lab_q.max_page_size,
        )
        if size < 1:
            raise StreamError(f"page_size must be >= 1, got {inner.page_size}")

        # THE GRID IS ANCHORED TO THE FIRST REAL ROW, NOT TO `start_after_seq`.
        #
        # Anchoring it to the parameter looks free and is not. `start_after_seq`
        # is an inclusive-in-practice lower bound, and at the default 0 no row 0
        # exists, so range 0 would hold one fewer row than a page and EVERY page
        # boundary after it would sit one row off the serial path's. That is not
        # a correctness bug -- the delivered rows are identical either way --
        # but `StreamBatcher.batches` cuts batches within a page, so a shifted
        # page split is a shifted batch split, and two runs of the same config
        # would take different gradient steps depending on a flag that is
        # supposed to change only transport. One `page_size=1` point lookup
        # (~3-4 s, the fixed scan) buys exact alignment; `fast_bootstrap`
        # already uses the same probe shape for its split cuts.
        probe = self._new_client()

        try:
            installed = probe.installed_queries()
            has_fused = FUSED_QUERY in installed
            has_range = RANGE_PAIR <= installed
            # The range-shaped GSQL REFUSES a width above RANGE_MAX_WIDTH by
            # returning nothing -- deliberately, so an impossible window is
            # not clamped into something plausible. That refusal would reach
            # this reader as `rows_returned == 0`, i.e. "chunk exhausted", so
            # the chunk would be delivered short and `_verify_dense` would
            # raise a confusing GAP rather than name the real cause. Refuse
            # here instead, where the cause is known.
            if (has_fused or has_range) and size > RANGE_MAX_WIDTH:
                print(
                    f"  parallel fill: --page-size {size:,} exceeds the "
                    f"{RANGE_MAX_WIDTH:,}-sequence cap the range-shaped "
                    "queries enforce, so the keyset queries are used instead. "
                    "Lower --page-size to pick up the indexed predicate.",
                    flush=True,
                )
            elif has_fused:
                fused_q = queries.get(FUSED_QUERY)
                self._mode = "fused"
            elif has_range:
                tx_q = queries.get("tfgnn_export_transactions_range")
                rel_q = queries.get("tfgnn_export_memory_relations_range")
                self._mode = "range"
        except Exception as exc:  # noqa: BLE001 -- a probe failure must not be fatal
            print(f"  parallel fill: could not probe installed queries ({exc}); "
                  "using the keyset queries", flush=True)

        origin = self._first_seq(probe, queries.get("tfgnn_export_transactions_page"),
                                 effective_stop)
        if origin is None:
            print(
                f"  parallel fill: window ({inner.start_after_seq:,}, "
                f"{effective_stop:,}] returned no rows; nothing to read",
                flush=True,
            )
            return

        span = effective_stop - origin + 1
        if span < 1:
            raise StreamError(
                f"window ({inner.start_after_seq:,}, {effective_stop:,}] is "
                "empty; there is nothing to split across readers"
            )

        total = -(-span // size)
        workers = max(1, min(self.readers, total))
        capacity = self.buffer_pages if self.buffer_pages > 0 else 2 * workers
        capacity = max(capacity, workers)

        chunks = _OrderedChunks(total, capacity)
        # The probe's connection is reused rather than discarded, so `readers`
        # is the number of connections, not `readers + 1`.
        clients = [probe] + [self._new_client() for _ in range(workers - 1)]

        contract_line = {
            "fused": "FUSED range (1 call/page, indexable)",
            "range": "RANGE (3 calls/page, indexable)",
            "keyset": "keyset (3 calls/page, no index)",
        }[self._mode]
        print(
            f"  parallel fill: {workers} reader(s) over {total:,} ranges of "
            f"{size:,} sequences from event_seq {origin:,}, reorder ceiling "
            f"{capacity} page(s) (~{capacity * 3.3:.0f} MB); delivery is "
            f"ordered and verified; predicate {contract_line}",
            flush=True,
        )

        threads = [
            threading.Thread(
                target=self._work,
                args=(clients[i], chunks, tx_q, rel_q, lab_q, fused_q, origin, size, effective_stop),
                name=f"tfgnn-fill-reader-{i}",
                daemon=True,
            )
            for i in range(workers)
        ]
        for thread in threads:
            thread.start()

        progress = _Progress(f"stream ({workers} readers)")
        expected_first: int | None = None
        index = 0
        try:
            while True:
                delivered = chunks.take()
                if delivered is None:
                    break
                for page in delivered:
                    expected_first = _verify_dense(page, expected_first, index)
                    progress.tick(len(page), span)
                    yield page
                index += 1
            progress.done()
            # RECONCILE THE TAIL OUT LOUD. The seam check proves nothing was
            # reordered, dropped or duplicated INSIDE what was delivered; it
            # cannot prove the window was as long as the caller believed. A
            # `--stop-after-seq` past the end of the graph ends the stream early
            # on the serial path too -- silently, there -- and "the run was
            # short" is not something anyone should have to infer from a row
            # count in a summary written hours later.
            if expected_first is not None and expected_first - 1 != effective_stop:
                print(
                    f"  parallel fill: the window ended at event_seq "
                    f"{expected_first - 1:,}, short of the requested stop "
                    f"{effective_stop:,} by {effective_stop - expected_first + 1:,} "
                    "row(s). The graph ends before the requested stop; the "
                    "delivered stream is complete and contiguous up to that "
                    "point.",
                    flush=True,
                )
        finally:
            # Reached on normal exhaustion, on a raise, and on GeneratorExit
            # when the consumer abandons the stream mid-pass. Without it the
            # readers keep issuing full-scan queries against a live instance
            # that nobody is listening to any more.
            chunks.stop()
            for thread in threads:
                thread.join(timeout=30.0)
            self.peak_buffered_rows = chunks.peak_buffered
            still_running = [t.name for t in threads if t.is_alive()]
            if still_running:
                print(
                    f"  parallel fill: {len(still_running)} reader(s) still in "
                    "an HTTP call after 30s; they are daemon threads and will "
                    "not hold the process open",
                    flush=True,
                )

    def _first_seq(
        self,
        client: Client,
        tx_q: queries.Query,
        effective_stop: int,
    ) -> int | None:
        """The window's first `event_seq`, LEARNED with one point lookup.

        Deriving it from `start_after_seq` is wrong in both directions: the
        keyset predicate admits the whole `event_seq == start_after_seq` group
        (`after_transaction_id` starts at ""), so the window is inclusive of its
        lower bound -- and at `--start-after-seq 0` no row 0 exists and the
        stream simply begins wherever the graph does. `bootstrap_remote` learns
        the same number from its first row for the same reason; this path needs
        it BEFORE the first row, because it is what the range grid is cut from.
        """
        cursor = initial_cursor(tx_q)
        cursor.values["after_event_seq"] = self.inner.start_after_seq
        response = client.run(
            tx_q.name,
            tx_q.bind(
                **cursor.values,
                export_through_event_seq=effective_stop,
                page_size=1,
            ),
        )
        if int(_control(response, "rows_returned")) == 0:
            return None
        rows = sort_page(_rows(response, "transaction_rows"), tx_q.sort_keys)
        if not rows:
            return None
        return int(rows[0]["event_seq"])

    def _work(
        self,
        client: Client,
        chunks: _OrderedChunks,
        tx_q: queries.Query,
        rel_q: queries.Query,
        lab_q: queries.Query,
        fused_q: queries.Query | None,
        origin: int,
        size: int,
        effective_stop: int,
    ) -> None:
        while True:
            index = chunks.claim()
            if index is None:
                return
            chunk_low = origin + index * size
            chunk_high = min(chunk_low + size - 1, effective_stop)
            try:
                if fused_q is not None:
                    pages = self._fetch_fused(client, fused_q, chunk_low, chunk_high)
                elif "through_event_seq" in tx_q.params:
                    pages = self._fetch_range(
                        client, tx_q, rel_q, lab_q, chunk_low, chunk_high, size
                    )
                else:
                    pages = self._fetch_keyset(
                        client, tx_q, rel_q, lab_q, chunk_low, chunk_high, size
                    )
            except BaseException as exc:  # noqa: BLE001 -- re-raised in take()
                chunks.fail(exc)
                return
            chunks.publish(index, pages)

    def _fetch_fused(
        self,
        client: Client,
        fused_q: queries.Query,
        chunk_low: int,
        chunk_high: int,
    ) -> list[EventPage]:
        """One chunk in ONE call: `tfgnn_export_fill_page_range`.

        SINGLE-SHOT, like `_fetch_range` and for the same reason. The fused
        query's `after_event_seq` is EXCLUSIVE, so `chunk_low - 1` returns the
        identical row set the keyset path fetches as `(chunk_low, "")` -- get
        this wrong and every chunk silently drops its first row, which
        `_verify_dense` would catch at delivery, but as a confusing gap rather
        than an off-by-one. No underflow: `chunk_low` is anchored to a real
        first row and `event_seq` is strictly positive (schema contract).

        Only the transaction rows are sorted. The endpoint and label lists join
        by `event_seq` inside `_assemble_fused`, which is order-independent.
        """
        payload = client.run(
            fused_q.name,
            fused_q.bind(
                after_event_seq=chunk_low - 1,
                through_event_seq=chunk_high,
                labels_as_of_event_seq=self.inner.labels_as_of_seq,
                labels_as_of_ts_ms=self.inner.labels_as_of_ts_ms,
            ),
        )
        if int(_control(payload, "rows_returned")) == 0:
            return []
        rows = sort_page(
            _rows(payload, "transaction_rows"),
            fused_q.sort_keys,
        )
        return [
            self.inner._assemble_fused(
                rows,
                _rows(payload, "event_relation_rows"),
                _rows(payload, "label_rows"),
            )
        ]

    def _fetch_range(
        self,
        client: Client,
        tx_q: queries.Query,
        rel_q: queries.Query,
        lab_q: queries.Query,
        chunk_low: int,
        chunk_high: int,
        size: int,
    ) -> list[EventPage]:
        """One chunk with the range pair, plus one keyset labels call.

        SINGLE-SHOT: the range IS the page, so the first response holds
        everything the range holds -- the whole chunk or, where the graph ends
        inside the range, its tail. Looping `while seen < wanted` here (as this
        file originally did) re-issues the SAME bind on a partial tail,
        collects the SAME rows again, and then aborts on a cursor that cannot
        advance -- for a stream that was complete and correct. There is no
        cursor in a range fetch; there is nothing to loop over.

        `after_event_seq` is EXCLUSIVE in the range form (see `_fetch_fused` on
        the `chunk_low - 1` translation). The labels call stays keyset --
        `(chunk_low, "")` is inclusive-in-practice of `chunk_low` -- and ONE
        call is complete by counting: the range holds at most `size`
        transactions, mature labels are a subset of them, so `page_size=size`
        can never truncate the label page.
        """
        tx = client.run(
            tx_q.name,
            tx_q.bind(after_event_seq=chunk_low - 1, through_event_seq=chunk_high),
        )
        if int(_control(tx, "rows_returned")) == 0:
            return []
        rows = sort_page(
            _rows(tx, "transaction_rows"),
            tx_q.sort_keys,
        )

        rel = client.run(
            rel_q.name,
            rel_q.bind(after_event_seq=chunk_low - 1, through_event_seq=chunk_high),
        )
        rel_rows = sort_page(
            _rows(rel, "event_relation_rows"),
            rel_q.sort_keys,
        )

        lab_cur = initial_cursor(lab_q)
        lab_cur.values["after_event_seq"] = chunk_low
        lab = client.run(
            lab_q.name,
            lab_q.bind(
                **lab_cur.values,
                export_through_event_seq=chunk_high,
                labels_as_of_event_seq=self.inner.labels_as_of_seq,
                labels_as_of_ts_ms=self.inner.labels_as_of_ts_ms,
                page_size=size,
            ),
        )
        lab_rows = sort_page(
            _rows(lab, "label_rows"),
            lab_q.sort_keys,
        )

        return [self.inner._assemble(rows, rel_rows, lab_rows)]

    def _fetch_keyset(
        self,
        client: Client,
        tx_q: queries.Query,
        rel_q: queries.Query,
        lab_q: queries.Query,
        chunk_low: int,
        chunk_high: int,
        size: int,
    ) -> list[EventPage]:
        """Page one `[chunk_low, chunk_high]` range with the keyset queries.

        Identical to one iteration of `RemoteStreamSource.pages` except for the
        two bounds. `after_event_seq = chunk_low` with `after_transaction_id`
        left at "" makes the range INCLUSIVE of `chunk_low` (the keyset
        predicate admits the whole equal-sequence group), and
        `export_through_event_seq = chunk_high` makes it inclusive of
        `chunk_high`. Chunk *j* therefore ends exactly where chunk *j+1* begins,
        with no shared cursor and no overlap.

        TERMINATION, AND WHY IT IS NOT `rows_returned == 0`.
        Stopping only when the server returns an empty page would cost one extra
        full-scan query per chunk -- with one page per chunk that DOUBLES the
        request count and most of the wall clock. Under the measured dense
        sequence a range of `n` sequences holds exactly `n` rows, so a covered
        row count is an exact terminator. If density is ever violated, the count
        is wrong -- and `_verify_dense` refuses the resulting page at delivery
        rather than letting it truncate silently. The empty-page condition is
        still honoured, because a window whose `--stop-after-seq` runs past the
        end of the graph has trailing ranges with nothing in them.
        """
        wanted = chunk_high - chunk_low + 1
        pages: list[EventPage] = []
        seen = 0

        tx_cur = initial_cursor(tx_q)
        tx_cur.values["after_event_seq"] = chunk_low
        rel_cur = Cursor(dict(tx_cur.values))
        lab_cur = Cursor(dict(tx_cur.values))

        while seen < wanted:
            tx = client.run(
                tx_q.name,
                tx_q.bind(
                    **tx_cur.values,
                    export_through_event_seq=chunk_high,
                    page_size=size,
                ),
            )
            if int(_control(tx, "rows_returned")) == 0:
                break
            rows = sort_page(
                _rows(tx, "transaction_rows"),
                tx_q.sort_keys,
            )

            rel = client.run(
                rel_q.name,
                rel_q.bind(
                    **rel_cur.values,
                    export_through_event_seq=chunk_high,
                    page_size=size,
                ),
            )
            rel_rows = sort_page(
                _rows(rel, "event_relation_rows"),
                rel_q.sort_keys,
            )

            lab = client.run(
                lab_q.name,
                lab_q.bind(
                    **lab_cur.values,
                    export_through_event_seq=chunk_high,
                    labels_as_of_event_seq=self.inner.labels_as_of_seq,
                    labels_as_of_ts_ms=self.inner.labels_as_of_ts_ms,
                    page_size=size,
                ),
            )
            lab_rows = sort_page(
                _rows(lab, "label_rows"),
                lab_q.sort_keys,
            )

            # The SAME assembly the serial path runs -- same method object, not
            # a copy of it. `Encoder.transform` and the entity index are
            # read-only, so calling it from N threads is safe and produces the
            # byte-identical page the serial path would have produced for this
            # cursor.
            pages.append(self.inner._assemble(rows, rel_rows, lab_rows))
            seen += len(rows)

            nxt = tx_cur.advance(tx, tx_q.cursor)
            if nxt == tx_cur:
                raise StreamError(
                    f"{tx_q.name}: cursor did not advance past "
                    f"{tx_cur.values} while rows_returned was non-zero. "
                    "Paging this range would loop forever."
                )
            tx_cur = nxt
            rel_cur = rel_cur.advance(rel, rel_q.cursor)
            # Realigned to the transaction cursor exactly as the serial path
            # does: the labels page filters to mature rows server-side, so its
            # own cursor would run ahead into transactions this page never
            # covered.
            lab_cur = Cursor(dict(tx_cur.values))

        return pages
