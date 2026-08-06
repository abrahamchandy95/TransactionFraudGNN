"""Keyset pagination over the export queries, to Parquet, resumably.

TigerGraph has no native GSQL response pagination and `PRINT` buffers the whole
result, so every bulk query implements keyset paging with a caller-supplied page
size. This module is the client half of that contract, and it is deliberately
generic: it drives any `Query` in the registry that declares `rows_key`,
`cursor` and `end_field`.

Three properties the caller gets for free:

* **Resume.** The cursor is checkpointed beside the shards after every write. A
  killed export restarts at the next unwritten shard, not at row zero.
* **Monotonicity.** Every page asserts that the cursor strictly advanced. A
  query that echoes its input cursor unchanged while returning rows would
  otherwise loop forever, writing the same shard under new names.
* **No silent truncation.** Paging stops only on the query's own declared
  `end_field` reaching zero. A short page is not an end condition -- the static
  relation pages bound *source vertices*, so a page can legitimately return
  fewer rows than requested and still have more to give.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from tfgnn.tigergraph import queries
from tfgnn.tigergraph.client import Client
from tfgnn.tigergraph.queries import Query


class PagingError(RuntimeError):
    pass


def _blocks(response: Sequence[Any]) -> list[dict[str, Any]]:
    return [b for b in response if isinstance(b, dict)]


def _rows(response: Sequence[Any], key: str) -> list[dict[str, Any]]:
    for block in _blocks(response):
        value = block.get(key)
        if isinstance(value, list):
            return value
    return []


def sort_page(rows: list[dict[str, Any]], keys: Sequence[str]) -> list[dict[str, Any]]:
    """Sort one page by its documented stable keys.

    NOT optional. TigerGraph guarantees neither accumulator merge order nor
    parallel file output order, so a page comes back shuffled even though the
    query says ORDER BY. Writing it unsorted produces a Parquet file whose rows
    are out of stream order, and a TGN consuming that is silently training on a
    shuffled stream -- which the seam tripwire catches, but only after the fact.
    """
    if not keys or not rows:
        return rows
    present = [k for k in keys if k in rows[0]]
    if not present:
        return rows
    return sorted(rows, key=lambda r: tuple(r[k] for k in present))


def _control(response: Sequence[Any], name: str) -> Any:
    """Find a scalar control field anywhere in the response envelope."""
    for block in _blocks(response):
        if name in block:
            return block[name]
    raise PagingError(
        f"control field {name!r} absent from response; blocks carried "
        f"{sorted({k for b in _blocks(response) for k in b})}"
    )


@dataclass(slots=True)
class Cursor:
    """The keyset position, as the query's own parameter names."""

    values: dict[str, Any]

    def advance(self, response: Sequence[Any], names: Sequence[str]) -> "Cursor":
        nxt = {}
        for name in names:
            # `after_event_seq` -> `next_after_event_seq`
            nxt[name] = _control(response, f"next_{name}")
        return Cursor(nxt)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Cursor) and self.values == other.values


def initial_cursor(query: Query) -> Cursor:
    """Start values. Sequence cursors start at 0, id cursors at the empty string.

    The empty string is safe as a start because the keyset predicate is a strict
    `>`; `tfgnn_validate_graph` separately gates that no real primary id is
    empty, which is what makes "" an exclusive lower bound rather than a row
    that gets skipped.
    """
    return Cursor({name: (0 if name.endswith("_seq") else "") for name in query.cursor})


@dataclass(slots=True)
class PageStats:
    pages: int = 0
    rows: int = 0
    per_relation: dict[str, int] = field(default_factory=dict)


def iter_pages(
    client: Client,
    query: Query,
    page_size: int,
    fixed: dict[str, Any],
    start: Cursor | None = None,
    stop_after_seq: int | None = None,
) -> Iterator[tuple[list[dict[str, Any]], Cursor]]:
    """Yield `(rows, cursor_after_this_page)` until the query says it is done."""
    if query.rows_key is None or query.end_field is None:
        raise PagingError(f"{query.name} is not a paged export")
    # Clamp to the QUERY's ceiling rather than the global one. GSQL clamps
    # silently, so asking for 10,000 from a 5,000-row node page would page at
    # half the believed size with no error.
    page_size = min(page_size, query.max_page_size)
    if page_size < 1:
        raise PagingError(f"page_size must be >= 1, got {page_size}")

    cursor = start or initial_cursor(query)
    while True:
        params = query.bind(**cursor.values, **fixed, page_size=page_size)
        response = client.run(query.name, params)

        # The clamp is silent, so a request outside [1, 10000] would page at a
        # different size than the caller believes and shard counts would not
        # reconcile. Detect it once rather than diagnosing it from row counts.
        if _control(response, "page_size_valid") is False:
            raise PagingError(
                f"{query.name}: page_size {page_size} was clamped to "
                f"{_control(response, 'effective_page_size')}"
            )

        rows = sort_page(_rows(response, query.rows_key), query.sort_keys)
        if int(_control(response, query.end_field)) == 0:
            return

        nxt = cursor.advance(response, query.cursor)
        if nxt == cursor:
            raise PagingError(
                f"{query.name}: cursor did not advance past {cursor.values} while "
                f"{query.end_field} was non-zero. Paging would loop forever."
            )
        cursor = nxt
        yield rows, cursor

        # Close the window from above by STREAM POSITION, not by row count.
        # The event-relation page emits ~5.6 rows per transaction, so bounding
        # it by rows would cover a different set of transactions than the
        # transaction page did -- and the two exports would silently disagree
        # about which events exist.
        if stop_after_seq is not None:
            reached = cursor.values.get("after_event_seq")
            if reached is not None and int(reached) >= stop_after_seq:
                return


def export_to_parquet(
    client: Client,
    query_name: str,
    out_dir: Path,
    fixed: dict[str, Any],
    page_size: int = queries.MAX_PAGE_SIZE,
    rows_per_shard: int = 250_000,
    resume: bool = True,
    start_after_seq: int | None = None,
    stop_after_seq: int | None = None,
) -> PageStats:
    """Page a query to Parquet shards under `out_dir`, resumably.

    `start_after_seq` opens the window from below. Combined with the query's own
    `export_through_event_seq` (which closes it from above) this exports a
    contiguous slice of the stream rather than the whole thing.

    MEASURED, and the reason this parameter exists: the bulk pages run at ~668
    transactions/s and ~294/s for event relations, and both carry a ~3-4s
    full-scan cost per page because `event_seq` has no index. A complete 38.8M
    export is therefore ~70 hours. A windowed export is not a shortcut around
    that -- it is a smaller experiment, and any run built on one must say so.
    """
    query = queries.get(query_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = out_dir / "_cursor.json"

    start = None
    if start_after_seq is not None and "after_event_seq" in query.cursor:
        start = initial_cursor(query)
        start.values["after_event_seq"] = start_after_seq

    # The resume checkpoint is written on every shard flush, so the shard size
    # is also the blast radius of a killed export. 250k rows is ~6 minutes of
    # paging at the measured 668 rows/s -- small enough that a crash costs
    # minutes, large enough that Parquet files stay usefully big.
    stats = PageStats()
    shard = 0
    if resume and checkpoint.is_file():
        saved = json.loads(checkpoint.read_text())
        start = Cursor(saved["cursor"])
        shard = int(saved["shard"])
        stats.rows = int(saved["rows"])
        stats.pages = int(saved["pages"])
        print(f"  resuming {query_name} at shard {shard}, {stats.rows:,} rows")

    buffer: list[dict[str, Any]] = []

    def flush(cursor: Cursor) -> None:
        nonlocal shard, buffer
        if not buffer:
            return
        table = pa.Table.from_pylist(buffer)
        pq.write_table(table, out_dir / f"part-{shard:05d}.parquet", compression="zstd")
        shard += 1
        buffer = []
        checkpoint.write_text(
            json.dumps(
                {
                    "cursor": cursor.values,
                    "shard": shard,
                    "rows": stats.rows,
                    "pages": stats.pages,
                    "query": query_name,
                    "fixed": fixed,
                },
                default=str,
            )
        )

    last = start or initial_cursor(query)
    for rows, cursor in iter_pages(
        client, query, page_size, fixed, start, stop_after_seq=stop_after_seq
    ):
        buffer.extend(rows)
        stats.rows += len(rows)
        stats.pages += 1
        last = cursor
        if len(buffer) >= rows_per_shard:
            flush(cursor)
        if stats.pages % 25 == 0:
            print(f"  {query_name}: {stats.pages:,} pages, {stats.rows:,} rows", flush=True)

    flush(last)
    return stats
