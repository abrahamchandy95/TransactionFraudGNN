"""Export one consistent snapshot of the graph to Parquet.

This implements `gsql/README.md`'s "Required export workflow" in order, and the
order is the correctness argument rather than a convenience:

1. gates      -- `tfgnn_validate_graph`, `tfgnn_validate_point_in_time_topology`
2. manifest   -- `tfgnn_snapshot_manifest(cutoff)`, retained
3. page       -- transactions, nodes, event relations, static relations
4. labels     -- separately, under the supervision role, with its own manifest
5. reconcile  -- re-run both manifests; require canonicalized equality

Step 5 is what makes the export a snapshot. TigerGraph gives no read
transaction across these calls, so the only evidence that the graph did not
change underneath a six-hour page walk is that the counts it reports before and
after are identical. **Writes must be paused for the duration.**

Usage::

    python -m tfgnn.export.run --cutoff-seq 38779423 --out data/snapshot
    python -m tfgnn.export.run --cutoff-seq 38779423 --out data/snapshot --skip-gates
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

from tfgnn.config import resolve
from tfgnn.contract import MEMORY_NODE_TYPES, NODE_TYPES
from tfgnn.export.pager import export_to_parquet
from tfgnn.tigergraph import queries
from tfgnn.tigergraph.client import Client
from tfgnn.tigergraph.gatecheck import GateFailure, check_gates


class ExportError(RuntimeError):
    pass


class SnapshotDrift(ExportError):
    """The graph changed between the pre- and post-export manifests."""


def _canonical(payload: Any) -> str:
    """Order-insensitive canonical form, for manifest comparison.

    JSON object key order is explicitly not significant (`gsql/README.md`), and
    TigerGraph does not guarantee accumulator merge order, so comparing raw
    response text would report drift on every run.
    """
    return json.dumps(payload, sort_keys=True, default=str)


def snapshot_manifest(client: Client, cutoff_seq: int) -> Any:
    q = queries.get("tfgnn_snapshot_manifest")
    return client.run(q.name, q.bind(export_through_event_seq=cutoff_seq))


def supervision_manifest(
    client: Client, cutoff_seq: int, as_of_seq: int, as_of_ts_ms: int
) -> Any:
    q = queries.get("tfgnn_supervision_manifest")
    return client.run(
        q.name,
        q.bind(
            export_through_event_seq=cutoff_seq,
            labels_as_of_event_seq=as_of_seq,
            labels_as_of_ts_ms=as_of_ts_ms,
        ),
    )


def run_gates(client: Client) -> None:
    for name in ("tfgnn_validate_graph", "tfgnn_validate_point_in_time_topology"):
        print(f"  {name} ...", flush=True)
        response = client.run_detached(name)
        failures = check_gates(response)
        if failures:
            raise GateFailure(
                f"{name} reported {len(failures)} non-zero hard gate(s):\n"
                + "\n".join(f"    {k} = {v}" for k, v in failures.items())
            )
        print("    all gates zero")


def export_snapshot(
    client: Client,
    out: Path,
    cutoff_seq: int,
    labels_as_of_seq: int,
    labels_as_of_ts_ms: int,
    page_size: int,
    skip_gates: bool = False,
    resume: bool = True,
    start_after_seq: int | None = None,
    stop_after_seq: int | None = None,
    node_types: tuple[str, ...] = MEMORY_NODE_TYPES,
    static_relations: bool = False,
) -> dict[str, int]:
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    if not skip_gates:
        print("[1/5] hard gates")
        run_gates(client)
    else:
        print("[1/5] hard gates SKIPPED (--skip-gates)")

    print(f"[2/5] pre-export manifest at cutoff {cutoff_seq:,}")
    pre = snapshot_manifest(client, cutoff_seq)
    (out / "manifest_pre.json").write_text(_canonical(pre))
    pre_sup = supervision_manifest(client, cutoff_seq, labels_as_of_seq, labels_as_of_ts_ms)
    (out / "supervision_manifest_pre.json").write_text(_canonical(pre_sup))

    fixed = {"export_through_event_seq": cutoff_seq}
    counts: dict[str, int] = {}

    print("[3/5] paging topology")
    plan: list[tuple[str, str, dict[str, Any]]] = [
        ("transactions", "tfgnn_export_transactions_page", fixed),
        ("event_relations", "tfgnn_export_event_relations_page", fixed),
    ]
    for node_type in node_types:
        if node_type not in NODE_TYPES:
            raise ExportError(f"unknown node type {node_type!r}")
        plan.append((f"nodes/{node_type}", queries.NODE_PAGES[node_type], fixed))
    # The static Party/Account/Merchant relations are OFF by default. They feed
    # only contract.OPTIONAL_RELATION_KEYS, which docs/CORPUS_PROFILE.md section
    # 3.4 measured at 0.99x-1.14x lift -- paying for them by default would be
    # hours of export time for a channel the data says is inert.
    if static_relations:
        for source_type, query_name in queries.STATIC_RELATION_PAGES.items():
            plan.append((f"static_relations/{source_type}", query_name, fixed))

    for label, query_name, params in plan:
        print(f"  {label} <- {query_name}")
        windowed = label in {"transactions", "event_relations"}
        stats = export_to_parquet(
            client, query_name, out / label, params, page_size=page_size, resume=resume,
            start_after_seq=start_after_seq if windowed else None,
            stop_after_seq=stop_after_seq if windowed else None,
        )
        counts[label] = stats.rows
        print(f"    {stats.rows:,} rows in {stats.pages:,} pages")

    print("[4/5] paging labels (supervision role)")
    label_fixed = {
        "export_through_event_seq": cutoff_seq,
        "labels_as_of_event_seq": labels_as_of_seq,
        "labels_as_of_ts_ms": labels_as_of_ts_ms,
    }
    stats = export_to_parquet(
        client,
        "tfgnn_export_labels_page",
        out / "labels",
        label_fixed,
        page_size=page_size,
        resume=resume,
        start_after_seq=start_after_seq,
        stop_after_seq=stop_after_seq,
    )
    counts["labels"] = stats.rows
    print(f"    {stats.rows:,} rows in {stats.pages:,} pages")

    print("[5/5] post-export reconciliation")
    post = snapshot_manifest(client, cutoff_seq)
    post_sup = supervision_manifest(client, cutoff_seq, labels_as_of_seq, labels_as_of_ts_ms)
    (out / "manifest_post.json").write_text(_canonical(post))
    (out / "supervision_manifest_post.json").write_text(_canonical(post_sup))

    drift = []
    if _canonical(pre) != _canonical(post):
        drift.append("topology snapshot manifest")
    if _canonical(pre_sup) != _canonical(post_sup):
        drift.append("supervision manifest")
    if drift:
        raise SnapshotDrift(
            f"{' and '.join(drift)} changed between the start and end of the "
            "export. The Parquet on disk is a mixture of two graph states and "
            "must not be trained on. Pause writes and re-export."
        )
    print("    manifests identical -- the export is one snapshot")

    summary = {
        "cutoff_event_seq": cutoff_seq,
        "start_after_seq": start_after_seq,
        "stop_after_seq": stop_after_seq,
        "windowed": start_after_seq is not None or stop_after_seq is not None,
        "labels_as_of_event_seq": labels_as_of_seq,
        "labels_as_of_ts_ms": labels_as_of_ts_ms,
        "rows": counts,
        "seconds": round(time.time() - started, 1),
    }
    (out / "export_summary.json").write_text(json.dumps(summary, indent=2))
    return counts


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cutoff-seq", type=int, required=True,
                   help="export_through_event_seq; must end an equal-millisecond group")
    p.add_argument("--labels-as-of-seq", type=int, required=True)
    p.add_argument("--labels-as-of-ts-ms", type=int, required=True)
    p.add_argument("--out", default="data/snapshot")
    p.add_argument("--page-size", type=int, default=queries.MAX_PAGE_SIZE)
    p.add_argument("--skip-gates", action="store_true",
                   help="skip the hard gates. Only for a known-failing gate you have triaged.")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--start-after-seq", type=int, default=None,
                   help="open the window from below; exports a slice, not the whole stream")
    p.add_argument("--stop-after-seq", type=int, default=None,
                   help="close the window from above at this event_seq")
    p.add_argument("--node-types", default=",".join(MEMORY_NODE_TYPES),
                   help="comma-separated node types to export")
    p.add_argument("--static-relations", action="store_true",
                   help="also export the party/account/merchant static relations")
    args = p.parse_args(argv)

    client = Client()
    counts = export_snapshot(
        client,
        out=resolve(args.out),
        cutoff_seq=args.cutoff_seq,
        labels_as_of_seq=args.labels_as_of_seq,
        labels_as_of_ts_ms=args.labels_as_of_ts_ms,
        page_size=args.page_size,
        skip_gates=args.skip_gates,
        resume=not args.no_resume,
        start_after_seq=args.start_after_seq,
        stop_after_seq=args.stop_after_seq,
        node_types=tuple(t for t in args.node_types.split(",") if t),
        static_relations=args.static_relations,
    )
    print("\nexported:")
    for k, v in counts.items():
        print(f"  {k:<32} {v:>12,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
