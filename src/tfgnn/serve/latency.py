"""How long does a decision take, end to end, against the live graph?

WHY THIS EXISTS
---------------
`gsql/serve/temporal_context.gsql` compiles, is installed, and had **zero
callers**. It is the entire serving story -- the single-seed point query that
fetches one transaction's neighbourhood so the model can score it -- and until
now nothing had ever executed it, let alone timed it. `docs/SCALING.md` §7 lists
that as the central unanswered question.

The training pipeline is a BULK READ and says nothing about this. Thirty ordered
passes over a window is a workload no database should serve, which is why the
run holds an in-RAM replay. Serving is the opposite shape: one seed, one
neighbourhood, one forward pass, discard. That is the access pattern a graph
database exists for, and it is the one worth measuring.

WHAT IT MEASURES, AND WHAT IT DOES NOT
--------------------------------------
Measured here: wall-clock for `tfgnn_get_temporal_context` per seed transaction,
over the network, against the live instance, reported as percentiles.

NOT measured here: the model forward pass (measure separately -- it is
~0.86 ms at batch 1 on CPU with state in hand), memory-table maintenance (no
service does this yet), or the write path.

A production system would not call this query at all -- it would read a resident
memory table. This measures the pessimistic bound: what it costs when every
decision goes back to the graph.

READ-ONLY, AND SAFE TO RUN AGAINST A BUSY INSTANCE ONLY WITH CARE
------------------------------------------------------------------
Every query used here is read-only. But a paging training job saturates the same
instance, so running this concurrently measures contention rather than latency
and steals throughput from the job. Run it when nothing else is.
"""

import argparse
import json
import statistics
import time

from tfgnn.tigergraph.client import Client

CONTEXT_QUERY = "tfgnn_get_temporal_context"
SEED_QUERY = "tfgnn_export_transactions_page"


def _percentiles(samples: list[float]) -> dict[str, float]:
    ordered = sorted(samples)
    if not ordered:
        return {}

    def at(fraction: float) -> float:
        # Nearest-rank. With 50-200 samples an interpolating estimator implies
        # a precision the sample size does not support.
        index = min(int(fraction * len(ordered)), len(ordered) - 1)
        return ordered[index]

    return {
        "min_ms": ordered[0],
        "p50_ms": at(0.50),
        "p90_ms": at(0.90),
        "p95_ms": at(0.95),
        "p99_ms": at(0.99),
        "max_ms": ordered[-1],
        "mean_ms": statistics.fmean(ordered),
    }


def _seed_transactions(
    client: Client, count: int, after_event_seq: int, through_event_seq: int
) -> list[str]:
    """Real transaction ids to score. Not synthetic -- neighbourhood size is
    power-law distributed, so invented ids would measure the wrong tail."""
    payload = client.run(
        SEED_QUERY,
        {
            "after_event_seq": after_event_seq,
            "after_transaction_id": "",
            "export_through_event_seq": through_event_seq,
            "page_size": count,
        },
    )
    rows: list[dict] = []
    for block in payload or []:
        if isinstance(block, dict):
            for key, value in block.items():
                if key.endswith("transaction_rows") and isinstance(value, list):
                    rows.extend(v for v in value if isinstance(v, dict))
    ids = [str(r["transaction_id"]) for r in rows if r.get("transaction_id")]
    if not ids:
        raise SystemExit(
            f"{SEED_QUERY} returned no rows for event_seq > {after_event_seq}. "
            "Pick a --after-event-seq inside the corpus."
        )
    return ids


def _time_one(client: Client, transaction_id: str, recent: int, lookback_ms: int):
    """One call, wall-clock. Returns (milliseconds, rows_returned)."""
    started = time.perf_counter()
    payload = client.run(
        CONTEXT_QUERY,
        {
            "seed_transaction": transaction_id,
            "recent_per_relation": recent,
            "lookback_ms": lookback_ms,
        },
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    returned = 0
    for block in payload or []:
        if isinstance(block, dict):
            for value in block.values():
                if isinstance(value, list):
                    returned += len(value)
    return elapsed_ms, returned


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=5,
                        help="calls made and discarded, so a cold cache is not "
                             "reported as the steady-state latency")
    parser.add_argument("--recent-per-relation", type=int, default=32)
    parser.add_argument("--lookback-ms", type=int, default=30 * 24 * 3600 * 1000)
    parser.add_argument("--after-event-seq", type=int, default=36_779_423)
    parser.add_argument("--through-event-seq", type=int, default=38_779_423)
    parser.add_argument("--budget-ms", type=float, default=100.0,
                        help="authorization latency budget to judge against")
    parser.add_argument("--model-ms", type=float, default=0.86,
                        help="measured model forward pass at batch 1, added to "
                             "the graph latency for an end-to-end figure")
    parser.add_argument("--json", help="write the raw payload here")
    args = parser.parse_args(argv)

    client = Client()

    installed = client.installed_queries()
    if CONTEXT_QUERY not in installed:
        raise SystemExit(
            f"{CONTEXT_QUERY} is not installed on {client.graphname}. "
            "Run `make install-queries` first."
        )

    print(f"sampling {args.samples} real transactions...")
    seeds = _seed_transactions(
        client, args.samples + args.warmup,
        args.after_event_seq, args.through_event_seq,
    )
    print(f"  got {len(seeds)}")

    print(f"warming up ({args.warmup} discarded calls)...")
    for transaction_id in seeds[: args.warmup]:
        _time_one(client, transaction_id, args.recent_per_relation, args.lookback_ms)

    print(f"timing {CONTEXT_QUERY} over {len(seeds[args.warmup:])} seeds...")
    latencies: list[float] = []
    rows: list[int] = []
    for index, transaction_id in enumerate(seeds[args.warmup:], 1):
        elapsed_ms, returned = _time_one(
            client, transaction_id, args.recent_per_relation, args.lookback_ms
        )
        latencies.append(elapsed_ms)
        rows.append(returned)
        if index % 20 == 0:
            print(f"  {index}/{len(seeds) - args.warmup}  "
                  f"running p50 {statistics.median(latencies):.1f} ms")

    stats = _percentiles(latencies)
    result = {
        "query": CONTEXT_QUERY,
        "samples": len(latencies),
        "recent_per_relation": args.recent_per_relation,
        "lookback_ms": args.lookback_ms,
        "graph_latency": stats,
        "context_rows": _percentiles([float(r) for r in rows]),
        "model_forward_ms_batch1": args.model_ms,
        "end_to_end_p99_ms": stats["p99_ms"] + args.model_ms,
        "budget_ms": args.budget_ms,
        "host": client.settings.host,
        "graph": client.graphname,
    }

    print("\n" + "=" * 62)
    print(f"GRAPH CONTEXT FETCH -- {CONTEXT_QUERY}, {len(latencies)} seeds")
    print("=" * 62)
    for key in ("min_ms", "p50_ms", "p90_ms", "p95_ms", "p99_ms", "max_ms"):
        print(f"  {key:<10}{stats[key]:>10.1f} ms")
    print(f"  {'rows p50':<10}{result['context_rows']['p50_ms']:>10.0f}   "
          "neighbourhood rows returned")
    print("\nEND TO END (graph fetch + model forward at batch 1)")
    print(f"  p99        {result['end_to_end_p99_ms']:>10.1f} ms"
          f"   against a {args.budget_ms:.0f} ms budget"
          f"   {'PASS' if result['end_to_end_p99_ms'] < args.budget_ms else 'OVER'}")
    print(
        "\n  Excludes memory-table maintenance, which no service performs yet.\n"
        "  A production path would read resident state instead of re-querying\n"
        "  the graph, so treat this as the pessimistic bound."
    )

    if args.json:
        with open(args.json, "w") as handle:
            json.dump(result, handle, indent=2)
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
