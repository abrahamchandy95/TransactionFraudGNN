"""Stage 2 entry point: export the graph, train the R-GCN, write embeddings.

One module so ``scripts/run_all.sh`` has a single thing to call. It replaces
``train.main``, which raised SystemExit while the exporter did not exist.

    python -m tfgnn.stage2.run --export-only        # transfer + cache, then stop
    python -m tfgnn.stage2.run --epochs 3           # train and export embeddings
    python -m tfgnn.stage2.run --relations pair     # 382k-edge graph, fast proof

BACKEND CHOICE. ``--backend cugraph`` is the default because cuGraph is a
project requirement. It gives PER-FOLD temporal exactness; ``--backend torch``
gives PER-SEED exactness and runs without RAPIDS. Both return the same Batch, so
they are A/B comparable on identical everything else -- which is the only way to
measure what the coarsening costs rather than argue about it. The chosen backend
and its guarantee are written into the metrics file.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from tfgnn.stage2.embed import write_tables
from tfgnn.stage2.fanout import NeighborFanout, describe as describe_fanout
from tfgnn.stage2.graph import ResidentGraph, build_timed_csr
from tfgnn.stage2.link_pred import DistMultDecoder, NegativeRegime, PairIndex
from tfgnn.stage2.load import (
    ALL_RELATIONS,
    PAIR_ONLY,
    export_graph,
    load_edges,
    load_node_features,
    load_vertex_maps,
)
from tfgnn.stage2.model import RGCN
from tfgnn.stage2.sampler import NeighborSampler, Strategy
from tfgnn.stage2.schema_spec import TARGET_RELATION
from tfgnn.stage2.train import Seeds, export_embeddings, train_epoch


def _build_ids(export_root: Path) -> list[tuple[str, int]]:
    """(build_id, cutoff) from the Stage 1 dimension manifests, in cutoff order.

    Read from Stage 1's own exports rather than recomputed, so the embedding
    tables are keyed to exactly the snapshots assemble routed rows to. Deriving
    them independently is how the two halves drift apart.
    """
    root = export_root / "dimensions"
    out: list[tuple[str, int]] = []
    for directory in sorted(root.iterdir()) if root.is_dir() else []:
        manifest = directory / "manifest.json"
        if manifest.is_file():
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            out.append((str(payload["build_id"]), int(payload["cutoff_event_seq"])))
    return sorted(out, key=lambda item: item[1])


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: R-GCN link prediction")
    _ = parser.add_argument("--graph-dir", type=Path, default=Path("data/stage2/graph"))
    _ = parser.add_argument("--out-dir", type=Path, default=Path("artifacts/stage2"))
    _ = parser.add_argument(
        "--stage1-export", type=Path, default=Path("data/stage1/export")
    )
    _ = parser.add_argument("--export-only", action="store_true")
    _ = parser.add_argument("--overwrite-export", action="store_true")
    _ = parser.add_argument("--relations", choices=["all", "pair"], default="all")
    # torch, not cugraph. The torch sampler is per-SEED exact, leak-asserted and
    # tested; the cuGraph one is per-FOLD and is not wired to the training loop
    # at all -- see the gate below, which explains and refuses rather than
    # letting it TypeError several minutes into a run.
    _ = parser.add_argument("--backend", choices=["cugraph", "torch"], default="torch")
    _ = parser.add_argument("--epochs", type=int, default=3)
    _ = parser.add_argument("--batch-size", type=int, default=1024)
    _ = parser.add_argument("--hidden", type=int, default=128)
    _ = parser.add_argument("--out-dim", type=int, default=64)
    _ = parser.add_argument("--lr", type=float, default=1e-3)
    _ = parser.add_argument(
        "--negatives", choices=[r.value for r in NegativeRegime],
        default=NegativeRegime.RANDOM.value,
    )
    _ = parser.add_argument("--max-batch-bytes", type=float, default=4e9)
    _ = parser.add_argument("--log-every", type=int, default=50)
    _ = parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    builds = _build_ids(args.stage1_export)
    build_id = builds[0][0] if builds else ""

    # ---- export (cached) ----
    export_graph(
        args.graph_dir,
        build_id=build_id,
        relations=PAIR_ONLY if args.relations == "pair" else ALL_RELATIONS,
        overwrite=args.overwrite_export,
    )
    if args.export_only:
        print("--export-only: graph cached, stopping.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\ndevice: {device}")
    if device.type != "cuda":
        print(
            "  NOTE no CUDA. The torch backend will run on CPU; cuGraph cannot. "
            "Forcing --backend torch."
        )
        args.backend = "torch"

    if args.backend == "cugraph":
        # Refuse HERE, before loading 200M edges, rather than letting the
        # training loop TypeError minutes later. Three gaps, all confirmed by
        # reading the call sites -- none is a cuGraph limitation, all are
        # unfinished wiring in this repo:
        raise SystemExit(
            "--backend cugraph is not wired to the training loop and would "
            "fail or silently leak. Three specific gaps:\n"
            "  1. SIGNATURE. train_epoch calls "
            "sample(cards, times, extra_seeds={'Merchant': ...}) but "
            "CuGraphSampler.sample(seed_global, seed_type) accepts neither the "
            "times nor extra_seeds -> TypeError. Without extra_seeds the "
            "positive/negative merchants are not guaranteed into the batch, so "
            "the decoder cannot score them.\n"
            "  2. ISOLATED SEEDS. CuGraphSampler registers only vertices that "
            "appear in sampled rows, so a card with no admissible edges is "
            "absent from the id map and to_local raises. The torch sampler "
            "registers seeds unconditionally.\n"
            "  3. LEAK. run.py builds ONE fold graph at max(cutoffs) for ALL "
            "seeds, not one graph per fold as cugraph_backend's docstring "
            "specifies. A seed at t < max(cutoffs) then finds its own target "
            "edge in the message-passing graph -- the D3a/D3c leak the "
            "per-fold design exists to prevent, and it is SILENT.\n\n"
            "Use --backend torch (the default). It is GPU-resident too, and "
            "its guarantee is STRONGER: per-seed exact "
            "(edge_event_seq < that seed's event_seq) rather than per-fold, so "
            "it does not pay cugraph_backend's documented ~10-month "
            "within-fold coarsening either."
        )

    edges, node_counts = load_edges(args.graph_dir, device)
    print(f"  node counts: {node_counts}")
    print(f"  relations loaded: {len(edges)}")

    fanout = NeighborFanout()
    print(describe_fanout(fanout, seeds=args.batch_size))

    # ---- resident graph ----
    # ONE path. The cuGraph branch that used to sit here was unreachable once
    # the backend gate above started refusing it, and an unreachable branch
    # constructing a sampler the training loop cannot call is worse than no
    # branch: it reads as a supported option. cugraph_backend.py documents what
    # has to be finished before it comes back.
    relations_csr = {
        triple: build_timed_csr(
            triple, src, dst, time,
            node_counts[triple[0]], node_counts[triple[2]], device,
        )
        for triple, (src, dst, time) in edges.items()
    }
    graph = ResidentGraph(
        relations=relations_csr, node_counts=node_counts, device=device
    )
    graph.validate()
    print()
    print(graph.describe())
    sampler = NeighborSampler(
        graph=graph, fanout=fanout, strategy=Strategy.MOST_RECENT
    )
    guarantee = "per-seed (edge_event_seq < seed event_seq)"

    # ---- seeds: the target relation's edges ----
    # An explicit failure, because `next()` on an empty generator raised a bare
    # StopIteration that named neither the relation nor either of its two real
    # causes.
    target = next((t for t in edges if t[1] == TARGET_RELATION), None)
    if target is None:
        raise SystemExit(
            f"no {TARGET_RELATION} edges are loaded, so there are no seeds to "
            "train on. Two causes, both actionable:\n"
            "  * --relations pair EXCLUDES the target by design (it is the 33.7M "
            "-edge relation pair mode exists to avoid). Pair mode proves the "
            "export path; it cannot train, because the seeds ARE the target "
            "relation's edges. Drop --pair-graph.\n"
            f"  * {TARGET_RELATION} is empty in TigerGraph. It is BUILT, not "
            "loaded: run `python -m tfgnn.tigergraph.target_edges` "
            "(scripts/run_all.sh does this automatically before the export)."
        )
    src, dst, time = edges[target]
    seeds = Seeds(card=src, merchant=dst, time=time)
    pairs = PairIndex.build(src, dst, node_counts["Merchant"])
    print(
        f"\nseeds: {len(seeds):,} target edges; "
        f"{pairs.keys.numel():,} distinct pairs of "
        f"{node_counts['Card'] * node_counts['Merchant']:,} possible "
        f"({pairs.keys.numel() / max(node_counts['Card'] * node_counts['Merchant'], 1):.2%} density)"
    )

    # ---- features: Stage 1's dimension block, shared by construction ----
    # Taken from Stage 1's own exports, not re-derived, so the GNN's node inputs
    # and Stage 1's columns cannot diverge. D5 requires that: otherwise
    # raw_plus_graph -> raw_plus_embeddings differs in two ways at once and
    # measures nothing.
    print("\nnode features from Stage 1 dimension tables:")
    features, raw_dims = load_node_features(
        args.stage1_export, args.graph_dir, build_id, node_counts, device
    )
    if not raw_dims:
        print(
            "  WARNING no node features found. The GNN will learn from "
            "STRUCTURE ONLY via type-level vectors, which is a different (and "
            "weaker) experiment than D5 specifies -- a poor result would not "
            "distinguish 'the GNN failed' from 'the GNN was starved'."
        )

    model = RGCN(raw_dims=raw_dims, hidden=args.hidden, out=args.out_dim).to(device)
    decoder = DistMultDecoder(args.out_dim).to(device)
    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(decoder.parameters()), lr=args.lr
    )
    generator = torch.Generator(device=device).manual_seed(args.seed)

    history: list[dict[str, float]] = []
    for epoch in range(args.epochs):
        print(f"\nepoch {epoch}")
        metrics = train_epoch(
            model, decoder, sampler, seeds, features, pairs, optimizer,
            batch_size=args.batch_size,
            num_merchants=node_counts["Merchant"],
            num_cards=node_counts["Card"],
            regime=NegativeRegime(args.negatives),
            max_batch_bytes=int(args.max_batch_bytes),
            log_every=args.log_every,
            generator=generator,
        )
        history.append(metrics)
        print(
            f"  loss {metrics['loss']:.4f}  steps {int(metrics['steps'])}  "
            f"peak batch {metrics['peak_batch_bytes'] / 1e6:.1f} MB"
        )

    # ---- embeddings, one table per build snapshot ----
    args.out_dir.mkdir(parents=True, exist_ok=True)
    keys = load_vertex_maps(args.graph_dir)
    tables = []
    for build, cutoff in builds:
        print(f"\nembedding at {build} (cutoff {cutoff:,})")
        tables.extend(
            export_embeddings(
                model, sampler, features, keys, build, cutoff,
                batch_size=args.batch_size,
            )
        )
    write_tables(tables, args.out_dir / "embeddings")

    (args.out_dir / "stage2_metrics.json").write_text(
        json.dumps(
            {
                "backend": args.backend,
                "temporal_guarantee": guarantee,
                "negative_regime": args.negatives,
                "epochs": args.epochs,
                "out_dim": args.out_dim,
                "history": history,
                "node_counts": node_counts,
                "seeds": len(seeds),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nwrote {args.out_dir / 'stage2_metrics.json'}")


if __name__ == "__main__":
    main()
