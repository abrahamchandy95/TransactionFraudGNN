"""Train the fused model on an exported snapshot, and report it honestly.

Usage::

    python -m tfgnn.train.run --snapshot data/snapshot --epochs 3
    python -m tfgnn.train.run --snapshot data/snapshot --arm memory_only
    python -m tfgnn.train.run --snapshot data/snapshot --limit 2000000   # a prefix, to time an epoch

Every run writes `metrics.json` containing the fused model's numbers, the three
null baselines on the identical rows, and the paired bootstrap delta against the
strongest of them. **The delta is the result.** A fused AUC-PR printed on its own
is not interpretable at 0.135% prevalence, and the baselines are cheap enough
that there is no reason to ever print one without the other.
"""

import argparse
from collections.abc import Iterator
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
import torch

from tfgnn.config import resolve
from tfgnn.contract import MEMORY_NODE_TYPES
from tfgnn.data.build import BatchBuilder, EventStream
from tfgnn.data.load import load_snapshot
from tfgnn.data.splits import (
    SplitPlan, assign_splits, batch_boundaries, default_plan, windowed_plan,
)
from tfgnn.model.fused import Batch, FusedFraudModel, ModelConfig
from tfgnn.train import baselines, metrics
from tfgnn.train.loop import Trainer, TrainConfig

#: The ablation matrix. Each arm is a config triple; the forward pass is identical.
ARMS: dict[str, dict[str, bool]] = {
    "fused":          {"use_event_features": True,  "use_memory": True,  "use_relational": True},
    "event_only":       {"use_event_features": True,  "use_memory": False, "use_relational": False},
    "memory_only":    {"use_event_features": False, "use_memory": True,  "use_relational": False},
    "relational_only": {"use_event_features": False, "use_memory": False, "use_relational": True},
    "event_memory":     {"use_event_features": True,  "use_memory": True,  "use_relational": False},
    "event_relational": {"use_event_features": True,  "use_memory": False, "use_relational": True},
    # STRUCTURE ONLY, and it exists because `relational_only` is NOT a clean
    # ablation of "topology without state". `RelationalEncoder` applies a
    # per-type self-transform to each node's own input, and that input IS the
    # node's memory when `relational_reads_memory` is true -- so the seed's own
    # memory reaches the head through the relational block even with
    # `use_memory=False`. Setting the flag false swaps the node input for a
    # per-TYPE embedding, leaving only who-is-connected-to-whom.
    "structure_only": {"use_event_features": False, "use_memory": False, "use_relational": True,
                       "relational_reads_memory": False},
    "fused_no_mem_input": {"use_event_features": True, "use_memory": True, "use_relational": True,
                           "relational_reads_memory": False},
}


def _batches(builder: BatchBuilder, lo: int, hi: int, batch_size: int) -> Iterator[Batch]:
    """Yield batches over `[lo, hi)`, never splitting an equal-millisecond group."""
    if hi <= lo:
        return
    ends = batch_boundaries(builder.stream.ts_ms[lo:hi], batch_size)
    start = lo
    for end in ends:
        yield builder.build(start, lo + int(end))
        start = lo + int(end)


def _ranges(stream: EventStream, plan: SplitPlan) -> dict[str, tuple[int, int]]:
    """Contiguous [lo, hi) index range per split.

    The stream is time-sorted and the windows are contiguous, so each split is a
    slice rather than a mask -- which is what lets the trainer consume the whole
    epoch as one ordered pass with no gather.
    """
    masks = assign_splits(stream.ts_ms, plan)
    out: dict[str, tuple[int, int]] = {}
    for name, mask in masks.items():
        idx = np.flatnonzero(mask)
        if idx.size:
            out[name] = (int(idx[0]), int(idx[-1]) + 1)
    return out


def run(
    snapshot: Path,
    out: Path,
    arm: str,
    epochs: int,
    batch_size: int,
    memory_dim: int,
    hidden_dim: int,
    fanout: int,
    limit: int | None,
    seed: int,
    device: str,
    auto_splits: bool,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    out.mkdir(parents=True, exist_ok=True)

    # A windowed export needs a plan fitted to the window; the full-stream
    # calendar geometry has no 181-day warm-up inside a fifty-day slice.
    bootstrap = default_plan()
    stream, index, csr = load_snapshot(snapshot, bootstrap.train.end_ts_ms)
    plan = windowed_plan(stream.ts_ms) if auto_splits else bootstrap
    if auto_splits:
        print("\nWINDOWED split plan (fitted to this export, not the full stream):")
    else:
        print("\nsplit plan:")
    print(plan.describe())

    if limit:
        print(f"\nLIMIT: using the first {limit:,} events only. This is a timing "
              "run; its metrics are not comparable to a full pass.")
        stream = EventStream(
            event_seq=stream.event_seq[:limit], ts_ms=stream.ts_ms[:limit],
            event_features=stream.event_features[:limit], label=stream.label[:limit],
            label_available_ts_ms=stream.label_available_ts_ms[:limit],
            endpoints={k: v[:limit] for k, v in stream.endpoints.items()},
            present={k: v[:limit] for k, v in stream.present.items()},
            feature_names=stream.feature_names,
        )

    layout = index.layout(MEMORY_NODE_TYPES)
    builder = BatchBuilder(stream, layout, csr, fanout={k: fanout for k in csr},
                           device=torch.device(device))

    ranges = _ranges(stream, plan)
    print("\nsplit sizes:")
    for name, (lo, hi) in ranges.items():
        sup = int((stream.label_available_ts_ms[lo:hi] > 0).sum())
        pos = int(stream.label[lo:hi].sum())
        print(f"  {name:<11} {hi-lo:>12,} rows  {sup:>12,} supervised  {pos:>7,} fraud")

    cfg = ModelConfig(memory_dim=memory_dim, hidden_dim=hidden_dim, **ARMS[arm])
    model = FusedFraudModel(cfg, index.counts, event_dim=stream.event_features.shape[1]).to(device)
    print(f"\narm={arm}  params={sum(p.numel() for p in model.parameters()):,}  "
          f"memory={model.memory.bytes_held()/1e6:.0f} MB  device={device}")

    trainer = Trainer(model, TrainConfig(device=device))
    best: dict | None = None
    for epoch in range(1, epochs + 1):
        started = time.time()
        splits = {
            name: _batches(builder, lo, hi, batch_size)
            for name, (lo, hi) in ranges.items()
            if name != "test"
        }
        results = trainer.epoch(splits, evaluate=("validation",))
        val = results["validation"].report(resamples=200) if "validation" in results else None
        line = (f"epoch {epoch}  " +
                "  ".join(f"{k}:{v.loss:.4f}" for k, v in results.items()) +
                f"  [{time.time()-started:.0f}s]")
        if val:
            line += f"  val AUC-PR {val['aucpr']:.4f}"
        print(line, flush=True)
        if val and (best is None or val["aucpr"] > best["aucpr"]):
            best = val
            torch.save(model.state_dict(), out / f"{arm}.pt")

    # -- test, read once, from the checkpoint selected on validation ------
    print("\ntest pass (read once)")
    model.load_state_dict(torch.load(out / f"{arm}.pt"))
    splits = {name: _batches(builder, lo, hi, batch_size)
              for name, (lo, hi) in ranges.items()}
    final = trainer.epoch(splits, evaluate=("test",))
    test_result = final.get("test")
    test = test_result.report(resamples=400) if test_result else None

    # -- the null baselines, on the identical rows ------------------------
    payload: dict = {
        "arm": arm,
        "config": asdict(cfg),
        "validation": best,
        "test": test,
        "manifest": trainer.manifest(),
        "baselines": {},
    }
    if test_result is not None and test_result.labels is not None:
        lo, hi = ranges["test"]
        st = baselines.Stream(
            entity=stream.endpoints["Card"][lo:hi],
            ts_ms=stream.ts_ms[lo:hi],
            label=stream.label[lo:hi],
            label_available_ts_ms=stream.label_available_ts_ms[lo:hi],
            n_entities=index.counts["Card"],
        )
        y = test_result.labels
        print("\nnull baselines on the same test rows:")
        # SAME ADMISSION RULE AS THE STREAMING PATH. This loop used to rank by
        # bare argmax with no degeneracy or informativeness test at all, so it
        # could select a literally constant null and publish `model - prevalence`
        # as `delta_vs_best_baseline`. Two paths disagreeing about what counts
        # as a control is how a retracted number comes back.
        payload.setdefault("uninformative_baselines", {})
        strongest, strongest_name, strongest_scores = -1.0, "", None
        for name, scores in baselines.all_baselines(st).items():
            r = metrics.report(y, scores, resamples=200)
            payload["baselines"][name] = r
            print(f"  {name:<20} AUC-PR {r['aucpr']:.4f}  "
                  f"recall@0.1%FPR {r['recall_at_fpr']['0.1%']:.4f}")
            if baselines.is_degenerate(scores):
                payload["uninformative_baselines"][name] = "constant"
                continue
            if baselines.is_uninformative(r["aucpr"], r["prevalence"]):
                payload["uninformative_baselines"][name] = (
                    f"aucpr {r['aucpr']:.7f} <= prevalence {r['prevalence']:.7f}"
                )
                continue
            if r["aucpr"] > strongest:
                strongest, strongest_name, strongest_scores = r["aucpr"], name, scores

        if payload["uninformative_baselines"]:
            print("  not competitors (no ranking information): "
                  f"{payload['uninformative_baselines']}")

        if test and strongest_scores is None:
            payload["null_comparison"] = {"status": "NO_INFORMATIVE_NULL"}
            print("\n  NO INFORMATIVE NULL SURVIVED: every null scored at or "
                  "below prevalence, so a margin would be model minus "
                  "prevalence. No delta is reported.")
        elif test and strongest_scores is not None:
            delta = metrics.paired_delta(y, strongest_scores, test_result.scores,
                                         resamples=400)
            payload["delta_vs_best_baseline"] = {"baseline": strongest_name, **delta}
            beat = delta["lower"] > 0
            print(f"\n  {arm} AUC-PR {test['aucpr']:.4f} vs best baseline "
                  f"({strongest_name}) {strongest:.4f}")
            print(f"  paired delta {delta['lower']:+.4f} .. {delta['upper']:+.4f}  "
                  f"-> {'BEATS the baseline' if beat else 'does NOT beat the baseline'}")

    (out / f"metrics_{arm}.json").write_text(json.dumps(payload, indent=2, default=str))
    print(f"\nwrote {out / f'metrics_{arm}.json'}")
    return payload


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", default="data/snapshot")
    p.add_argument("--out", default="artifacts/train")
    p.add_argument("--arm", default="fused", choices=sorted(ARMS))
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--memory-dim", type=int, default=128)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--fanout", type=int, default=16)
    p.add_argument("--limit", type=int, default=None,
                   help="use only the first N events; for timing an epoch")
    p.add_argument("--seed", type=int, default=0)
    # CPU by default and deliberately: MPS scatter-add is non-deterministic, so
    # a fixed seed does not reproduce a run there, and the memory module measured
    # 11.9x SLOWER on MPS than CPU because its cost is launch overhead rather
    # than FLOPs.
    p.add_argument("--device", default="cpu")
    p.add_argument("--auto-splits", action="store_true",
                   help="fit the four windows to this export by time quantile; "
                        "required for a windowed snapshot")
    args = p.parse_args(argv)

    run(
        snapshot=resolve(args.snapshot), out=resolve(args.out), arm=args.arm,
        epochs=args.epochs, batch_size=args.batch_size, memory_dim=args.memory_dim,
        hidden_dim=args.hidden_dim, fanout=args.fanout, limit=args.limit,
        seed=args.seed, device=args.device, auto_splits=args.auto_splits,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
