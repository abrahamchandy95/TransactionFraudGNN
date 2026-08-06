"""Train from the stream, page by page, without materialising the graph.

    python -m tfgnn.train.stream_run --source cached --snapshot data/snapshot \
        --arm fused --seeds 0,1,2 --max-epochs 20 --patience 4
    python -m tfgnn.train.stream_run --source cached --hops 2 --layers 2

PROTOCOL, POST-AUDIT
--------------------
Three findings from the result audit are structural here, not options:

* **Test comes from the best-validation checkpoint**, evaluated in a separate
  replay pass. The previous runner selected `best` from the max over epochs but
  reported test from the *final* epoch -- two different models in one artifact.
* **Seed replicates are first-class.** `--seeds 0,1,2` runs the full protocol
  per seed and reports mean +/- sd. A single-seed number is a point estimate of
  a distribution whose width we measured to be non-trivial (the 3-epoch
  ablation ladder was non-monotone), so no cross-arm claim rests on one seed.
* **A degenerate baseline is never reported as a control.** Fraud confirms at
  30 days; on a test window shorter than that, the label-based nulls return a
  constant and their "margin" is arithmetically `model - prevalence`. They are
  still computed -- their degeneracy is itself a property of the window worth
  recording -- but the delta is taken against the best NON-degenerate null,
  normally the label-free device fan-out counter (0.3083 on the 2M window).

WHAT IS BOUNDED, AND WHAT IS NOT
---------------------------------
Resident cost is one page + the memory table + the neighbour buffers, none of
which grows with the stream. What is not bounded is time: a TGN visits every
event in order, so an epoch is linear in stream length. That is a property of
the model, not the transport.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
import pyarrow.dataset as ds
import torch

from tfgnn.config import resolve
from tfgnn.contract import MEMORY_NODE_TYPES, NODE_TYPES, model_feature_columns
from tfgnn.data.load import Encoder
from tfgnn.data.splits import windowed_plan
from tfgnn.model.fused import FusedFraudModel, ModelConfig
from tfgnn.model.memory import MemoryLayout
from tfgnn.stream.batching import StreamBatcher
from tfgnn.stream.source import CachedStreamSource, RemoteStreamSource, StreamSource
from tfgnn.tigergraph.client import Client
from tfgnn.train import baselines, metrics
from tfgnn.train.loop import Trainer, TrainConfig, _bce
from tfgnn.accel import cugraph_capabilities, describe_device, pick_device
from tfgnn.train.run import ARMS

CATEGORICAL = ("currency", "entry_mode", "merchant_category_code")


def _entity_index(snapshot: Path) -> dict[str, dict[str, int]]:
    """External id -> dense index, per memory node type. O(entities), not O(events)."""
    index: dict[str, dict[str, int]] = {}
    for node_type in MEMORY_NODE_TYPES:
        col = NODE_TYPES[node_type]
        table = ds.dataset(snapshot / "nodes" / node_type, format="parquet").to_table(
            columns=[col])
        ids = sorted(set(table.column(col).to_pylist()))
        index[node_type] = {k: i for i, k in enumerate(ids)}
        print(f"  {node_type}: {len(ids):,} entities")
    return index


def _fit_encoder(snapshot: Path, train_end_ts_ms: int,
                 drop_columns: tuple[str, ...] = ()) -> Encoder:
    """Fit feature statistics on the TRAIN window only.

    Fitting on the whole stream is the quietest leak in a temporal pipeline: a
    category that only appears in the test period would get its own column, and
    a mean over the test period encodes the future into every row.
    """
    keep = [c for c in model_feature_columns() if c not in drop_columns]
    if drop_columns:
        print(f"  feature-ablation control: dropping {sorted(drop_columns)}")
    table = ds.dataset(snapshot / "transactions", format="parquet").to_table(
        columns=[*keep, "event_ts_ms"])
    ts = np.asarray(table.column("event_ts_ms").to_pylist(), dtype=np.int64)
    mask = ts < train_end_ts_ms
    if not mask.any():
        mask = np.ones_like(ts, dtype=bool)
    categorical = tuple(c for c in keep if c in CATEGORICAL)
    numeric = tuple(c for c in keep if c not in CATEGORICAL)
    return Encoder.fit(table, categorical, numeric, mask)


def _split_of(ts_ms: int, plan) -> str:
    for w in plan.windows():
        if w.start_ts_ms <= ts_ms < w.end_ts_ms:
            return w.name
    return "test"


def _step(trainer: Trainer, model, batcher, batch, split: str,
          eval_only: bool, collect: bool):
    """One batch through the loop, honouring read-before-write.

    `eval_only` disables every parameter update while keeping the memory and
    neighbour writes -- the replay that rebuilds state for the frozen model.
    """
    training = (split in {"warmup", "train"}) and not eval_only
    model.train(training)
    trainer.guard.check(batch.event_seq, batch.t_ms)

    with torch.set_grad_enabled(training):
        logits = model(batch)
        loss = (logits.sum() * 0.0 if split == "warmup" or eval_only
                else _bce(logits, batch.y, batch.y_known, trainer.config.pos_weight))
    if training and split != "warmup":
        trainer.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), trainer.config.grad_clip)
        trainer.optimizer.step()

    model.commit(batch)
    batcher.commit(batch)
    model.detach_memory()

    if collect:
        return (torch.sigmoid(logits.detach()).cpu().numpy(),
                batch.y.detach().cpu().numpy())
    return None


def _epoch_pass(trainer, model, batcher, source: StreamSource, plan, batch_size: int,
                eval_only: bool, collect_splits: tuple[str, ...],
                grab_test_context: bool = False):
    """One ordered pass over the whole stream."""
    model.reset_memory()
    batcher.reset()
    trainer.guard.reset()

    seen = {k: 0 for k in ("warmup", "train", "validation", "test")}
    scores = {k: [] for k in seen}
    labels = {k: [] for k in seen}
    # Baseline context covers EVERY split, not just test. A counter scored from
    # test-window history alone starts its counts at zero at test start and
    # understates the null (measured: device_fanout 0.0921 test-only vs 0.3083
    # with full history) -- which flatters the model. The test mask picks the
    # scored rows out of the full-history stream afterwards.
    ctx = {"card": [], "device": [], "ts": [], "avail": [], "y": [], "is_test": []}

    for page in source.pages():
        for batch in batcher.batches(page, batch_size):
            split = _split_of(int(batch.t_ms[0]), plan)
            out = _step(trainer, model, batcher, batch, split, eval_only,
                        collect=split in collect_splits)
            seen[split] += batch.size()
            if out is not None:
                scores[split].append(out[0])
                labels[split].append(out[1])
            if grab_test_context:
                ctx["card"].append(batch.endpoints["Card"].cpu().numpy())
                ctx["device"].append(batch.endpoints["Device"].cpu().numpy())
                ctx["ts"].append(batch.t_ms.cpu().numpy())
                ctx["avail"].append(batch.label_available_ts_ms.cpu().numpy())
                ctx["y"].append(batch.y.cpu().numpy())
                ctx["is_test"].append(
                    np.full(batch.size(), split == "test", dtype=bool))
    return seen, scores, labels, ctx


def _train_one_seed(seed: int, args, snapshot: Path, out: Path, index, plan,
                    encoder: Encoder, make_source) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)

    counts = {t: len(index[t]) for t in MEMORY_NODE_TYPES}
    layout = MemoryLayout.build(counts)
    raw_dim = encoder.width()

    cfg = ModelConfig(memory_dim=args.memory_dim, hidden_dim=args.hidden_dim,
                      layers=args.layers, **ARMS[args.arm])
    model = FusedFraudModel(cfg, counts, raw_dim=raw_dim).to(args.device)
    batcher = StreamBatcher(layout=layout, fanout=args.fanout, slots=args.slots,
                            hops=args.hops, fanout2=args.fanout2,
                            device=torch.device(args.device))
    trainer = Trainer(model, TrainConfig(lr=args.lr, pos_weight=args.pos_weight,
                                         device=args.device))
    ckpt = out / f"{args.arm}.s{seed}.pt"

    print(f"\n[seed {seed}] arm={args.arm} hops={args.hops} layers={args.layers} "
          f"raw_dim={raw_dim} params={sum(p.numel() for p in model.parameters()):,}")

    best_val, best_epoch, epochs_run = -1.0, 0, 0
    for epoch in range(1, args.max_epochs + 1):
        started = time.time()
        _, scores, labels, _ = _epoch_pass(
            trainer, model, batcher, make_source(), plan, args.batch_size,
            eval_only=False, collect_splits=("validation",))
        epochs_run = epoch
        val = None
        if scores["validation"]:
            val = metrics.aucpr(np.concatenate(labels["validation"]),
                                np.concatenate(scores["validation"]))
        print(f"  epoch {epoch:>2}  val AUC-PR {val if val is not None else float('nan'):.4f}"
              f"  [{time.time()-started:.0f}s]", flush=True)
        if val is not None and val > best_val:
            best_val, best_epoch = val, epoch
            torch.save(model.state_dict(), ckpt)
        elif epoch - best_epoch >= args.patience:
            print(f"  early stop: no val improvement in {args.patience} epochs")
            break

    # -- the evaluation pass: FROZEN best checkpoint, fresh state replay -----
    print(f"  eval pass from best checkpoint (epoch {best_epoch}, val {best_val:.4f})")
    model.load_state_dict(torch.load(ckpt))
    _, scores, labels, ctx = _epoch_pass(
        trainer, model, batcher, make_source(), plan, args.batch_size,
        eval_only=True, collect_splits=("validation", "test"), grab_test_context=True)

    payload: dict = {
        "seed": seed,
        "arm": args.arm,
        "config": {
            **asdict(cfg),
            "hops": args.hops, "fanout": args.fanout, "fanout2": args.fanout2,
            "slots": args.slots, "batch_size": args.batch_size,
            "page_size": args.page_size, "lr": args.lr,
            "pos_weight": args.pos_weight, "max_epochs": args.max_epochs,
            "patience": args.patience, "epochs_run": epochs_run,
            "best_epoch": best_epoch, "device": args.device,
            "source": args.source, "snapshot": str(snapshot),
            "encoder_features": raw_dim, "encoder_dropped": list(encoder.dropped),
        },
        "manifest": {
            **trainer.manifest(),
            "device": describe_device(torch.device(args.device)),
            **cugraph_capabilities().manifest(),
        },
        "baselines": {},
        "degenerate_baselines": [],
    }

    if scores["validation"]:
        payload["validation"] = metrics.report(
            np.concatenate(labels["validation"]), np.concatenate(scores["validation"]),
            resamples=200)
    if scores["test"]:
        y = np.concatenate(labels["test"])
        s = np.concatenate(scores["test"])
        payload["test"] = metrics.report(y, s, resamples=400)

        test_mask = np.concatenate(ctx["is_test"])
        st = baselines.Stream(
            entity=np.concatenate(ctx["card"]),
            ts_ms=np.concatenate(ctx["ts"]),
            label=np.concatenate(ctx["y"]).astype(bool),
            label_available_ts_ms=np.concatenate(ctx["avail"]),
            n_entities=layout.total,
            shared=np.concatenate(ctx["device"]),
            counterpart=np.concatenate(ctx["card"]),
            n_shared=layout.total,
        )
        best_null, best_null_name, best_null_scores = -1.0, "", None
        for name, sc_full in baselines.all_baselines(st).items():
            sc = sc_full[test_mask]
            r = metrics.report(y, sc, resamples=200)
            payload["baselines"][name] = r
            if baselines.is_degenerate(sc):
                payload["degenerate_baselines"].append(name)
                continue
            if r["aucpr"] > best_null:
                best_null, best_null_name, best_null_scores = r["aucpr"], name, sc
        if best_null_scores is not None:
            d = metrics.paired_delta(y, best_null_scores, s, resamples=400)
            payload["delta_vs_best_nondegenerate_null"] = {
                "baseline": best_null_name, **d}
            print(f"  test AUC-PR {payload['test']['aucpr']:.4f} vs {best_null_name} "
                  f"{best_null:.4f}  delta [{d['lower']:+.4f}, {d['upper']:+.4f}]"
                  f"  -> {'BEATS' if d['lower'] > 0 else 'does NOT beat'} the null")
        if payload["degenerate_baselines"]:
            print(f"  degenerate (constant) nulls, excluded from the delta: "
                  f"{payload['degenerate_baselines']}")
    return payload


def run(args) -> dict:
    snapshot = resolve(args.snapshot)
    out = resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("entity index (O(entities), not O(events)):")
    index = _entity_index(snapshot)

    tstab = ds.dataset(snapshot / "transactions", format="parquet").to_table(
        columns=["event_ts_ms"])
    ts_all = np.sort(np.asarray(tstab.column("event_ts_ms").to_pylist(), dtype=np.int64))
    plan = windowed_plan(ts_all)
    print("\nWINDOWED split plan:\n" + plan.describe())

    encoder = _fit_encoder(
        snapshot, plan.train.end_ts_ms,
        drop_columns=tuple(c for c in args.drop_columns.split(",") if c.strip()))

    def make_source() -> StreamSource:
        if args.source == "cached":
            return CachedStreamSource(snapshot=snapshot, encoder=encoder,
                                      index=index, page_size=args.page_size)
        remote_args = {
            "cutoff_seq": args.cutoff_seq,
            "labels_as_of_seq": args.labels_as_of_seq,
            "labels_as_of_ts_ms": args.labels_as_of_ts_ms,
        }
        if any(v is None for v in remote_args.values()):
            raise SystemExit("--source remote needs --cutoff-seq, --labels-as-of-seq, "
                             "--labels-as-of-ts-ms")
        return RemoteStreamSource(
            client=Client(), encoder=encoder, index=index,
            start_after_seq=args.start_after_seq, stop_after_seq=args.stop_after_seq,
            page_size=args.page_size,
            cache_dir=resolve(args.cache) if args.cache else None,
            **remote_args)

    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    per_seed = [
        _train_one_seed(seed, args, snapshot, out, index, plan, encoder, make_source)
        for seed in seeds
    ]

    result: dict = {"arm": args.arm, "seeds": seeds, "runs": per_seed}
    tests = [p["test"]["aucpr"] for p in per_seed if "test" in p]
    if tests:
        result["test_aucpr_mean"] = float(np.mean(tests))
        result["test_aucpr_sd"] = float(np.std(tests, ddof=1)) if len(tests) > 1 else None
        line = f"\n{args.arm}: test AUC-PR {np.mean(tests):.4f}"
        if len(tests) > 1:
            line += f" +/- {np.std(tests, ddof=1):.4f} over {len(tests)} seeds"
        else:
            line += "  (SINGLE SEED -- no variance estimate, treat as provisional)"
        print(line)

    tag = f"{args.arm}_h{args.hops}l{args.layers}"
    (out / f"metrics_{tag}.json").write_text(json.dumps(result, indent=2, default=str))
    print(f"wrote {out / f'metrics_{tag}.json'}")
    return result


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", choices=("cached", "remote"), default="cached")
    p.add_argument("--snapshot", default="data/snapshot")
    p.add_argument("--out", default="artifacts/stream")
    p.add_argument("--arm", default="fused", choices=sorted(ARMS))
    p.add_argument("--seeds", default="0", help="comma-separated, e.g. 0,1,2")
    p.add_argument("--max-epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=4,
                   help="stop when validation AUC-PR has not improved for this many epochs")
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--page-size", type=int, default=20_000)
    p.add_argument("--memory-dim", type=int, default=128)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--layers", type=int, default=1)
    p.add_argument("--hops", type=int, default=1)
    p.add_argument("--fanout", type=int, default=16)
    p.add_argument("--fanout2", type=int, default=8)
    p.add_argument("--slots", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--pos-weight", type=float, default=50.0)
    # CPU by default: MPS scatter-add is non-deterministic (a fixed seed does
    # not reproduce a run) and the memory loop measured 11.9x slower there. On
    # the CUDA box pass --device cuda.
    p.add_argument("--device", default="auto",
                   help="auto = cuda if present, else cpu. MPS must be asked "
                        "for explicitly (non-deterministic scatter-add).")
    p.add_argument("--cutoff-seq", type=int)
    p.add_argument("--start-after-seq", type=int, default=0)
    p.add_argument("--stop-after-seq", type=int)
    p.add_argument("--labels-as-of-seq", type=int)
    p.add_argument("--labels-as-of-ts-ms", type=int)
    p.add_argument("--cache", default=None)
    p.add_argument("--drop-columns", default="",
                   help="comma-separated feature columns to EXCLUDE, e.g. "
                        "'amount' -- the leak-vs-signature control: if the "
                        "score survives without the signature channel, "
                        "something else is carrying it and must be found")
    args = p.parse_args(argv)

    args.device = str(pick_device(args.device))
    if args.layers >= 2 and args.hops < 2:
        p.error("--layers >= 2 needs --hops 2: without hop-2 edges the extra "
                "layers see no incoming messages for intermediate nodes and "
                "silently degrade to self-transforms")

    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
