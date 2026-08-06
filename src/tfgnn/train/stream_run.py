"""Train from the stream, page by page, without materializing the graph.

Example:

    python -m tfgnn.train.stream_run \
        --source remote \
        --cutoff-seq 38779423 \
        --start-after-seq 36779423 \
        --stop-after-seq 38779423 \
        --labels-as-of-seq 43798919 \
        --labels-as-of-ts-ms 1735689593000 \
        --arm fused \
        --seeds 0,1,2

PROTOCOL
--------
* Test metrics come from the best-validation checkpoint.
* Every seed runs the complete train, validation, and evaluation protocol.
* Degenerate constant baselines are recorded but are not used as competitors.
* Training labels are restricted to labels available by the training cutoff.
* Remote mode writes no transaction, relation, label, or node cache locally.

MEMORY
------
Resident cost is one remote page, the model memory table, and the bounded
neighbor buffers. It does not grow with the number of events.

Runtime is still linear in the number of events. Without a persistent cache,
each epoch and each seed must stream the selected window again from TigerGraph.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import numpy as np
import pyarrow.dataset as ds
import torch

from tfgnn.accel import (
    cugraph_capabilities,
    describe_device,
    pick_device,
)
from tfgnn.config import resolve
from tfgnn.contract import (
    MEMORY_NODE_TYPES,
    NODE_TYPES,
    model_feature_columns,
)
from tfgnn.data.load import Encoder
from tfgnn.data.splits import windowed_plan
from tfgnn.model.fused import FusedFraudModel, ModelConfig
from tfgnn.model.memory import MemoryLayout
from tfgnn.stream.batching import StreamBatcher
from tfgnn.stream.source import (
    CachedStreamSource,
    RemoteStreamSource,
    MaskedStreamSource,
    ReplayStreamSource,
    StreamSource,
    column_mask,
    bootstrap_remote,
)
from tfgnn.tigergraph.client import Client
from tfgnn.train import baselines, metrics
from tfgnn.train.loop import Trainer, TrainConfig, _bce
from tfgnn.train.run import ARMS


CATEGORICAL = (
    "currency",
    "entry_mode",
    "merchant_category_code",
)


def _entity_index(snapshot: Path) -> dict[str, dict[str, int]]:
    """Build a dense entity index for the optional cached compatibility path."""
    index: dict[str, dict[str, int]] = {}

    for node_type in MEMORY_NODE_TYPES:
        id_column = NODE_TYPES[node_type]

        table = ds.dataset(
            snapshot / "nodes" / node_type,
            format="parquet",
        ).to_table(columns=[id_column])

        ids = sorted(set(table.column(id_column).to_pylist()))

        index[node_type] = {
            str(external_id): dense_id for dense_id, external_id in enumerate(ids)
        }

        print(f"  {node_type}: {len(ids):,} entities")

    return index


def _fit_encoder(
    snapshot: Path,
    train_end_ts_ms: int,
    drop_columns: tuple[str, ...] = (),
) -> Encoder:
    """Fit the encoder for the optional cached compatibility path."""
    keep = [column for column in model_feature_columns() if column not in drop_columns]

    if drop_columns:
        print(f"  feature-ablation control: dropping {sorted(drop_columns)}")

    table = ds.dataset(
        snapshot / "transactions",
        format="parquet",
    ).to_table(columns=[*keep, "event_ts_ms"])

    timestamps = np.asarray(
        table.column("event_ts_ms").to_pylist(),
        dtype=np.int64,
    )

    train_mask = timestamps < train_end_ts_ms

    if not train_mask.any():
        train_mask = np.ones_like(
            timestamps,
            dtype=bool,
        )

    categorical = tuple(column for column in keep if column in CATEGORICAL)

    numeric = tuple(column for column in keep if column not in CATEGORICAL)

    return Encoder.fit(
        table,
        categorical,
        numeric,
        train_mask,
    )


def _split_of(ts_ms: int, plan) -> str:
    """Return the temporal split containing one timestamp."""
    for window in plan.windows():
        if window.start_ts_ms <= ts_ms < window.end_ts_ms:
            return window.name

    raise RuntimeError(f"timestamp {ts_ms} falls outside every configured split")


def _step(
    trainer: Trainer,
    model: FusedFraudModel,
    batcher: StreamBatcher,
    batch,
    split: str,
    eval_only: bool,
    collect: bool,
    training_labels_as_of_ts_ms: int,
    labels_pre_filtered: bool,
):
    """Process one batch while preserving read-before-write ordering."""
    training = split in {"warmup", "train"} and not eval_only

    model.train(training)

    trainer.guard.check(
        batch.event_seq,
        batch.t_ms,
    )

    with torch.set_grad_enabled(training):
        logits = model(batch)

        # A label returned under the later evaluation clock must not enter
        # training merely because the label exists by evaluation time -- BUT
        # only when the fit clock is a real instant outside the window. On a
        # windowed export it is an in-window row quantile and every
        # `label_available_ts_ms` is 30-120 days past the window's end, so the
        # comparison admits nothing and training becomes a silent no-op. See
        # SplitPlan.labels_pre_filtered for the measurement.
        training_label_known = batch.y_known & (batch.label_available_ts_ms > 0)
        if not labels_pre_filtered:
            training_label_known &= (
                batch.label_available_ts_ms <= training_labels_as_of_ts_ms
            )

        if split == "warmup" or eval_only:
            loss = logits.sum() * 0.0
        else:
            loss = _bce(
                logits,
                batch.y,
                training_label_known,
                trainer.config.pos_weight,
            )

    if training and split != "warmup":
        trainer.optimizer.zero_grad(set_to_none=True)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            trainer.config.grad_clip,
        )

        trainer.optimizer.step()

    # The transaction is scored before its effects become visible.
    model.commit(batch)
    batcher.commit(batch)
    model.detach_memory()

    supervised = int(training_label_known.sum()) if training and split != "warmup" else 0

    if not collect:
        return None, supervised

    return (
        torch.sigmoid(logits.detach()).cpu().numpy(),
        batch.y.detach().cpu().numpy(),
    ), supervised


def _epoch_pass(
    trainer: Trainer,
    model: FusedFraudModel,
    batcher: StreamBatcher,
    source: StreamSource,
    plan,
    batch_size: int,
    eval_only: bool,
    collect_splits: tuple[str, ...],
    grab_test_context: bool = False,
    epoch: int = 0,
    seed: int = 0,
    reset_state: bool = True,
):
    """Perform one ordered pass over the selected remote or cached stream.

    `reset_state=True` clears the memory table and the neighbor ring buffers
    first. That is correct for BOTH training and offline evaluation: the
    evaluation pass replays the whole window against the frozen best
    checkpoint, so it rebuilds exactly the state the model would have had, and
    starting from a warm table would score the test window against memory that
    a live system could not have held at that instant.

    `reset_state=False` exists for the serving direction -- resume from a
    checkpoint and continue -- and requires BOTH the model state_dict and
    `StreamBatcher.load_state_dict`. Restoring one without the other is the
    trap: memory would be warm and every neighborhood empty.
    """
    if reset_state:
        model.reset_memory()
        batcher.reset()
    trainer.guard.reset()
    # Re-cut the chunk boundaries for this epoch (TGL Algorithm 2). The
    # evaluation pass keeps the fixed grid so a reported number is not a
    # function of which boundaries happened to be drawn.
    batcher.reschedule(
        epoch=None if eval_only else epoch, seed=seed, batch_size=batch_size
    )

    split_names = (
        "warmup",
        "train",
        "validation",
        "test",
    )

    seen = {name: 0 for name in split_names}

    supervised_rows = 0

    scores: dict[str, list[np.ndarray]] = {name: [] for name in split_names}

    labels: dict[str, list[np.ndarray]] = {name: [] for name in split_names}

    # Baselines need the full chronological history. The test mask is applied
    # after constructing that history.
    context: dict[str, list[np.ndarray]] = {
        "card": [],
        "device": [],
        "ts": [],
        "avail": [],
        "y": [],
        "is_test": [],
    }

    for page in source.pages():
        for batch in batcher.batches(
            page,
            batch_size,
        ):
            split = _split_of(
                int(batch.t_ms[0]),
                plan,
            )

            output, supervised = _step(
                trainer=trainer,
                model=model,
                batcher=batcher,
                batch=batch,
                split=split,
                eval_only=eval_only,
                collect=split in collect_splits,
                training_labels_as_of_ts_ms=(plan.training_labels_as_of_ts_ms),
                labels_pre_filtered=plan.labels_pre_filtered,
            )

            supervised_rows += supervised

            seen[split] += batch.size()

            if output is not None:
                batch_scores, batch_labels = output

                scores[split].append(batch_scores)
                labels[split].append(batch_labels)

            if grab_test_context:
                context["card"].append(batch.endpoints["Card"].cpu().numpy())
                context["device"].append(batch.endpoints["Device"].cpu().numpy())
                context["ts"].append(batch.t_ms.cpu().numpy())
                context["avail"].append(batch.label_available_ts_ms.cpu().numpy())
                context["y"].append(batch.y.cpu().numpy())
                context["is_test"].append(
                    np.full(
                        batch.size(),
                        split == "test",
                        dtype=bool,
                    )
                )

    if not eval_only and seen["train"] and supervised_rows == 0:
        raise RuntimeError(
            f"the training window held {seen['train']:,} rows and NONE carried a "
            "usable label, so every gradient was exactly zero and the pass "
            "trained nothing. _bce returns a zero-gradient constant on an empty "
            "mask, so this fails silently rather than raising -- which is why it "
            "is checked here. Usual cause: a label as-of clock that no row can "
            "satisfy (see SplitPlan.labels_pre_filtered), or a labels page that "
            "returned nothing for this window."
        )

    return seen, scores, labels, context


def _dropped_width(encoder: Encoder, drop: tuple[str, ...]) -> list[str]:
    """Output columns a control removes. Empty when nothing is dropped."""
    if not drop:
        return []
    names = encoder.output_columns()
    return [
        n
        for n in names
        if any(n == d or n.startswith(f"{d}_") or n.startswith(f"{d}=") for d in drop)
    ]


def _train_one_seed(
    seed: int,
    args: argparse.Namespace,
    snapshot: Path | None,
    out: Path,
    index: dict[str, dict[str, int]],
    plan,
    encoder: Encoder,
    make_source,
    tag: str = "",
    dropped_columns: tuple[str, ...] = (),
) -> dict:
    """Run the complete protocol for one random seed."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    counts = {node_type: len(index[node_type]) for node_type in MEMORY_NODE_TYPES}

    layout = MemoryLayout.build(counts)
    raw_dim = encoder.width() - len(_dropped_width(encoder, dropped_columns))

    model_config = ModelConfig(
        memory_dim=args.memory_dim,
        hidden_dim=args.hidden_dim,
        layers=args.layers,
        **ARMS[args.arm],
    )

    model = FusedFraudModel(
        model_config,
        counts,
        raw_dim=raw_dim,
    ).to(args.device)

    batcher = StreamBatcher(
        layout=layout,
        fanout=args.fanout,
        slots=args.slots,
        hops=args.hops,
        fanout2=args.fanout2,
        device=torch.device(args.device),
    )

    trainer = Trainer(
        model,
        TrainConfig(
            lr=args.lr,
            pos_weight=args.pos_weight,
            device=args.device,
        ),
    )

    checkpoint = out / f"{tag or args.arm}.s{seed}.pt"

    parameter_count = sum(parameter.numel() for parameter in model.parameters())

    print(
        f"\n[seed {seed}] "
        f"arm={args.arm} "
        f"hops={args.hops} "
        f"layers={args.layers} "
        f"raw_dim={raw_dim} "
        f"params={parameter_count:,}"
    )

    best_val = -1.0
    best_epoch = 0
    epochs_run = 0

    history: list[dict] = []
    stopped_early = False

    for epoch in range(
        1,
        args.max_epochs + 1,
    ):
        started = time.time()

        _, epoch_scores, epoch_labels, _ = _epoch_pass(
            trainer=trainer,
            model=model,
            batcher=batcher,
            source=make_source(),
            plan=plan,
            batch_size=args.batch_size,
            eval_only=False,
            collect_splits=("validation",),
            epoch=epoch,
            seed=seed,
        )

        epochs_run = epoch
        validation_aucpr: float | None = None

        if epoch_scores["validation"]:
            validation_aucpr = metrics.aucpr(
                np.concatenate(epoch_labels["validation"]),
                np.concatenate(epoch_scores["validation"]),
            )

        displayed_aucpr = (
            validation_aucpr if validation_aucpr is not None else float("nan")
        )

        seconds = time.time() - started
        # Recorded so `make report` can draw the learning curve. Without it the
        # only trace of training dynamics is stdout, which no artifact keeps.
        history.append(
            {
                "epoch": epoch,
                "validation_aucpr": validation_aucpr,
                "seconds": round(seconds, 1),
            }
        )

        print(
            f"  epoch {epoch:>2}  "
            f"val AUC-PR {displayed_aucpr:.4f}  "
            f"[{seconds:.0f}s]",
            flush=True,
        )

        if validation_aucpr is not None and validation_aucpr > best_val:
            best_val = validation_aucpr
            best_epoch = epoch

            torch.save(
                model.state_dict(),
                checkpoint,
            )

        elif best_epoch > 0 and epoch - best_epoch >= args.patience:
            print(f"  early stop: no validation improvement in {args.patience} epochs")
            stopped_early = True
            break

    # --max-epochs is a CEILING, not the stopping rule -- `--patience` is. But a
    # run that hits the ceiling was still improving when it was cut off, and
    # that is invisible unless it is said. artifacts/tuned ran 17 of 20 with
    # best at 13, i.e. three epochs short of binding, so this is not
    # hypothetical on this data.
    if not stopped_early:
        print(
            f"  NOTE: stopped at the --max-epochs ceiling ({args.max_epochs}), "
            f"not by early stopping. Best epoch was {best_epoch}"
            + (
                "; validation was still improving, so raise --max-epochs and "
                "rerun before treating this as converged."
                if best_epoch == epochs_run
                else f", {epochs_run - best_epoch} epoch(s) before the ceiling, "
                "so more budget would probably not have helped."
            )
        )

    if best_epoch == 0 or not checkpoint.is_file():
        raise RuntimeError(
            "training produced no valid validation checkpoint. "
            "Check the remote sequence window, split geometry, "
            "and mature-label availability."
        )

    print(f"  eval pass from best checkpoint (epoch {best_epoch}, val {best_val:.4f})")

    model.load_state_dict(
        torch.load(
            checkpoint,
            map_location=args.device,
            weights_only=True,
        )
    )

    _, evaluation_scores, evaluation_labels, context = _epoch_pass(
        trainer=trainer,
        model=model,
        batcher=batcher,
        source=make_source(),
        plan=plan,
        batch_size=args.batch_size,
        eval_only=True,
        collect_splits=(
            "validation",
            "test",
        ),
        grab_test_context=True,
    )

    remote_window = None

    if args.source == "remote":
        remote_window = {
            "cutoff_seq": args.cutoff_seq,
            "start_after_seq": args.start_after_seq,
            "stop_after_seq": args.stop_after_seq,
            "labels_as_of_seq": args.labels_as_of_seq,
            "labels_as_of_ts_ms": args.labels_as_of_ts_ms,
        }

    payload: dict = {
        "seed": seed,
        "arm": args.arm,
        #: Per-epoch validation, for the learning curve in `make report`.
        "history": history,
        "config": {
            **asdict(model_config),
            "hops": args.hops,
            "fanout": args.fanout,
            "fanout2": args.fanout2,
            "slots": args.slots,
            "batch_size": args.batch_size,
            "page_size": args.page_size,
            "lr": args.lr,
            "pos_weight": args.pos_weight,
            "max_epochs": args.max_epochs,
            "patience": args.patience,
            "epochs_run": epochs_run,
            "best_epoch": best_epoch,
            "device": args.device,
            "source": args.source,
            "snapshot": (str(snapshot) if snapshot is not None else None),
            "remote_window": remote_window,
            "split_windows": {
                window.name: {
                    "start_ts_ms": window.start_ts_ms,
                    "end_ts_ms": window.end_ts_ms,
                }
                for window in plan.windows()
            },
            "training_labels_as_of_ts_ms": (plan.training_labels_as_of_ts_ms),
            "evaluation_labels_as_of_ts_ms": (plan.evaluation_labels_as_of_ts_ms),
            "encoder_features": raw_dim,
            "dropped_columns": list(dropped_columns),
            "encoder_dropped": list(encoder.dropped),
        },
        "manifest": {
            **trainer.manifest(),
            "device": describe_device(torch.device(args.device)),
            **cugraph_capabilities().manifest(),
        },
        "baselines": {},
        "degenerate_baselines": [],
    }

    if evaluation_scores["validation"]:
        payload["validation"] = metrics.report(
            np.concatenate(evaluation_labels["validation"]),
            np.concatenate(evaluation_scores["validation"]),
            resamples=200,
        )

    if evaluation_scores["test"]:
        y = np.concatenate(evaluation_labels["test"])
        model_scores = np.concatenate(evaluation_scores["test"])

        payload["test"] = metrics.report(
            y,
            model_scores,
            resamples=400,
        )

        test_mask = np.concatenate(context["is_test"])

        baseline_stream = baselines.Stream(
            entity=np.concatenate(context["card"]),
            ts_ms=np.concatenate(context["ts"]),
            label=np.concatenate(context["y"]).astype(bool),
            label_available_ts_ms=np.concatenate(context["avail"]),
            n_entities=layout.total,
            shared=np.concatenate(context["device"]),
            counterpart=np.concatenate(context["card"]),
            n_shared=layout.total,
        )

        best_null_aucpr = -1.0
        best_null_name = ""
        best_null_scores: np.ndarray | None = None

        for name, complete_null_scores in baselines.all_baselines(
            baseline_stream
        ).items():
            null_scores = complete_null_scores[test_mask]

            null_report = metrics.report(
                y,
                null_scores,
                resamples=200,
            )

            payload["baselines"][name] = null_report

            if baselines.is_degenerate(null_scores):
                payload["degenerate_baselines"].append(name)
                continue

            if null_report["aucpr"] > best_null_aucpr:
                best_null_aucpr = null_report["aucpr"]
                best_null_name = name
                best_null_scores = null_scores

        if best_null_scores is not None:
            delta = metrics.paired_delta(
                y,
                best_null_scores,
                model_scores,
                resamples=400,
            )

            payload["delta_vs_best_nondegenerate_null"] = {
                "baseline": best_null_name,
                **delta,
            }

            result_word = "BEATS" if delta["lower"] > 0 else "does NOT beat"

            print(
                f"  test AUC-PR "
                f"{payload['test']['aucpr']:.4f} "
                f"vs {best_null_name} "
                f"{best_null_aucpr:.4f}  "
                f"delta "
                f"[{delta['lower']:+.4f}, "
                f"{delta['upper']:+.4f}]  "
                f"-> {result_word} the null"
            )

        if payload["degenerate_baselines"]:
            print(
                "  degenerate constant nulls, "
                "excluded from the comparison: "
                f"{payload['degenerate_baselines']}"
            )

    return payload


def _validate_remote_arguments(
    args: argparse.Namespace,
) -> None:
    required = {
        "--cutoff-seq": args.cutoff_seq,
        "--labels-as-of-seq": args.labels_as_of_seq,
        "--labels-as-of-ts-ms": (args.labels_as_of_ts_ms),
    }

    missing = [flag for flag, value in required.items() if value is None]

    if missing:
        raise SystemExit(
            "--source remote is missing required argument(s): " + ", ".join(missing)
        )

    if args.start_after_seq < 0:
        raise SystemExit("--start-after-seq cannot be negative")

    effective_stop = (
        args.cutoff_seq
        if args.stop_after_seq is None
        else min(
            args.cutoff_seq,
            args.stop_after_seq,
        )
    )

    if effective_stop <= args.start_after_seq:
        raise SystemExit(
            "the effective stop sequence must be greater than --start-after-seq"
        )


def run(args: argparse.Namespace) -> dict:
    """Prepare the selected source and run all requested seeds."""
    out = resolve(args.out)
    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    dropped_columns = tuple(
        column.strip() for column in args.drop_columns.split(",") if column.strip()
    )

    snapshot: Path | None = None

    if args.source == "cached":
        snapshot = resolve(args.snapshot)

        if not snapshot.is_dir():
            raise SystemExit(f"cached source does not exist: {snapshot}")

        print("entity index (O(entities), not O(events)):")

        index = _entity_index(snapshot)

        timestamp_table = ds.dataset(
            snapshot / "transactions",
            format="parquet",
        ).to_table(columns=["event_ts_ms"])

        timestamps = np.sort(
            np.asarray(
                timestamp_table.column("event_ts_ms").to_pylist(),
                dtype=np.int64,
            )
        )

        plan = windowed_plan(timestamps)

        encoder = _fit_encoder(
            snapshot,
            plan.train.end_ts_ms,
            drop_columns=dropped_columns,
        )

        def make_source() -> StreamSource:
            assert snapshot is not None

            return CachedStreamSource(
                snapshot=snapshot,
                encoder=encoder,
                index=index,
                page_size=args.page_size,
            )

    else:
        _validate_remote_arguments(args)

        client = Client()

        bootstrap_started = time.monotonic()
        bootstrap = bootstrap_remote(
            client,
            cutoff_seq=args.cutoff_seq,
            start_after_seq=args.start_after_seq,
            stop_after_seq=args.stop_after_seq,
            page_size=args.page_size,
            drop_columns=dropped_columns,
            quantile_sample_size=(args.quantile_sample_size),
        )
        bootstrap_seconds = time.monotonic() - bootstrap_started

        index = bootstrap.index
        plan = bootstrap.plan
        encoder = bootstrap.encoder

        # WITHOUT A CACHE, EVERY EPOCH RE-PAGES THE WHOLE WINDOW.
        #
        # That is the price of writing nothing locally, and it is large enough
        # that it must be stated before the first epoch rather than discovered
        # eight hours in. The bootstrap pass just measured the real rate on this
        # instance, so the estimate below is measured rather than assumed.
        seed_count = len([v for v in args.seeds.split(",") if v.strip()])
        pages_per_pass = -(-bootstrap.rows // args.page_size)
        passes = seed_count * (args.max_epochs + 1)
        # The bootstrap walks 2 queries per page; a training pass walks 3.
        pass_seconds = bootstrap_seconds * 1.5
        print(
            f"\nremote budget (no cache -- every pass re-reads the window):\n"
            f"  bootstrap        {bootstrap_seconds / 60:.1f} min for "
            f"{bootstrap.rows:,} rows over {pages_per_pass:,} pages\n"
            f"  per training pass ~{pass_seconds / 60:.1f} min, "
            f"{pages_per_pass * 3:,} REST calls\n"
            f"  {passes} passes ({seed_count} seed(s) x {args.max_epochs} epochs "
            f"+ 1 eval each) -> ~{passes * pass_seconds / 3600:.1f} hours worst case\n"
            f"  early stopping (--patience {args.patience}) usually cuts this."
        )
        if args.max_replay_rows >= bootstrap.rows:
            print(
                "  ...but --max-replay-rows covers this window, so only the "
                "FIRST pass hits the API; the rest replay from RAM."
            )

        remote_source = None

        def make_source() -> StreamSource:
            # cache_dir is deliberately absent. No Parquet cache or snapshot is
            # created by remote training.
            nonlocal remote_source
            if remote_source is not None:
                return remote_source

            live = RemoteStreamSource(
                client=client,
                encoder=encoder,
                index=index,
                cutoff_seq=args.cutoff_seq,
                labels_as_of_seq=(args.labels_as_of_seq),
                labels_as_of_ts_ms=(args.labels_as_of_ts_ms),
                start_after_seq=(args.start_after_seq),
                stop_after_seq=(args.stop_after_seq),
                page_size=args.page_size,
                cache_dir=None,
            )
            if args.max_replay_rows < 1:
                # Explicitly opted out: re-page every epoch, hold nothing.
                return live
            remote_source = ReplayStreamSource(
                inner=live,
                max_rows=args.max_replay_rows,
            )
            return remote_source

    print("\nWINDOWED split plan:\n" + plan.describe())

    seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]

    if not seeds:
        raise SystemExit("--seeds must contain at least one integer")

    def _run_config(
        source_factory, tag: str, drop: tuple[str, ...] = ()
    ) -> dict:
        runs = [
            _train_one_seed(
                seed=seed,
                args=args,
                snapshot=snapshot,
                out=out,
                index=index,
                plan=plan,
                encoder=encoder,
                make_source=source_factory,
                tag=tag,
                dropped_columns=drop,
            )
            for seed in seeds
        ]
        return {"arm": args.arm, "seeds": seeds, "runs": runs, "dropped_columns": list(drop)}

    result: dict = _run_config(make_source, f"{args.arm}_h{args.hops}l{args.layers}")
    per_seed = result["runs"]

    test_scores = [
        payload["test"]["aucpr"] for payload in per_seed if "test" in payload
    ]

    if test_scores:
        result["test_aucpr_mean"] = float(np.mean(test_scores))

        result["test_aucpr_sd"] = (
            float(
                np.std(
                    test_scores,
                    ddof=1,
                )
            )
            if len(test_scores) > 1
            else None
        )

        summary = f"\n{args.arm}: test AUC-PR {np.mean(test_scores):.4f}"

        if len(test_scores) > 1:
            summary += (
                f" +/- {np.std(test_scores, ddof=1):.4f} over {len(test_scores)} seeds"
            )
        else:
            summary += "  (SINGLE SEED -- no variance estimate; treat as provisional)"

        print(summary)

    tag = f"{args.arm}_h{args.hops}l{args.layers}"

    metrics_path = out / f"metrics_{tag}.json"

    metrics_path.write_text(
        json.dumps(
            result,
            indent=2,
            default=str,
        )
    )

    print(f"wrote {metrics_path}")

    # ---- ablation controls, on the SAME stream -------------------------
    #
    # Each control used to be a separate process, which re-paged the whole
    # window to re-fit an encoder differing only by a column it was about to
    # drop: ~3 hours of transport for ~22 seconds of compute. Column statistics
    # are fitted independently, so masking the encoded matrix is bit-identical
    # to refitting without that column (verified, max abs diff 0.0). One
    # bootstrap and one REST pass therefore serve every control.
    controls = tuple(c.strip() for c in args.controls.split(",") if c.strip())
    for column in controls:
        keep, kept_names = column_mask(encoder, (column,))
        removed = len(encoder.output_columns()) - len(kept_names)
        print(
            f"\ncontrol: dropping {column!r} "
            f"({removed} of {len(encoder.output_columns())} encoder columns) "
            "-- reusing the stream already in RAM"
        )

        def masked_factory(_keep=keep):
            return MaskedStreamSource(inner=make_source(), keep=_keep)

        control_tag = f"{args.arm}_h{args.hops}l{args.layers}_no_{column}"
        control = _run_config(masked_factory, control_tag, (column,))

        scores = [r["test"]["aucpr"] for r in control["runs"] if "test" in r]
        if scores:
            control["test_aucpr_mean"] = float(np.mean(scores))
            control["test_aucpr_sd"] = (
                float(np.std(scores, ddof=1)) if len(scores) > 1 else None
            )
        control_path = out / f"metrics_{control_tag}.json"
        control_path.write_text(json.dumps(control, indent=2, default=str))

        base = result.get("test_aucpr_mean")
        got = control.get("test_aucpr_mean")
        if base and got:
            verdict = (
                "COLLAPSED -- the score rode on this column, which is the "
                "control passing"
                if got < base * 0.6
                else "HELD UP -- something else carries the signal; find it "
                "before quoting the headline"
            )
            print(
                f"  control without {column}: {got:.4f} vs {base:.4f} "
                f"({got / base:.0%} of headline) -> {verdict}"
            )
        print(f"wrote {control_path}")
        result.setdefault("controls", {})[column] = got

    return result


def main(
    argv: list[str] | None = None,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--source",
        choices=(
            "cached",
            "remote",
        ),
        default="remote",
        help=(
            "remote streams directly from TigerGraph; "
            "cached is retained only for explicit compatibility runs"
        ),
    )

    parser.add_argument(
        "--snapshot",
        default="data/snapshot",
        help=("used only when --source cached"),
    )

    parser.add_argument(
        "--out",
        default="artifacts/stream",
    )

    parser.add_argument(
        "--arm",
        default="fused",
        choices=sorted(ARMS),
    )

    parser.add_argument(
        "--seeds",
        default="0",
        help="comma-separated integers, for example 0,1,2",
    )

    parser.add_argument(
        "--max-epochs",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=4,
        help=("stop when validation AUC-PR has not improved for this many epochs"),
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=4096,
    )

    parser.add_argument(
        "--page-size",
        type=int,
        default=10_000,
    )

    parser.add_argument(
        "--memory-dim",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--layers",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--hops",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--fanout",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--fanout2",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--slots",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
    )

    parser.add_argument(
        "--pos-weight",
        type=float,
        default=50.0,
    )

    parser.add_argument(
        "--device",
        default="auto",
        help=("auto selects CUDA when available and CPU otherwise"),
    )

    parser.add_argument(
        "--cutoff-seq",
        type=int,
    )

    parser.add_argument(
        "--start-after-seq",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--stop-after-seq",
        type=int,
    )

    parser.add_argument(
        "--labels-as-of-seq",
        type=int,
    )

    parser.add_argument(
        "--labels-as-of-ts-ms",
        type=int,
    )

    parser.add_argument(
        "--quantile-sample-size",
        type=int,
        default=250_000,
        help=(
            "bounded number of training rows retained in memory "
            "for the amount quantile encoding"
        ),
    )

    parser.add_argument(
        "--max-replay-rows",
        type=int,
        default=4_000_000,
        help=(
            "hold this many encoded events in RAM after the first pass so "
            "later epochs make no REST calls; nothing is written to disk. "
            "0 disables it and re-pages the window every epoch."
        ),
    )

    parser.add_argument(
        "--controls",
        default="",
        help=(
            "comma-separated feature columns; each is additionally run as an "
            "ablation control on the SAME stream, so it costs one extra pass "
            "over RAM rather than a second bootstrap. e.g. --controls amount"
        ),
    )

    parser.add_argument(
        "--drop-columns",
        default="",
        help=("comma-separated model feature columns to exclude, for example amount"),
    )

    args = parser.parse_args(argv)

    args.device = str(pick_device(args.device))

    if args.layers >= 2 and args.hops < 2:
        parser.error(
            "--layers >= 2 requires --hops 2; otherwise the "
            "additional layers receive no hop-2 messages"
        )

    if args.page_size < 1:
        parser.error("--page-size must be at least 1")

    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")

    if args.max_epochs < 1:
        parser.error("--max-epochs must be at least 1")

    if args.patience < 1:
        parser.error("--patience must be at least 1")

    if args.quantile_sample_size < 1:
        parser.error("--quantile-sample-size must be at least 1")

    run(args)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
