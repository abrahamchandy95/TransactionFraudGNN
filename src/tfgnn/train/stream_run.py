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
import os
from pathlib import Path
import pickle
import sys
import time
import traceback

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
    MEASURED,
    MEMORY_NODE_TYPES,
    NODE_TYPES,
    model_feature_columns,
)
from tfgnn.data.load import Encoder
from tfgnn.data.splits import MATURITY_MS, MS_PER_DAY, windowed_plan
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
from tfgnn.stream import bootstrap_cache
from tfgnn.stream.fast_bootstrap import fast_bootstrap
from tfgnn.stream.parallel_source import SAFE_READERS, ParallelRemoteStreamSource
from tfgnn.tigergraph.client import Client
from tfgnn.train import baselines, metrics
from tfgnn.train.loop import Trainer, TrainConfig, _bce, prior_logit
from tfgnn.train.tabular import TabularFit, fit_hgb
from tfgnn.train.run import ARMS


#: Streaming rate used ONLY to project the remote budget when no walking
#: bootstrap ran to measure it. MEASURED: the two-query bootstrap walk covers
#: ~465 rows/s on this instance (17.4M rows in ~10.4 h) and a training pass adds
#: a third query per page, so ~310 rows/s. A projection, never a measurement,
#: and labelled as such wherever it is printed.
PROJECTED_STREAM_ROWS_PER_S = 310.0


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
    training_as_of_ts_ms: int | None,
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

        # `y_known` is `label_available_ts_ms > 0` by construction
        # (batching.py), so the existence test is stated once.
        training_label_known = batch.label_available_ts_ms > 0

        if training_as_of_ts_ms is not None:
            # MATURITY-COMPLETE, not merely adjudicated-by-now. The weaker test
            # -- `label_available_ts_ms <= cutoff` on its own -- admits every
            # fraud (30-day delay) and no legitimate row (120-day delay) on any
            # training window between those two constants, producing an
            # all-positive supervised set and a model that predicts fraud
            # everywhere while the loss looks fine. Requiring the whole horizon
            # to have elapsed keeps the supervised subsample class-unbiased.
            # See SplitPlan.supervised_days.
            training_label_known &= (
                batch.t_ms + MATURITY_MS
            ) <= training_as_of_ts_ms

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

        # Clip, set the scheduled rate, apply -- one call, shared with
        # `loop.run_split`, so the two training paths cannot drift onto
        # different learning-rate schedules.
        trainer.step()

    # The transaction is scored before its effects become visible.
    model.commit(batch)
    batcher.commit(batch)
    model.detach_memory()

    labeled = training_label_known.sum()
    supervised = int(labeled) if training and split != "warmup" else 0

    # The loss and its denominator leave as DETACHED TENSORS, not floats. The
    # caller averages them once per epoch, so recording a loss curve costs one
    # host sync per epoch rather than one per batch -- the same reason
    # `Trainer.step` hands back grad_norm as a tensor.
    #
    # Validation batches reach here with `training=False`, so they compute a
    # loss under no_grad and never backprop (`training` is
    # `split in {warmup, train} and not eval_only`). That is what makes a
    # validation loss curve available at all, and it is also why `supervised`
    # stays 0 for them: it counts rows that produced GRADIENT, which is a
    # different question from rows that had a label.
    loss_out = loss.detach()
    if not collect:
        return None, supervised, loss_out, labeled

    return (
        torch.sigmoid(logits.detach()).cpu().numpy(),
        batch.y.detach().cpu().numpy(),
    ), supervised, loss_out, labeled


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
    training_as_of_ts_ms: int | None = None,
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

    #: seam -> rows on the wrong side of it, e.g. "train->validation".
    straddles: dict[str, int] = {}

    supervised_rows = 0

    #: Per-split loss, accumulated as tensors and averaged once at the end.
    #: WHY THE LOSS IS RECORDED AT ALL: checkpoint selection runs on validation
    #: AUC-PR, which is the right criterion (the loss is a pos_weight-reweighted
    #: surrogate dominated by the 99.9% negatives, and a model can lower it
    #: while ranking positives WORSE). But that left no way to tell an
    #: underfit run from an overfit one -- "validation AUC-PR still climbing at
    #: epoch 55" and "training loss flat for 20 epochs" call for opposite
    #: actions, and neither was observable. Recording both curves costs one
    #: host sync per epoch and settles it.
    loss_sum: dict[str, object] = {name: None for name in split_names}
    loss_rows: dict[str, object] = {name: None for name in split_names}

    scores: dict[str, list[np.ndarray]] = {name: [] for name in split_names}

    labels: dict[str, list[np.ndarray]] = {name: [] for name in split_names}

    # Baselines need the full chronological history. The test mask is applied
    # after constructing that history.
    # The presence masks are collected alongside the ids and never folded into
    # them: `card` doubles as `Stream.entity`, which the label-based scorers use
    # as a raw index, where a -1 wraps silently instead of raising.
    context: dict[str, list[np.ndarray]] = {
        "card": [],
        "card_present": [],
        "device": [],
        "device_present": [],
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
            # A batch is assigned to ONE split by its first row, so a batch
            # straddling a window edge is treated as belonging entirely to the
            # earlier split. At the train/validation seam that means the tail
            # rows -- genuinely validation rows -- contribute gradient, and at
            # the validation/test seam it means test rows are scored into the
            # validation vector. The effect is bounded by one batch per seam,
            # but it is silent, and "silent and small" is how a number stops
            # meaning what its name says.
            split = _split_of(
                int(batch.t_ms[0]),
                plan,
            )
            tail_split = _split_of(int(batch.t_ms[-1]), plan)
            if tail_split != split:
                straddles[f"{split}->{tail_split}"] = (
                    straddles.get(f"{split}->{tail_split}", 0) + int(batch.size())
                )

            output, supervised, batch_loss, batch_labeled = _step(
                trainer=trainer,
                model=model,
                batcher=batcher,
                batch=batch,
                split=split,
                eval_only=eval_only,
                collect=split in collect_splits,
                training_as_of_ts_ms=training_as_of_ts_ms,
            )

            supervised_rows += supervised

            # Accumulate as tensors; averaged once after the pass. Skipped for
            # warmup (loss is a hardcoded zero there) and for the evaluation
            # pass (same -- `eval_only` short-circuits `_bce`), because
            # recording those would put a meaningless 0.0 on the curve and
            # invite it to be read as a converged loss.
            if not eval_only and split != "warmup":
                weight = batch_labeled.to(batch_loss.dtype)
                weighted = batch_loss * weight
                loss_sum[split] = (
                    weighted if loss_sum[split] is None else loss_sum[split] + weighted
                )
                loss_rows[split] = (
                    weight if loss_rows[split] is None else loss_rows[split] + weight
                )

            seen[split] += batch.size()

            if output is not None:
                batch_scores, batch_labels = output

                scores[split].append(batch_scores)
                labels[split].append(batch_labels)

            if grab_test_context:
                context["card"].append(batch.endpoints["Card"].cpu().numpy())
                context["card_present"].append(
                    batch.endpoint_present["Card"].cpu().numpy()
                )
                context["device"].append(batch.endpoints["Device"].cpu().numpy())
                context["device_present"].append(
                    batch.endpoint_present["Device"].cpu().numpy()
                )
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

    # One sync per split per pass, not per batch.
    losses = {
        name: (
            float(loss_sum[name] / loss_rows[name])
            if loss_sum[name] is not None and float(loss_rows[name]) > 0
            else None
        )
        for name in split_names
    }

    return seen, scores, labels, context, straddles, losses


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
    tabular: TabularFit | None = None,
    shared: dict | None = None,
) -> dict:
    """Run the complete protocol for one random seed.

    `shared` is one dict per CONFIG, threaded through every seed of that
    config. The evaluation pass runs on the fixed batch grid, so everything
    derived from `context` alone -- the null baseline scores, their bootstrap
    reports, the informativeness classification, the best-null choice, and the
    tree's own report -- is bit-identical across seeds; only `model_scores`
    differs. Those products are computed on the first seed and reused, which
    removes ~5 minutes of pure recomputation per additional seed. Safe because
    `metrics.aucpr_interval` and `metrics.paired_delta` draw from LOCALLY
    seeded generators, never the np.random global stream that
    `np.random.seed(seed)` controls -- and the fingerprint assertion below
    turns "identical across seeds" from an argument into a checked invariant.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    training_as_of_ts_ms = plan.supervised_cutoff(args.supervision == "causal")

    counts = {node_type: len(index[node_type]) for node_type in MEMORY_NODE_TYPES}

    layout = MemoryLayout.build(counts)
    event_dim = encoder.width() - len(_dropped_width(encoder, dropped_columns))

    model_config = ModelConfig(
        memory_dim=args.memory_dim,
        hidden_dim=args.hidden_dim,
        layers=args.layers,
        # An ASSUMED base rate, not a measured one -- it is a hyperparameter
        # supplied before the stream is read, which is what keeps it causal.
        # 0 disables and restores PyTorch's default bias.
        prior_logit=(
            prior_logit(args.prior_prevalence, args.pos_weight)
            if args.prior_prevalence > 0
            else None
        ),
        **ARMS[args.arm],
    )

    model = FusedFraudModel(
        model_config,
        counts,
        event_dim=event_dim,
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
            grad_clip=args.grad_clip,
            weight_decay=args.weight_decay,
            lr_warmup_steps=args.lr_warmup_steps,
            lr_final_frac=args.lr_final_frac,
            lr_decay_epochs=args.lr_decay_epochs or args.max_epochs,
        ),
    )

    checkpoint = out / f"{tag or args.arm}.s{seed}.pt"

    parameter_count = sum(parameter.numel() for parameter in model.parameters())

    print(
        f"\n[seed {seed}] "
        f"arm={args.arm} "
        f"hops={args.hops} "
        f"layers={args.layers} "
        f"event_dim={event_dim} "
        f"params={parameter_count:,}"
    )

    # The schedule, stated. A cosine horizon shorter than the run anneals the
    # rate away before the model has converged; one much longer than the run is
    # a flat rate wearing a schedule's name. Neither is visible from the loss
    # curve alone, so both are printed.
    horizon = trainer.config.lr_decay_epochs
    print(
        f"  lr {args.lr:g}: warmup {trainer.config.lr_warmup_steps} steps, "
        f"cosine to {trainer.config.lr_final_frac:.0%} over {horizon} epochs"
        + (
            f"  [NOTE: horizon {horizon} exceeds the ceiling {args.max_epochs}; "
            "the rate will barely move]"
            if horizon > args.max_epochs
            else ""
        )
        + (
            f"  [NOTE: --patience {args.patience} will usually stop this run "
            f"well before epoch {horizon}, so most of the decay never happens; "
            "set --lr-decay-epochs to the length you expect]"
            if horizon >= args.max_epochs and args.max_epochs > 3 * args.patience
            else ""
        )
    )

    # SELECTION RUNS ON A SMOOTHED CURVE, NOT THE RAW ONE
    # ---------------------------------------------------
    # `best_val` is a trailing mean of the last `--select-window` validation
    # scores, NOT a validation AUC-PR, and printing it as one would create a new
    # wrong number -- so both are carried and both are printed.
    #
    # Why: the per-epoch validation AUC-PR moves by more between adjacent epochs
    # than the epochs differ in quality. A measured trace from this pipeline
    # went .6238 -> .5148 -> .6128 on consecutive epochs; nothing about the
    # model changed by 0.11 in one pass. A strict argmax over ~20 such draws
    # therefore selects the luckiest epoch rather than the best one, which
    # inflates the reported `best_val` (the winner's curse) and picks a
    # checkpoint on noise. Averaging a short window costs a little responsiveness
    # and removes most of that.
    best_val = -1.0  # best SMOOTHED value
    best_raw = float("nan")  # the raw val AUC-PR at the selected epoch
    best_epoch = 0
    best_window_end = 0
    epochs_run = 0
    recent: list[float] = []

    history: list[dict] = []
    stopped_early = False

    for epoch in range(
        1,
        args.max_epochs + 1,
    ):
        started = time.time()
        trainer.begin_epoch(epoch)

        _, epoch_scores, epoch_labels, _, _, epoch_losses = _epoch_pass(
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
            training_as_of_ts_ms=training_as_of_ts_ms,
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

        smoothed: float | None = None
        if validation_aucpr is not None:
            recent.append(validation_aucpr)
            del recent[: -args.select_window]
            # Mean over however many epochs exist, so epochs 1..K-1 are
            # selectable rather than being skipped while the window fills.
            smoothed = float(np.mean(recent))

        seconds = time.time() - started
        # Recorded so `make report` can draw the learning curve. Without it the
        # only trace of training dynamics is stdout, which no artifact keeps.
        history.append(
            {
                "epoch": epoch,
                # Both losses, so an UNCONVERGED run can be diagnosed rather
                # than guessed at. Training loss still falling with validation
                # loss following it down means UNDERFIT -- raise --max-epochs.
                # Training loss falling while validation loss turns up means
                # the usual overfit, and the AUC-PR selection is what protects
                # the checkpoint. The two call for opposite actions.
                "train_loss": epoch_losses.get("train"),
                "validation_loss": epoch_losses.get("validation"),
                "validation_aucpr": validation_aucpr,
                "validation_aucpr_smoothed": smoothed,
                "selection_window": len(recent),
                "lr": trainer.current_lr(),
                "seconds": round(seconds, 1),
            }
        )

        train_loss = epoch_losses.get("train")
        val_loss = epoch_losses.get("validation")
        print(
            f"  epoch {epoch:>2}  "
            f"val AUC-PR {displayed_aucpr:.4f}"
            + (
                f"  (mean{len(recent)} {smoothed:.4f})"
                if smoothed is not None and args.select_window > 1
                else ""
            )
            + (f"  loss {train_loss:.4f}" if train_loss is not None else "")
            + (f"/{val_loss:.4f}" if val_loss is not None else "")
            + f"  [{seconds:.0f}s]",
            flush=True,
        )

        # Acceptance and patience are deliberately SEPARATE tests. Chaining them
        # (the `elif` this replaces) makes the +1e-4 tie margin double as an
        # early-stop trigger, so a run drifting inside the margin would be cut
        # off as though it had stopped improving.
        improved = smoothed is not None and smoothed > best_val + 1e-4
        first = best_epoch == 0 and smoothed is not None

        if improved or first:
            best_val = smoothed
            best_raw = validation_aucpr
            best_epoch = epoch
            best_window_end = epoch

            torch.save(
                model.state_dict(),
                checkpoint,
            )

        if (
            not improved
            and best_epoch > 0
            and epoch >= args.min_epochs
            # Counted from the window END, not its centre: measuring from the
            # centre silently hands out `select_window // 2` extra epochs.
            and epoch - best_window_end >= args.patience
        ):
            print(f"  early stop: no validation improvement in {args.patience} epochs")
            stopped_early = True
            break

    if best_epoch == 0 or not checkpoint.is_file():
        raise RuntimeError(
            "training produced no valid validation checkpoint. "
            "Check the remote sequence window, split geometry, "
            "and mature-label availability."
        )

    # --max-epochs is a CEILING, not the stopping rule -- `--patience` is.
    #
    # This NOTE used to have a second branch saying that a best epoch a few
    # short of the ceiling meant "more budget would probably not have helped".
    # That was never sound. Reaching the ceiling means the patience rule DID NOT
    # FIRE, i.e. the run was still inside its improvement window at the moment
    # it was cut off -- which is the definition of unconverged, whichever epoch
    # happened to be best. There is only one honest message here.
    ceiling_bound = not stopped_early
    if ceiling_bound:
        print(
            f"  UNCONVERGED: stopped at the --max-epochs ceiling "
            f"({args.max_epochs}), not by early stopping, so the patience rule "
            f"({args.patience} epochs) never fired and this run was still "
            f"inside its improvement window. Best epoch {best_epoch} of "
            f"{epochs_run}. Raise --max-epochs and rerun before treating this "
            "number as converged."
        )

    print(
        f"  eval pass from best checkpoint (epoch {best_epoch}, "
        f"select mean{args.select_window} {best_val:.4f}, raw val {best_raw:.4f})"
    )

    def _report_straddles(counts: dict[str, int]) -> None:
        if counts:
            detail = ", ".join(f"{k} {v:,} rows" for k, v in sorted(counts.items()))
            print(f"  split-seam straddles (assigned to the earlier split): {detail}")

    model.load_state_dict(
        torch.load(
            checkpoint,
            map_location=args.device,
            weights_only=True,
        )
    )

    _, evaluation_scores, evaluation_labels, context, straddles, _ = _epoch_pass(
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
        training_as_of_ts_ms=training_as_of_ts_ms,
    )
    _report_straddles(straddles)

    remote_window = None

    if args.source == "remote":
        remote_window = {
            "cutoff_seq": args.cutoff_seq,
            "start_after_seq": args.start_after_seq,
            "stop_after_seq": args.stop_after_seq,
            "labels_as_of_seq": args.labels_as_of_seq,
            "labels_as_of_ts_ms": args.labels_as_of_ts_ms,
            # Which implementation produced the encoder and entity index this
            # result was trained through. The two are equivalent by design and
            # verified by tfgnn.stream.verify_bootstrap, not by assumption, so
            # a metrics file that cannot say which one it used is a result that
            # cannot be reproduced.
            "bootstrap_impl": "fast" if args.fast_bootstrap else "remote",
            # How the fill pass was transported. 1 is the serial path this
            # project measured everything else on; anything higher used the
            # parallel range reader, and a result that cannot say which one it
            # used cannot be reproduced or compared on timing.
            "fill_readers": args.readers,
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
            "grad_clip": args.grad_clip,
            "weight_decay": args.weight_decay,
            "lr_warmup_steps": args.lr_warmup_steps,
            "lr_decay_epochs": args.lr_decay_epochs or args.max_epochs,
            "lr_final_frac": args.lr_final_frac,
            "pos_weight": args.pos_weight,
            "max_epochs": args.max_epochs,
            "patience": args.patience,
            "select_window": args.select_window,
            "min_epochs": args.min_epochs,
            "epochs_run": epochs_run,
            "best_epoch": best_epoch,
            "best_selection_score": best_val,
            "best_validation_aucpr": best_raw,
            # Convergence state, so a reader of the JSON does not have to infer
            # it from stdout. `ceiling_bound` true means the patience rule never
            # fired and the number is a function of the budget.
            "stopped_early": stopped_early,
            "ceiling_bound": ceiling_bound,
            # The training label clock as it actually behaved. On a windowed
            # export `labels_pre_filtered` is True, which DISABLES the per-row
            # fit cutoff in `_step`, leaving only the server-side clock -- set
            # to the corpus end. Training labels are then adjudicated 30-120
            # days after the training window closes. No test label reaches
            # training, so the score is not arithmetically contaminated, but no
            # causal system could have fitted this model at that instant. It is
            # recorded rather than left to prose in splits.py.
            "labels_pre_filtered": plan.labels_pre_filtered,
            "supervision": args.supervision,
            "causal_train_supervision": args.supervision == "causal",
            "supervised_train_days": round(plan.supervised_days(), 1),
            "maturity_days": MATURITY_MS // MS_PER_DAY,
            # Rows that a batch carried across a split boundary and which were
            # therefore handled as though they belonged to the earlier split.
            # Bounded by one batch per seam; recorded because it is otherwise
            # invisible, and "train->validation" is the entry that matters.
            "split_seam_straddles": straddles,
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
            "encoder_features": event_dim,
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
        "uninformative_baselines": {},
        "reference_models": {},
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

        card_present = np.concatenate(context["card_present"])
        device_present = np.concatenate(context["device_present"])

        # Device no longer reaches the nulls: the structural fan-out baseline
        # that consumed it was removed (see baselines.py's header -- it keyed
        # on an upstream generation artifact that has since been corrected, and
        # its score was a property of the window rather than of the method).
        # The device arrays are still collected, because endpoint coverage and
        # the cold-start measurement below both report on them.
        baseline_stream = baselines.Stream(
            entity=np.concatenate(context["card"]),
            ts_ms=np.concatenate(context["ts"]),
            label=np.concatenate(context["y"]).astype(bool),
            label_available_ts_ms=np.concatenate(context["avail"]),
            n_entities=layout.total,
            entity_present=card_present,
        )

        # Measured coverage, printed rather than assumed. Device coverage no
        # longer feeds a null, but it still decides whether the Device half of
        # the model's memory has anything to hold: below 1.0 means rows whose
        # device endpoint is absent are being aliased onto one real node by
        # `StreamBatcher._globals`, which is worth seeing rather than guessing.
        # The
        # fraud-conditional figure is the one that carries sign information --
        # device-less rows being fraud-enriched or fraud-depleted pushes the
        # counter in opposite directions.
        y_window = np.concatenate(context["y"]).astype(bool)
        test_fraud = test_mask & y_window
        payload["endpoint_coverage"] = {
            "device_window": float(device_present.mean()),
            "device_test": float(device_present[test_mask].mean()),
            "device_test_fraud": (
                float(device_present[test_fraud].mean()) if test_fraud.any() else None
            ),
            "card_window": float(card_present.mean()),
            "card_test": float(card_present[test_mask].mean()),
        }
        _coverage = payload["endpoint_coverage"]
        print(
            f"  endpoint coverage: Device {_coverage['device_window']:.4f} window"
            f" / {_coverage['device_test']:.4f} test"
            f" / {_coverage['device_test_fraud']} test-fraud"
            f"; Card {_coverage['card_window']:.4f} window"
        )

        # ---- the per-config cache, and its proof obligation ---------------
        #
        # Everything placed in `shared` below is a function of `context` and
        # the tabular fit alone -- never of `model_scores` -- and the eval pass
        # runs on the fixed grid, so it is bit-identical across seeds. The
        # fingerprint is what makes that a checked invariant rather than an
        # argument: if it ever differs between seeds, reusing seed 0's products
        # would be silently wrong, so the run refuses instead.
        if shared is None:
            shared = {}
        fingerprint = (
            int(y.size),
            int(y.sum()),
            int(test_mask.sum()),
            int(baseline_stream.ts_ms[0]),
            int(baseline_stream.ts_ms[-1]),
        )
        if shared.setdefault("fingerprint", fingerprint) != fingerprint:
            raise RuntimeError(
                "the evaluation context differs between seeds of one config "
                f"(cached {shared['fingerprint']}, this seed {fingerprint}). "
                "The eval pass runs on the fixed batch grid, so this should be "
                "impossible -- and the seed-invariant cache would silently "
                "report the first seed's null landscape for every seed if it "
                "proceeded."
            )

        # ---- inductive capacity, MEASURED on this corpus -------------------
        #
        # The architecture's inductive claim -- no per-node parameter exists,
        # so an entity never seen during training is still scorable -- is only
        # as interesting as the share of test traffic it actually covers. That
        # share lived in a source comment as a figure from an older corpus,
        # which is precisely the stale cross-run number this project has been
        # burned by before. It costs nothing to measure properly: `context` is
        # the whole window in stream order and the test split is last, so
        # "never appeared before the test window" is one vectorized pass over
        # arrays already in RAM. No query, no extra pass over the stream.
        #
        # Two figures, because they answer different questions. The ROW share
        # is how much test traffic rides on an entity with no history (the
        # operational number). The DISTINCT share is what fraction of the
        # entities themselves are new (the architectural one). Reported for
        # Card and Device -- the two memory-bearing endpoints the context
        # carries.
        if "cold_start" not in shared:
            cold: dict[str, dict] = {}
            for name, ids, present in (
                ("Card", np.concatenate(context["card"]), card_present),
                ("Device", np.concatenate(context["device"]), device_present),
            ):
                before = np.zeros(layout.total, dtype=bool)
                before[ids[(~test_mask) & present]] = True
                test_ids = ids[test_mask & present]
                if test_ids.size == 0:
                    continue
                distinct = np.unique(test_ids)
                cold[name] = {
                    "test_rows_on_unseen_entity": float(1.0 - before[test_ids].mean()),
                    "distinct_test_entities_unseen": float(
                        1.0 - before[distinct].mean()
                    ),
                    "distinct_test_entities": int(distinct.size),
                }
            shared["cold_start"] = cold
        payload["cold_start"] = shared["cold_start"]
        for name, figures in payload["cold_start"].items():
            print(
                f"  cold start {name}: "
                f"{figures['test_rows_on_unseen_entity']:.1%} of test rows are on "
                f"an entity with no prior history; "
                f"{figures['distinct_test_entities_unseen']:.1%} of the "
                f"{figures['distinct_test_entities']:,} distinct test "
                f"{name.lower()}s are new"
            )

        # ---- the reference model, reported BEFORE the nulls ---------------
        #
        # This is the comparison that bounds the claim. The nulls answer "is
        # the model better than nothing"; the tree answers "is the graph and
        # the memory worth anything over the same columns without them", which
        # is the question the architecture exists to make a case for.
        if tabular is not None:
            hgb_test = tabular.scores[test_mask]
            if "hgb_report" not in shared:
                shared["hgb_report"] = metrics.report(y, hgb_test, resamples=400)
            payload["reference_models"]["hgb_event_features"] = {
                **shared["hgb_report"],
                "best_iter": tabular.best_iter,
                "selection_grid": list(tabular.grid),
                "validation_aucpr": tabular.validation_aucpr,
                "n_fit_rows": tabular.n_fit_rows,
                "n_fit_positives": tabular.n_fit_positives,
                "n_features": tabular.n_features,
                "random_state": tabular.random_state,
                "fit_predicate": tabular.fit_predicate,
            }
            hgb_delta = metrics.paired_delta(y, hgb_test, model_scores, resamples=400)
            payload["delta_vs_hgb"] = hgb_delta
            hgb_aucpr = payload["reference_models"]["hgb_event_features"]["aucpr"]
            verdict = "BEATS" if hgb_delta["lower"] > 0 else "does NOT beat"
            print(
                f"  test AUC-PR {payload['test']['aucpr']:.4f} "
                f"vs hgb_event_features {hgb_aucpr:.4f}  "
                f"delta [{hgb_delta['lower']:+.4f}, {hgb_delta['upper']:+.4f}]  "
                f"-> {verdict} the tree on the same columns"
            )

        if "nulls" not in shared:
            reports: dict[str, dict] = {}
            degenerate: list[str] = []
            uninformative: dict[str, str] = {}
            best_aucpr = -1.0
            best_name = ""
            best_scores: np.ndarray | None = None

            for name, complete_null_scores in baselines.all_baselines(
                baseline_stream
            ).items():
                null_scores = complete_null_scores[test_mask]

                null_report = metrics.report(
                    y,
                    null_scores,
                    resamples=200,
                )

                reports[name] = null_report

                if baselines.is_degenerate(null_scores):
                    degenerate.append(name)
                    uninformative[name] = "constant"
                    continue

                if baselines.is_uninformative(
                    null_report["aucpr"], null_report["prevalence"]
                ):
                    uninformative[name] = (
                        f"aucpr {null_report['aucpr']:.7f} <= prevalence "
                        f"{null_report['prevalence']:.7f}"
                    )
                    continue

                # Rank survivors by AUC-PR -- the metric the delta is reported
                # in. Deliberately choosing a weaker competitor would inflate
                # the margin, which is the error this block exists to prevent.
                if null_report["aucpr"] > best_aucpr:
                    best_aucpr = null_report["aucpr"]
                    best_name = name
                    best_scores = null_scores

            shared["nulls"] = {
                "reports": reports,
                "degenerate": degenerate,
                "uninformative": uninformative,
                "best_aucpr": best_aucpr,
                "best_name": best_name,
                "best_scores": best_scores,
                # How far the SURVIVOR itself clears the constant scorer --
                # seed-invariant, so it lives here rather than being resampled
                # per seed.
                "null_vs_constant": (
                    metrics.paired_delta(
                        y,
                        np.zeros_like(best_scores),
                        best_scores,
                        resamples=200,
                    )
                    if best_scores is not None
                    else None
                ),
            }

        nulls = shared["nulls"]
        payload["baselines"] = dict(nulls["reports"])
        payload["degenerate_baselines"] = list(nulls["degenerate"])
        payload["uninformative_baselines"] = dict(nulls["uninformative"])
        best_null_aucpr = nulls["best_aucpr"]
        best_null_name = nulls["best_name"]
        best_null_scores = nulls["best_scores"]

        if best_null_scores is None:
            # REFUSE, rather than print a margin against prevalence. Every
            # candidate scored at or below the constant scorer, so any delta
            # here would be `model - prevalence` -- an identity, not a
            # comparison. The diagnosis is computed from this window's own
            # rows, never hardcoded, because the whole failure being corrected
            # was prose asserting a number the data no longer supported.
            # Seed-invariant like the nulls themselves, so it is cached too.
            if "no_informative_null" not in shared:
                confirmed = y_window & (np.concatenate(context["avail"]) > 0)
                delay_days = None
                if confirmed.any():
                    delay = (
                        np.concatenate(context["avail"])[confirmed]
                        - np.concatenate(context["ts"])[confirmed]
                    )
                    delay_days = float(np.median(delay)) / 86_400_000.0
                test_ts = np.concatenate(context["ts"])[test_mask]
                span_days = float(test_ts.max() - test_ts.min()) / 86_400_000.0

                shared["no_informative_null"] = {
                    "status": "NO_INFORMATIVE_NULL",
                    "prevalence": payload["test"]["prevalence"],
                    "test_window_days": span_days,
                    "median_confirmation_delay_days": delay_days,
                    "candidates": {
                        name: {
                            "aucpr": rep["aucpr"],
                            "roc_auc": rep["roc_auc"],
                            "lift_over_prevalence": rep["aucpr"] - rep["prevalence"],
                        }
                        for name, rep in payload["baselines"].items()
                    },
                }
            payload["null_comparison"] = shared["no_informative_null"]
            span_days = payload["null_comparison"]["test_window_days"]
            delay_days = payload["null_comparison"]["median_confirmation_delay_days"]
            print(
                "  NO INFORMATIVE NULL SURVIVED on this window: every null "
                f"scored at or below the test prevalence "
                f"({payload['test']['prevalence']:.7f}), so any margin would be "
                "model minus prevalence, which is an identity rather than a "
                "comparison. NO DELTA IS REPORTED."
            )
            if delay_days is not None:
                print(
                    f"    test window spans {span_days:.1f} days against a "
                    f"median confirmation delay of {delay_days:.1f} days -- the "
                    "label-based nulls cannot see a confirmation inside it."
                )
            print(
                f"    test AUC-PR {payload['test']['aucpr']:.4f} stands on its "
                "own and is UNCOMPARED. To earn a margin: lengthen the test "
                "window past the confirmation delay, or compare against "
                "reference_models (a trained model on the same rows)."
            )
        else:
            delta = metrics.paired_delta(
                y,
                best_null_scores,
                model_scores,
                resamples=400,
            )

            payload["delta_vs_best_nondegenerate_null"] = {
                "baseline": best_null_name,
                **delta,
                # How far the SURVIVOR itself clears the constant scorer. A null
                # at 1.01x prevalence passes the point-estimate gate and is
                # still nearly circular; this makes that visible without letting
                # a noisy gate delete a strong competitor. Seed-invariant, so it
                # comes from the per-config cache.
                "null_vs_constant": nulls["null_vs_constant"],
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

        if payload["uninformative_baselines"]:
            print(
                "  nulls carrying no ranking information, excluded from the "
                f"comparison: {payload['uninformative_baselines']}"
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

    # Bound in the remote branch below; hoisted so the fork guard in
    # `_train_seeds` can inspect it under BOTH sources without a NameError.
    remote_source = None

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

        # PROJECTED pre-flight, before a single row is paged.
        #
        # The real check needs the split plan, and the plan is derived from the
        # DOWNLOADED timestamps -- so it cannot run until the bootstrap has
        # finished, which on a large window is hours. That is far too late to
        # discover the window cannot support a causal fit at all. This estimate
        # uses the corpus density recorded in `contract.MEASURED`, so it is a
        # projection rather than a measurement and it only ever WARNS; the
        # authoritative check still runs on the real plan below.
        if args.supervision == "causal" and args.stop_after_seq:
            corpus_days = (
                MEASURED["event_ts_ms_max"] - MEASURED["event_ts_ms_min"]
            ) / MS_PER_DAY
            per_day = MEASURED["transactions"] / corpus_days
            rows = args.stop_after_seq - args.start_after_seq
            window_days = rows / per_day
            projected_train = window_days * 0.55
            projected_supervised = projected_train - MATURITY_MS / MS_PER_DAY
            projected_test = window_days * 0.15
            print(
                f"\nprojected geometry (from the recorded corpus density, "
                f"{per_day:,.0f} rows/day):\n"
                f"  window {window_days:.0f}d, train ~{projected_train:.0f}d, "
                f"supervised ~{projected_supervised:.0f}d, "
                f"test ~{projected_test:.0f}d"
            )
            if projected_supervised <= 0:
                raise SystemExit(
                    f"\nREFUSING TO PAGE {rows:,} ROWS.\n\n"
                    f"  projected training window   {projected_train:8.0f} days\n"
                    f"  maturity horizon            "
                    f"{MATURITY_MS / MS_PER_DAY:8.0f} days\n"
                    f"  projected supervised days   "
                    f"{projected_supervised:8.0f}  <-- must be positive\n\n"
                    "Causal supervision would select no rows on a window this "
                    "short, and the download alone\nwould take hours before "
                    "anything said so. Widen --start-after-seq, or pass\n"
                    "--supervision as-of-corpus for a deliberately "
                    "non-deployable smoke run.\n"
                )
            if projected_test <= 30:
                print(
                    f"  NOTE: a ~{projected_test:.0f}-day test window is "
                    "shorter than the 30-day fraud-confirmation delay, so the "
                    "label-based\n  nulls will degenerate to prevalence and no "
                    "margin against them can be reported."
                )

        client = Client()

        cache_path = resolve(args.bootstrap_cache)
        window_key = dict(
            cutoff_seq=args.cutoff_seq,
            start_after_seq=args.start_after_seq,
            stop_after_seq=args.stop_after_seq,
            labels_as_of_seq=args.labels_as_of_seq,
            labels_as_of_ts_ms=args.labels_as_of_ts_ms,
            drop_columns=tuple(dropped_columns),
            # The two paths assign DIFFERENT dense ids to the same entity, so a
            # cache written by one must never be loaded by the other. See
            # bootstrap_cache._window_key.
            bootstrap_impl="fast" if args.fast_bootstrap else "remote",
        )

        bootstrap = None
        if args.reuse_bootstrap:
            bootstrap = bootstrap_cache.load(cache_path, **window_key)

        bootstrap_started = time.monotonic()
        # None means "the bootstrap did not walk the stream, so it did not
        # measure the streaming rate either". Kept separate from
        # `bootstrap_seconds`, which is always the wall time this step took.
        measured_pass_seconds: float | None = None
        if bootstrap is not None:
            bootstrap_seconds = 0.0
        elif args.fast_bootstrap:
            # OPT-IN. The default path below is untouched.
            bootstrap = fast_bootstrap(
                client,
                cutoff_seq=args.cutoff_seq,
                start_after_seq=args.start_after_seq,
                stop_after_seq=args.stop_after_seq,
                page_size=args.page_size,
                drop_columns=dropped_columns,
                quantile_sample_size=(args.quantile_sample_size),
            )
            bootstrap_seconds = time.monotonic() - bootstrap_started
            bootstrap_cache.save(cache_path, bootstrap, **window_key)
        else:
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
            # The bootstrap walks 2 queries per page; a training pass walks 3.
            measured_pass_seconds = bootstrap_seconds * 1.5
            # Written AFTER the pass succeeds, so a crash mid-bootstrap leaves
            # no partial cache. Best-effort: a failure here warns and continues.
            bootstrap_cache.save(cache_path, bootstrap, **window_key)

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
        # WHEN NOTHING WALKED THE STREAM, PROJECT INSTEAD OF EXTRAPOLATING.
        #
        # `bootstrap_seconds * 1.5` is only a per-pass estimate when the
        # bootstrap actually paged the window. Under --fast-bootstrap it is a
        # few minutes of aggregates, and under --reuse-bootstrap it is zero;
        # multiplying either by 1.5 reports a per-pass cost that is off by two
        # orders of magnitude, which is worse than no estimate at all.
        projected = measured_pass_seconds is None
        pass_seconds = (
            bootstrap.rows / PROJECTED_STREAM_ROWS_PER_S
            if projected
            else measured_pass_seconds
        )
        basis = (
            "PROJECTED from the recorded ~310 rows/s -- no walk happened to "
            "measure it"
            if projected
            else "measured on this instance by the bootstrap pass"
        )
        # LEAD WITH THE ESTIMATE THAT APPLIES.
        #
        # This block used to print the no-cache worst case as its headline and
        # mention the replay cache as a trailing afterthought. On a 17.4M-row
        # window that headline reads "~4768 hours", which is both true of a
        # configuration nobody is running and terrifying enough to make someone
        # kill a healthy job. The applicable number goes first; the worst case
        # is kept, because it is what you would pay with --max-replay-rows 0,
        # but it is labelled as the branch not taken.
        replay_covers = args.max_replay_rows >= bootstrap.rows
        worst_case_hours = passes * pass_seconds / 3600
        if replay_covers:
            print(
                f"\nremote budget ({basis}):\n"
                f"  bootstrap        {bootstrap_seconds / 60:.1f} min for "
                f"{bootstrap.rows:,} rows over {pages_per_pass:,} pages "
                f"-- ALREADY PAID, once\n"
                f"  --max-replay-rows ({args.max_replay_rows:,}) covers this "
                f"window, so the {bootstrap.rows:,} rows are now held in RAM.\n"
                f"  EVERY REMAINING PASS MAKES ZERO REST CALLS. Epoch time from "
                f"here is GPU-bound,\n"
                f"  typically seconds to a few minutes -- not the paging rate "
                f"above.\n"
                f"  (Had you passed --max-replay-rows 0, the same run would "
                f"re-page every pass: ~{worst_case_hours:.0f} hours. That is "
                f"the branch NOT taken.)"
            )
        else:
            print(
                f"\nremote budget -- NO CACHE, so every pass re-reads the "
                f"window over REST ({basis}):\n"
                f"  bootstrap        {bootstrap_seconds / 60:.1f} min for "
                f"{bootstrap.rows:,} rows over {pages_per_pass:,} pages\n"
                f"  per training pass ~{pass_seconds / 60:.1f} min, "
                f"{pages_per_pass * 3:,} REST calls\n"
                f"  {passes} passes ({seed_count} seed(s) x {args.max_epochs} "
                f"epochs + 1 eval each) -> ~{worst_case_hours:.0f} hours worst "
                f"case\n"
                f"  early stopping (--patience {args.patience}) usually cuts "
                f"this, but the fix is\n"
                f"  --max-replay-rows >= {bootstrap.rows:,}, which pays the "
                f"paging cost exactly once."
            )

        def make_source() -> StreamSource:
            # cache_dir is deliberately absent. No Parquet cache or snapshot is
            # created by remote training.
            nonlocal remote_source
            if remote_source is not None:
                return remote_source

            serial = RemoteStreamSource(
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
            # THE ORDERED READER OWNS THE FILL, EVEN AT ONE CONNECTION.
            #
            # This used to read `if args.readers > 1`, leaving --readers 1 on
            # the untouched serial generator. That looked conservative and cost
            # the DEFAULT configuration everything the fused query buys: only
            # `ParallelRemoteStreamSource` probes the installed catalog, so at
            # one reader the fill issued three keyset queries per page no
            # matter what was installed on the server. Measured on the live
            # instance: 397 rows/s, i.e. ~12 hours, with an installed query
            # sitting unused that collapses those three calls into one.
            #
            # At `readers=1` there is exactly one worker and therefore no
            # concurrency and no extra load on the instance -- the only thing
            # that changes is which predicate the server evaluates.
            # `verify_parallel_reader` covers `readers=1` alongside 2, 3 and 8,
            # in all three fetch modes, so this path is byte-identical to the
            # serial one by test rather than by assertion.
            #
            # `--readers 0` still selects the raw serial generator, untouched,
            # for when the question is whether this machinery is at fault.
            live: StreamSource = serial
            if args.readers >= 1:
                live = ParallelRemoteStreamSource(
                    inner=serial,
                    readers=args.readers,
                    buffer_pages=args.reader_buffer_pages,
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

    # PRE-FLIGHT. Whether a causal run is possible at all is arithmetic on the
    # window, known before a single row is paged, so it is settled here rather
    # than four hours in when the supervised set turns out to be empty.
    supervised_days = plan.supervised_days()
    maturity_days = MATURITY_MS // MS_PER_DAY
    if args.supervision == "causal":
        if supervised_days <= 0:
            train_days = plan.train.days
            total_days = plan.test.end_ts_ms - plan.warmup.start_ts_ms
            total_days /= MS_PER_DAY
            # `windowed_plan` cuts by row quantile, so train is a fixed share
            # of the window; solve for the window that makes train exceed the
            # maturity horizon with room to spare.
            needed = total_days * (maturity_days + 60.0) / max(train_days, 1e-9)
            raise SystemExit(
                "\nCAUSAL SUPERVISION IS IMPOSSIBLE ON THIS WINDOW.\n\n"
                f"  training window     {train_days:8.1f} days\n"
                f"  maturity horizon    {maturity_days:8.1f} days  "
                "(legitimate outcomes confirm this late)\n"
                f"  supervised days     {supervised_days:8.1f}  <-- must be positive\n\n"
                "A row may only train the model once its whole outcome horizon "
                "has elapsed by the end of\ntraining. On this geometry no row "
                "qualifies, so the loss would see nothing.\n\n"
                "This is a property of the export window, not of the code, and "
                "it cannot be fixed by\nweakening the predicate: a cutoff that "
                "admits fraud (30-day delay) but not legitimate rows\n(120-day "
                "delay) yields an all-positive supervised set and a model that "
                "predicts fraud\neverywhere while the loss curve looks healthy.\n\n"
                "Two ways forward:\n"
                f"  1. Widen the export window to roughly {needed:,.0f} days "
                "and rerun. At the measured\n     density this is the run that "
                "also lengthens the test window past the 30-day\n     "
                "confirmation delay, so the null baselines stop being "
                "degenerate.\n"
                "  2. --supervision as-of-corpus reproduces the previous "
                "behaviour for a smoke run.\n     It is NOT deployable "
                "evidence: training would see outcomes adjudicated after\n"
                "     the training window closed.\n"
            )
        print(
            f"  causal supervision: {supervised_days:.1f} training days are "
            f"fully adjudicated by the fit clock\n"
            f"  (the trailing {maturity_days} days of the training window "
            "stream and update memory, but carry no gradient)"
        )
    else:
        print(
            "  !! supervision=as-of-corpus: training labels are adjudicated "
            f"up to {maturity_days} days AFTER the\n"
            "     training window closes. No test label reaches training, so "
            "the score is not\n"
            "     contaminated -- but no live system could have fitted this "
            "model at this cutoff.\n"
            "     Not deployable evidence. Recorded as "
            "causal_train_supervision=false."
        )

    training_as_of_ts_ms = plan.supervised_cutoff(args.supervision == "causal")

    seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]

    if not seeds:
        raise SystemExit("--seeds must contain at least one integer")

    if len(set(seeds)) != len(seeds):
        # Almost certainly a typo -- and every per-seed artifact (checkpoint,
        # log, result file) is keyed by seed, so a duplicate would overwrite
        # its twin's files: silently in the sequential loop, racily under
        # --parallel-seeds. Refuse rather than let either happen.
        raise SystemExit(f"--seeds contains duplicates: {args.seeds!r}")

    def _fork_probe(device: str, timeout_s: float = 120.0) -> str | None:
        """Fork once, do real work in the child, and see whether it survives.

        TWO FAILURE MODES, BOTH MEASURED RATHER THAN PREDICTED.

        1. ACCELERATOR STATE. `torch.cuda.is_initialized()` is not a sufficient
           guard: resolving `--device auto` calls `torch.cuda.is_available()`
           before anything else runs, and depending on the torch build (whether
           device counting goes through NVML) that can leave enough CUDA state
           in the parent that a forked child raises "Cannot re-initialize CUDA
           in forked subprocess" on its first allocation.

        2. OPENMP AFTER FORK. The fork happens right after `fit_hgb`, and
           sklearn's histogram booster runs an OpenMP pool. A `fork()` from a
           process with a live OpenMP/BLAS pool can DEADLOCK in the child
           rather than fail -- CPython 3.12+ warns about exactly this. A hang
           is worse than an error, because it strands the run silently with
           the replay warm.

        Both are properties of the installed toolchain, so this measures them:
        one throwaway fork that touches the device AND runs a small threaded
        matmul, waited on with a DEADLINE. Timeout is treated as failure, so a
        deadlock degrades to the sequential path instead of hanging the run.
        Returns None when forking is safe, else the reason it is not.

        Coverage is partial and deliberately stated: the probe child does far
        less than a training child, so it can clear a hazard a real worker
        would hit. The short-window rehearsal in `--parallel-seeds`' help text
        is the real gate; this only makes the common failures cheap and loud.
        """
        sys.stdout.flush()
        sys.stderr.flush()
        pid = os.fork()
        if pid == 0:
            status = 1
            try:
                with open(os.devnull, "w") as null:
                    os.dup2(null.fileno(), 1)
                    os.dup2(null.fileno(), 2)
                # Threaded CPU work first: this is what an OpenMP-after-fork
                # deadlock hangs on, and it hangs on the parent's pool, not the
                # device.
                probe = torch.ones(256, 256) @ torch.ones(256, 256)
                if device != "cpu":
                    probe = torch.zeros(8, device=device)
                    if device.startswith("cuda"):
                        torch.cuda.synchronize()
                status = 0 if probe.numel() else 1
            except BaseException:  # noqa: BLE001 -- any failure means "no"
                pass
            finally:
                os._exit(status)

        deadline = time.monotonic() + timeout_s
        while True:
            done, raw_status = os.waitpid(pid, os.WNOHANG)
            if done:
                if os.waitstatus_to_exitcode(raw_status) == 0:
                    return None
                return (
                    f"a forked child could not run on {device!r} -- the parent "
                    "has already touched the driver, so children inherit an "
                    "unusable context (measured with a throwaway fork, not "
                    "assumed; --device cpu is unaffected)"
                )
            if time.monotonic() >= deadline:
                import signal

                try:
                    os.kill(pid, signal.SIGKILL)
                    os.waitpid(pid, 0)
                except (ProcessLookupError, ChildProcessError):
                    pass
                return (
                    f"a forked child made no progress within {timeout_s:.0f}s "
                    "-- most likely an OpenMP/BLAS pool inherited across "
                    "fork(), which deadlocks rather than failing. Sequential "
                    "seeds are correct and unaffected"
                )
            time.sleep(0.05)

    def _fork_guard_reason(workers: int) -> str | None:
        """Why forked seeds would be unsafe RIGHT NOW, or None if they are safe.

        Every branch here is a condition under which `--parallel-seeds` must
        quietly become the sequential path rather than a hazard:

        * no fork on this platform -- nothing to discuss;
        * a replay that does not hold the whole window means every forked seed
          would RE-PAGE the stream over REST -- N concurrent full fills against
          a live 64 GB instance that has OOMed under one heavy query;
        * an already-initialized CUDA context does not survive fork; children
          must create their own AFTER forking (`.to(device)` runs inside
          `_train_one_seed`, i.e. inside the child).
        """
        if workers <= 1:
            return "one worker requested"
        if os.name != "posix":
            return "os.fork is unavailable on this platform"
        if args.source == "remote" and (
            remote_source is None or not remote_source._complete
        ):
            return (
                "the replay does not hold the whole window (either no pass has "
                "run yet, or --max-replay-rows was exceeded), so each forked "
                "seed would re-page the stream over REST concurrently"
            )
        if args.device.startswith("cuda") and torch.cuda.is_initialized():
            return (
                "a CUDA context already exists in the parent process and does "
                "not survive fork"
            )
        return _fork_probe(args.device)

    def _train_seeds(source_factory, tag, drop, tabular) -> list[dict]:
        """All seeds of one config: sequential, or forked workers sharing the replay.

        THE SEED BLOCK IS EMBARRASSINGLY PARALLEL, AND THE FORK IS EXACT.
        `_train_one_seed` resets both global RNGs from the constant seed at its
        top, builds its own model/batcher/trainer, and writes a per-seed
        checkpoint -- no state crosses seeds. The only shared object is the
        warmed `ReplayStreamSource`, which is read-only after its first full
        pass, and `os.fork` shares its ~3 GB of encoded pages copy-on-write.
        Each seed's op stream is therefore the byte-identical stream the
        sequential loop would have produced; the wall clock just stops being a
        SUM over seeds and becomes the slowest seed.

        Default OFF (`--parallel-seeds 1` is the untouched sequential loop).
        Before relying on it for a real run, rehearse once: same short window,
        `--seeds 0,1` sequential then `--parallel-seeds 2`, and diff the two
        metrics JSONs -- they must be identical apart from timing fields
        (`seconds`, per-epoch wall clock).

        Child stdout/stderr go to `{tag}.s{seed}.log` beside the checkpoint --
        five interleaved epoch tickers are unreadable -- and the result payload
        returns through a pickle file, not a pipe, so a large payload cannot
        deadlock against a 64 KB pipe buffer.
        """
        shared_eval: dict = {}
        workers = min(args.parallel_seeds, len(seeds))
        reason = _fork_guard_reason(workers)
        if reason is not None:
            if args.parallel_seeds > 1:
                print(
                    f"  --parallel-seeds {args.parallel_seeds}: sequential "
                    f"fallback -- {reason}"
                )
            return [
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
                    tabular=tabular,
                    shared=shared_eval,
                )
                for seed in seeds
            ]

        print(
            f"  parallel seeds: forking up to {workers} worker(s) over seeds "
            f"{seeds}; per-seed logs land beside the checkpoints"
        )

        def _spawn(seed: int) -> tuple[int, int, Path, Path]:
            log_path = out / f"{tag or args.arm}.s{seed}.log"
            result_path = out / f"{tag or args.arm}.s{seed}.result.pkl"
            # Flush BEFORE forking: a fork duplicates buffered stdout, and the
            # duplicate would be replayed into the child's log.
            sys.stdout.flush()
            sys.stderr.flush()
            pid = os.fork()
            if pid == 0:
                # CHILD. Exits through os._exit in every path; it must never
                # return into the parent's control flow.
                status = 1
                try:
                    log_fd = os.open(
                        str(log_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644
                    )
                    os.dup2(log_fd, 1)
                    os.dup2(log_fd, 2)
                    os.close(log_fd)
                    payload = _train_one_seed(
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
                        tabular=tabular,
                        # Each child computes its own null landscape; they run
                        # concurrently, so nothing is lost by not sharing it.
                        shared={},
                    )
                    result_path.write_bytes(
                        pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
                    )
                    status = 0
                except BaseException:  # noqa: BLE001 -- child must report, then die
                    traceback.print_exc()
                finally:
                    sys.stdout.flush()
                    sys.stderr.flush()
                    os._exit(status)
            return seed, pid, log_path, result_path

        queue = list(seeds)
        active: list[tuple[int, int, Path, Path]] = []
        results: dict[int, dict] = {}
        try:
            while queue or active:
                while queue and len(active) < workers:
                    active.append(_spawn(queue.pop(0)))
                seed, pid, log_path, result_path = active.pop(0)
                _, raw_status = os.waitpid(pid, 0)
                code = os.waitstatus_to_exitcode(raw_status)
                if code != 0 or not result_path.is_file():
                    tail = ""
                    if log_path.is_file():
                        tail = "\n".join(
                            log_path.read_text(errors="replace").splitlines()[-25:]
                        )
                    raise RuntimeError(
                        f"seed {seed} worker exited {code} without a result. "
                        f"Full log: {log_path}\n--- last lines ---\n{tail}"
                    )
                results[seed] = pickle.loads(result_path.read_bytes())
                result_path.unlink()
                test_aucpr = results[seed].get("test", {}).get("aucpr")
                print(
                    f"  [seed {seed}] worker done"
                    + (f": test AUC-PR {test_aucpr:.4f}" if test_aucpr else "")
                    + f"  (log: {log_path.name})",
                    flush=True,
                )
        finally:
            # A raise above must not leave orphaned trainers running against
            # the shared replay; terminate whatever is still alive.
            import signal

            for _, pid, _, _ in active:
                try:
                    os.kill(pid, signal.SIGTERM)
                    os.waitpid(pid, 0)
                except (ProcessLookupError, ChildProcessError):
                    pass

        # Parent-side aggregation order is the SEQUENTIAL order, so everything
        # downstream (metrics JSON layout, seed summaries) is unchanged.
        return [results[seed] for seed in seeds]

    def _run_config(
        source_factory, tag: str, drop: tuple[str, ...] = ()
    ) -> dict:
        # PER CONFIG, not per seed and not once globally. Per seed would refit
        # an identical tree N times; globally would score an ablated GNN
        # against a full-column tree, which strengthens the comparator exactly
        # where the control is trying to measure a weakening -- and can flip a
        # HELD UP verdict to COLLAPSED for a reason that has nothing to do with
        # the model.
        #
        # No column mask is passed: `source_factory` for a control already
        # returns a `MaskedStreamSource`, so the pages arrive ablated and the
        # tree is ablated by construction. Passing `keep` here as well would
        # apply the 33-wide mask to an 18-wide page.
        tabular = None
        if not args.no_tabular:
            started = time.monotonic()
            tabular = fit_hgb(source_factory(), plan, training_as_of_ts_ms)
            print(
                f"  reference model hgb_event_features: fit {tabular.n_fit_rows:,} train "
                f"rows ({tabular.n_fit_positives} positives, "
                f"{tabular.n_features} features), stage {tabular.best_iter} of "
                f"{tabular.grid[-1] if tabular.grid else 0}, val AUC-PR "
                f"{tabular.validation_aucpr:.4f}  [{time.monotonic() - started:.0f}s]"
            )

        runs = _train_seeds(source_factory, tag, drop, tabular)
        config_result = {
            "arm": args.arm,
            "seeds": seeds,
            "runs": runs,
            "dropped_columns": list(drop),
        }
        hgb = [
            payload["reference_models"]["hgb_event_features"]["aucpr"]
            for payload in runs
            if "hgb_event_features" in payload.get("reference_models", {})
        ]
        if hgb:
            # Seed-invariant by construction (one fit per config), so this is a
            # single number rather than a mean -- recorded per config so the
            # control loop can compute the tree's own retention ratio.
            config_result["hgb_aucpr"] = hgb[0]
        return config_result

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

            # ATTRIBUTION. A collapse alone cannot distinguish "this column is
            # where the signal is in this corpus" from "the model learned
            # nothing but this column". Running the same ablation on the tree
            # separates them, because the tree has no memory and no graph to
            # fall back on:
            #
            #   both collapse       -> a fact about the DATA
            #   tree holds, GNN collapses -> a MODEL DEFECT, and the actionable
            #                                case: the structure was available
            #                                and the GNN did not use it
            #   GNN holds, tree collapses -> the relational path is doing real
            #                                work
            tree_base = result.get("hgb_aucpr")
            tree_got = control.get("hgb_aucpr")
            if tree_base and tree_got is not None:
                gnn_retained = got / base
                tree_retained = tree_got / tree_base
                # THE COMPARISON IS THE RATIO, NOT TWO INDEPENDENT THRESHOLDS.
                #
                # Asking "did each side fall below 60%?" separately reports
                # "both collapse" when one side keeps 56% and the other keeps
                # 1% -- a FIFTYFOLD difference flattened into a single word,
                # and the conclusion drawn from it ("a property of the DATA,
                # not of the architecture") is the exact opposite of what those
                # numbers say. Measured on the 17.4M-row causal run: GNN 56%,
                # tree 1%, and the old rule called that a data property.
                #
                # What the control is actually asking is whether the two models
                # depend on the column to the SAME degree. That is a ratio.
                ratio = (
                    gnn_retained / tree_retained
                    if tree_retained > 0
                    else float("inf")
                )
                if gnn_retained >= 0.6 and tree_retained >= 0.6:
                    reading = "both held up -> this column was not load-bearing"
                elif tree_retained >= 0.6 > gnn_retained:
                    reading = (
                        "the tree held up where the GNN did not -> MODEL "
                        "DEFECT: the remaining columns carry signal the GNN "
                        "failed to use"
                    )
                elif ratio >= 3.0:
                    reading = (
                        f"the GNN keeps {ratio:.0f}x more of its performance "
                        "than the tree -> the memory/relational path carries "
                        "signal the columns alone do not"
                    )
                else:
                    reading = (
                        "both lose a comparable share -> this is a property of "
                        "the DATA, not of the architecture"
                    )
                print(
                    f"    attribution: GNN retains {gnn_retained:.0%}, "
                    f"hgb_event_features retains {tree_retained:.0%} "
                    f"({tree_got:.4f} vs {tree_base:.4f}) -- {reading}"
                )
                # THRESHOLD-FREE, and the strongest form of the result when it
                # holds: the ablated model beating the tree that still HAS the
                # column cannot be explained by the column at all.
                if got > tree_base:
                    print(
                        f"    and the ABLATED model ({got:.4f}) still beats the "
                        f"FULL-column tree ({tree_base:.4f}) by "
                        f"{got / tree_base:.1f}x -- whatever the graph and the "
                        "memory contribute, the tree cannot reach it with the "
                        "dropped column still in hand"
                    )

        print(f"wrote {control_path}")
        result.setdefault("controls", {})[column] = {
            "gnn": got,
            "hgb_event_features": control.get("hgb_aucpr"),
        }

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
        "--parallel-seeds",
        type=int,
        default=1,
        help=(
            "run up to this many seeds as forked worker processes sharing the "
            "warmed replay copy-on-write. 1 (the default) is the untouched "
            "sequential loop. The seed block is embarrassingly parallel -- "
            "each seed reseeds both RNGs from its constant and shares only "
            "the read-only replay -- so forked results are byte-identical to "
            "sequential ones; REHEARSE that once on a short window "
            "(sequential vs forked, diff the metrics JSONs) before a long "
            "run leans on it. Falls back to sequential, with the reason "
            "printed, when the replay does not hold the whole window, on "
            "non-POSIX platforms, or when a CUDA context predates the fork."
        ),
    )

    parser.add_argument(
        "--max-epochs",
        type=int,
        default=60,
        help=(
            "CEILING, not the stopping rule -- --patience is. Raised from 20 "
            "because 20 was binding: runs were reaching it with the patience "
            "rule never having fired, which means they were cut off while "
            "still improving. A ceiling that binds turns the reported number "
            "into a function of the budget."
        ),
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=8,
        help=(
            "stop when the SMOOTHED validation AUC-PR has not improved for "
            "this many epochs. Raised with --max-epochs: patience is counted "
            "in epochs against a metric that moves ~0.10 between adjacent "
            "epochs, so 4 was short enough to end a run inside ordinary noise"
        ),
    )

    parser.add_argument(
        "--select-window",
        type=int,
        default=3,
        help=(
            "epochs in the trailing mean used to pick the checkpoint. 1 "
            "restores strict argmax over the raw per-epoch value, which "
            "selects the luckiest epoch rather than the best one"
        ),
    )

    parser.add_argument(
        "--min-epochs",
        type=int,
        default=8,
        help="never early-stop before this epoch, whatever patience says",
    )

    parser.add_argument(
        "--lr-warmup-steps",
        type=int,
        default=200,
        help="linear LR warmup, in optimizer steps (0 disables)",
    )

    parser.add_argument(
        "--lr-decay-epochs",
        type=int,
        default=0,
        help=(
            "cosine decay horizon in epochs; 0 means follow --max-epochs. Do "
            "not hard-tie it: with a raised ceiling and patience stopping "
            "early, a horizon of --max-epochs leaves the cosine nearly flat "
            "over the epochs actually run"
        ),
    )

    parser.add_argument(
        "--lr-final-frac",
        type=float,
        default=0.05,
        help="cosine floor as a fraction of --lr",
    )

    parser.add_argument(
        "--supervision",
        choices=("causal", "as-of-corpus"),
        default="causal",
        help=(
            "which training labels the loss may see. 'causal' admits a row "
            "only once its FULL maturity horizon has elapsed by the end of "
            "training, which is what a live system at that cutoff would have "
            "had. 'as-of-corpus' keeps only the export's server-side clock, so "
            "training sees outcomes adjudicated 30-120 days after the training "
            "window closed -- not a leak into test, but not deployable "
            "evidence either. Use it for short-window smoke runs only"
        ),
    )

    parser.add_argument(
        "--bootstrap-cache",
        default="artifacts/bootstrap_cache.json",
        help=(
            "where the bootstrap SUMMARY is written after a successful "
            "pre-pass: the entity index, split cuts and fitted encoder, a few "
            "MB. The event stream itself is still never written to disk"
        ),
    )

    parser.add_argument(
        "--reuse-bootstrap",
        action="store_true",
        help=(
            "load --bootstrap-cache instead of re-reading the window to learn "
            "it. Refused unless the cached window parameters match this run "
            "exactly, because an index built over a different window maps "
            "entities to different dense ids and would corrupt every memory "
            "lookup without raising"
        ),
    )

    parser.add_argument(
        "--fast-bootstrap",
        action="store_true",
        help=(
            "OFF BY DEFAULT. Learn the entity index, split cuts and encoder "
            "from server-side aggregates instead of walking the window: the "
            "node pages for the index (275,774 vertices against 17.4M "
            "transactions), five page_size=1 point lookups for the cuts, and "
            "tfgnn_bootstrap_stats for the encoder. Turns a ~10 h pre-pass "
            "into minutes and needs that query installed. Its GSQL has not "
            "been executed against a live instance, so run "
            "`python -m tfgnn.stream.verify_bootstrap` on a small window "
            "first: it runs both paths and diffs every product. Note the "
            "entity index is a SUPERSET (every vertex, not only the window's "
            "active ones), so dense ids differ from the default path and the "
            "bootstrap cache is keyed by mode -- the two never share one"
        ),
    )

    parser.add_argument(
        "--no-tabular",
        action="store_true",
        help=(
            "skip the hgb_event_features reference model. It costs one extra pass over "
            "the stream, which is free when --max-replay-rows covers the "
            "window and a full REST re-paging when it does not"
        ),
    )

    parser.add_argument(
        "--prior-prevalence",
        type=float,
        default=0.001353,
        help=(
            "assumed fraud base rate used to initialize the output bias to "
            "log(pos_weight * p / (1-p)). The corpus-wide mature-row rate from "
            "docs/CORPUS_PROFILE.md section 2, supplied as a hyperparameter "
            "rather than measured from the stream, so it stays causal. 0 "
            "restores PyTorch's default bias (p ~= 0.5 on a 0.1% stream)"
        ),
    )

    parser.add_argument(
        "--grad-clip",
        type=float,
        default=1.0,
        help=(
            "gradient-norm clip. Was a dataclass default the CLI could not "
            "reach, so the artifact recorded a value that was never used"
        ),
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-5,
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
        "--readers",
        type=int,
        default=1,
        help=(
            "REST connections for the fill pass. 1 (the default) is ONE "
            "connection and therefore no concurrency and no extra load on the "
            "instance -- but it still goes through the ordered reader, which "
            "probes the installed catalog and uses the fused single-call page "
            "query when `make install-queries` has been run. That probe is the "
            "whole reason 1 is not the raw serial path: only the ordered "
            "reader can reach the fused query, and without it the fill issues "
            "three keyset queries per page regardless of what is installed. "
            "Above 1, the window is split into contiguous disjoint event_seq "
            "ranges walked by N threads and delivered in one verified stream "
            "order -- sound only because event_seq is measured dense and "
            "gap-free. RISK above 1: the instance is 64 GB holding ~40 GB of "
            "graph and has OOMed once under a SINGLE heavy query, so N readers "
            f"means N concurrent queries. 2-{SAFE_READERS} is the range this "
            "is written for; rehearse a higher N on a short window first. "
            "0 selects the raw serial generator, untouched, for isolating "
            "whether this machinery is at fault"
        ),
    )

    parser.add_argument(
        "--reader-buffer-pages",
        type=int,
        default=0,
        help=(
            "ceiling on pages held in the reorder buffer while --readers > 1 "
            "waits for a slow range. 0 means 2 x --readers, which lets each "
            "reader hold one finished page while fetching the next. This is "
            "the memory bound: ~3.3 MB per page at --page-size 10000, so the "
            "default at --readers 4 is ~26 MB, independent of window size"
        ),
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

    if args.select_window < 1:
        parser.error("--select-window must be at least 1 (1 = strict argmax)")

    if args.min_epochs < 1:
        parser.error("--min-epochs must be at least 1")

    if args.min_epochs > args.max_epochs:
        # Clamp rather than refuse. --min-epochs is a floor whose default is
        # tuned for a full run, and a deliberately small budget (`make smoke`
        # is EPOCHS=2) is a legitimate use, not a misconfiguration. Erroring
        # here would make the smoke target -- the first thing anyone runs
        # against a new instance -- fail on argument parsing.
        print(
            f"  note: --min-epochs {args.min_epochs} exceeds --max-epochs "
            f"{args.max_epochs}; clamping the floor to {args.max_epochs}"
        )
        args.min_epochs = args.max_epochs

    if args.quantile_sample_size < 1:
        parser.error("--quantile-sample-size must be at least 1")

    if args.readers < 1:
        parser.error("--readers must be at least 1 (1 is the serial path)")

    if args.reader_buffer_pages < 0:
        parser.error("--reader-buffer-pages must be 0 (auto) or positive")

    if args.readers > 1 and args.source != "remote":
        # The cached path reads Parquet already on disk; there is no REST call
        # to parallelize. Ignoring the flag silently would let someone believe
        # they had exercised the parallel reader when they had not.
        parser.error(
            f"--readers applies to --source remote only (got {args.source!r}); "
            "the cached path reads a local snapshot and issues no REST calls"
        )

    if args.readers > SAFE_READERS:
        # A warning, not a refusal: the safe N is a property of the instance,
        # which the client cannot measure. But it must be said out loud, once,
        # because the failure it invites is a server OOM that kills whatever
        # else is running against the same instance -- possibly another
        # training job -- and not a slow run.
        print(
            f"  WARNING: --readers {args.readers} exceeds the rehearsed "
            f"ceiling of {SAFE_READERS}. Each reader issues its own full scan "
            "of Payment_Transaction; this instance holds ~40 GB of graph in "
            "64 GB and has OOMed once under a single heavy query. Rehearse "
            "this N on a short window first."
        )

    if args.fast_bootstrap and args.source != "remote":
        # There is nothing to speed up on the cached path: it reads Parquet
        # already on disk. Silently ignoring the flag would let someone believe
        # they had exercised the fast path when they had not.
        parser.error(
            f"--fast-bootstrap applies to --source remote only (got "
            f"{args.source!r}); the cached path reads a local snapshot and "
            "never runs a bootstrap pass"
        )

    run(args)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
