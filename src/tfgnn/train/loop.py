"""One ordered pass over the stream per epoch.

ORDERING IS THE GUARANTEE, SO THE TRIPWIRE IS THE ARCHITECTURE
---------------------------------------------------------------
This model has no per-seed cutoff predicate to fall back on. "No future
information" holds because the stream is consumed in non-decreasing event order
and memory is read before it is written. That makes shuffling not a quality
regression but a silent destruction of the entire correctness argument -- and it
leaves an excellent loss curve behind, because a shuffled stream lets a card's
later transactions inform its earlier ones.

The previous pipeline asserted ordering *within* each batch, at three call
sites, and never compared batch N to batch N-1. `random.shuffle(batches)`, a
`DataLoader` with `shuffle=True`, or concatenating validation before train
passed every check it had. `StreamGuard` below is the missing comparison: one
scalar, checked at every seam, cleared only by an explicit `reset`.

MEMORY RESETS AT EPOCH START ONLY
----------------------------------
Never at a split boundary. Resetting at the validation boundary would score
validation from cold memory and depress the metric -- a train/serve mismatch
rather than a leak, but wrong either way. Warm-up rows update memory and are
never scored, and the only thing that keeps their labels out of training is that
memory carries no label information at all: `contract.FORBIDDEN` is what
protects that, and `assert_no_forbidden` is its enforcing reader.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
import time

import numpy as np
import torch
from torch import Tensor, nn

from tfgnn.model.fused import Batch, FusedFraudModel
from tfgnn.train import metrics


class OrderingViolation(RuntimeError):
    """The stream was consumed out of order. The run is invalid, not degraded."""


@dataclass(slots=True)
class StreamGuard:
    """Enforces non-decreasing event order ACROSS batch seams, not just within.

    `stream_seam_violations` is the gate name; it must read zero in the run
    manifest for any reported number to mean anything.
    """

    last_seq: int = -1
    last_ts_ms: int = -1
    batches: int = 0
    events: int = 0
    violations: int = 0

    def reset(self) -> None:
        self.last_seq = -1
        self.last_ts_ms = -1

    def check(self, event_seq: Tensor, ts_ms: Tensor) -> None:
        if event_seq.numel() == 0:
            return
        first_seq = int(event_seq[0])
        first_ts = int(ts_ms[0])

        # within the batch
        if bool((event_seq[1:] < event_seq[:-1]).any()):
            self.violations += 1
            raise OrderingViolation(
                f"batch {self.batches}: event_seq decreases inside the batch"
            )
        if bool((ts_ms[1:] < ts_ms[:-1]).any()):
            self.violations += 1
            raise OrderingViolation(
                f"batch {self.batches}: event_ts_ms decreases inside the batch"
            )

        # THE SEAM -- this is the comparison the previous pipeline lacked
        if first_seq <= self.last_seq:
            self.violations += 1
            raise OrderingViolation(
                f"batch {self.batches} starts at event_seq {first_seq}, but the "
                f"previous batch ended at {self.last_seq}. The batch list is "
                "shuffled or a split was concatenated out of order. Every "
                "temporal guarantee in this pipeline is void; the metrics from "
                "this run must be discarded rather than reported."
            )
        if first_ts < self.last_ts_ms:
            self.violations += 1
            raise OrderingViolation(
                f"batch {self.batches} starts at ts {first_ts} < previous end "
                f"{self.last_ts_ms}"
            )

        self.last_seq = int(event_seq[-1])
        self.last_ts_ms = int(ts_ms[-1])
        self.batches += 1
        self.events += int(event_seq.numel())


@dataclass(slots=True)
class EpochResult:
    split: str
    loss: float
    rows: int
    supervised: int
    seconds: float
    scores: np.ndarray | None = None
    labels: np.ndarray | None = None

    def report(self, resamples: int = 200) -> metrics.Report | None:
        if self.scores is None or self.labels is None or self.labels.sum() == 0:
            return None
        return metrics.report(self.labels, self.scores, resamples=resamples)


@dataclass(slots=True)
class TrainConfig:
    lr: float = 1e-3
    weight_decay: float = 1e-5
    grad_clip: float = 1.0
    #: Positive class weight in the loss. At 0.135% prevalence an unweighted
    #: BCE puts almost all of its mass on the negatives. Weighting is preferred
    #: over negative subsampling because it leaves the stream intact -- dropping
    #: negatives would break the memory update sequence, which is the one thing
    #: this architecture cannot afford to perturb.
    pos_weight: float = 50.0
    device: str = "cpu"


def _bce(logits: Tensor, y: Tensor, mask: Tensor, pos_weight: float) -> Tensor:
    """Weighted BCE over supervised rows only.

    `mask` is the label-maturity mask. An immature row still updates memory --
    it is a real event and withholding it would corrupt the stream -- but it
    contributes no gradient, because its `fraud_label` of 0 is a placeholder
    rather than an observation (`docs/CORPUS_PROFILE.md` section 2.1).
    """
    if not bool(mask.any()):
        return logits.sum() * 0.0
    w = torch.as_tensor(pos_weight, device=logits.device, dtype=logits.dtype)
    per_row = nn.functional.binary_cross_entropy_with_logits(
        logits[mask], y[mask], pos_weight=w, reduction="mean"
    )
    return per_row


def run_split(
    model: FusedFraudModel,
    batches: Iterable[Batch],
    split: str,
    guard: StreamGuard,
    config: TrainConfig,
    optimizer: torch.optim.Optimizer | None = None,
    collect_scores: bool = False,
    on_commit: "Callable[[Batch], None] | None" = None,
) -> EpochResult:
    """Consume one split in order.

    `optimizer is None` means no gradient: memory still updates (that is what
    warm-up is for, and what keeps validation from being scored cold), but no
    parameter moves.
    """
    training = optimizer is not None
    model.train(training)

    total_loss, n_rows, n_sup = 0.0, 0, 0
    all_scores: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    started = time.time()

    for batch in batches:
        guard.check(batch.event_seq, batch.t_ms)

        with torch.set_grad_enabled(training):
            logits = model(batch)
            # Warm-up is scored but never contributes loss, and the reason must
            # be stated: warm-up rows are sound ONLY because memory carries no
            # label information, so their outcomes cannot reach training.
            if split == "warmup":
                loss = logits.sum() * 0.0
            else:
                loss = _bce(logits, batch.y, batch.y_known, config.pos_weight)

        if training and split != "warmup":
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            optimizer.step()

        # WRITE, strictly after scoring. The neighbour buffers are written in
        # the same place as memory and for the same reason: an event must not
        # enter the neighbourhood that scored it any more than it may enter the
        # memory that scored it. One hook, so the two cannot drift apart.
        model.commit(batch)
        if on_commit is not None:
            on_commit(batch)
        model.detach_memory()

        total_loss += float(loss.detach()) * batch.size()
        n_rows += batch.size()
        n_sup += int(batch.y_known.sum())
        if collect_scores:
            all_scores.append(torch.sigmoid(logits.detach()).cpu().numpy())
            all_labels.append(batch.y.detach().cpu().numpy())

    return EpochResult(
        split=split,
        loss=total_loss / max(n_rows, 1),
        rows=n_rows,
        supervised=n_sup,
        seconds=time.time() - started,
        scores=np.concatenate(all_scores) if all_scores else None,
        labels=np.concatenate(all_labels) if all_labels else None,
    )


@dataclass(slots=True)
class Trainer:
    model: FusedFraudModel
    config: TrainConfig
    optimizer: torch.optim.Optimizer = field(init=False)
    guard: StreamGuard = field(default_factory=StreamGuard)

    def __post_init__(self) -> None:
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )

    def epoch(
        self,
        splits: dict[str, Iterator[Batch]],
        evaluate: tuple[str, ...] = ("validation",),
        on_commit: Callable[[Batch], None] | None = None,
    ) -> dict[str, EpochResult]:
        """One pass: warm-up, train, then whichever splits are being scored.

        Memory resets HERE and nowhere else.
        """
        self.model.reset_memory()
        self.guard.reset()

        results: dict[str, EpochResult] = {}
        for name in ("warmup", "train", "validation", "test"):
            if name not in splits:
                continue
            results[name] = run_split(
                self.model,
                splits[name],
                split=name,
                guard=self.guard,
                config=self.config,
                optimizer=self.optimizer if name in {"warmup", "train"} else None,
                collect_scores=name in evaluate,
                on_commit=on_commit,
            )
        return results

    def manifest(self) -> dict[str, object]:
        """The provenance a reported number must be accompanied by."""
        return {
            "stream_seam_violations": self.guard.violations,
            "batches_consumed": self.guard.batches,
            "events_consumed": self.guard.events,
            "memory_bytes": self.model.memory.bytes_held(),
            "ablation": {
                "use_raw": self.model.config.use_raw,
                "use_memory": self.model.config.use_memory,
                "use_relational": self.model.config.use_relational,
                "relational_reads_memory": self.model.config.relational_reads_memory,
            },
        }
