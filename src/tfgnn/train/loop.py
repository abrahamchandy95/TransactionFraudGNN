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

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
import math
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

    `stream_seam_violations` READING ZERO PROVES NOTHING BY ITSELF, and the
    manifest used to present it as though it did. Every branch in `check`
    increments the counter and then immediately raises, so a run that completes
    at all necessarily reports zero: the field is a tautology, not a passed
    test. What actually enforces ordering is that the exception is fatal.

    That is a strictly stronger guarantee than a counter would be -- an
    out-of-order stream cannot produce a number at all -- but it has to be
    described accurately, because a reader auditing the manifest for evidence
    that the ordering held will otherwise find a green light that was wired to
    always be green. The manifest therefore reports
    `ordering_enforcement: "raise"` alongside the count.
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

    # -- learning-rate schedule -------------------------------------------
    # There was none: a flat 1e-3 for every step of every epoch. At ~270
    # optimizer steps per epoch that leaves the weights at each epoch boundary
    # sitting wherever an undamped random walk happened to end, which is one
    # reason the validation curve moves more between adjacent epochs than the
    # epochs differ in quality.
    #
    # Warmup is justified by Adam's second-moment estimate, which is badly
    # conditioned over its first few hundred steps -- NOT by cold memory, which
    # resets every epoch and would be unaffected by the learning rate anyway.
    lr_warmup_steps: int = 200
    #: Floor as a fraction of `lr`, reached at `lr_decay_epochs`.
    lr_final_frac: float = 0.05
    #: Cosine horizon, in EPOCHS. Epoch granularity is deliberate: steps per
    #: epoch cannot be known in advance because `batches()` cuts inside pages
    #: and `reschedule` jitters the first chunk each epoch.
    lr_decay_epochs: int = 20


def prior_logit(prevalence: float, pos_weight: float) -> float:
    """Where the output bias should start: `log(w * pi / (1 - pi))`.

    The head opens at whatever `nn.Linear`'s default bias says, which is
    p ~= 0.5. Against a base rate near 0.1% that is off by roughly seven
    logits, and the first epochs are spent relocating the output level rather
    than learning anything about fraud -- visible in every trace here as a first
    epoch far below the second.

    `pos_weight` BELONGS IN THIS FORMULA and omitting it is the easy mistake.
    Weighted BCE does not converge to the data prevalence; at the population
    optimum it converges to `w*pi / (w*pi + 1 - pi)`. Initializing at the
    unweighted logit would just relocate the error rather than remove it. At
    pi = 0.001353 and w = 50 the correct value is -2.694, not -6.605.

    `prevalence` MUST come from the training window. Passing the test
    prevalence would be a small leak, and one no metric here would catch.
    """
    prevalence = min(max(prevalence, 1e-12), 1.0 - 1e-12)
    odds = pos_weight * prevalence / (1.0 - prevalence)
    return float(math.log(odds))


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
    step_fn: "Callable[[], Tensor] | None" = None,
) -> EpochResult:
    """Consume one split in order.

    `optimizer is None` means no gradient: memory still updates (that is what
    warm-up is for, and what keeps validation from being scored cold), but no
    parameter moves.

    `step_fn` is `Trainer.step` -- clip, set the scheduled learning rate, apply.
    It is threaded through rather than reached for directly so that this path
    and `stream_run`'s cannot drift into applying different schedules; when it
    is None the behaviour falls back to a bare clip-and-step at a flat rate.
    Its return value (the pre-clip gradient norm) is a device tensor and is
    deliberately not read here -- doing so would sync the host every step.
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
            if step_fn is not None:
                step_fn()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
                optimizer.step()

        # WRITE, strictly after scoring. The neighbor buffers are written in
        # the same place as memory and for the same reason: an event must not
        # enter the neighborhood that scored it any more than it may enter the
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
    #: Declared fields, not attributes assigned in `__post_init__` -- this
    #: dataclass is `slots=True` and would reject the latter.
    global_step: int = 0
    epoch_index: int = 0

    def __post_init__(self) -> None:
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )

    # -- learning rate ----------------------------------------------------

    def begin_epoch(self, epoch: int) -> None:
        """Advance the cosine. Call once per epoch, before the first batch."""
        self.epoch_index = max(epoch - 1, 0)

    def current_lr(self) -> float:
        """Warmup (per step) composed with cosine decay (per epoch).

        Both live here rather than in a `torch.optim.lr_scheduler`, because a
        scheduler stepped at two different granularities is the classic way to
        emit the ordering warning and then silently apply the wrong rate.
        """
        cfg = self.config
        scale = 1.0
        if cfg.lr_warmup_steps > 0 and self.global_step < cfg.lr_warmup_steps:
            # +1 so step 0 gets a non-zero rate rather than freezing the model.
            scale = (self.global_step + 1) / cfg.lr_warmup_steps
        horizon = max(cfg.lr_decay_epochs, 1)
        progress = min(self.epoch_index / horizon, 1.0)
        cosine = cfg.lr_final_frac + (1.0 - cfg.lr_final_frac) * 0.5 * (
            1.0 + math.cos(math.pi * progress)
        )
        return cfg.lr * scale * cosine

    def step(self) -> Tensor:
        """Clip, set the rate, and apply. Returns the pre-clip gradient norm.

        The return value is the only way to tell "clipping fires occasionally"
        from "clipping fires every step", and the second case means the clip
        threshold -- not the learning rate -- is the real step size.

        It is returned as a TENSOR, still on the device, deliberately.
        `float()` on it would be a `.item()`, i.e. a host sync on every
        optimizer step -- roughly 270 forced stalls per epoch on CUDA, paid
        whether or not any caller reads the value. Callers that want the number
        convert it themselves, outside the hot path.
        """
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.config.grad_clip
        )
        lr = self.current_lr()
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.optimizer.step()
        self.global_step += 1
        return grad_norm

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
        self.begin_epoch(self.epoch_index + 1)

        results: dict[str, EpochResult] = {}
        for name in ("warmup", "train", "validation", "test"):
            if name not in splits:
                continue
            training = name in {"warmup", "train"}
            results[name] = run_split(
                self.model,
                splits[name],
                split=name,
                guard=self.guard,
                config=self.config,
                optimizer=self.optimizer if training else None,
                collect_scores=name in evaluate,
                on_commit=on_commit,
                step_fn=self.step if training else None,
            )
        return results

    def manifest(self) -> dict[str, object]:
        """The provenance a reported number must be accompanied by."""
        return {
            "stream_seam_violations": self.guard.violations,
            # How ordering is actually enforced. Without this the zero above
            # reads as a passed check rather than as a consequence of the run
            # having completed -- see StreamGuard's docstring.
            "ordering_enforcement": "raise",
            # CUMULATIVE across every pass, not row counts: `events_consumed`
            # on an N-epoch run is roughly N x the window size, and has been
            # misread as a corpus size.
            "batches_consumed_cumulative": self.guard.batches,
            "events_consumed_cumulative": self.guard.events,
            "batches_consumed": self.guard.batches,
            "events_consumed": self.guard.events,
            "memory_bytes": self.model.memory.bytes_held(),
            "ablation": {
                "use_event_features": self.model.config.use_event_features,
                "use_memory": self.model.config.use_memory,
                "use_relational": self.model.config.use_relational,
                "relational_reads_memory": self.model.config.relational_reads_memory,
            },
        }
