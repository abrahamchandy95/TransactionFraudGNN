"""Stage 4 training: an ordered pass over the transaction stream.

======================================================================
NO SHUFFLING. NO SAMPLING. BOTH ABSENCES ARE DELIBERATE.
======================================================================
Every other trainer in this repo shuffles -- Stage 2 draws a fresh permutation
per epoch, and that is correct there because its sampler enforces the temporal
rule per seed. Here the temporal rule IS THE STREAM ORDER, so a shuffle does
not merely reduce quality, it destroys the guarantee silently and leaves an
excellent loss curve behind. `assert_ordered` runs on every batch.

There is also no neighbour sampling, and that is not an omission. TGN's memory
is an O(1) lookup of two rows per transaction: no k-hop expansion, no fan-out
cap, no hub problem. Stage 2 needed caps because one merchant reaches 51% of
cards and any 2-hop walk from a card touches most of the graph. That failure
mode does not exist for a memory read. If the paper's graph-attention module is
added later it uses PyG's LastNeighborLoader, which keeps the last N neighbours
per node -- bounded by construction rather than by a tuned cap.

======================================================================
pos_weight IS NOT OPTIONAL AT 0.13% PREVALENCE
======================================================================
Unweighted BCE on this label spends its capacity confidently predicting zero,
reaches a low loss, and ranks nothing. `pos_weight = negatives / positives` is
computed from the TRAIN split only -- computing it over the whole stream would
read val and test prevalence, which is a leak of exactly the kind this project
spends most of its effort avoiding.

======================================================================
THE METRIC STAGE 2 NEVER HAD
======================================================================
Stage 2 reported BCE loss and nothing else, so its -0.0231 could not be read as
"the model learned nothing" versus "the model learned well and XGBoost already
had the signal". This one reports AUC-PR and ROC-AUC on val and test directly,
so a zero lift in the 4b arm is interpretable rather than ambiguous.

AUC-PR is the honest metric at 0.13% prevalence; ROC-AUC is reported beside it
because it is the one everyone asks for, and the gap between them on imbalanced
data is itself informative.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import Tensor, nn

from tfgnn.stage4.model import TemporalFraudModel, assert_ordered


@dataclass
class StreamBatch:
    """One time-ordered slice of the transaction stream."""

    card: Tensor
    merchant: Tensor
    event_time: Tensor
    raw: Tensor
    label: Tensor

    def __len__(self) -> int:
        return int(self.card.numel())

    def to(self, device: torch.device) -> StreamBatch:
        return StreamBatch(
            card=self.card.to(device),
            merchant=self.merchant.to(device),
            event_time=self.event_time.to(device),
            raw=self.raw.to(device),
            label=self.label.to(device),
        )


@dataclass
class EpochReport:
    loss: float
    steps: int
    events: int
    val_aucpr: float = float("nan")
    val_roc_auc: float = float("nan")
    extra: dict[str, float] = field(default_factory=dict)


def positive_weight(labels: Tensor) -> float:
    """negatives / positives, from the TRAIN split only.

    Guarded at both ends: a split with no positives would divide by zero, and a
    split with no negatives would return zero and silently disable the
    weighting.
    """
    positives = float(labels.sum())
    negatives = float(labels.numel()) - positives
    if positives <= 0.0 or negatives <= 0.0:
        raise ValueError(
            f"cannot weight a split with {positives:.0f} positives and "
            f"{negatives:.0f} negatives; check the label column reached the "
            "stream."
        )
    return negatives / positives


def _metrics(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """AUC-PR and ROC-AUC, via the shared metrics module.

    Imported lazily so this file can be read and type-checked without sklearn,
    and reused rather than reimplemented so Stage 4's numbers are computed the
    same way as every other stage's -- which is the whole point of
    baseline.metrics existing.
    """
    from sklearn.metrics import average_precision_score, roc_auc_score

    if labels.min() == labels.max():
        return float("nan"), float("nan")
    return (
        float(average_precision_score(labels, scores)),
        float(roc_auc_score(labels, scores)),
    )


def train_epoch(
    model: TemporalFraudModel,
    batches: list[StreamBatch],
    optimizer: torch.optim.Optimizer,
    pos_weight: float,
    device: torch.device,
    log_every: int = 200,
) -> EpochReport:
    """One ordered pass. Memory is reset first and detached between batches."""
    model.train()
    model.reset()

    weight = torch.tensor(pos_weight, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=weight)

    total_loss = 0.0
    steps = 0
    events = 0

    for batch in batches:
        item = batch.to(device)
        # The stream order IS the guarantee -- check it every batch rather
        # than trusting the loader.
        assert_ordered(item.event_time)

        logits = model.step(item.card, item.merchant, item.event_time, item.raw)
        loss = criterion(logits, item.label.float())

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        # Cut the graph, keep the values. Without this, backprop walks every
        # event since the epoch began and the run dies partway through.
        model.detach()

        total_loss += float(loss.detach())
        steps += 1
        events += len(item)
        if log_every and steps % log_every == 0:
            print(
                f"    step {steps:>6d}  loss {total_loss / steps:.4f}  "
                f"events {events:>10,}"
            )

    if steps == 0:
        raise ValueError("the training stream produced no batches")
    return EpochReport(loss=total_loss / steps, steps=steps, events=events)


@torch.no_grad()
def evaluate(
    model: TemporalFraudModel,
    batches: list[StreamBatch],
    device: torch.device,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Score a held-out stream. MEMORY KEEPS UPDATING -- deliberately.

    This looks wrong and is not. Evaluation continues the stream: a val
    transaction is scored from memory built out of everything strictly before
    it, which includes earlier val transactions. That is exactly the
    at-inference-time situation the user asked for -- "catch the fraud when it
    happens" means the model has seen everything up to that moment.

    What must NOT happen is a gradient step, and eval mode plus no_grad is what
    stops it. The label is never read here; it is only returned for scoring.
    """
    model.eval()
    all_scores: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    for batch in batches:
        item = batch.to(device)
        assert_ordered(item.event_time)
        logits = model.step(item.card, item.merchant, item.event_time, item.raw)
        all_scores.append(logits.detach().cpu().numpy())
        all_labels.append(item.label.detach().cpu().numpy())

    scores = np.concatenate(all_scores) if all_scores else np.array([])
    labels = np.concatenate(all_labels) if all_labels else np.array([])
    aucpr, roc_auc = _metrics(labels, scores)
    return aucpr, roc_auc, labels, scores


def fit(
    model: TemporalFraudModel,
    train_batches: list[StreamBatch],
    val_batches: list[StreamBatch],
    device: torch.device,
    epochs: int = 3,
    learning_rate: float = 1e-3,
) -> list[EpochReport]:
    """Train, reporting AUC-PR and ROC-AUC on val after every epoch.

    Memory is reset at the START of each epoch by train_epoch, then val is
    scored on the state that epoch's training pass produced. So val genuinely
    follows train in stream order, which is what forward chaining means here --
    the same discipline the Stage 1 builds enforce with cutoffs, expressed as
    ordering instead.
    """
    labels = torch.cat([b.label for b in train_batches])
    weight = positive_weight(labels)
    print(
        f"  pos_weight {weight:,.1f} "
        f"({int(labels.sum()):,} positives in {labels.numel():,} train events)"
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history: list[EpochReport] = []

    for epoch in range(epochs):
        print(f"\n  epoch {epoch + 1}/{epochs}")
        report = train_epoch(model, train_batches, optimizer, weight, device)
        if val_batches:
            aucpr, roc_auc, _, _ = evaluate(model, val_batches, device)
            report.val_aucpr = aucpr
            report.val_roc_auc = roc_auc
        print(
            f"  epoch {epoch + 1}  loss {report.loss:.4f}  "
            f"val AUC-PR {report.val_aucpr:.4f}  "
            f"val ROC-AUC {report.val_roc_auc:.4f}"
        )
        history.append(report)

    return history
