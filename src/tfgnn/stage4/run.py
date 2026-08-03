"""Stage 4 entry point: train the TGN, score it, export both heads.

    python -m tfgnn.stage4.run --epochs 3

WRITES
  artifacts/stage4/stage4_metrics.json   4a scores + per-epoch history
  artifacts/stage4/embeddings/           4b tables, one per node type

======================================================================
WHAT THE TWO NUMBERS MEAN, AND WHY THEY ARE NOT INTERCHANGEABLE
======================================================================
4a is the user's goal -- score a transaction as it arrives -- and it BREAKS D5
by training on the label. It is reported here, on its own, never inside the
XGBoost lift table, because an arm trained on the label is not comparable to
arms that were not.

4a's AUC-PR is also not directly comparable to an XGBoost arm's for a second
reason: `evaluate` keeps updating memory while scoring, because "catch it when
it happens" means the model has seen everything up to that moment. An XGBoost
arm scores a frozen model. Both are legitimate; they answer different
questions, and the difference must be stated wherever the number is.

4b is the comparable one. The embedding export never sees a label -- it is a
read of memory after a pass -- so `raw_plus_temporal_embeddings` sits in the
lift table beside Stage 2's -0.0231 and Stage 3's +0.3115 honestly.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from common.config import project_root
from tfgnn.stage4 import cugraph_sampler
from tfgnn.stage4.model import TemporalFraudModel
from tfgnn.stage4.stream import load_stream
from tfgnn.stage4.train import evaluate, fit

CARD_EMBED_PREFIX = "temb_c"
MERCHANT_EMBED_PREFIX = "temb_m"


def _device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4: temporal GNN (TGN)")
    # 50 with early stopping, not a fixed 3. The old 3 was inherited from Stage
    # 2's default and was arbitrary; every XGBoost arm in this project stops on
    # val with early_stopping_rounds: 50, and the TGN is held to the same rule.
    _ = parser.add_argument("--epochs", type=int, default=50)
    _ = parser.add_argument(
        "--patience", type=int, default=5,
        help="epochs without a val AUC-PR gain before stopping",
    )
    _ = parser.add_argument("--batch-size", type=int, default=4096)
    _ = parser.add_argument(
        "--no-attention", action="store_true",
        help="reduce to memory-only, which does NOT use the graph. The "
             "baseline it scored 0.3964 against; attention is the canonical "
             "TGN and is on by default.",
    )
    _ = parser.add_argument("--neighbours", type=int, default=10)
    _ = parser.add_argument("--memory-dim", type=int, default=100)
    _ = parser.add_argument("--time-dim", type=int, default=100)
    _ = parser.add_argument("--lr", type=float, default=1e-3)
    _ = parser.add_argument("--device", type=str, default="auto")
    _ = parser.add_argument(
        "--limit", type=int, default=None, help="first N events only, for a smoke"
    )
    _ = parser.add_argument(
        "--out-dir", type=Path, default=Path("artifacts/stage4")
    )
    _ = parser.add_argument(
        "--objective", choices=("fraud", "link"), default="fraud",
        help="fraud = 4a, the supervised head, BREAKS D5. link = 4b, "
             "self-supervised link prediction, D5-COMPLIANT and the only "
             "version whose embeddings belong in the XGBoost lift table.",
    )
    args = parser.parse_args()

    device = _device(str(args.device))
    print(f"device: {device}")
    # PRINTED, not assumed. This project believed cuGraph was in use while it
    # was PyG throughout; a run log should say which.
    print(cugraph_sampler.describe())

    stream = load_stream(batch_size=int(args.batch_size), limit=args.limit)
    model = TemporalFraudModel(
        stream.space,
        raw_dim=stream.raw_dim,
        memory_dim=int(args.memory_dim),
        time_dim=int(args.time_dim),
        neighbours=int(args.neighbours),
        attention=not bool(args.no_attention),
    ).to(device)
    model.objective = str(args.objective)

    print("\n=== 4a: supervised fraud head (BREAKS D5 by design) ===")
    history = fit(
        model,
        stream.train,
        stream.val,
        device,
        epochs=int(args.epochs),
        learning_rate=float(args.lr),
        patience=int(args.patience),
    )

    test_aucpr, test_roc, labels, scores = evaluate(model, stream.test, device)
    base = float(labels.mean()) if labels.size else float("nan")
    print(
        f"\n4a TEST  AUC-PR {test_aucpr:.4f}  ROC-AUC {test_roc:.4f}  "
        f"base rate {base:.5f}  lift {test_aucpr / base:.1f}x"
    )

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = project_root() / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 4b: memory read out per entity, no label anywhere on this path ----
    print("\n=== 4b: embedding export for raw_plus_temporal_embeddings ===")
    card_memory, merchant_memory = model.entity_embeddings()
    embed_dir = out_dir / "embeddings"
    embed_dir.mkdir(parents=True, exist_ok=True)
    # Cleared first, for the same reason Stage 2's export now is: the reader
    # concatenates whatever it finds, so a leftover joins silently.
    for stale in sorted(embed_dir.glob("*.parquet")):
        stale.unlink()
    _write_embeddings(embed_dir, card_memory, merchant_memory, stream)

    payload = {
        "model": "TGN",
        "objective": str(args.objective),
        "breaks_d5": str(args.objective) == "fraud",
        "cugraph": cugraph_sampler.available(),
        "d5_note": (
            "4a trains on the fraud label. Not comparable to Stage 2's arms on "
            "that axis, and never reported inside the XGBoost lift table."
        ),
        "scoring_note": (
            "4a evaluation keeps updating memory while scoring, which is the "
            "at-arrival situation. An XGBoost arm scores a frozen model; the "
            "two answer different questions."
        ),
        "epochs_max": int(args.epochs),
        "epochs_run": len(history),
        "patience": int(args.patience),
        "memory_dim": int(args.memory_dim),
        "time_dim": int(args.time_dim),
        "attention": not bool(args.no_attention),
        "neighbours": int(args.neighbours),
        "raw_dim": stream.raw_dim,
        "events": stream.n_events,
        "n_cards": stream.space.n_cards,
        "n_merchants": stream.space.n_merchants,
        "test_aucpr": test_aucpr,
        "test_roc_auc": test_roc,
        "test_base_rate": base,
        "history": [
            {
                "loss": r.loss,
                "steps": r.steps,
                "events": r.events,
                "val_aucpr": r.val_aucpr,
                "val_roc_auc": r.val_roc_auc,
                "median_step_ms": r.median_step_ms,
                "wall_seconds": r.wall_seconds,
            }
            for r in history
        ],
    }
    metrics = out_dir / "stage4_metrics.json"
    _ = metrics.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {metrics}")


def _write_embeddings(
    directory: Path,
    card_memory: torch.Tensor,
    merchant_memory: torch.Tensor,
    stream: object,
) -> None:
    """One parquet per node type, keyed for the XGBoost join.

    Keys are the ORIGINAL card_number / merchant_id, recovered from the
    stream's index order -- a positional assumption here would give every
    entity another entity's memory, which trains and scores without error.
    """
    import pandas as pd

    from tfgnn.stage4.stream import Stream

    assert isinstance(stream, Stream)
    for node_type, memory, prefix, keys in (
        ("Card", card_memory, CARD_EMBED_PREFIX, stream.card_keys),
        ("Merchant", merchant_memory, MERCHANT_EMBED_PREFIX, stream.merchant_keys),
    ):
        block = memory.detach().cpu().numpy().astype(np.float32)
        frame = pd.DataFrame(
            block, columns=[f"{prefix}_{i}" for i in range(block.shape[1])]
        )
        frame.insert(0, "_key", pd.Series(keys, dtype="string"))
        path = directory / f"{node_type}__stage4.parquet"
        frame.to_parquet(path, index=False)
        print(f"  {node_type:<10s} {len(frame):>8,} rows x {block.shape[1]} dims")


if __name__ == "__main__":
    main()
