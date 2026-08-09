"""Persist the remote bootstrap's SUMMARY, so a crash does not cost the pass.

WHY THIS EXISTS
---------------
`bootstrap_remote` reads the whole window once to learn three things: the entity
index, the four split cut timestamps, and the train-only encoder. On a 17M-row
window that pass is ~8 hours of REST traffic -- and it was held only in the
process's heap, so a dropped connection at hour 14 discarded it entirely and the
next attempt started from zero. That happened, and it cost a night.

Remote training's "writes nothing locally" property is a real and deliberate
one: it exists so the pipeline never materialises a local copy of the event
stream. That principle is about the DATA -- gigabytes of transaction rows. It
was over-applied to the derived summary, which is a few megabytes:

    entity index   275,774 str->int mappings across Card/Merchant/Device
    split plan     four windows and two clocks
    encoder        vocabularies, moments, and one quantile grid

Caching that breaks no principle worth keeping. The event stream is still never
written; only what was LEARNED from it is.

SAFETY
------
Three rules, because this must not be able to break a run that would otherwise
have succeeded.

0. **`save` takes its payload as `result`, not `bootstrap`.** That reads worse
   and is deliberate. The window key carries a `bootstrap_impl` field, and while
   the parameter was named `bootstrap` the call
   `save(path, bootstrap, **window_key)` bound the same name twice and raised
   `TypeError` -- at CALL BINDING, so the try/except below could not catch it,
   on the DEFAULT path, immediately after a ten-hour pre-pass and before a
   single training step. Caught in review, never shipped. Do not rename it back.

1. **Writing is best-effort.** Any failure warns and continues. A run that
   trains correctly but cannot write its cache is still a correct run.
2. **Reading is opt-in and validated.** `--reuse-bootstrap` is off by default,
   and a cache whose window parameters differ from the current run's is refused
   rather than adapted. Silently reusing an index built over a different window
   would corrupt every entity id in the run.
"""

import json
from pathlib import Path

import numpy as np

from tfgnn.data.load import Encoder
from tfgnn.data.splits import SplitPlan, Window

#: Bumped whenever the on-disk shape changes. An older file is refused, not
#: guessed at.
FORMAT_VERSION = 1


def _window_key(
    *,
    cutoff_seq: int,
    start_after_seq: int,
    stop_after_seq: int | None,
    labels_as_of_seq: int,
    labels_as_of_ts_ms: int,
    drop_columns: tuple[str, ...],
    bootstrap_impl: str = "remote",
) -> dict:
    """Everything that changes what a bootstrap would learn.

    `drop_columns` is in here because an ablation control fits a DIFFERENT
    encoder over the same window, and reusing the full-column one would silently
    hand the control the very feature it exists to remove.

    `bootstrap_impl` names the implementation -- "remote" for the walking
    `bootstrap_remote`, "fast" for `fast_bootstrap`. It is NOT a cosmetic tag.
    The two produce entity indexes over different id sets (`fast_bootstrap`
    pages every vertex, `bootstrap_remote` keeps only the window's active ones),
    and both assign dense ids by `sorted(ids)` then `enumerate`, so the SAME
    entity gets a DIFFERENT dense id under each. Loading one path's cache on the
    other would remap every memory row without raising anything -- the exact
    corruption the window check exists to prevent. An older cache written before
    this key existed simply mismatches and is re-run, which is the safe
    direction.
    """
    return {
        "cutoff_seq": cutoff_seq,
        "start_after_seq": start_after_seq,
        "stop_after_seq": stop_after_seq,
        "labels_as_of_seq": labels_as_of_seq,
        "labels_as_of_ts_ms": labels_as_of_ts_ms,
        "drop_columns": sorted(drop_columns),
        "bootstrap_impl": bootstrap_impl,
    }


def _encoder_to_json(encoder: Encoder) -> dict:
    return {
        "vocab": encoder.vocab,
        "mean": encoder.mean,
        "std": encoder.std,
        "numeric": list(encoder.numeric),
        "categorical": list(encoder.categorical),
        "dropped": list(encoder.dropped),
        "ple_edges": {k: np.asarray(v).tolist() for k, v in encoder.ple_edges.items()},
        "log_mean": encoder.log_mean,
        "log_std": encoder.log_std,
    }


def _encoder_from_json(blob: dict) -> Encoder:
    return Encoder(
        vocab={k: dict(v) for k, v in blob["vocab"].items()},
        mean=dict(blob["mean"]),
        std=dict(blob["std"]),
        numeric=tuple(blob["numeric"]),
        categorical=tuple(blob["categorical"]),
        dropped=tuple(blob["dropped"]),
        ple_edges={
            k: np.asarray(v, dtype=np.float64) for k, v in blob["ple_edges"].items()
        },
        log_mean=dict(blob["log_mean"]),
        log_std=dict(blob["log_std"]),
    )


def _plan_to_json(plan: SplitPlan) -> dict:
    return {
        "windows": {
            w.name: {"start_ts_ms": w.start_ts_ms, "end_ts_ms": w.end_ts_ms}
            for w in plan.windows()
        },
        "training_labels_as_of_ts_ms": plan.training_labels_as_of_ts_ms,
        "evaluation_labels_as_of_ts_ms": plan.evaluation_labels_as_of_ts_ms,
        "labels_pre_filtered": plan.labels_pre_filtered,
    }


def _plan_from_json(blob: dict) -> SplitPlan:
    windows = blob["windows"]
    plan = SplitPlan(
        warmup=Window("warmup", **windows["warmup"]),
        train=Window("train", **windows["train"]),
        validation=Window("validation", **windows["validation"]),
        test=Window("test", **windows["test"]),
        training_labels_as_of_ts_ms=blob["training_labels_as_of_ts_ms"],
        evaluation_labels_as_of_ts_ms=blob["evaluation_labels_as_of_ts_ms"],
        labels_pre_filtered=blob["labels_pre_filtered"],
    )
    plan.validate()
    return plan


def save(path: Path, result, **window) -> None:
    """Best-effort. A failure here must never fail a run that is otherwise fine."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": FORMAT_VERSION,
            "window": _window_key(**window),
            "rows": result.rows,
            "index": result.index,
            "plan": _plan_to_json(result.plan),
            "encoder": _encoder_to_json(result.encoder),
        }
        # Write beside the target and rename, so an interrupted write cannot
        # leave a half-file that a later run would try to load.
        staging = path.with_suffix(path.suffix + ".partial")
        staging.write_text(json.dumps(payload))
        staging.replace(path)
        size_mb = path.stat().st_size / 1e6
        print(
            f"  bootstrap cached -> {path} ({size_mb:.1f} MB). "
            f"Re-run with --reuse-bootstrap to skip this pass."
        )
    except Exception as exc:  # noqa: BLE001 -- writing a cache is never fatal
        print(f"  note: could not cache the bootstrap ({type(exc).__name__}: {exc})")


def load(path: Path, **window):
    """Return a RemoteBootstrap, or None if the cache is absent or mismatched."""
    from tfgnn.stream.source import RemoteBootstrap

    if not path.is_file():
        print(f"  --reuse-bootstrap: no cache at {path}; running the full pass")
        return None
    try:
        payload = json.loads(path.read_text())
    except Exception as exc:  # noqa: BLE001
        print(f"  --reuse-bootstrap: {path} is unreadable ({exc}); running the full pass")
        return None

    if payload.get("format_version") != FORMAT_VERSION:
        print(
            f"  --reuse-bootstrap: {path} is format "
            f"{payload.get('format_version')}, this build expects "
            f"{FORMAT_VERSION}; running the full pass"
        )
        return None

    expected = _window_key(**window)

    cached_window = dict(payload.get("window") or {})
    # ONE FIELD, ONE DIRECTION, AND IT IS HISTORY RATHER THAN ASSUMPTION.
    #
    # `bootstrap_impl` was added to this key AFTER the first caches were
    # written, and adding a field to a comparison silently invalidates every
    # cache that predates it. That is not hypothetical: a ten-hour remote
    # bootstrap completed, wrote its cache, and was then refused by a client
    # that had merely been updated -- the user was told to re-run the whole
    # pass for a cache that was perfectly good.
    #
    # Defaulting the absent field is safe because `fast_bootstrap` DID NOT
    # EXIST in any commit that could have written a key without it (verified
    # against the tree, not assumed). So a cache missing this field was
    # necessarily written by `bootstrap_remote`, and saying so restores a
    # valid cache without weakening anything: every other field must still
    # match exactly, and a cache that DOES carry the field is compared on it
    # as before, which is what keeps the two implementations' incompatible
    # entity ids apart.
    if "bootstrap_impl" not in cached_window:
        cached_window["bootstrap_impl"] = "remote"
        print(
            "  --reuse-bootstrap: this cache predates the bootstrap_impl key; "
            "it can only have come from the remote pass, so it is read as "
            "such."
        )

    if cached_window != expected:
        # REFUSE rather than adapt. An index built over a different window maps
        # entity ids to different dense positions, so reusing it would corrupt
        # every memory lookup in the run without raising anything.
        print(
            "  --reuse-bootstrap: cached window does not match this run.\n"
            f"    cached: {cached_window}\n"
            f"    wanted: {expected}\n"
            "  Running the full pass."
        )
        return None

    try:
        bootstrap = RemoteBootstrap(
            index={k: {str(i): int(j) for i, j in v.items()}
                   for k, v in payload["index"].items()},
            plan=_plan_from_json(payload["plan"]),
            encoder=_encoder_from_json(payload["encoder"]),
            rows=int(payload["rows"]),
        )
    except Exception as exc:  # noqa: BLE001
        print(f"  --reuse-bootstrap: {path} failed to load ({exc}); running the full pass")
        return None

    counts = ", ".join(f"{k} {len(v):,}" for k, v in bootstrap.index.items())
    print(
        f"  REUSING the cached bootstrap from {path}\n"
        f"    {bootstrap.rows:,} rows, entities: {counts}\n"
        f"    This skips the pre-pass entirely. The training stream is still "
        f"read from TigerGraph."
    )
    return bootstrap
