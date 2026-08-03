"""Load and validate the assembled Stage-1 training matrix.

WHAT CHANGED, AND THE SECOND ONE IS THE IMPORTANT ONE
-----------------------------------------------------
1. The source is the assembled matrix from ``tfgnn.tigergraph.assemble``, not a
   wide export. Feature columns are the star-schema join's output, prefixed by
   dimension.

2. NaN IS NOW LEGAL AND EXPECTED. The previous loader raised on any non-finite
   value in a numeric column::

       if not np.isfinite(values).all():
           raise ValueError("numeric columns contain NaN or infinite values")

   Under schema r3 that check rejects every correct export. A card that this
   build did not see has no history under the cutoff, so every number for it is
   unknown; the -1 sentinel exists specifically so it can arrive as NaN.
   ``export_card_features``' header is blunt about the alternative: ``Absent
   from this table means NaN after the join, which is what you want. DO NOT
   left-join and fillna(0).`` Zero-filling makes "unseen" a value, and unseen
   correlates with "appears later in time".

WHAT IS STILL CHECKED
---------------------
The two things NaN does not excuse:

* ``>1e30`` magnitudes. An uninitialised ``MinAccum<FLOAT>`` holds roughly
  3.4e38, and which rows receive it correlates with which entities are unseen,
  which correlates with time. The rewritten queries do not have that defect;
  this is the tripwire that says one came back.
* ``+/-inf``. A division by a zero count would produce it.

A fully-NaN column is reported, not rejected: it is the correct output for a
feature whose producing query was disabled, and a column that appears and
disappears between builds is worse than a column of NaN.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import NotRequired, SupportsFloat, SupportsInt, TypedDict, cast

import numpy as np
import pandas as pd
import pyarrow.dataset as pads
from pydantic import TypeAdapter

from common.config import load_config, project_root
from tfgnn.features_meta import (
    ALL_FEATURE_COLUMNS,
    ASSEMBLED_COLUMNS,
    FACT_CATEGORICAL,
    FACT_ID,
    LABEL,
    METADATA_COLUMNS,
    SPLIT,
)


class DataSource(TypedDict):
    matrix_dir: str
    require_all_feature_columns: bool
    # Where Stage 2's embedding tables live. Optional, defaulting to the
    # project-anchored path, because production has exactly one location and
    # config.yaml should not have to name it.
    #
    # IT IS OVERRIDABLE SO THE OFFLINE SMOKE CAN BE HERMETIC. It used to be
    # hardcoded, so the smoke -- which builds a synthetic matrix in a temp
    # workspace -- read the developer's REAL artifacts/stage2/embeddings.
    # Those tables key on real card_numbers and real build_ids, so on any
    # machine that had run Stage 2 the smoke joined 128 all-NaN columns and
    # trained its embedding arm on them. It passed, every time, having tested
    # nothing. The null-share gate below is what surfaced it.
    embeddings_dir: NotRequired[str]

    # Stage 4's TGN read-out, overridable for the same hermeticity reason. A
    # SEPARATE key because the two families feed different arms: pointing one
    # directory at both is what made `raw_plus_temporal_embeddings` report Stage
    # 2's R-GCN vectors under the TGN's name.
    temporal_embeddings_dir: NotRequired[str]


DATASOURCE_ADAPTER = TypeAdapter(DataSource)

# An uninitialised MinAccum<FLOAT> holds ~3.4e38.
_ACCUMULATOR_DEFAULT = 1.0e30

# Above this share of rows with no Stage 2 embedding, the tables are assumed to
# describe a different matrix rather than an unusually inductive one. See
# _attach_embeddings for why it is loose: the honest value is 0.0% and the
# failure value is near 1.0, with nothing meaningful in between.
_EMBEDDING_NULL_LIMIT = 0.60


def _resolve(path_value: str) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else project_root() / path


def _parquet_files(root: Path) -> list[Path]:
    if root.is_file() and root.suffix == ".parquet":
        return [root]
    if not root.is_dir():
        raise FileNotFoundError(
            f"the assembled matrix does not exist: {root}. Run "
            "`python -m tfgnn.tigergraph.assemble` first."
        )
    files = sorted(root.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no Parquet parts below: {root}")
    return files


def _require(frame: pd.DataFrame, required: Iterable[str], label: str) -> None:
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"the assembled matrix is missing {label}: {missing}")


def _validate(frame: pd.DataFrame, require_features: bool) -> None:
    _require(frame, METADATA_COLUMNS + [LABEL, SPLIT], "required columns")
    if require_features:
        _require(frame, ALL_FEATURE_COLUMNS, "feature columns")

    if frame[FACT_ID].isna().any():
        raise ValueError(f"{FACT_ID} contains null values")
    duplicates = int(cast(SupportsInt, frame[FACT_ID].duplicated().sum()))
    if duplicates:
        raise ValueError(f"{FACT_ID} is not unique: {duplicates:,} duplicates")

    labels = set(frame[LABEL].dropna().astype(int).unique().tolist())
    if not labels.issubset({0, 1}):
        raise ValueError(f"{LABEL} must be binary; observed {sorted(labels)}")

    present = [name for name in ALL_FEATURE_COLUMNS if name in frame.columns]
    numeric = [name for name in present if name not in set(FACT_CATEGORICAL)]
    if not numeric:
        return

    block = frame[numeric].to_numpy(dtype="float64", copy=False)
    finite = np.isfinite(block)

    infinite = int((~finite & ~np.isnan(block)).sum())
    if infinite:
        raise ValueError(
            f"{infinite:,} numeric feature values are +/-inf. A count of zero "
            "reached a divisor somewhere; find it rather than clipping it."
        )

    huge = int((np.abs(np.where(finite, block, 0.0)) > _ACCUMULATOR_DEFAULT).sum())
    if huge:
        columns = [
            name
            for index, name in enumerate(numeric)
            if bool(
                (
                    np.abs(
                        np.where(finite[:, index], block[:, index], 0.0)
                    )
                    > _ACCUMULATOR_DEFAULT
                ).any()
            )
        ]
        raise ValueError(
            f"{huge:,} values exceed 1e30 in {columns}. That is an "
            "uninitialised MinAccum<FLOAT> reaching the matrix, and which rows "
            "get it correlates with which entities are unseen, which "
            "correlates with time."
        )

    nulls = frame[numeric].isna().mean()
    empty = sorted(nulls.index[nulls >= 1.0].astype(str).tolist())
    if empty:
        print(
            f"  {len(empty)} feature columns are NaN on every row (their "
            "producing query did not run):"
        )
        for name in empty:
            print(f"    {name}")
    partial = nulls[(nulls > 0.0) & (nulls < 1.0)].sort_values(ascending=False)
    if len(partial):
        print("  highest partial null fractions:")
        for name, fraction in partial.head(8).items():
            print(f"    {str(name):<40s} {float(cast(SupportsFloat, fraction)):.4f}")


def _attach_embedding_family(
    frame: pd.DataFrame,
    embeddings_dir: str,
    card_prefix: str,
    merchant_prefix: str,
    family: str,
) -> tuple[pd.DataFrame, list[str]]:
    """Join ONE embedding family if it exists, and return the columns it added.

    ======================================================================
    TWO FAMILIES SHARE THIS BODY, AND THEY USED TO SHARE THE REGISTRY TOO
    ======================================================================
    Stage 2's R-GCN tables are `cemb_`/`memb_` under artifacts/stage2/embeddings;
    Stage 4's TGN memory read-out is `temb_c`/`temb_m` under
    artifacts/stage4/embeddings. This function knew only the first: one
    directory, Stage 2's prefixes, one global registry. So
    `raw_plus_temporal_embeddings` -- the arm named for the TGN -- was fed Stage
    2's R-GCN vectors, and the number reported as the TGN's contribution was
    `raw_plus_temporal + R-GCN`. Parameterised, each arm gets its own encoder.

    Absent embeddings are NOT an error: three of the four arms do not use them,
    and Stage 1 must keep running before Stage 2 has ever been trained. When the
    tables are missing this returns the frame untouched and
    `raw_plus_embeddings` then fails with a message telling you to run Stage 2 --
    which is better than silently training a duplicate of raw_plus_graph and
    reporting it as the GNN arm.

    *** THE JOIN IS ON (key, build_id). *** The embedding for a card differs per
    snapshot, and joining on card_number alone would attach whichever build
    sorted first -- a leak whenever that build is later than the row, and it
    would silently undo the forward-chaining fix that turned the graph lift
    positive.
    """
    # Project-anchored, not cwd-anchored, and that distinction is load-bearing
    # HERE specifically: a miss returns the frame untouched, so reading the
    # wrong directory is indistinguishable from "Stage 2 has not run" -- the
    # embedding arm would quietly report a duplicate of raw_plus_graph. Every
    # other path in this module already resolves through _resolve; this one
    # was the exception.
    directory = _resolve(embeddings_dir)
    if not directory.is_dir():
        return frame, []

    added: list[str] = []
    for node_type, key_column, prefix in (
        ("Card", "card_number", card_prefix),
        ("Merchant", "merchant_id", merchant_prefix),
    ):
        parts = sorted(directory.glob(f"{node_type}__*.parquet"))
        if not parts:
            continue
        stacked = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
        stacked = stacked.rename(columns={"_key": key_column})
        # NAMED, not a KeyError from .astype two lines down. Stage 4 exported a
        # single global table with no build_id at all until 2026-08-03, and the
        # failure that produced was an unexplained KeyError deep in a join.
        if "build_id" not in stacked.columns:
            raise ValueError(
                f"{family} embedding tables in {directory} have no `build_id` "
                "column. The join is on (key, build_id) because a card's "
                "embedding differs per snapshot -- an export with one global "
                "state cannot be joined without attaching post-cutoff "
                "information to earlier rows. Re-export with per-build "
                "snapshots."
            )
        stacked[key_column] = stacked[key_column].astype("string")
        stacked["build_id"] = stacked["build_id"].astype("string")
        before = len(frame)
        frame = frame.merge(stacked, how="left", on=[key_column, "build_id"])
        if len(frame) != before:
            raise RuntimeError(
                f"joining {node_type} embeddings changed the row count "
                f"{before:,} -> {len(frame):,}. Some (key, build_id) is "
                "duplicated in the embedding tables."
            )
        added.extend(c for c in stacked.columns if c.startswith(prefix))

    if added:
        null_share = float(frame[added[0]].isna().mean())
        print(
            f"joined {len(added)} {family} embedding columns from {directory} "
            f"({null_share:.1%} of rows have no embedding -- an entity the "
            "snapshot never saw, which is the inductive case and stays NaN)"
        )
        # A GATE, not a note (2026-08-02). This number was computed and
        # printed and nothing acted on it, which made it useless in the one
        # case it exists for: embeddings that do not correspond to this
        # matrix. The join is on (key, build_id), so a mismatched set does not
        # error -- it MISSES, and a near-total miss reads as "the inductive
        # case" in the line above while the arm trains on a column of NaN and
        # reports a number.
        #
        # The threshold is deliberately loose. A genuine inductive share is
        # entities the snapshot never saw; a wrong-embeddings share is close
        # to everything. There is a wide gap between those and no reason to
        # tune inside it -- the observed value on a correct run is 0.0%.
        if null_share > _EMBEDDING_NULL_LIMIT:
            raise ValueError(
                f"{null_share:.1%} of rows got no {family} embedding, above "
                f"the {_EMBEDDING_NULL_LIMIT:.0%} limit. The join is on "
                "(card_number, build_id) and (merchant_id, build_id), so this "
                "means the embedding tables in "
                f"{directory} do not describe this matrix's "
                "builds -- most likely the exporting stage ran against a "
                "different feature build, or only some builds were exported. "
                "Re-run that stage, which clears the directory, or delete "
                f"{directory} to drop the arm entirely."
            )
    return frame, added


def _attach_embeddings(
    frame: pd.DataFrame,
    matrix_root: Path,
    embeddings_dir: str,
    temporal_embeddings_dir: str,
) -> pd.DataFrame:
    """Join every embedding family present and register each in its own slot.

    Stage 2's R-GCN and Stage 4's TGN are DIFFERENT ENCODERS feeding DIFFERENT
    arms, so they get different registries. Either may be absent -- three of the
    six arms use neither, and Stage 1 has to keep running before Stage 2 or
    Stage 4 has ever been trained. A missing family leaves its arm to fail with a
    message naming the stage to run, which beats silently training a duplicate of
    a neighbouring arm and reporting it as the GNN's.
    """
    from tfgnn.features_meta import (
        TEMPORAL_CARD_EMBED_PREFIX,
        TEMPORAL_MERCHANT_EMBED_PREFIX,
        set_embedding_features,
        set_temporal_embedding_features,
    )
    from tfgnn.stage2.embed import CARD_EMBED_PREFIX, MERCHANT_EMBED_PREFIX

    frame, rgcn = _attach_embedding_family(
        frame, embeddings_dir, CARD_EMBED_PREFIX, MERCHANT_EMBED_PREFIX,
        "Stage 2 R-GCN",
    )
    if rgcn:
        set_embedding_features(rgcn)

    frame, tgn = _attach_embedding_family(
        frame, temporal_embeddings_dir, TEMPORAL_CARD_EMBED_PREFIX,
        TEMPORAL_MERCHANT_EMBED_PREFIX, "Stage 4 TGN",
    )
    if tgn:
        set_temporal_embedding_features(tgn)

    return frame


def load(source: DataSource) -> pd.DataFrame:
    root = _resolve(source["matrix_dir"])
    files = _parquet_files(root)
    print(f"reading {len(files):,} assembled parts from {root}")

    manifest = root / "manifest.json"
    if manifest.is_file():
        payload = cast(
            dict[str, object], json.loads(manifest.read_text(encoding="utf-8"))
        )
        builds = payload.get("builds")
        if isinstance(builds, list):
            print("feature snapshots behind this matrix:")
            for entry in cast(list[dict[str, object]], builds):
                print(
                    f"  {entry.get('build_id')}: cutoff="
                    f"{entry.get('cutoff_event_seq')} "
                    f"({entry.get('cutoff_source')}) "
                    f"serves splits {entry.get('serves_splits')}"
                )

    columns = [name for name in ASSEMBLED_COLUMNS]
    table = pads.dataset([str(path) for path in files], format="parquet").to_table(
        columns=columns
    )
    frame = table.to_pandas()

    for column in [FACT_ID, "card_number", "merchant_id", "mer_cat", "build_id"]:
        if column in frame:
            frame[column] = frame[column].fillna("").astype("string")
    for column in FACT_CATEGORICAL:
        if column in frame:
            frame[column] = frame[column].fillna("").astype("string")
    frame[LABEL] = frame[LABEL].astype("int8")

    frame = _attach_embeddings(
        frame,
        root,
        source.get("embeddings_dir", "artifacts/stage2/embeddings"),
        # embeddings/, never embeddings_fraud/. A fraud-objective run writes the
        # latter precisely so the lift table cannot pick up label-trained
        # vectors by default.
        source.get("temporal_embeddings_dir", "artifacts/stage4/embeddings"),
    )
    _validate(frame, source["require_all_feature_columns"])
    return frame


def main() -> None:
    source = load_config("data", DATASOURCE_ADAPTER)
    frame = load(source)
    frauds = int(cast(SupportsInt, frame[LABEL].sum()))
    rate = float(cast(SupportsFloat, frame[LABEL].mean()))
    print(f"loaded rows={len(frame):,}, columns={frame.shape[1]:,}")
    print(f"frauds={frauds:,} ({100.0 * rate:.6f}%)")
    print(f"contract: {len(ASSEMBLED_COLUMNS)} columns, {len(ALL_FEATURE_COLUMNS)} features")


if __name__ == "__main__":
    main()
