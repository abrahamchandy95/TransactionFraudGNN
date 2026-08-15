"""Read an exported snapshot into an `EventStream` and the relation CSRs.

This is the join the export deliberately does not do. `gsql/README.md` keeps the
event export and the label export physically separate — "model-input code
consumes the event export; loss construction joins the separate supervision
export by `transaction_id`/`event_seq`" — so the two only ever meet here, once,
under an explicit maturity clock.

FEATURE ENCODING IS FITTED ON TRAIN ONLY
-----------------------------------------
Category vocabularies and standardization statistics are fitted on the **train
window** and applied everywhere. Fitting on the full corpus is the quietest leak
in a temporal pipeline: a category that only appears in the test period would
get its own column, and a mean computed over the test period encodes the future
into every row. Neither shows up as an error, and both inflate the metric.

An unseen category at scoring time maps to a dedicated `<unk>` slot rather than
being dropped — "this merchant category has never been seen before" is real
signal for a blocking model, and silently zeroing it would throw it away.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pyarrow.compute as pc
import pyarrow.dataset as ds

from tfgnn import contract
from tfgnn.data.build import BuildError, EventStream, StableIndex, TimedCSR

IntArray = npt.NDArray[np.int64]

#: Numeric columns whose -1 means UNAVAILABLE rather than "low". Each emits an
#: explicit `*_present` mask beside its value, so the model can tell "unknown"
#: from a real reading instead of learning that unknown means safe.
SENTINEL_NUMERIC: frozenset[str] = frozenset({"device_risk_score", "ip_risk_score"})

#: Columns whose distribution is heavy-tailed and whose signal lives in a tail.
#: These get a log transform and a piecewise-linear quantile encoding on top of
#: the z-score -- see the Encoder docstring for the measured failure this fixes.
HEAVY_TAILED: frozenset[str] = frozenset({"amount"})


@dataclass(slots=True)
class _RunningMoments:
    """Mergeable population moments for one numeric feature."""

    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def update(self, values: npt.NDArray[np.float64]) -> None:
        values = values[np.isfinite(values)]
        if values.size == 0:
            return
        n = int(values.size)
        mean = float(values.mean())
        delta = mean - self.mean
        total = self.count + n
        self.m2 += float(np.square(values - mean).sum())
        self.m2 += delta * delta * self.count * n / total
        self.mean += delta * n / total
        self.count = total

    def std(self) -> float:
        return float(np.sqrt(self.m2 / self.count)) if self.count else 0.0


@dataclass(slots=True)
class EncoderFitter:
    """Fit an :class:`Encoder` incrementally without retaining the event stream.

    Means, variances, dead-column detection, and categorical vocabularies are
    exact over the training rows. The one heavy-tailed feature (``amount``) keeps
    a deterministic bounded reservoir for its PLE quantiles, so bootstrap memory
    is independent of the number of transactions and no local snapshot is needed.
    """

    categorical: tuple[str, ...]
    numeric: tuple[str, ...]
    quantile_sample_size: int = 250_000
    seed: int = 42
    _categories: dict[str, set[str]] = field(init=False)
    _moments: dict[str, _RunningMoments] = field(init=False)
    _log_moments: dict[str, _RunningMoments] = field(init=False)
    _sample_values: dict[str, npt.NDArray[np.float64]] = field(init=False)
    _sample_keys: dict[str, npt.NDArray[np.float64]] = field(init=False)
    _rng: np.random.Generator = field(init=False)
    rows_seen: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if self.quantile_sample_size < 1:
            raise ValueError("quantile_sample_size must be >= 1")
        self._categories = {c: set() for c in self.categorical}
        self._moments = {c: _RunningMoments() for c in self.numeric}
        self._log_moments = {
            c: _RunningMoments() for c in self.numeric if c in HEAVY_TAILED
        }
        self._sample_values = {
            c: np.empty(0, dtype=np.float64) for c in HEAVY_TAILED if c in self.numeric
        }
        self._sample_keys = {
            c: np.empty(0, dtype=np.float64) for c in HEAVY_TAILED if c in self.numeric
        }
        self._rng = np.random.default_rng(self.seed)

    def update(self, table) -> None:
        """Consume one train-only Arrow table."""
        self.rows_seen += int(table.num_rows)
        for col in self.categorical:
            self._categories[col].update(map(str, table.column(col).to_pylist()))

        for col in self.numeric:
            values = np.asarray(table.column(col).to_pylist(), dtype=np.float64)
            values = values[np.isfinite(values)]
            if col in SENTINEL_NUMERIC:
                values = values[values != contract.RISK_SENTINEL]
            self._moments[col].update(values)
            if col not in HEAVY_TAILED or values.size == 0:
                continue
            logged = np.log1p(np.clip(values, 0.0, None))
            self._log_moments[col].update(logged)
            self._reservoir_update(col, values)

    def _reservoir_update(
        self,
        col: str,
        values: npt.NDArray[np.float64],
    ) -> None:
        keys = self._rng.random(values.size)
        all_values = np.concatenate((self._sample_values[col], values))
        all_keys = np.concatenate((self._sample_keys[col], keys))
        if all_values.size > self.quantile_sample_size:
            keep = np.argpartition(
                all_keys,
                self.quantile_sample_size - 1,
            )[: self.quantile_sample_size]
            all_values = all_values[keep]
            all_keys = all_keys[keep]
        self._sample_values[col] = all_values
        self._sample_keys[col] = all_keys

    def finish(self) -> "Encoder":
        if self.rows_seen == 0:
            raise BuildError(
                "cannot fit the encoder: the remote training window is empty"
            )

        dropped: list[str] = []
        vocab: dict[str, dict[str, int]] = {}
        live_cat: list[str] = []
        for col in self.categorical:
            distinct = sorted(self._categories[col])
            if len(distinct) <= 1:
                dropped.append(col)
                continue
            vocab[col] = {v: i + 1 for i, v in enumerate(distinct)}
            live_cat.append(col)

        mean: dict[str, float] = {}
        std: dict[str, float] = {}
        ple_edges: dict[str, npt.NDArray[np.float64]] = {}
        log_mean: dict[str, float] = {}
        log_std: dict[str, float] = {}
        live_num: list[str] = []
        for col in self.numeric:
            moments = self._moments[col]
            s = moments.std()
            if moments.count == 0 or s < 1e-9:
                dropped.append(col)
                continue
            mean[col] = moments.mean
            std[col] = s
            live_num.append(col)

            if col in HEAVY_TAILED:
                logged = self._log_moments[col]
                log_mean[col] = logged.mean
                ls = logged.std()
                log_std[col] = ls if ls > 1e-9 else 1.0
                sample = self._sample_values[col]
                ple_edges[col] = np.unique(np.quantile(sample, Encoder.PLE_QUANTILES))

        if dropped:
            print(
                f"  encoder: dropped {len(dropped)} dead column(s): {sorted(dropped)}"
            )
        print(
            f"  encoder: fitted on {self.rows_seen:,} train rows; "
            f"PLE quantiles use at most {self.quantile_sample_size:,} rows"
        )
        return Encoder(
            vocab=vocab,
            mean=mean,
            std=std,
            numeric=tuple(live_num),
            categorical=tuple(live_cat),
            dropped=tuple(dropped),
            ple_edges=ple_edges,
            log_mean=log_mean,
            log_std=log_std,
        )


def _read(path: Path, columns: list[str] | None = None):
    if not path.is_dir():
        raise BuildError(f"missing export directory: {path}")
    return ds.dataset(path, format="parquet").to_table(columns=columns)


@dataclass(slots=True)
class Encoder:
    """Feature encoding fitted on the TRAIN window only.

    Three lessons from the result audit are baked in rather than remembered:

    **Dead columns are dropped at fit time, with a printed note.** The contract's
    `CONSTANT_COLUMNS` catches columns known constant at design time; it cannot
    catch a column that goes dead in the data (`device_risk_score` and
    `ip_risk_score` are -1 on every row of the 2M export, `currency` is "").
    Carrying them costs accuracy, not just width -- the r4 era measured dead
    input slots actively hurting -- and reporting nine features when six are
    live misstates the experiment.

    **Heavy-tailed columns get a log transform AND a piecewise-linear quantile
    encoding, not a bare z-score.** Measured failure: train mean of `amount` is
    114.6, std 115.2, and the discriminative region is the LOW tail --
    `amount < 2` is 24/25 fraud -- so z-scoring put amount=0.5 (fraud) and
    amount=50 (base rate) within 0.43 sd of each other and a linear layer could
    not see the threshold a stump finds instantly. The reported
    `event_only = 0.0031` was this encoding failure, not the data. log1p separates
    the tail (-4 sd), and the PLE bins (Gorishniy et al., "On Embeddings for
    Numerical Features") make ANY train-quantile threshold linearly readable.

    **The tail grid is deliberately dense at the extremes** (0.1%, 0.5%, 1% ...)
    because at 0.13% prevalence the signal lives in sub-percent quantiles that
    an evenly spaced grid never isolates.
    """

    vocab: dict[str, dict[str, int]]
    mean: dict[str, float]
    std: dict[str, float]
    #: Effective column lists after dropping dead ones. `transform` and `width`
    #: read these, so caller and encoder cannot disagree about what is live.
    numeric: tuple[str, ...]
    categorical: tuple[str, ...]
    dropped: tuple[str, ...]
    #: Per heavy-tailed column: the train quantile edges for the PLE block.
    ple_edges: dict[str, npt.NDArray[np.float64]]
    log_mean: dict[str, float]
    log_std: dict[str, float]

    #: Tail-dense quantile grid for the piecewise-linear encoding.
    PLE_QUANTILES = (
        0.001,
        0.005,
        0.01,
        0.05,
        0.10,
        0.25,
        0.50,
        0.75,
        0.90,
        0.95,
        0.99,
        0.995,
        0.999,
    )

    @classmethod
    def fit(
        cls,
        table,
        categorical: tuple[str, ...],
        numeric: tuple[str, ...],
        train_mask: npt.NDArray[np.bool_],
    ) -> "Encoder":
        dropped: list[str] = []

        vocab: dict[str, dict[str, int]] = {}
        live_cat: list[str] = []
        for col in categorical:
            values = np.asarray(
                table.column(col).to_pylist(),
                dtype=object,
            )[train_mask]
            distinct = sorted(set(map(str, values)))
            if len(distinct) <= 1:
                # One value on train means the one-hot is a constant column and
                # the only possible eval-time signal is <unk>-ness, which the
                # novelty bits already carry elsewhere.
                dropped.append(col)
                continue
            # index 0 is reserved for <unk>; a category first seen after the
            # train window is a genuine novelty signal, not a missing value.
            vocab[col] = {v: i + 1 for i, v in enumerate(distinct)}
            live_cat.append(col)

        mean: dict[str, float] = {}
        std: dict[str, float] = {}
        ple_edges: dict[str, npt.NDArray[np.float64]] = {}
        log_mean: dict[str, float] = {}
        log_std: dict[str, float] = {}
        live_num: list[str] = []
        for col in numeric:
            values = np.asarray(
                table.column(col).to_pylist(),
                dtype="float64",
            )[train_mask]
            if col in SENTINEL_NUMERIC:
                real = values[values != contract.RISK_SENTINEL]
                if real.size == 0:
                    # The sentinel is the only value: both the reading and its
                    # presence mask are constants. Dead.
                    dropped.append(col)
                    continue
                values = real
            s = float(np.nanstd(values)) if values.size else 0.0
            if s < 1e-9:
                dropped.append(col)
                continue
            mean[col] = float(np.nanmean(values))
            std[col] = s
            live_num.append(col)

            if col in HEAVY_TAILED:
                logged = np.log1p(np.clip(values, 0.0, None))
                log_mean[col] = float(np.nanmean(logged))
                ls = float(np.nanstd(logged))
                log_std[col] = ls if ls > 1e-9 else 1.0
                edges = np.quantile(values, cls.PLE_QUANTILES)
                # Collapse duplicate edges so a spike in the distribution does
                # not create zero-width bins.
                ple_edges[col] = np.unique(edges)

        if dropped:
            print(
                f"  encoder: dropped {len(dropped)} dead column(s): {sorted(dropped)}"
            )

        return cls(
            vocab=vocab,
            mean=mean,
            std=std,
            numeric=tuple(live_num),
            categorical=tuple(live_cat),
            dropped=tuple(dropped),
            ple_edges=ple_edges,
            log_mean=log_mean,
            log_std=log_std,
        )

    def width(self) -> int:
        """Exact output width of `transform`, derived from the same lists."""
        w = 0
        for col in self.numeric:
            w += 1
            if col in SENTINEL_NUMERIC:
                w += 1
            if col in self.ple_edges:
                w += 1 + len(self.ple_edges[col])
        for col in self.categorical:
            w += len(self.vocab[col]) + 1
        return w

    def output_columns(self) -> tuple[str, ...]:
        """The names `transform` emits, in order, without encoding anything.

        Mirrors `transform`'s naming exactly and is asserted against it, so a
        column ablation can be expressed as a mask over positions rather than by
        refitting. Numeric derivations use `col_...`; a one-hot uses `col=value`,
        and the two separators differ, which a naive prefix match gets wrong.
        """
        names: list[str] = []
        for col in self.numeric:
            if col in SENTINEL_NUMERIC:
                names.append(f"{col}_present")
            names.append(col)
            if col in self.ple_edges:
                names.append(f"{col}_log")
                names.extend(f"{col}_ple{t}" for t in range(len(self.ple_edges[col])))
        for col in self.categorical:
            names.extend(f"{col}={k}" for k in ("<unk>", *sorted(self.vocab[col])))
        return tuple(names)

    def transform(
        self,
        table,
    ) -> tuple[npt.NDArray[np.float32], tuple[str, ...]]:
        n = table.num_rows
        blocks: list[npt.NDArray[np.float32]] = []
        names: list[str] = []

        for col in self.numeric:
            v = np.asarray(table.column(col).to_pylist(), dtype="float64")
            # Sentinel values mean UNAVAILABLE, not "low". They are replaced by
            # zero and flagged by their own mask column, never imputed to a
            # plausible-looking number.
            if col in SENTINEL_NUMERIC:
                present = (v != contract.RISK_SENTINEL).astype("float32")
                v = np.where(present > 0, v, 0.0)
                blocks.append(present[:, None])
                names.append(f"{col}_present")
            z = (v - self.mean[col]) / self.std[col]
            blocks.append(np.nan_to_num(z).astype("float32")[:, None])
            names.append(col)

            if col in self.ple_edges:
                logged = np.log1p(np.clip(v, 0.0, None))
                lz = (logged - self.log_mean[col]) / self.log_std[col]
                blocks.append(np.nan_to_num(lz).astype("float32")[:, None])
                names.append(f"{col}_log")
                # Piecewise-linear encoding: feature t is 1 if v is past bin
                # edge t+1, else the fractional position inside bin t. Every
                # train-quantile threshold becomes a linear read.
                edges = self.ple_edges[col]
                bounds = np.concatenate([[-np.inf], edges, [np.inf]])
                ple = np.zeros((n, len(edges)), dtype="float32")
                for t in range(len(edges)):
                    lo, hi = bounds[t], bounds[t + 1]
                    span = hi - lo
                    if not np.isfinite(span) or span <= 0:
                        frac = (v >= hi).astype("float64")
                    else:
                        frac = np.clip((v - lo) / span, 0.0, 1.0)
                    ple[:, t] = np.where(v >= hi, 1.0, frac).astype("float32")
                blocks.append(ple)
                names.extend(f"{col}_ple{t}" for t in range(len(edges)))

        for col in self.categorical:
            table_vocab = self.vocab[col]
            values = np.asarray(
                table.column(col).to_pylist(),
                dtype=object,
            )
            idx = np.fromiter(
                (table_vocab.get(str(x), 0) for x in values),
                dtype=np.int64,
                count=n,
            )
            onehot = np.zeros(
                (n, len(table_vocab) + 1),
                dtype="float32",
            )
            onehot[np.arange(n), idx] = 1.0
            blocks.append(onehot)
            names.extend([f"{col}={k}" for k in ("<unk>", *sorted(table_vocab))])

        out = np.concatenate(blocks, axis=1) if blocks else np.zeros((n, 0), "float32")
        return out, tuple(names)


def load_snapshot(
    snapshot: Path,
    train_end_ts_ms: int,
    memory_node_types: tuple[str, ...] = contract.MEMORY_NODE_TYPES,
) -> tuple[
    EventStream,
    StableIndex,
    dict[tuple[str, str, str], TimedCSR],
]:
    """Read an export directory into everything the trainer needs."""
    print(f"reading {snapshot}")

    # -- transactions, in stream order ------------------------------------
    keep = [c for c in contract.TRANSACTION_COLUMNS if c != "event_time"]
    tx = _read(snapshot / "transactions", keep)
    order = pc.sort_indices(
        tx,
        sort_keys=[
            ("event_ts_ms", "ascending"),
            ("transaction_id", "ascending"),
        ],
    )
    tx = tx.take(order)
    n = tx.num_rows
    print(f"  transactions: {n:,}")

    tid = np.asarray(
        tx.column("transaction_id").to_pylist(),
        dtype=object,
    )
    event_seq = np.asarray(
        tx.column("event_seq").to_pylist(),
        dtype=np.int64,
    )
    ts_ms = np.asarray(
        tx.column("event_ts_ms").to_pylist(),
        dtype=np.int64,
    )

    # -- constants asserted, then dropped ---------------------------------
    for col, expected in contract.CONSTANT_COLUMNS.items():
        if col not in tx.column_names:
            continue
        distinct = set(tx.column(col).to_pylist()[:100_000])
        if distinct != {expected}:
            print(
                f"  note: {col} was measured constant at {expected!r} but this "
                f"export carries {sorted(distinct)[:4]}. It is no longer dropped."
            )

    # -- labels, joined under the maturity clock --------------------------
    lab = _read(
        snapshot / "labels",
        [
            "transaction_id",
            contract.LABEL,
            "label_available_ts_ms",
        ],
    )
    lab_id = np.asarray(
        lab.column("transaction_id").to_pylist(),
        dtype=object,
    )
    lab_y = np.asarray(
        lab.column(contract.LABEL).to_pylist(),
        dtype=np.int64,
    )
    lab_ts = np.asarray(
        lab.column("label_available_ts_ms").to_pylist(),
        dtype=np.int64,
    )

    # Every row in the label export is mature by construction (the query filters
    # on both as-of clocks). A transaction absent from it has NO usable label,
    # which is a different thing from a label of zero.
    pos = {t: i for i, t in enumerate(lab_id)}
    label = np.zeros(n, dtype=bool)
    label_avail = np.zeros(n, dtype=np.int64)
    hit = 0
    for i, t in enumerate(tid):
        j = pos.get(t)
        if j is not None:
            label[i] = bool(lab_y[j])
            label_avail[i] = lab_ts[j]
            hit += 1
    print(
        f"  labels: {hit:,} mature of {n:,} "
        f"({100 * hit / max(n, 1):.1f}%), "
        f"{int(label.sum()):,} fraud"
    )

    # -- endpoints, from the event relation export ------------------------
    rel = _read(
        snapshot / "event_relations",
        [
            "source_id",
            "relation_type",
            "target_id",
            "event_ts_ms",
        ],
    )
    rel_src = np.asarray(
        rel.column("source_id").to_pylist(),
        dtype=object,
    )
    rel_type = np.asarray(
        rel.column("relation_type").to_pylist(),
        dtype=object,
    )
    rel_tgt = np.asarray(
        rel.column("target_id").to_pylist(),
        dtype=object,
    )
    print(f"  event relation rows: {rel.num_rows:,}")

    index = StableIndex.from_export(
        snapshot,
        memory_node_types,
    )
    for t in memory_node_types:
        print(f"  {t}: {index.counts[t]:,} entities")

    row_of = {t: i for i, t in enumerate(tid)}
    relation_for = {
        "Transaction_Used_Card": "Card",
        "Transaction_At_Merchant": "Merchant",
        "Transaction_Used_Device": "Device",
    }
    endpoints = {t: np.zeros(n, dtype=np.int64) for t in memory_node_types}
    present = {t: np.zeros(n, dtype=bool) for t in memory_node_types}
    for rt, node_type in relation_for.items():
        if node_type not in memory_node_types:
            continue
        sel = rel_type == rt
        srcs = rel_src[sel]
        tgts = rel_tgt[sel]
        table_vocab = index.tables[node_type]
        for source_id, target_id in zip(srcs, tgts):
            i = row_of.get(source_id)
            if i is None:
                continue
            dense = table_vocab.get(target_id)
            if dense is None:
                continue
            endpoints[node_type][i] = dense
            present[node_type][i] = True
    for t in memory_node_types:
        print(f"  {t} endpoint coverage: {100 * present[t].mean():.1f}%")

    # -- features, fitted on train only -----------------------------------
    train_mask = ts_ms < train_end_ts_ms
    features = contract.model_feature_columns()
    categorical = tuple(
        c
        for c in features
        if c
        in {
            "currency",
            "entry_mode",
            "merchant_category_code",
        }
    )
    numeric = tuple(c for c in features if c not in categorical)
    encoder = Encoder.fit(
        tx,
        categorical,
        numeric,
        train_mask,
    )
    event_features, feature_names = encoder.transform(tx)
    print(
        f"  feature width: {event_features.shape[1]} "
        f"({len(numeric)} numeric + "
        f"{len(categorical)} categorical)"
    )

    stream = EventStream(
        event_seq=event_seq,
        ts_ms=ts_ms,
        event_features=event_features,
        label=label,
        label_available_ts_ms=label_avail,
        endpoints=endpoints,
        present=present,
        feature_names=feature_names,
    )

    # -- time-sorted adjacency, one per message-passing relation ----------
    csr: dict[
        tuple[str, str, str],
        TimedCSR,
    ] = {}
    for src_t, name, dst_t in contract.RELATION_KEYS:
        # The CSR is keyed by the DESTINATION (the seed we sample for) and
        # stores the SOURCE as the neighbor.
        both = present[src_t] & present[dst_t]
        csr[(src_t, name, dst_t)] = TimedCSR.build(
            src=endpoints[dst_t][both],
            dst=endpoints[src_t][both],
            ts_ms=ts_ms[both],
            n_src=index.counts[dst_t],
        )
        print(f"  csr {src_t}->{dst_t}: {int(both.sum()):,} edges")

    return stream, index, csr
