"""Charts from the metrics a run wrote. Reads artifacts only, never TigerGraph.

WHAT IS PLOTTED, AND WHY EACH PANEL EXISTS
-------------------------------------------
Every panel answers a question that a bare AUC-PR cannot, because at 0.126%
prevalence a bare AUC-PR is not interpretable on its own:

1. **Model vs the nulls.** The result is the *margin* over the strongest
   non-degenerate baseline, not the model's own number. Degenerate constant
   nulls are labelled as such and every value is printed, so nobody reads a
   0.0013 bar as a competitor that was beaten -- and so bars three orders of
   magnitude apart stay comparable.
2. **Recall at fixed FPR.** This is the operating point a fraud team actually
   runs at. A model can win on AUC-PR and lose here.
3. **Precision at k.** How many of the top k alerts are real, which is what
   sizes a review queue.
4. **The learning curve**, from the recorded per-epoch validation, with the
   selected checkpoint marked -- so "best epoch 13 of 17" is visible rather
   than asserted.

Matplotlib runs on the Agg backend so this works headless over SSH, which is
where it will be used.

Usage::

    make report                 # reads $(OUT), writes $(OUT)/report.png
    make report OUT=artifacts/tuned
"""

import argparse
import json
from pathlib import Path
import shutil

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MODEL_COLOR = "#1f77b4"
NULL_COLOR = "#7f7f7f"
#: Reference models sit between nulls and the model: they are trained, so they
#: are not nulls, but they are not arms either.
REFERENCE_COLOR = "#9467bd"
ACCENT = "#d62728"

#: Minimum lift over prevalence for a null baseline to be DRAWN. See
#: `_panel_vs_nulls`: the runner's refusal rule is exact and stays strict, but
#: at a 0.1% base rate a null at 1.1x prevalence is noise, and drawing it as a
#: bar makes the model look like it swept a field of real competitors.
NULL_PLOT_MIN_LIFT = 2.0


class ReportError(RuntimeError):
    pass


def _load(directory: Path) -> list[tuple[Path, dict]]:
    paths = sorted(directory.glob("metrics_*.json"))
    if not paths:
        raise ReportError(
            f"no metrics_*.json under {directory} -- run `make` first, or point "
            "at another directory with OUT=..."
        )
    return [(p, json.loads(p.read_text())) for p in paths]


def _panel_vs_nulls(ax, payload: dict) -> None:
    run = payload["runs"][0]
    # `uninformative` is the superset that matters: it contains every null the
    # runner refused to compare against, including the merely-constant ones.
    # Reading only `degenerate_baselines` would still draw a null that scored
    # at prevalence as though it were a live competitor.
    excluded = dict(run.get("uninformative_baselines", {}))
    for name in run.get("degenerate_baselines", []):
        excluded.setdefault(name, "constant")

    # A null the runner refused to compare against is NOT DRAWN. It used to be
    # drawn in grey labelled "(not a competitor)", on the reasoning that hiding
    # it concealed a weak comparison. In practice it did the opposite: five
    # flat bars at prevalence next to a tall model bar reads as a sweep,
    # whatever the label says, and the caption doing the correcting is three
    # lines long and below the chart. The refusal is stated in the title and in
    # the metrics JSON, which is where a reader who wants it will look.
    # A NULL IS PLOTTED ONLY IF IT CLEARS PREVALENCE BY A VISIBLE MARGIN.
    #
    # `is_uninformative` uses a strict `aucpr > prevalence`, which is the right
    # rule for REFUSING a delta -- it is exact, because a constant scorer's
    # average precision equals the prevalence identically. It is the wrong rule
    # for a CHART. Measured on the 17.4M-row run: four nulls sat at 1.04x to
    # 1.23x prevalence with ROC between 0.43 and 0.53 -- statistically
    # distinguishable from constant across 2.6M rows, and practically noise --
    # so all four passed the gate and were drawn as bars. Five flat bars beside
    # a tall model bar reads as a sweep no matter what the caption says.
    #
    # At a 0.1% base rate an effect under 2x prevalence is not a competitor,
    # and that threshold is stated in the panel title rather than applied
    # silently. Everything evaluated stays in the metrics JSON.
    prevalence_now = (run.get("test") or {}).get("prevalence") or 0.0
    floor = NULL_PLOT_MIN_LIFT * prevalence_now
    nulls = {
        name: b["aucpr"]
        for name, b in run.get("baselines", {}).items()
        if isinstance(b, dict)
        and isinstance(b.get("aucpr"), float)
        and name not in excluded
        and b["aucpr"] >= floor
    }
    references = {
        name: r["aucpr"]
        for name, r in run.get("reference_models", {}).items()
        if isinstance(r, dict) and isinstance(r.get("aucpr"), float)
    }

    order = sorted(nulls, key=lambda n: nulls[n])
    ref_order = sorted(references, key=lambda n: references[n])

    names = (
        [n for n in order]
        + [f"{n}  [reference model]" for n in ref_order]
        + [f"model ({payload.get('arm')})"]
    )
    values = [
        *(nulls[n] for n in order),
        *(references[n] for n in ref_order),
        payload.get("test_aucpr_mean", float("nan")),
    ]
    colors = (
        [NULL_COLOR] * len(order)
        + [REFERENCE_COLOR] * len(ref_order)
        + [MODEL_COLOR]
    )
    ax.barh(names, values, color=colors)

    # THE WHISKER MUST MATCH THE BAR. The bar is `test_aucpr_mean`, the mean
    # ACROSS SEEDS. This used to draw `runs[0]["test"]["aucpr_interval"]` around
    # it -- seed 0's within-seed bootstrap interval around a five-seed mean, two
    # different quantities. On the ablation control, where seed 0 (0.4335) sits
    # well above the five-seed mean (0.3693), `mean - lower` went NEGATIVE and
    # matplotlib refused the call, taking the whole report down with it. The
    # crash was the visible symptom; the mismatched whisker was the real defect,
    # and it had been silently drawing the wrong uncertainty on every chart
    # where it happened not to go negative.
    #
    # With several seeds the honest spread on the headline is the across-seed
    # standard deviation -- the same +/- the run summary prints. With one seed
    # there is no such spread, and that seed's own bootstrap interval is then
    # the correctly paired quantity.
    interval = (run.get("test") or {}).get("aucpr_interval") or {}
    mean = payload.get("test_aucpr_mean")
    sd = payload.get("test_aucpr_sd")
    upper = values[-1]
    low_err = high_err = None

    if mean is not None and sd:
        low_err = high_err = float(sd)
        upper = mean + high_err
    elif mean is not None and "lower" in interval and len(payload.get("runs", [])) == 1:
        low_err = mean - interval["lower"]
        high_err = interval["upper"] - mean
        upper = interval["upper"]

    if low_err is not None:
        # Clamped, so a degenerate interval can never again abort the report.
        # A whisker of zero length is a legible statement; a traceback is not.
        low_err = max(0.0, low_err)
        high_err = max(0.0, high_err)
        upper = max(upper, mean + high_err)
        ax.errorbar(
            mean,
            len(names) - 1,
            xerr=[[low_err], [high_err]],
            fmt="none",
            ecolor="black",
            capsize=4,
            lw=1.2,
        )

    # Print every value: the bars that matter differ by three orders of
    # magnitude, so length alone cannot carry the comparison.
    span = max([*values, upper]) if values else 1.0
    for i, v in enumerate(values):
        at = upper if i == len(values) - 1 else v
        ax.text(at + span * 0.02, i, f"{v:.4f}", va="center", fontsize=7.5)
    ax.set_xlim(0, span * 1.22)

    prevalence = (run.get("test") or {}).get("prevalence")
    if prevalence:
        ax.axvline(prevalence, color=ACCENT, ls=":", lw=1.2)
        ax.text(
            prevalence,
            -0.8,
            f" prevalence {prevalence:.4%}",
            color=ACCENT,
            fontsize=7,
            va="top",
        )

    ax.set_xlabel("test AUC-PR")
    dropped = len(run.get("baselines", {})) - len(nulls)
    if not nulls:
        # Every null was refused. Say so in the title rather than drawing them:
        # the comparison this chart still carries is against the reference
        # model, which is a trained competitor on identical columns and does
        # not depend on label maturity.
        title = (
            "Model vs reference model on identical columns\n"
            f"(all {dropped} nulls scored under {NULL_PLOT_MIN_LIFT:g}x the "
            f"{prevalence_now:.3%} base rate — not plotted)"
        )
    else:
        title = (
            "Model vs reference model vs null baselines\n"
            + (
                f"({dropped} null(s) at or below prevalence excluded: "
                "beating them means nothing)"
                if dropped
                else "(all nulls shown cleared the constant scorer)"
            )
        )
    ax.set_title(title, fontsize=9)
    ax.grid(axis="x", alpha=0.25)


def _seed_stats(payload: dict, block: str) -> dict[str, tuple[float, float]]:
    """key -> (mean, sd) across seeds for a dict-valued metric in `test`.

    The AUC-PR panel reports the across-seed mean; these panels used to report
    seed 0 alone, so the same figure quoted two different runs depending on
    which panel you read.
    """
    per_key: dict[str, list[float]] = {}
    for run in payload.get("runs", []):
        for key, value in ((run.get("test") or {}).get(block) or {}).items():
            if isinstance(value, (int, float)):
                per_key.setdefault(key, []).append(float(value))
    return {
        k: (float(np.mean(v)), float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)
        for k, v in per_key.items()
    }


def _operating_panel(
    ax, payload: dict, block: str, xlabel: str, title: str, ceiling: bool = False
) -> None:
    """Model vs reference model at fixed operating points.

    THIS PANEL CARRIES THE CLAIM, so it has to carry the COMPARISON. It used to
    draw the model alone, which made the two most business-legible numbers in
    the figure -- how much fraud is caught at a fixed false-positive budget, and
    how clean a review queue is -- the only ones with nothing to compare
    against. The reference model is fitted on identical columns and already
    records the same metrics; not plotting them was an omission, not a choice.
    """
    model = _seed_stats(payload, block)
    if not model:
        ax.set_visible(False)
        return
    reference = _reference(payload)
    ref_values = (reference[1].get(block) or {}) if reference else {}

    keys = list(model)
    index = np.arange(len(keys))
    width = 0.38 if ref_values else 0.6

    ax.bar(
        index - (width / 2 if ref_values else 0),
        [model[k][0] for k in keys],
        width,
        yerr=[model[k][1] for k in keys] if any(model[k][1] for k in keys) else None,
        capsize=3,
        color=MODEL_COLOR,
        label=f"model ({payload.get('arm')})",
    )
    for i, k in enumerate(keys):
        ax.text(
            i - (width / 2 if ref_values else 0),
            # Above the whisker, not through it.
            model[k][0] + model[k][1] + 0.015,
            f"{model[k][0]:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )

    if ref_values:
        ax.bar(
            index + width / 2,
            [ref_values.get(k, 0.0) for k in keys],
            width,
            color=REFERENCE_COLOR,
            label=f"{reference[0]} [reference]",
        )
        for i, k in enumerate(keys):
            value = ref_values.get(k, 0.0)
            ratio = model[k][0] / value if value else float("inf")
            ax.text(
                i + width / 2,
                value,
                f"{value:.3f}\n({ratio:.1f}x)" if np.isfinite(ratio) else f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    top = max(
        [model[k][0] + model[k][1] for k in keys] + [*ref_values.values(), 0.0]
    )

    # THE CEILING IS NOT 1.0 AND SAYING SO PREVENTS A REAL MISREADING.
    # Precision at k cannot exceed positives/k: with 3,105 frauds in the window,
    # reviewing 10,000 alerts caps precision at 0.310 however good the model is.
    # Without this line, 0.267 beside 0.782 reads as a collapse rather than as
    # 86% of what is achievable.
    if ceiling:
        positives = (payload["runs"][0].get("test") or {}).get("positives")
        if positives:
            caps = []
            for i, k in enumerate(keys):
                digits = "".join(c for c in k if c.isdigit())
                if not digits:
                    caps.append(None)
                    continue
                n = int(digits) * (1000 if "k" in k.lower() else 1)
                cap = min(1.0, positives / n)
                # A ceiling of 1.0 does not bind and says nothing; drawing it
                # just puts a red line through the legend.
                if cap >= 1.0:
                    caps.append(None)
                    continue
                caps.append(cap)
                ax.plot(
                    [i - 0.45, i + 0.45], [cap, cap], ls="--", lw=1.4, color=ACCENT
                )
                ax.text(
                    i,
                    cap,
                    f"ceiling {cap:.3f} — only {positives:,} frauds exist",
                    color=ACCENT,
                    fontsize=7,
                    ha="center",
                    va="bottom",
                )
            top = max([top] + [c for c in caps if c])

    ax.set_xticks(index)
    ax.set_xticklabels(keys)
    ax.set_ylim(0, min(1.05, top * 1.30) if top else 1.0)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(block.split("_")[0])
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7.5, loc="upper left")
    ax.grid(axis="y", alpha=0.25)


def _panel_recall_at_fpr(ax, payload: dict) -> None:
    _operating_panel(
        ax,
        payload,
        "recall_at_fpr",
        "false positive rate budget",
        "Fraud caught at a fixed false-alarm budget\n"
        "(bars = mean over seeds, whisker = across-seed sd)",
    )


def _panel_precision_at_k(ax, payload: dict) -> None:
    _operating_panel(
        ax,
        payload,
        "precision_at_k",
        "alerts sent for review (k highest-scoring transactions)",
        "Review-queue quality: share of the top k that is real fraud\n"
        "(dashed = the most any scorer could achieve at this k)",
        ceiling=True,
    )


def _reference(payload: dict) -> tuple[str, dict] | None:
    """The strongest reference model, or None. Client charts compare to this."""
    refs = payload["runs"][0].get("reference_models") or {}
    live = {k: v for k, v in refs.items() if isinstance(v.get("aucpr"), float)}
    if not live:
        return None
    name = max(live, key=lambda k: live[k]["aucpr"])
    return name, live[name]


def _panel_client_aucpr(ax, payload: dict) -> None:
    """Model vs reference model. No nulls.

    The null baselines are an internal validity control: they answer "is this
    window capable of supporting a margin at all". On a test window shorter
    than the corpus's label-confirmation delay they are all uninformative by
    construction, and a reader who has not been walked through why will read
    the flat bars as a weakness of the model rather than a property of the
    window. The comparison that carries the claim is against a trained model on
    the same rows, and that is what this panel shows.
    """
    ref = _reference(payload)
    labels = [f"{payload.get('arm')} (graph + memory)"]
    values = [payload.get("test_aucpr_mean", float("nan"))]
    colors = [MODEL_COLOR]
    if ref is not None:
        labels.append("gradient-boosted trees\n(same columns, no graph)")
        values.append(ref[1]["aucpr"])
        colors.append(REFERENCE_COLOR)

    bars = ax.barh(labels, values, color=colors, height=0.5)
    ax.invert_yaxis()

    # Same pairing rule as `_panel_vs_nulls`, and for the same reason: the bar
    # is the ACROSS-SEED mean, so the whisker must be the across-seed spread.
    # Pairing it with runs[0]'s within-seed bootstrap interval produced a
    # negative error bar on the ablation control -- seed 0 sits above the
    # five-seed mean there -- which aborted the whole figure.
    interval = (payload["runs"][0].get("test") or {}).get("aucpr_interval") or {}
    sd = payload.get("test_aucpr_sd")
    # The label must clear the whisker, not sit on it -- `right` tracks the
    # rightmost ink per bar rather than the bar length.
    right = list(values)
    mean = values[0]
    low_err = high_err = None
    if sd:
        low_err = high_err = float(sd)
    elif "lower" in interval and len(payload.get("runs", [])) == 1:
        low_err = mean - interval["lower"]
        high_err = interval["upper"] - mean
    if low_err is not None:
        low_err, high_err = max(0.0, low_err), max(0.0, high_err)
        ax.errorbar(
            mean,
            0,
            xerr=[[low_err], [high_err]],
            fmt="none",
            ecolor="black",
            capsize=4,
            lw=1.2,
        )
        right[0] = mean + high_err
    span = max(right) if right else 1.0
    for bar, v, edge in zip(bars, values, right):
        ax.text(
            edge + span * 0.03,
            bar.get_y() + bar.get_height() / 2,
            f"{v:.3f}",
            va="center",
            fontsize=9,
        )
    ax.set_xlim(0, span * 1.30)
    ax.set_xlabel("AUC-PR on held-out future transactions")
    title = "Detection quality"
    if ref is not None and ref[1]["aucpr"]:
        title += f"  —  {values[0] / ref[1]['aucpr']:.1f}x the tree"
    ax.set_title(title, fontsize=10)
    ax.grid(axis="x", alpha=0.25)


def _grouped(ax, payload: dict, field: str, xlabel: str, title: str) -> None:
    """Model vs reference across the operating points a fraud team buys."""
    run = payload["runs"][0]
    model = (run.get("test") or {}).get(field) or {}
    if not model:
        ax.set_visible(False)
        return
    ref = _reference(payload)
    keys = list(model)
    idx = np.arange(len(keys))
    width = 0.38 if ref is not None else 0.6

    ax.bar(idx - (width / 2 if ref else 0), [model[k] for k in keys],
           width, color=MODEL_COLOR, label="graph + memory")
    for i, k in enumerate(keys):
        ax.text(i - (width / 2 if ref else 0), model[k], f"{model[k]:.3f}",
                ha="center", va="bottom", fontsize=8)

    if ref is not None:
        other = ref[1].get(field) or {}
        ax.bar(idx + width / 2, [other.get(k, 0.0) for k in keys],
               width, color=REFERENCE_COLOR, label="trees, no graph")
        for i, k in enumerate(keys):
            ax.text(i + width / 2, other.get(k, 0.0), f"{other.get(k, 0.0):.3f}",
                    ha="center", va="bottom", fontsize=8)
        ax.legend(fontsize=8, frameon=False)

    ax.set_xticks(idx)
    ax.set_xticklabels(keys)
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=10)
    ax.grid(axis="y", alpha=0.25)


def _panel_learning_curve(ax, payload: dict) -> None:
    drawn = False
    for run in payload.get("runs", []):
        # `is not None`, not truthiness: an epoch scoring exactly 0.0 is a real
        # measurement and dropping it silently breaks the epoch axis.
        history = [
            h for h in run.get("history", []) if h.get("validation_aucpr") is not None
        ]
        if not history:
            continue
        drawn = True
        epochs = [h["epoch"] for h in history]
        values = [h["validation_aucpr"] for h in history]
        seed = run.get("seed")
        # ONE LEGEND ENTRY PER SEED, NOT TWO.
        #
        # Each seed draws two series -- the per-epoch score and the smoothed
        # score selection actually reads -- and both used to be labelled, so
        # five seeds produced a ten-entry legend of "(raw)" and "(mean3,
        # selected on)". "raw" is internal vocabulary that says nothing to a
        # reader about what the faint line IS, and the legend ended up larger
        # than the plot. The distinction now lives in the axis title, where it
        # is stated in words once.
        (line,) = ax.plot(epochs, values, marker="o", ms=3, alpha=0.30)
        # The smoothed series is what selection actually reads, so plotting only
        # the per-epoch one shows a curve whose argmax is not the circled point.
        smoothed = [h.get("validation_aucpr_smoothed") for h in history]
        if any(s is not None for s in smoothed):
            ax.plot(
                [e for e, s in zip(epochs, smoothed) if s is not None],
                [s for s in smoothed if s is not None],
                color=line.get_color(),
                lw=2.0,
                label=f"seed {seed}",
            )
        else:
            line.set_label(f"seed {seed}")
        best = run.get("config", {}).get("best_epoch")
        if best:
            match = next((h for h in history if h["epoch"] == best), None)
            if match:
                ax.scatter(
                    [best],
                    [match["validation_aucpr"]],
                    s=90,
                    facecolors="none",
                    edgecolors=ACCENT,
                    zorder=5,
                )
        if run.get("config", {}).get("ceiling_bound") and epochs:
            # A run cut off by the ceiling was still inside its improvement
            # window; without this the last point reads as convergence.
            ax.annotate(
                "ceiling",
                (epochs[-1], values[-1]),
                textcoords="offset points",
                xytext=(4, -10),
                fontsize=7,
                color=ACCENT,
            )
    if not drawn:
        ax.text(
            0.5,
            0.5,
            "no per-epoch history in this artifact\n(runs before the history field "
            "was recorded)",
            ha="center",
            va="center",
            fontsize=8,
            color=NULL_COLOR,
            transform=ax.transAxes,
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        return
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation AUC-PR")
    ax.set_title(
        "Learning curve — validation AUC-PR per epoch\n"
        "faint = each epoch, bold = 3-epoch average, circle = chosen checkpoint",
        fontsize=9,
    )
    ax.legend(fontsize=7.5, ncol=2)
    ax.grid(alpha=0.25)


def build(directory: Path, client: bool = False) -> list[Path]:
    """Chart EVERY metrics file in `directory`, not just the first.

    This used to render `loaded[0]` and print "N metrics files; charting X" for
    the rest -- so the ablation control, the one artifact whose whole job is to
    be looked at beside the headline, never got a chart at all.

    `client=True` renders the external-audience variant: compared against the
    reference model rather than the nulls, with both arms shown at each
    operating point. See `_panel_client_aucpr` for why the nulls come out
    rather than being relabelled.
    """
    loaded = _load(directory)
    if client:
        return [_build_client(directory, path, payload) for path, payload in loaded]

    written = [_build_one(directory, path, payload) for path, payload in loaded]

    # `report.png` stays the headline chart's name: it is referenced by the
    # docs and by anyone's muscle memory.
    headline = directory / "report.png"
    shutil.copyfile(written[0], headline)
    return [headline, *written]


def _build_client(directory: Path, path: Path, payload: dict) -> Path:
    """The external-audience chart: model vs reference model, no nulls."""
    run = payload["runs"][0]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    _panel_client_aucpr(axes[0][0], payload)
    _grouped(
        axes[0][1],
        payload,
        "recall_at_fpr",
        "false-alarm budget (share of legitimate transactions declined)",
        "Fraud caught at a fixed false-alarm budget",
    )
    _grouped(
        axes[1][0],
        payload,
        "precision_at_k",
        "alerts reviewed",
        "Review-queue quality (share of alerts that are fraud)",
    )
    _panel_learning_curve(axes[1][1], payload)

    test = run.get("test") or {}
    sd = payload.get("test_aucpr_sd")
    spread = f" ± {sd:.4f}" if sd else ""
    fig.suptitle(
        f"Temporal graph neural network — held-out future transactions\n"
        f"{test.get('rows', 0):,} transactions, {test.get('positives', 0)} fraud "
        f"({test.get('prevalence', 0):.3%})   |   AUC-PR "
        f"{payload.get('test_aucpr_mean', float('nan')):.4f}{spread} over "
        f"{len(payload.get('seeds') or [])} seeds",
        fontsize=11,
    )
    # A client chart still has to carry the two facts that bound the claim, or
    # it is a sales asset rather than a result. Both are stated in the language
    # a model-risk reviewer uses, not in this repo's internal vocabulary.
    caveats = [
        "Evaluated on a strictly forward-in-time split: the model is trained on "
        "earlier transactions and scored on later ones it has never seen.",
    ]
    if run.get("config", {}).get("causal_train_supervision") is False:
        caveats.append(
            "Training labels were taken as-of the end of the corpus, not as-of "
            "the end of the training window — outcomes mature 30–120 days after "
            "the event. No test-period label reached training, so the score is "
            "not contaminated, but a live system at this cutoff would have had "
            "fewer confirmed labels to learn from."
        )
    fig.text(
        0.5,
        0.005,
        "\n".join(caveats),
        ha="center",
        fontsize=7.5,
        color=NULL_COLOR,
        wrap=True,
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))

    out = directory / f"client_{path.stem.removeprefix('metrics_')}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _build_one(directory: Path, path: Path, payload: dict) -> Path:
    run = payload["runs"][0]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    _panel_vs_nulls(axes[0][0], payload)
    _panel_learning_curve(axes[0][1], payload)
    _panel_recall_at_fpr(axes[1][0], payload)
    _panel_precision_at_k(axes[1][1], payload)

    test = run.get("test") or {}
    sd = payload.get("test_aucpr_sd")
    spread = f" ± {sd:.4f}" if sd else "  (single seed)"
    fig.suptitle(
        f"{payload.get('arm')}  —  test AUC-PR "
        f"{payload.get('test_aucpr_mean', float('nan')):.4f}{spread}   |   "
        f"{test.get('rows', 0):,} test rows, {test.get('positives', 0)} fraud "
        f"({test.get('prevalence', 0):.3%})   |   seeds {payload.get('seeds')}",
        fontsize=11,
    )
    # A chart is quotable in a way stdout is not, so it carries its own caveat.
    fig.text(
        0.5,
        0.005,
        "An AUC-PR alone is not interpretable at this prevalence — the result is the margin over the\n"
        "strongest surviving comparator. See docs/RESULTS.md before quoting any number from this chart.",
        ha="center",
        va="bottom",
        fontsize=7.5,
        color=ACCENT,
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))

    # metrics_fused_h1l1.json -> report_fused_h1l1.png, so the control's chart
    # sits beside the headline's under a name that says which is which.
    out = directory / f"report_{path.stem.removeprefix('metrics_')}.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory",
        nargs="?",
        default="artifacts/train",
        help="directory holding metrics_*.json",
    )
    parser.add_argument(
        "--client",
        action="store_true",
        help=(
            "external-audience chart: compares against the reference model "
            "instead of the null baselines, shows both arms at each operating "
            "point, and states the two caveats that bound the claim"
        ),
    )
    args = parser.parse_args(argv)
    for out in build(Path(args.directory), client=args.client):
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
