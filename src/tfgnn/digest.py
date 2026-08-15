"""A compact, paste-able summary of a finished run.

`make results` prints everything a reader might want. This prints the subset
that decides whether the run is USABLE, in an order that mirrors how it should
be read: did the protocol hold, then did it scale, then did it win.

Written to be pasted into a message or an email without editing, so every line
is short and no line needs a terminal wider than 90 columns.
"""

import argparse
import glob
import json
from pathlib import Path

MS_PER_DAY = 86_400_000


def _line(label: str, value: object, note: str = "") -> str:
    return f"  {label:<34}{value}" + (f"   {note}" if note else "")


def _window_days(config: dict) -> float:
    windows = config.get("split_windows") or {}
    if not windows:
        return float("nan")
    starts = [w["start_ts_ms"] for w in windows.values()]
    ends = [w["end_ts_ms"] for w in windows.values()]
    return (max(ends) - min(starts)) / MS_PER_DAY


def _summarize(path: Path, payload: dict) -> list[str]:
    runs = payload.get("runs") or []
    if not runs:
        return [f"\n{path.name}: no runs recorded"]
    first = runs[0]
    config = first.get("config") or {}
    test = first.get("test") or {}
    out = [f"\n=== {path.name} " + "=" * max(0, 66 - len(path.name))]

    # 1. Did the protocol hold? Everything downstream is void if not.
    out.append("PROTOCOL")
    out.append(_line("causal train supervision", config.get("causal_train_supervision")))
    out.append(_line("supervised train days", config.get("supervised_train_days")))
    out.append(_line("window / train / test days",
                     f"{_window_days(config):.0f} / "
                     f"{(config.get('split_windows', {}).get('train', {}).get('end_ts_ms', 0) - config.get('split_windows', {}).get('train', {}).get('start_ts_ms', 0)) / MS_PER_DAY:.0f} / "
                     f"{(config.get('split_windows', {}).get('test', {}).get('end_ts_ms', 0) - config.get('split_windows', {}).get('test', {}).get('start_ts_ms', 0)) / MS_PER_DAY:.0f}"))
    cov = first.get("endpoint_coverage") or {}
    out.append(_line("endpoint coverage (device)", cov.get("device_window")))
    manifest = first.get("manifest") or {}
    out.append(_line("stream ordering", manifest.get("ordering_enforcement", "?"),
                     f"violations={manifest.get('stream_seam_violations')}"))
    out.append(_line("split-seam straddles", config.get("split_seam_straddles")))

    # 2. Did it scale? memory_bytes against row count is the whole argument.
    out.append("SCALE")
    out.append(_line("test rows / fraud",
                     f"{test.get('rows', 0):,} / {test.get('positives', 0)}",
                     f"prevalence {test.get('prevalence', 0):.4%}"))
    out.append(_line("memory table bytes", f"{manifest.get('memory_bytes', 0):,}",
                     "<- vs transactions is the scaling claim"))
    out.append(_line("device", manifest.get("device", "?")))

    # 3. Did it converge, or did the budget decide the number?
    out.append("CONVERGENCE")
    for run in runs:
        c = run.get("config") or {}
        out.append(_line(f"seed {run.get('seed')}",
                         f"best epoch {c.get('best_epoch')} of {c.get('epochs_run')}",
                         "CEILING-BOUND" if c.get("ceiling_bound") else "early-stopped"))

    # 4. Did it win, and against what.
    out.append("RESULT")
    mean, sd = payload.get("test_aucpr_mean"), payload.get("test_aucpr_sd")
    out.append(_line("test AUC-PR",
                     f"{mean:.4f} +/- {sd:.4f}" if sd else f"{mean:.4f}",
                     f"over {len(payload.get('seeds') or [])} seeds"))
    for name, ref in sorted((first.get("reference_models") or {}).items()):
        out.append(_line(f"reference {name}", f"{ref.get('aucpr', float('nan')):.4f}",
                         f"fit {ref.get('n_fit_rows', 0):,} rows / "
                         f"{ref.get('n_fit_positives', 0)} positives"))
    for run in runs:
        d = run.get("delta_vs_hgb") or {}
        if "lower" in d:
            out.append(_line(f"  seed {run.get('seed')} delta vs tree",
                             f"[{d['lower']:+.4f}, {d['upper']:+.4f}]"))

    # 5. THE NULLS. On a long-enough window these stop being degenerate, and
    #    whether they did is the single most informative line about the window.
    out.append("NULL BASELINES")
    excluded = first.get("uninformative_baselines") or {}
    for name, b in sorted((first.get("baselines") or {}).items()):
        mark = "not a competitor" if name in excluded else "INFORMATIVE"
        out.append(_line(f"  {name}", f"{b.get('aucpr', float('nan')):.4f}", mark))
    nc = first.get("null_comparison") or {}
    if nc.get("status"):
        out.append(_line("  status", nc["status"]))
    for run in runs:
        d = run.get("delta_vs_best_nondegenerate_null") or {}
        if "lower" in d:
            out.append(_line(f"  seed {run.get('seed')} delta vs {d.get('baseline')}",
                             f"[{d['lower']:+.4f}, {d['upper']:+.4f}]"))

    # 6. The operating points a fraud team buys.
    out.append("OPERATING POINTS (model | tree)")
    ref = (first.get("reference_models") or {}).get("hgb_event_features") or {}
    for field, label in (("recall_at_fpr", "recall@"), ("precision_at_k", "precision@")):
        for key, value in (test.get(field) or {}).items():
            other = (ref.get(field) or {}).get(key)
            other_s = f"{other:.4f}" if isinstance(other, float) else "-"
            out.append(_line(f"  {label}{key}", f"{value:.4f}  |  {other_s}"))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", default="artifacts/train")
    args = parser.parse_args(argv)

    directory = Path(args.directory)
    paths = sorted(Path(p) for p in glob.glob(str(directory / "metrics_*.json")))
    if not paths:
        raise SystemExit(f"no metrics_*.json under {directory}")

    lines = ["RUN DIGEST -- paste this whole block"]
    controls: dict = {}
    for path in paths:
        payload = json.loads(path.read_text())
        lines += _summarize(path, payload)
        if payload.get("controls"):
            controls = payload["controls"]
    if controls:
        lines.append("\nABLATION CONTROLS")
        for column, got in controls.items():
            lines.append(_line(f"  without '{column}'", json.dumps(got)))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
