"""
- apply_overrides: layer `--set a.b=c` onto the config, so config.yaml stays
  the pinned baseline and each experiment's deltas are explicit and captured.
- record_run: hash the exact config used and write results/runs/<ts>_<hash>.json
  (full config + metrics + versions + git commit). Never overwrites.
- append to results/runs.csv: one greppable row per run.
"""

import csv
import hashlib
import json
import subprocess
from copy import deepcopy
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TypedDict, cast

import yaml

from common.config import project_root


type ConfigValue = (
    None | bool | int | float | str | list[ConfigValue] | dict[str, ConfigValue]
)

type Config = dict[str, ConfigValue]


class Scores(TypedDict):
    train: float
    val: float
    test: float


class RunMetrics(TypedDict):
    aucpr: Scores
    best_iteration: int
    n_features: int


_LEDGER_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "config_hash",
    "label",
    "train",
    "val",
    "test",
    "best_iteration",
    "n_features",
)

_TRACK_VERSIONS: tuple[str, ...] = (
    "pandas",
    "numpy",
    "scikit-learn",
    "xgboost",
    "pydantic",
)


def _config_value(value: object) -> ConfigValue:
    """
    Validate and recursively type a value returned by yaml.safe_load().

    Configuration values are restricted to plain JSON-compatible values.
    """
    if value is None or isinstance(
        value,
        (
            bool,
            int,
            float,
            str,
        ),
    ):
        return value

    if isinstance(value, list):
        items = cast(list[object], value)
        return [_config_value(item) for item in items]

    if isinstance(value, dict):
        mapping = cast(dict[object, object], value)
        result: Config = {}

        for key, item in mapping.items():
            if not isinstance(key, str):
                raise TypeError(
                    "Configuration mapping keys must be strings; "
                    + f"received {type(key).__name__}."
                )

            result[key] = _config_value(item)

        return result

    raise TypeError(
        "Unsupported configuration value type: " + f"{type(value).__name__}"
    )


def apply_overrides(
    config: Config,
    sets: list[str],
) -> Config:
    """
    Return a deep copy of config with each key.path=value override applied.

    Values are parsed as YAML scalars, so false becomes bool, [a,b] becomes
    a list, and 3 becomes an int.
    """
    result = deepcopy(config)

    for item in sets:
        key, separator, raw_value = item.partition("=")

        if not separator:
            raise ValueError(f"--set expects key=value, got {item!r}")

        if not key:
            raise ValueError(f"--set requires a non-empty key, got {item!r}")

        loaded_value = cast(
            object,
            yaml.safe_load(raw_value),
        )
        value = _config_value(loaded_value)

        parts = key.split(".")
        node: Config = result

        for part in parts[:-1]:
            child = node.get(part)

            if not isinstance(child, dict):
                raise KeyError(
                    f"--set path {key!r}: " + f"{part!r} is not a config section"
                )

            node = cast(Config, child)

        node[parts[-1]] = value

    return result


def _versions() -> dict[str, str]:
    installed_versions: dict[str, str] = {}

    for package in _TRACK_VERSIONS:
        try:
            installed_versions[package] = version(package)
        except PackageNotFoundError:
            installed_versions[package] = "not-installed"

    return installed_versions


def _git_commit() -> str | None:
    try:
        output = subprocess.check_output(
            [
                "git",
                "rev-parse",
                "HEAD",
            ],
            stderr=subprocess.DEVNULL,
        )

        return output.decode().strip()
    except (
        FileNotFoundError,
        subprocess.CalledProcessError,
    ):
        return None


def _config_hash(config: Config) -> str:
    canonical = json.dumps(
        config,
        sort_keys=True,
    )

    return hashlib.sha256(
        canonical.encode(),
    ).hexdigest()[:12]


def record_run(
    config_used: Config,
    metrics: RunMetrics,
    results_dir: Path | None = None,
    label: str = "",
) -> Path:
    """
    Write a content-addressed run record and append a ledger row.

    Returns the JSON path. The same configuration produces the same hash,
    allowing reruns to be distinguished from configuration edits.
    """
    # Project-anchored default: this writes a run LEDGER, and a cwd-relative
    # default scatters it into whichever directory the caller happened to be
    # in, which defeats the point of a ledger. An explicit results_dir is
    # honoured as given.
    if results_dir is None:
        results_dir = project_root() / "results"

    runs_dir = results_dir / "runs"
    runs_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now(
        timezone.utc,
    ).strftime("%Y%m%dT%H%M%SZ")

    config_hash = _config_hash(config_used)

    record = {
        "timestamp": timestamp,
        "config_hash": config_hash,
        "label": label,
        "config": config_used,
        "metrics": metrics,
        "versions": _versions(),
        "git_commit": _git_commit(),
    }

    json_path = runs_dir / f"{timestamp}_{config_hash}.json"

    _ = json_path.write_text(
        json.dumps(
            record,
            indent=2,
        ),
        encoding="utf-8",
    )

    scores = metrics["aucpr"]

    row: dict[str, str | int | float | None] = {
        "timestamp": timestamp,
        "config_hash": config_hash,
        "label": label,
        "train": scores["train"],
        "val": scores["val"],
        "test": scores["test"],
        "best_iteration": metrics["best_iteration"],
        "n_features": metrics["n_features"],
    }

    ledger = results_dir / "runs.csv"
    write_header = not ledger.exists()

    with ledger.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=_LEDGER_COLUMNS,
        )

        if write_header:
            writer.writeheader()

        writer.writerow(row)

    return json_path
