"""Capability detection for the RAPIDS/cuGraph GNN stack. Guarded, never required.

WHAT cuGRAPH IS FOR IN THIS PIPELINE, STATED HONESTLY
------------------------------------------------------
The user runs training on an NVIDIA box and asked for cuGraph. The honest
division of labour, given what this architecture actually spends time on:

* **The conv forward and the head** are plain PyTorch and move to CUDA with
  `--device cuda`. This is where the FLOPs are and where CUDA pays immediately.
  No cuGraph involvement.
* **The sequential memory pass does not parallelise on any backend.** Memory at
  event *n* depends on event *n-1*. cuGraph does not change that; TGL-style
  chunking trades staleness for parallelism and is a modelling decision, not an
  install.
* **cuGraph-PyG's samplers earn their place at full scale (38.8M events) for
  BULK, NON-temporal neighbourhood work** -- the static PII relations, whole-
  graph algorithms, and any future multi-hop sampling over a materialised
  window. Our per-event temporal sampling stays in `TemporalNeighborStore`:
  it is O(1) per event, bounded, and enforces the strict `t < t_seed` cutoff
  that (verified) PyG's own loader gets wrong, and that a bulk sampler does not
  express per-seed.

`cugraph_capabilities()` reports what is importable so a run manifest can say
truthfully which stack produced a number. Import failures are reported, not
raised: a missing optional dependency is a fact about the machine, not an error
in the run.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import importlib


@dataclass(slots=True)
class CugraphCapabilities:
    available: bool
    packages: dict[str, str] = field(default_factory=dict)
    missing: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def manifest(self) -> dict:
        return {
            "cugraph_available": self.available,
            "cugraph_packages": self.packages,
            "cugraph_missing": self.missing,
            "cugraph_notes": self.notes,
        }


#: The stack, probed in dependency order. Names verified against the RAPIDS
#: 25.x package layout (see docs/CUDA.md for install commands and versions).
_PROBES = ("cugraph", "cugraph_pyg", "pylibwholegraph")


def cugraph_capabilities() -> CugraphCapabilities:
    caps = CugraphCapabilities(available=False)

    try:
        import torch
    except Exception:  # pragma: no cover - torch is a hard dependency elsewhere
        caps.notes.append("torch itself failed to import")
        return caps

    if not torch.cuda.is_available():
        caps.notes.append(
            "no CUDA device visible; RAPIDS/cuGraph is CUDA-only, so the "
            "temporal ring-buffer sampler and CPU/MPS paths are used"
        )
        caps.missing.extend(_PROBES)
        return caps

    for name in _PROBES:
        try:
            module = importlib.import_module(name)
            caps.packages[name] = str(getattr(module, "__version__", "?"))
        except Exception as exc:
            caps.missing.append(name)
            caps.notes.append(f"{name}: {type(exc).__name__}: {exc}")

    caps.available = "cugraph_pyg" in caps.packages
    if caps.available:
        caps.notes.append(
            "cugraph-pyg present: bulk/static sampling can be offloaded; the "
            "per-event temporal sampler stays in TemporalNeighborStore (strict "
            "t < t_seed cutoff is not expressible in a bulk sampler)"
        )
    return caps
