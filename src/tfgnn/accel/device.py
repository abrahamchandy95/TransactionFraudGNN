"""Device selection, with the measured reasons encoded rather than remembered.

The rules below are not preferences; each carries the measurement that set it.

* **CUDA when available.** The conv forward is where the FLOPs are, and the
  hetero `TransformerConv` measured 1.4-3.3x faster on MPS than CPU at scale --
  CUDA widens that further and additionally makes scatter-add deterministic
  (unlike MPS), so a fixed seed reproduces a run.
* **CPU over MPS by default.** Two measured reasons: MPS scatter-add is
  NON-deterministic (a fixed seed does not reproduce a training run, which for a
  fraud model that must explain scores is disqualifying by default), and Apple
  MPS has no float64 (a stray `.double()` on an epoch-millisecond tensor
  silently fails). `--device mps` remains available for anyone who accepts both.
* **The memory loop stays cheap everywhere.** PyG's TGNMemory measured 11.9x
  SLOWER on GPU-style devices because of per-node Python dict lookups; our
  `EventMemory` is pure tensor ops, so it moves to CUDA with the model instead
  of fighting it.
"""

from __future__ import annotations

import torch


def pick_device(requested: str = "auto") -> torch.device:
    """Resolve a device request against what the machine actually has.

    "auto" prefers CUDA, then CPU. It deliberately does NOT auto-pick MPS --
    see the module docstring for the two measured reasons; MPS must be asked
    for explicitly.
    """
    if requested != "auto":
        device = torch.device(requested)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "cuda requested but torch.cuda.is_available() is False. On the "
                "NVIDIA box, check the torch build matches the CUDA driver "
                "(python -c 'import torch; print(torch.version.cuda)')."
            )
        if device.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("mps requested but not available")
        return device
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def describe_device(device: torch.device) -> str:
    """One line for the run manifest, so an artifact says where it was made."""
    if device.type == "cuda":
        idx = device.index or 0
        props = torch.cuda.get_device_properties(idx)
        return (
            f"cuda:{idx} {props.name} {props.total_memory / 2**30:.0f}GiB "
            f"cc{props.major}.{props.minor} torch={torch.__version__} "
            f"cuda={torch.version.cuda}"
        )
    if device.type == "mps":
        return (
            f"mps torch={torch.__version__} "
            "(WARNING: non-deterministic scatter-add; runs are not reproducible)"
        )
    return f"cpu torch={torch.__version__} threads={torch.get_num_threads()}"
