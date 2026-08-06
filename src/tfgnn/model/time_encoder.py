"""One shared time encoder for every relation and every memory message.

Two decisions, both corrections of measured defects rather than preferences.

**It is shared.** The previous model instantiated `nn.Linear(1, time_dim)`
*inside* its embedding module, so a `HeteroConv` version would have built one
encoder per relation key and trained each from a different, much smaller sample.
Every delta in this pipeline is in the same unit (milliseconds), so one encoder
pools all of them.

**Its input is bounded and compressed.** PyG's own `TimeEncoder` is
`Linear(1, d)` followed by `.cos()` with no clamp and no `log1p` anywhere on the
path (`torch_geometric/nn/models/tgn.py:174-175`). That is worse than
saturation: `.cos()` *wraps*, so a raw millisecond stamp of ~1.7e12 does not
saturate to a bound, it produces an essentially arbitrary value that changes
discontinuously with `t`. Any node whose `last_update` is still zero -- every
node's first appearance -- feeds the encoder the raw epoch.

The fix is to encode `[log1p(clamp(dt, 0, MAX_AGE_MS)) * seen, seen]`:

* `clamp(min=0)` so a negative delta cannot arise from a neighbour whose state
  is stamped in the future,
* `clamp(max=MAX_AGE_MS)` so a never-active entity reads *maximally stale*,
  which is true, rather than wrapping to something arbitrary,
* `log1p` so three seconds and three days are separated by a usable distance --
  a linear encoding puts them 5 orders of magnitude apart and the network sees
  one number,
* and the explicit `seen` bit, because `last_update == 0` is otherwise
  ambiguous between "never active" and "active at the epoch". Encoding novelty
  as a continuous extreme is a calendar proxy: novelty correlates with lateness
  in a calendar-split stream, so the model would learn the split.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

#: 400 days in milliseconds. Longer than the widest gap the corpus can contain
#: (three calendar years) would make the clamp inert; much shorter would erase
#: real dormancy. 400d covers a full seasonal cycle plus slack.
MAX_AGE_MS: int = 400 * 24 * 60 * 60 * 1000


def bounded_age(
    now_ms: Tensor, last_update_ms: Tensor, seen: Tensor
) -> tuple[Tensor, Tensor]:
    """`(log1p_age, seen_float)`, both `[N]`, safe to feed anything.

    `now_ms` and `last_update_ms` are int64 milliseconds. The subtraction happens
    in int64 -- doing it in float32 would quantize a ~1.7e12 stamp to ~128ms
    steps and silently destroy every sub-second delta, and float64 is
    unavailable on Apple MPS.
    """
    delta = (now_ms - last_update_ms).clamp(min=0, max=MAX_AGE_MS)
    seen_f = seen.to(torch.float32)
    # Unseen entities read maximally stale rather than maximally fresh.
    age = torch.where(seen, delta, torch.full_like(delta, MAX_AGE_MS))
    return torch.log1p(age.to(torch.float32)), seen_f


class TimeEncoder(nn.Module):
    """`[log1p_age, seen] -> [N, dim]` via a learned projection and a cosine.

    The cosine is kept from the original TGN formulation -- it is what makes the
    encoder a learnable Fourier basis over the log-age -- but it is now applied
    to a bounded input, which is the entire difference.
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.lin = nn.Linear(2, dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        self.lin.reset_parameters()

    def forward(self, log1p_age: Tensor, seen: Tensor) -> Tensor:
        return torch.cos(self.lin(torch.stack([log1p_age, seen], dim=-1)))

    def encode(
        self, now_ms: Tensor, last_update_ms: Tensor, seen: Tensor
    ) -> Tensor:
        """Convenience: raw clocks in, encoding out."""
        return self.forward(*bounded_age(now_ms, last_update_ms, seen))
