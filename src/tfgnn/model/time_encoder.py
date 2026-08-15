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

* `clamp(min=0)` so a negative delta cannot arise from a neighbor whose state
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

import math

import torch
from torch import Tensor, nn

#: 400 days in milliseconds. Longer than the widest gap the corpus can contain
#: (three calendar years) would make the clamp inert; much shorter would erase
#: real dormancy. 400d covers a full seasonal cycle plus slack.
MAX_AGE_MS: int = 400 * 24 * 60 * 60 * 1000

#: The full span of the encoder's first input, `log1p(age_ms)`: [0, 24.2659].
#: Every frequency below is expressed in cycles across THIS range, which is the
#: only way to state one that is not accidentally tied to the time unit.
LOG_MAX_AGE: float = math.log1p(MAX_AGE_MS)


def bounded_age(
    now_ms: Tensor, last_update_ms: Tensor, seen: Tensor
) -> tuple[Tensor, Tensor]:
    """`(log1p_age, seen_float)`, both `[N]`, safe to feed anything.

    `now_ms` and `last_update_ms` are int64 milliseconds. The subtraction happens
    in int64 because float32 cannot hold these stamps: a ~1.7e12 ms value lies in
    [2**40, 2**41), where consecutive representable float32s are 2**17 = 131,072
    ms apart -- roughly TWO MINUTES. Every delta shorter than that collapses to
    zero, which takes the whole card-testing burst window with it, not merely the
    sub-second deltas. (An earlier version of this note said "~128ms steps"; that
    is the ulp at a ~1.7e9 SECONDS stamp, carrying a millisecond label. Verified:
    np.spacing(np.float32(1.7e12)) == 131072.0.) float64 is unavailable on
    Apple MPS, so int64 is the only correct choice.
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

    #: Cycles across the full log-age range, widest and narrowest. 2 cycles
    #: resolves gaps a few log-units apart; 1/8 of a cycle is a near-monotone
    #: ramp over the whole range, so the basis spans "sharp recency contrast"
    #: through "how old is this, broadly".
    MAX_CYCLES: float = 2.0
    MIN_CYCLES: float = 0.125

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.lin = nn.Linear(2, dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """A geometric frequency ladder in quadrature, not the default init.

        THE BUG THIS REPLACES. `nn.Linear.reset_parameters` is Kaiming-uniform
        on fan_in=2, so weights are drawn from U(-0.707, 0.707). The input
        `log1p_age` spans [0, 24.27], so a typical unit's pre-cosine argument
        sweeps ~17 radians -- between one and three full cycles -- and `cos`
        WRAPS. The encoding is then a non-monotone pseudo-random hash of
        log-age rather than a similarity-preserving basis: measured over 20
        seeds, cosine similarity between the encodings of 1 minute and 1 day
        came out NEGATIVE (-0.13) while 1 minute and 30 days came out POSITIVE
        (+0.13). "One minute ago" was encoded as more like "a month ago" than
        like "yesterday", which is precisely backwards for a model whose stated
        signal is that compromised cards burn out inside 7 days.

        Note this was hidden by the module's own framing: bounding the input
        (the fix documented at the top of this file) stops the cosine wrapping
        on ABSOLUTE stamps, but does nothing about the learned weight wrapping
        it again on the bounded value.

        THE LADDER. `dim/2` frequencies log-spaced from `MAX_CYCLES` down to
        `MIN_CYCLES` cycles across `LOG_MAX_AGE`, each emitted twice at phases
        0 and -pi/2.

        QUADRATURE, NOT A ZERO BIAS. Emitting each frequency as both cos and
        sin makes ||enc|| constant in age -- so no age is intrinsically
        "louder" -- and keeps d(enc)/d(age) non-zero at age 0. With a plain
        zero bias every unit sits at a stationary point of the cosine at age 0,
        where the gradient with respect to age vanishes and the freshest events
        are exactly the ones the encoder cannot learn to distinguish.

        The `seen` column starts at zero: `bounded_age` already routes unseen
        entities to maximal age, so the explicit bit is a redundant marker the
        model may learn to use. Frequencies break unit symmetry, so a zero
        column here does not.
        """
        weight = self.lin.weight
        n_freq = (self.dim + 1) // 2

        cycles = torch.logspace(
            math.log10(self.MAX_CYCLES),
            math.log10(self.MIN_CYCLES),
            n_freq,
            device=weight.device,
            dtype=weight.dtype,
        )
        omega = 2.0 * math.pi * cycles / LOG_MAX_AGE

        # Interleave [w, w] and phases [0, -pi/2]; slice to `dim` so an odd dim
        # simply drops the final sine.
        age_column = omega.repeat_interleave(2)[: self.dim]
        phase = torch.tensor(
            [0.0, -math.pi / 2.0], device=weight.device, dtype=weight.dtype
        ).repeat(n_freq)[: self.dim]

        with torch.no_grad():
            weight[:, 0] = age_column
            weight[:, 1] = 0.0
            self.lin.bias.copy_(phase)

    def forward(self, log1p_age: Tensor, seen: Tensor) -> Tensor:
        return torch.cos(self.lin(torch.stack([log1p_age, seen], dim=-1)))

    def encode(
        self, now_ms: Tensor, last_update_ms: Tensor, seen: Tensor
    ) -> Tensor:
        """Convenience: raw clocks in, encoding out."""
        return self.forward(*bounded_age(now_ms, last_update_ms, seen))
