"""Per-entity TGN memory, written here rather than taken from PyG.

`torch_geometric.nn.models.TGNMemory` is not used, and the reasons are four
measured defects rather than a preference for local code. All four were
reproduced against the installed `torch-geometric 2.8.0.post1`:

1. **`_compute_msg` is unclamped** (`tgn.py:163-179`). `t_rel = t - last_update[src]`
   goes straight into `Linear(1, d)` then `.cos()`. No clamp, no `log1p`. A raw
   epoch stamp wraps rather than saturating, and a negative delta passes
   silently -- verified to hand the encoder `-90.0` on a back-dated event.
2. **`LastAggregator` fabricates messages for nodes that have none.**
   `scatter_argmax` over an empty index group returns a valid index, so a node
   with no pending message receives some *other* node's message.
3. **Memory and `last_update` are clobbered for message-less nodes.** The
   aggregate is written back unconditionally, so a quiet entity's state is
   overwritten with the fabricated message from (2).
4. **It is O(num_nodes) per step regardless of batch size.**
   `_get_updated_memory` allocates a full `[num_nodes]` scatter buffer every
   call (`tgn.py:151-152`) and `_reset_message_store` builds a `num_nodes`-entry
   *Python dict* (`tgn.py:118-123`). `_compute_msg` then does
   `msg_store[i] for i in n_id.tolist()` -- a device-to-host sync plus a Python
   dict lookup per node per direction per step. Measured: 11.9x SLOWER on MPS
   than CPU, entirely from launch overhead.

This module is the same mathematics with none of the four: tensor message store,
no Python dict, work proportional to the batch, and a bounded time encoding.

THE DELAYED-MESSAGE DESIGN, AND WHY IT IS NOT OPTIONAL
------------------------------------------------------
An event's message is *stored* when the event is committed and *consumed* at the
next batch that touches the node. That is TGN's own design and it exists for two
reasons at once:

* **Leakage.** A transaction must not contribute to the state that scores it.
  Storing rather than applying is what guarantees that structurally.
* **Gradient.** The GRU is applied during `read()`, to a message stored by an
  earlier batch, and its output feeds the loss. That is the ONLY differentiable
  path into the memory parameters. Applying the GRU only inside a `no_grad`
  write -- the obvious first implementation -- produces a model that trains its
  head perfectly well while the memory GRU stays at its random initialization,
  and nothing in the loss curve reveals it.

THE TWO ORDERINGS THAT ARE THE CORRECTNESS ARGUMENT
---------------------------------------------------
* `read()` before `commit()`, always.
* The stream is processed in non-decreasing `event_seq`, so "no future
  information" is a property of the update order rather than a filter someone
  can forget to write. `train.loop` enforces the batch-to-batch seam.

WITHIN-BATCH INDEPENDENCE, STATED EXPLICITLY
--------------------------------------------
Every event in a batch reads memory as it stood before the batch, so two
transactions on the same card in one batch do not see each other. This is
conservative -- it can only withhold information, never leak it -- and it makes
`gsql/README.md`'s equal-millisecond rule ("score the entire timestamp group
against pre-group memory, then apply every update") hold automatically for any
batch that does not split such a group. `data.splits.batch_boundaries`
guarantees the group is never split.
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from tfgnn.model.time_encoder import TimeEncoder, bounded_age


@dataclass(frozen=True, slots=True)
class MemoryLayout:
    """Where each node type's rows live in the single flat memory table.

    One table rather than one per type, because the GRU is shared and a flat
    table makes an update a single scatter instead of one per type. The offsets
    are the only place type identity enters.
    """

    offsets: dict[str, int]
    counts: dict[str, int]

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    def block(self, node_type: str) -> tuple[int, int]:
        start = self.offsets[node_type]
        return start, start + self.counts[node_type]

    def to_global(self, node_type: str, local: Tensor) -> Tensor:
        return local + self.offsets[node_type]

    @classmethod
    def build(cls, counts: dict[str, int]) -> "MemoryLayout":
        offsets: dict[str, int] = {}
        running = 0
        for node_type, n in counts.items():
            offsets[node_type] = running
            running += n
        return cls(offsets=offsets, counts=dict(counts))


class EventMemory(nn.Module):
    """A GRU-updated state vector per entity, in event time."""

    def __init__(
        self,
        layout: MemoryLayout,
        memory_dim: int,
        event_dim: int,
        time_dim: int,
        time_encoder: TimeEncoder | None = None,
    ) -> None:
        super().__init__()
        self.layout = layout
        self.memory_dim = memory_dim
        self.event_dim = event_dim

        self.time_encoder = time_encoder or TimeEncoder(time_dim)
        # message = [own state, counterpart state, time encoding, event features]
        msg_dim = 2 * memory_dim + self.time_encoder.dim + event_dim
        self.gru = nn.GRUCell(msg_dim, memory_dim)

        n = layout.total
        # State. Buffers, not parameters: memory must reset at epoch start and
        # travel with state_dict for serving without the optimizer touching it.
        self.register_buffer("memory", torch.zeros(n, memory_dim))
        self.register_buffer("last_update", torch.zeros(n, dtype=torch.int64))
        # `last_update == 0` is ambiguous with a legitimate epoch stamp, so
        # novelty gets its own bit rather than being inferred from a sentinel.
        self.register_buffer("seen", torch.zeros(n, dtype=torch.bool))

        # Pending-message store, as TENSORS. PyG uses a num_nodes-entry Python
        # dict and indexes it with `.tolist()`, which is defect (4).
        self.register_buffer("pend_valid", torch.zeros(n, dtype=torch.bool))
        self.register_buffer("pend_other", torch.zeros(n, dtype=torch.int64))
        self.register_buffer("pend_t", torch.zeros(n, dtype=torch.int64))
        self.register_buffer("pend_event_features", torch.zeros(n, event_dim))

    # -- state -------------------------------------------------------------

    def reset(self) -> None:
        """Zero every row and drop every pending message.

        Called at epoch start ONLY, never at a split boundary. Resetting at the
        validation boundary would score validation from cold memory and depress
        the metric -- a train/serve mismatch rather than a leak, but wrong
        either way.
        """
        self.memory.zero_()
        self.last_update.zero_()
        self.seen.zero_()
        self.pend_valid.zero_()
        self.pend_other.zero_()
        self.pend_t.zero_()
        self.pend_event_features.zero_()

    def detach(self) -> None:
        """Cut the autograd graph between steps.

        Without this, backprop would walk the whole history of the stream and
        the graph would grow without bound across an epoch.
        """
        self.memory = self.memory.detach()

    # -- read (differentiable) --------------------------------------------

    def updated_state(self, node_ids: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """State with each node's pending message applied, WITH gradient.

        Returns `(state, effective_last_update, effective_seen)`.

        A node with no pending message returns its stored state unchanged. This
        is where the GRU earns its gradient, and it is the reason a node's own
        current event cannot influence its own score: that event's message is
        not stored until `commit`.
        """
        flat = node_ids.reshape(-1)
        base = self.memory[flat]
        valid = self.pend_valid[flat]

        if not bool(valid.any()):
            state = base
            eff_t = self.last_update[flat]
            eff_seen = self.seen[flat]
        else:
            other = self.memory[self.pend_other[flat]]
            age, seen = bounded_age(
                self.pend_t[flat], self.last_update[flat], self.seen[flat]
            )
            enc = self.time_encoder(age, seen)
            message = torch.cat([base, other, enc, self.pend_event_features[flat]], dim=-1)
            updated = self.gru(message, base)

            v = valid.unsqueeze(-1)
            state = torch.where(v, updated, base)
            eff_t = torch.where(valid, self.pend_t[flat], self.last_update[flat])
            eff_seen = self.seen[flat] | valid

        shape = (*node_ids.shape, self.memory_dim)
        return state.reshape(shape), eff_t.reshape(node_ids.shape), eff_seen.reshape(node_ids.shape)

    def read(self, node_ids: Tensor, now_ms: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """`(state, log1p_age, seen)` for `node_ids` as of `now_ms`."""
        state, eff_t, eff_seen = self.updated_state(node_ids)
        age, seen = bounded_age(now_ms.expand(node_ids.shape), eff_t, eff_seen)
        return state, age, seen

    # -- write -------------------------------------------------------------

    @torch.no_grad()
    def commit(
        self,
        src: Tensor,
        dst: Tensor,
        t_ms: Tensor,
        event_features: Tensor,
        order: Tensor,
    ) -> None:
        """Flush pending messages into state, then store this batch's messages.

        `src`/`dst` are flat global memory indices `[E]`; `t_ms` is int64
        milliseconds; `event_features` is `[E, event_dim]`; `order` is the
        stream position, used to decide which of several events on one entity
        in this batch wins.
        """
        if src.numel() == 0:
            return

        nodes = torch.cat([src, dst])
        others = torch.cat([dst, src])
        times = torch.cat([t_ms, t_ms])
        features = torch.cat([event_features, event_features])
        seq = torch.cat([order, order])

        # 1. Flush: apply whatever was pending for these nodes.
        touched = torch.unique(nodes)
        pending = touched[self.pend_valid[touched]]
        if pending.numel():
            state, eff_t, eff_seen = self.updated_state(pending)
            self.memory[pending] = state.to(self.memory.dtype)
            self.last_update[pending] = eff_t
            self.seen[pending] = eff_seen
            self.pend_valid[pending] = False

        # 2. Store this batch's messages, keeping the LAST per node.
        #
        # Not scatter_argmax: over an EMPTY index group it returns a valid
        # index, which is defect (2) -- a node with no message receives another
        # node's. Sorting by (node, order) and taking the last row of each run
        # cannot produce a row for a node that has none, because a node with no
        # rows has no run.
        stride = int(seq.max()) + 2
        key = nodes * stride + seq
        sort_idx = torch.argsort(key)
        sorted_nodes = nodes[sort_idx]
        is_last = torch.ones_like(sorted_nodes, dtype=torch.bool)
        is_last[:-1] = sorted_nodes[:-1] != sorted_nodes[1:]
        pick = sort_idx[is_last]

        winners = nodes[pick]
        self.pend_valid[winners] = True
        self.pend_other[winners] = others[pick]
        self.pend_t[winners] = times[pick]
        self.pend_event_features[winners] = features[pick].to(
            self.pend_event_features.dtype
        )

    def bytes_held(self) -> int:
        total = 0
        for name in ("memory", "last_update", "seen", "pend_valid", "pend_other", "pend_t", "pend_event_features"):
            buf = getattr(self, name)
            total += buf.numel() * buf.element_size()
        return total
