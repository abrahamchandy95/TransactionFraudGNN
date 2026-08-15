"""One supervised model: TGN memory + typed R-GCN -> one fraud logit.

    for each batch of transactions, in non-decreasing event order:

      1. READ  memory for the batch's entity endpoints, as it stood before them
      2. sample each seed's typed neighborhood, every edge strictly earlier
      3. R-GCN over those neighbors, whose node features ARE their memory
      4. logit = head([row features, memory slots, relational slots, masks])
      5. WRITE memory and insert the new edges -- only now do these events exist

Step 1 before step 5 is the whole leak argument, and it is an ordering rather
than a predicate: there is no filter to forget.

ABLATIONS ARE CONFIG, NOT CODE PATHS
------------------------------------
`use_event_features`, `use_memory`, `use_relational` are floats in {0.0, 1.0} multiplied
into the head input. Every arm runs the identical forward pass, so an arm cannot
differ from another by an accidental code difference, and a gated-off block is
bit-exactly zero (asserted in the tests). The measured question this exists to
answer is stated in `docs/CORPUS_PROFILE.md` section 6.3: per-card fraud is so
bursty that a recency counter is a serious competitor, and an architecture that
cannot be ablated cannot answer it.
"""

from dataclasses import dataclass, field
import math

import torch
from torch import Tensor, nn

from tfgnn.model.memory import EventMemory, MemoryLayout
from tfgnn.model.relational import RelationalEncoder, RelationKey
from tfgnn.model.time_encoder import MAX_AGE_MS, TimeEncoder

#: `log1p(MAX_AGE_MS)` = 24.2659, the upper bound of the head's age slots.
#: A compile-time constant derived from the clamp, not a statistic of the
#: stream, so dividing by it cannot leak anything.
_LOG_MAX_AGE: float = math.log1p(MAX_AGE_MS)


@dataclass(slots=True)
class ModelConfig:
    memory_dim: int = 128
    time_dim: int = 64
    hidden_dim: int = 128
    heads: int = 2
    dropout: float = 0.1
    head_hidden: int = 128
    #: Conv depth. Only useful when the sampler supplies hop-2 edges
    #: (StreamBatcher hops=2); the two settings travel together.
    layers: int = 1

    # Ablation gates. Exactly one forward pass serves every arm.
    use_event_features: bool = True
    use_memory: bool = True
    use_relational: bool = True
    #: When true the R-GCN's node input IS the memory vector (TGN's own
    #: graph-embedding formulation). When false it is a learned type embedding,
    #: which isolates *structure* from *state* and is the fifth ablation cell.
    relational_reads_memory: bool = True

    #: Initial value of the output bias, i.e. where the head's opinion starts
    #: before it has learned anything. `None` keeps PyTorch's default, which
    #: opens at p ~= 0.5 against a base rate near 0.1% and spends the first
    #: epochs doing nothing but relocating the output level. Set it to
    #: `loop.prior_logit(prevalence, pos_weight)` and the head starts at the
    #: base rate instead. It MUST be derived from the training window only --
    #: reading it off the test prevalence would be a small but real leak.
    prior_logit: float | None = None

    memory_node_types: tuple[str, ...] = ("Card", "Merchant", "Device")
    relation_keys: tuple[RelationKey, ...] = field(
        default_factory=lambda: (
            ("Card", "transacted_at", "Merchant"),
            ("Merchant", "rev_transacted_at", "Card"),
            ("Card", "used_device", "Device"),
            ("Device", "rev_used_device", "Card"),
        )
    )


@dataclass(slots=True)
class Batch:
    """One time-ordered slice of the stream, already mapped to dense indices."""

    #: `[B]` int64 global memory index of each seed's endpoint, per type.
    endpoints: dict[str, Tensor]
    #: `[B]` bool -- whether this seed actually has that endpoint type.
    endpoint_present: dict[str, Tensor]
    #: `[B]` int64 event time in milliseconds, non-decreasing.
    t_ms: Tensor
    #: `[B]` int64 stream position, strictly increasing.
    event_seq: Tensor
    #: `[B, event_dim]` the event's OWN attributes, encoded. Named for where
    #: they come from (this row) rather than for their state: they are the most
    #: processed tensor here, not the least. Never a label, never a label clock.
    event_features: Tensor
    #: `[B]` float target, and `[B]` bool mask of which targets are mature.
    y: Tensor
    y_known: Tensor
    #: `[B]` int64 -- when this row's outcome BECAME KNOWABLE, 0 if never.
    #: Carried on the batch because the null baselines are only honest if they
    #: replay confirmations at the moment they were actually available. Feeding
    #: them `event_time + 1ms` instead makes a recency counter near-omniscient
    #: (measured: AUC-PR 0.74 against a true 0.012) and would understate the
    #: model by comparing it to a baseline that cheats.
    #: It is NEVER a feature: contract.FORBIDDEN refuses label_available_ts_ms.
    label_available_ts_ms: Tensor
    #: Sampled neighborhood: node features are gathered by the caller.
    n_id: dict[str, Tensor]
    edge_index: dict[RelationKey, Tensor]
    edge_attr_ms: dict[RelationKey, Tensor]
    #: `[N_type]` per-node reference time, aligned with `n_id`: a seed's own
    #: event time, an intermediate's hop-2 cutoff. Edge ages are computed
    #: against the DESTINATION's reference, which is exact for both hop-1 and
    #: hop-2 edges. The previous implementation clamped destination indices
    #: into the seed range, which silently assigned the last seed's time to any
    #: edge into a non-seed node -- harmless at one hop only by accident.
    n_ref_ms: dict[str, Tensor] | None = None

    def size(self) -> int:
        return int(self.t_ms.numel())


class FusedFraudModel(nn.Module):
    def __init__(
        self, config: ModelConfig, node_counts: dict[str, int], event_dim: int
    ) -> None:
        super().__init__()
        self.config = config
        self.event_dim = event_dim

        counts = {t: node_counts[t] for t in config.memory_node_types}
        self.layout = MemoryLayout.build(counts)

        self.time_encoder = TimeEncoder(config.time_dim)
        self.memory = EventMemory(
            layout=self.layout,
            memory_dim=config.memory_dim,
            event_dim=event_dim,
            time_dim=config.time_dim,
            time_encoder=self.time_encoder,
        )

        # When the relational half does not read memory it needs *some* node
        # input. A per-TYPE embedding (not per node) keeps the model inductive:
        # a learnable per-node id embedding cannot generalize to a card unseen
        # in training, and it would also grow with the entity count rather than
        # staying at 3 x memory_dim.
        #
        # HOW MUCH that inductive capacity is worth on a given corpus is a
        # MEASUREMENT, not a constant, and this comment used to assert a
        # percentage carried over from an older corpus with different data.
        # `stream_run` now measures it on the window actually being run and
        # writes it to the metrics JSON under `cold_start`; read it there
        # rather than trusting a number frozen into a source comment.
        self.type_embedding = nn.ParameterDict(
            {t: nn.Parameter(torch.randn(config.memory_dim) * 0.02)
             for t in config.memory_node_types}
        )

        self.relational = RelationalEncoder(
            relation_keys=config.relation_keys,
            node_types=config.memory_node_types,
            in_dim=config.memory_dim,
            hidden_dim=config.hidden_dim,
            edge_dim=config.time_dim,
            heads=config.heads,
            dropout=config.dropout,
            layers=config.layers,
        )

        n_slots = len(config.memory_node_types)
        head_in = (
            event_dim
            # per slot: memory vector, its log-age, its seen bit, its presence bit
            + n_slots * (config.memory_dim + 3)
            + n_slots * config.hidden_dim
        )
        self.head = nn.Sequential(
            nn.Linear(head_in, config.head_hidden),
            nn.ELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.head_hidden, config.head_hidden // 2),
            nn.ELU(),
            nn.Linear(config.head_hidden // 2, 1),
        )
        self.head_in = head_in

        if config.prior_logit is not None:
            # Zero the final weight as well as setting the bias: with a
            # non-zero weight the initial logit is `prior + noise`, and at this
            # base rate the noise term is the larger of the two, so the head
            # would not actually start at the prior it was told to start at.
            final = self.head[-1]
            with torch.no_grad():
                final.weight.zero_()
                final.bias.fill_(config.prior_logit)

    # -- the ordered step --------------------------------------------------

    def forward(self, batch: Batch) -> Tensor:
        """Score a batch. Does NOT write memory -- see `commit`."""
        cfg = self.config
        device = batch.t_ms.device
        b = batch.size()

        # ---- 1. READ memory, strictly before any write ----
        mem_slots: list[Tensor] = []
        state_by_type: dict[str, Tensor] = {}
        for node_type in cfg.memory_node_types:
            gid = batch.endpoints[node_type]
            present = batch.endpoint_present[node_type].to(torch.float32)
            state, age, seen = self.memory.read(gid, batch.t_ms)
            state_by_type[node_type] = state
            # Mask by presence: an absent endpoint contributes zero, and the
            # mask bit tells the head that the zero means "absent" rather than
            # "an entity whose state happens to be zero".
            mem_slots.append(
                torch.cat(
                    [
                        state * present.unsqueeze(-1),
                        # SCALED to [0, 1], to sit on the same footing as the
                        # `seen` and `present` bits beside it. `age` is
                        # log1p(ms) spanning [0, 24.27] and used to be
                        # concatenated unscaled, next to standardized features
                        # (~N(0,1)) and LayerNorm'd relational output. Three
                        # coordinates therefore entered the head at ~20x the
                        # scale of the other 807, giving them ~20x the
                        # functional leverage per Adam step -- a conditioning
                        # defect, and one that time_encoder.py:19 already
                        # states the rule against ("bounded before it meets a
                        # linear layer") for the encoder's own input.
                        ((age / _LOG_MAX_AGE) * present).unsqueeze(-1),
                        (seen * present).unsqueeze(-1),
                        present.unsqueeze(-1),
                    ],
                    dim=-1,
                )
            )
        memory_block = torch.cat(mem_slots, dim=-1)

        # ---- 2-3. the relational half over the sampled neighborhood ----
        x_dict: dict[str, Tensor] = {}
        for node_type in cfg.memory_node_types:
            n_id = batch.n_id[node_type]
            if cfg.relational_reads_memory:
                # The neighbors' memory, with their own pending messages
                # applied -- the same differentiable read the seeds get, so a
                # neighbor's state is as current as the stream allows and the
                # gradient reaches the GRU through the relational half too.
                x_dict[node_type] = self.memory.updated_state(n_id)[0]
            else:
                x_dict[node_type] = self.type_embedding[node_type].expand(
                    n_id.numel(), cfg.memory_dim
                )

        edge_attr_dict = {}
        for key in batch.edge_index:
            dst_type = key[2]
            if batch.n_ref_ms is not None and dst_type in batch.n_ref_ms:
                ref = batch.n_ref_ms[dst_type]
            else:
                ref = batch.t_ms  # hop-1-only builders: dst is a seed position
            edge_attr_dict[key] = self.time_encoder(
                *_edge_age(batch.edge_attr_ms[key], ref, batch.edge_index[key])
            )
        rel_out = self.relational(x_dict, batch.edge_index, edge_attr_dict)

        rel_slots: list[Tensor] = []
        for node_type in cfg.memory_node_types:
            present = batch.endpoint_present[node_type].to(torch.float32).unsqueeze(-1)
            # The seed's own row inside the sampled subgraph is the first B rows
            # by construction of the sampler.
            rel_slots.append(rel_out[node_type][:b] * present)
        relational_block = torch.cat(rel_slots, dim=-1)

        # ---- 4. the head ----
        z = torch.cat(
            [
                batch.event_features * float(cfg.use_event_features),
                memory_block * float(cfg.use_memory),
                relational_block * float(cfg.use_relational),
            ],
            dim=-1,
        )
        return self.head(z).squeeze(-1)

    @torch.no_grad()
    def commit(self, batch: Batch) -> None:
        """Apply the batch to memory. Call AFTER scoring, never before.

        Every ordered pair of present endpoints in the batch is an event edge.
        The card-merchant pair is the payment itself; card-device is the same
        event observed through its device. Both update state.

        `use_event_features` IS APPLIED HERE TOO, and it was not before. The
        gate at the head input zeroed that block on the way into `self.head`,
        but `batch.event_features` went ungated into the GRU message -- so the
        `memory_only`, `relational_only` and `structure_only` arms all still
        consumed `amount` through memory, and their scores could not be read as
        "without row features". That is an ablation-interpretability defect
        rather than a leak: memory holds only committed past events either way.

        The multiply happens INSIDE `commit` rather than being stashed from
        `forward`, because `commit` is an independent no-grad entry point with
        two call sites; a cached attribute would make the write depend on a
        prior `forward` over the identical batch, and fail silently otherwise.
        """
        cfg = self.config
        event_eff = batch.event_features * float(cfg.use_event_features)
        pairs = [("Card", "Merchant"), ("Card", "Device")]
        for a, b_type in pairs:
            if a not in batch.endpoints or b_type not in batch.endpoints:
                continue
            mask = batch.endpoint_present[a] & batch.endpoint_present[b_type]
            if not bool(mask.any()):
                continue
            self.memory.commit(
                src=batch.endpoints[a][mask],
                dst=batch.endpoints[b_type][mask],
                t_ms=batch.t_ms[mask],
                event_features=event_eff[mask],
                order=batch.event_seq[mask],
            )

    def reset_memory(self) -> None:
        self.memory.reset()

    def detach_memory(self) -> None:
        self.memory.detach()

    #: Buffers renamed since a checkpoint may have been written. The key is what
    #: the old file holds, the value is what this class registers now.
    LEGACY_BUFFERS = {"memory.pend_raw": "memory.pend_event_features"}

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        """Accept checkpoints written before the `raw` -> `event_features` rename.

        `pend_raw` was a REGISTERED BUFFER, so its name is baked into every
        checkpoint produced up to that rename. Without this, loading one raises
        on a missing key and an unexpected key at once, which reads as a
        corrupt file rather than as a vocabulary change. The remap is applied
        in place before the normal load, so a renamed checkpoint and a current
        one take the identical path afterwards.
        """
        for old, new in self.LEGACY_BUFFERS.items():
            old_key, new_key = prefix + old, prefix + new
            if old_key in state_dict and new_key not in state_dict:
                state_dict[new_key] = state_dict.pop(old_key)
        return super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)


def _edge_age(
    edge_ts_ms: Tensor, ref_ts_ms: Tensor, edge_index: Tensor
) -> tuple[Tensor, Tensor]:
    """Per-edge `(log1p_age, seen)` relative to the destination's reference time.

    Every sampled edge is strictly older than its destination's cutoff, so
    `seen` is all ones and the age is a genuine elapsed-time delta. The clamp is
    still applied, because an edge whose stamp is corrupt should read maximally
    stale rather than producing a negative that wraps the cosine.
    """
    from tfgnn.model.time_encoder import MAX_AGE_MS

    dst = edge_index[1]
    ref = ref_ts_ms[dst.clamp(max=ref_ts_ms.numel() - 1)]
    delta = (ref - edge_ts_ms).clamp(min=0, max=MAX_AGE_MS)
    return torch.log1p(delta.to(torch.float32)), torch.ones_like(delta, dtype=torch.float32)
