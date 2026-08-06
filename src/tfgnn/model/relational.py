"""The typed R-GCN half: one attention conv per relation key, over memory.

CONVOLUTION CHOICE, ON EVIDENCE
-------------------------------
`HeteroConv({rel: TransformerConv(...)}, aggr="mean")`.

* `RGCNConv` and `FastRGCNConv` are eliminated structurally, not stylistically:
  their forward is `forward(self, x, edge_index, edge_type=None)`
  (`torch_geometric/nn/conv/rgcn_conv.py:164-165`) and passing `edge_attr`
  raises. Our edges carry a time encoding, and a relation whose messages cannot
  be modulated by *when* the edge happened is not a temporal model.
* `HGTConv` has the same limitation -- its only per-relation edge term is a
  learned scalar prior.
* `TransformerConv` routes `edge_attr` through `lin_edge` into both the
  attention key and the value, so "a two-minute-old co-purchase outweighs a
  two-month-old one" is learnable as an attention weighting.

TWO SETTINGS THAT ARE BUG FIXES, NOT TUNING
-------------------------------------------
`root_weight=False, bias=False`.

`HeteroConv` runs one conv per relation and then reduces across relations. Every
sub-conv with `root_weight=True` adds its own copy of the self-transform, and
every one with `bias=True` adds its own bias, so with N relations delivering
edges the self-term and the bias are multiplied by N -- and N *varies per batch*,
because a relation with no edges in this batch contributes nothing. The scale of
a node's own representation would then depend on which relations happened to
fire. The self-transform is applied once, outside, by `FusedFraudModel`.

`aggr="mean"` rather than `"sum"` for the same reason at the level of the
messages themselves.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torch_geometric.nn import HeteroConv, TransformerConv

RelationKey = tuple[str, str, str]


class RelationalEncoder(nn.Module):
    """Stacked `HeteroConv` layers over entity-to-entity relations.

    ONE LAYER IS THE DEFAULT, and the reasoning stands: TGN's own ablation
    reports that with memory present a single attention layer suffices where a
    memory-less TGAT needs two -- the two-hop breach path
    `card -> merchant -> other compromised cards` is traversed in one conv hop
    because the merchant's MEMORY already aggregates every card that transacted
    there. The second hop happened in event time, not message-passing depth.

    Depth is nevertheless configurable, because that argument deserves a
    measurement rather than a citation: with `layers=2` and a sampler supplying
    hop-2 edges (`StreamBatcher(hops=2)`), the breach cohort reaches the seed as
    explicit structure, not only as compressed memory. Whether that pays is an
    empirical question the ablation matrix answers. `layers >= 2` WITHOUT hop-2
    edges is a configuration error in the caller: the extra layers see no
    incoming edges for intermediates and degrade to self-transforms.
    """

    def __init__(
        self,
        relation_keys: tuple[RelationKey, ...],
        node_types: tuple[str, ...],
        in_dim: int,
        hidden_dim: int,
        edge_dim: int,
        heads: int = 2,
        dropout: float = 0.1,
        layers: int = 1,
    ) -> None:
        super().__init__()
        if hidden_dim % heads:
            raise ValueError(f"hidden_dim {hidden_dim} must divide by heads {heads}")
        if layers < 1:
            raise ValueError(f"layers must be >= 1, got {layers}")
        self.relation_keys = relation_keys
        self.node_types = node_types
        self.hidden_dim = hidden_dim
        self.layers = layers

        def make_layer(dim_in: int) -> HeteroConv:
            return HeteroConv(
                {
                    key: TransformerConv(
                        dim_in,
                        hidden_dim // heads,
                        heads=heads,
                        edge_dim=edge_dim,
                        dropout=dropout,
                        root_weight=False,  # see module docstring
                        bias=False,
                    )
                    for key in relation_keys
                },
                aggr="mean",
            )

        # Layer 0 maps memory_dim -> hidden; deeper layers map hidden -> hidden.
        # Depth only pays if the SAMPLER supplied edges into non-seed nodes
        # (hops >= 2 in StreamBatcher); with one-hop batches a second layer sees
        # no incoming edges for the intermediates and degrades to the
        # self-transform. The two knobs travel together via ModelConfig.
        self.convs = nn.ModuleList(
            [make_layer(in_dim)] + [make_layer(hidden_dim) for _ in range(layers - 1)]
        )
        self.root = nn.ModuleList(
            [
                nn.ModuleDict(
                    {t: nn.Linear(in_dim if i == 0 else hidden_dim, hidden_dim)
                     for t in node_types}
                )
                for i in range(layers)
            ]
        )
        self.norm = nn.ModuleList(
            [
                nn.ModuleDict({t: nn.LayerNorm(hidden_dim) for t in node_types})
                for _ in range(layers)
            ]
        )
        self.act = nn.ELU()

    def forward(
        self,
        x_dict: dict[str, Tensor],
        edge_index_dict: dict[RelationKey, Tensor],
        edge_attr_dict: dict[RelationKey, Tensor],
    ) -> dict[str, Tensor]:
        h = x_dict
        for i in range(self.layers):
            out = self.convs[i](h, edge_index_dict, edge_attr_dict=edge_attr_dict)
            nxt: dict[str, Tensor] = {}
            for node_type, x in h.items():
                # A node type that received no messages this batch is absent
                # from `out`. Substituting zeros keeps the self-transform
                # meaningful instead of dropping the type from the batch.
                messages = out.get(node_type)
                if messages is None:
                    messages = x.new_zeros((x.size(0), self.hidden_dim))
                nxt[node_type] = self.norm[i][node_type](
                    self.act(self.root[i][node_type](x) + messages)
                )
            h = nxt
        return h
