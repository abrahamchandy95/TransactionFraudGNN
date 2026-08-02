"""Stage 4: a TGN that scores a transaction as it arrives.

======================================================================
WHY TGN, AND WHY IT IS NOT A PREFERENCE
======================================================================
Stage 3 measured `row_pair_gap_seconds` -- per-(card, merchant) recency -- at
**15.3% of total gain**, and its arm lifted test AUC-PR by +0.3115 where the
whole 37-column graph family gave +0.0098. That feature is the hand-built
scalar version of exactly what TGN's memory computes natively: a per-node state
updated on every interaction, whose principal input is a time encoding of the
gap since that node's last event.

It also diagnoses why Stage 2 lost 0.0231. The R-GCN produced STATIC
per-snapshot embeddings from a link-prediction objective with no notion of
recency, then handed 128 dense dimensions to a tree that can only threshold one
at a time. TGN inverts all three: the state is dynamic, the signal is recency,
and (4a below) the objective is the task.

======================================================================
TWO HEADS, ONE MEMORY. 4a IS THE POINT; 4b KEEPS THE COMPARISON HONEST.
======================================================================
4a  FraudHead      -- supervised, scores THIS transaction. The user's goal:
                      "actually catch the payment fraud transactions when they
                      happen."
4b  embeddings     -- memory read out per entity, exported for XGBoost as
                      `raw_plus_temporal_embeddings`, sibling to Stage 2's
                      arm and Stage 3's, so the 2x2 stays comparable.

*** 4a DELIBERATELY BREAKS D5. *** D5 is "the label never enters the GNN", and
it is why Stage 2 trained on link prediction instead. The user overrode it for
this arm on 2026-08-03. That is a legitimate decision and it is NOT a licence to
be quiet about it: any 4a number must be reported as breaking D5, because it is
not comparable to Stage 2's on that axis. 4b does not break it -- the embedding
export never sees a label -- which is precisely why 4b is the arm that belongs
in the lift table.

======================================================================
THE TEMPORAL GUARANTEE IS STRUCTURAL HERE, NOT A FILTER
======================================================================
Stage 2 had to FILTER sampled edges against each seed's event_seq (D3a) because
its graph was a static snapshot that contained everything. TGN has no such
graph. Memory is updated by a STRICTLY ORDERED STREAM of events, and a
transaction is scored from memory as it stood BEFORE that transaction was
applied. So "no future information" is a property of the update order rather
than a predicate someone can forget to write.

That is a stronger guarantee, and it is also more fragile in one specific way:
**the stream must be processed in non-decreasing time order, and the score must
be taken BEFORE update_state.** Reverse those two lines and the model reads its
own answer. `_assert_ordered` and the score-then-update sequencing in
`TemporalFraudModel.step` exist for that and must not be "tidied".

event_seq is a dense deterministic rank ordered by (unix_time, id)
(schema.gsql:181), so ordering by event_seq is ordering by time, with ties
broken deterministically. Order on event_seq, not unix_time: same order, no
ties to resolve.

======================================================================
ONE ID SPACE, AND THE REASON IT IS NOT OPTIONAL
======================================================================
`TGNMemory` takes a single `num_nodes` and indexes one flat memory table, so
cards and merchants share an index space here even though the rest of this repo
keeps them typed. Cards occupy [0, n_cards) and merchants
[n_cards, n_cards + n_merchants). `NodeSpace` owns that arithmetic so the
offset appears in exactly one place -- an off-by-one would silently give every
merchant a card's memory, which trains and scores without error and produces a
quietly meaningless model.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch_geometric.nn.models.tgn import (
    IdentityMessage,
    LastAggregator,
    TGNMemory,
)


@dataclass(frozen=True)
class NodeSpace:
    """The flat index space TGNMemory requires. Cards first, then merchants."""

    n_cards: int
    n_merchants: int

    @property
    def total(self) -> int:
        return self.n_cards + self.n_merchants

    def card(self, index: Tensor) -> Tensor:
        return index

    def merchant(self, index: Tensor) -> Tensor:
        return index + self.n_cards


class FraudHead(nn.Module):
    """4a. Score one transaction from both endpoints' memory plus its own row.

    Takes the card memory, the merchant memory, their elementwise product, and
    the transaction's own features. The product term is there deliberately:
    Stage 2's post-mortem was that a tree cannot form an interaction between
    two embedding blocks, so handing the model the product rather than hoping
    it is discovered is the one structural lesson that transfers.
    """

    def __init__(self, memory_dim: int, raw_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(memory_dim * 3 + raw_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(
        self, card_memory: Tensor, merchant_memory: Tensor, raw: Tensor
    ) -> Tensor:
        """Returns LOGITS, not probabilities.

        Logits so the caller can use BCEWithLogitsLoss, which is numerically
        stable and takes pos_weight -- both of which matter at 0.13%
        prevalence, where a plain BCE on probabilities spends its time
        confidently predicting zero.
        """
        features = torch.cat(
            [card_memory, merchant_memory, card_memory * merchant_memory, raw],
            dim=-1,
        )
        return self.net(features).squeeze(-1)


class TemporalFraudModel(nn.Module):
    """TGN memory + a fraud head, driven by a time-ordered transaction stream."""

    def __init__(
        self,
        space: NodeSpace,
        raw_dim: int,
        memory_dim: int = 100,
        time_dim: int = 100,
    ) -> None:
        super().__init__()
        self.space = space
        self.memory = TGNMemory(
            num_nodes=space.total,
            raw_msg_dim=raw_dim,
            memory_dim=memory_dim,
            time_dim=time_dim,
            message_module=IdentityMessage(raw_dim, memory_dim, time_dim),
            aggregator_module=LastAggregator(),
        )
        self.head = FraudHead(memory_dim, raw_dim)

    def reset(self) -> None:
        """Clear memory. Call at the start of every epoch.

        Not optional: memory carried across epochs would let epoch 2 begin with
        state derived from the whole stream, including its own future.
        """
        self.memory.reset_state()

    def detach(self) -> None:
        """Cut the graph between batches so backprop does not walk the whole
        stream. TGN's standard idiom; without it memory grows a gradient path
        back to the first event and the run OOMs partway through an epoch."""
        self.memory.detach()

    def step(
        self,
        card_index: Tensor,
        merchant_index: Tensor,
        event_time: Tensor,
        raw: Tensor,
    ) -> Tensor:
        """Score a batch of transactions, THEN fold them into memory.

        *** THE ORDER OF THE TWO BLOCKS BELOW IS THE TEMPORAL GUARANTEE. ***
        Reading memory before update_state is what makes the score depend only
        on strictly earlier events. Swapping them lets each transaction
        contribute to the state used to score itself, which produces an
        excellent loss curve and a worthless model.
        """
        # PyG's TGNMemory keeps `last_update` as a LONG buffer and index-puts
        # into it, so a float time raises "Index put requires the source and
        # destination dtypes match" from inside update_state -- a confusing
        # place to learn it. Caught here instead, and the fix is free: pass
        # event_seq, a dense integer rank over (unix_time, id), which is the
        # ordering this model wants anyway.
        if torch.is_floating_point(event_time):
            raise TypeError(
                "event_time must be an INTEGER tensor -- TGNMemory stores "
                "last_update as Long. Pass event_seq (a dense rank over "
                "(unix_time, id)) rather than a float unix_time; it is the "
                "same order with ties already broken."
            )

        src = self.space.card(card_index)
        dst = self.space.merchant(merchant_index)

        # --- read: memory as it stood BEFORE these events ---
        nodes = torch.cat([src, dst])
        memory, _ = self.memory(nodes)
        card_memory = memory[: src.numel()]
        merchant_memory = memory[src.numel() :]
        logits = self.head(card_memory, merchant_memory, raw)

        # --- write: only now do these events exist ---
        self.memory.update_state(src, dst, event_time, raw)
        return logits

    @torch.no_grad()
    def entity_embeddings(self) -> tuple[Tensor, Tensor]:
        """4b. Current memory, split back into (cards, merchants).

        Read AFTER a pass over a build's stream, so it is the state implied by
        every event below that build's cutoff and nothing later. Exported as
        `raw_plus_temporal_embeddings`; no label has touched this path.
        """
        index = torch.arange(self.space.total, device=self.memory.memory.device)
        memory, _ = self.memory(index)
        return memory[: self.space.n_cards], memory[self.space.n_cards :]


def assert_ordered(event_time: Tensor) -> None:
    """Refuse an out-of-order stream.

    The temporal guarantee is the update ORDER, so a shuffled stream silently
    destroys it -- and a per-epoch shuffle is the reflex on every other trainer
    in this repo. This is the tripwire for someone adding one here.
    """
    if event_time.numel() > 1 and bool((event_time[1:] < event_time[:-1]).any()):
        raise ValueError(
            "the event stream is not in non-decreasing time order. TGN's "
            "temporal guarantee IS the update order -- there is no per-seed "
            "filter to fall back on, unlike Stage 2's sampler. Sort on "
            "event_seq (a dense rank over (unix_time, id)) and do not shuffle."
        )
