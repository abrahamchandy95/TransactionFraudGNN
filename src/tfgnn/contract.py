"""The single source of truth for column names, relations, and what may be a feature.

Every string a downstream module needs about the `TransactionFraud_GNN` schema
lives here. Nothing else hard-codes a column or an edge type, so a schema change
is one edit and a failed import rather than a silent column drop.

Three kinds of fact are encoded, and the distinction matters:

* **Contract** -- read off `gsql/queries/*.gsql` and `gsql/schema/schema.gsql`.
  These are what the database will emit.
* **Measured** -- read off the live instance on 2026-08-06 and recorded in
  `docs/CORPUS_PROFILE.md`. These are properties of the data *as loaded*, and
  each one is re-asserted at build time (see `assert_measured_invariants`) so a
  reload that changes them fails loudly instead of quietly degrading a model.
* **Refusal** -- columns that exist and must never reach the model. Each carries
  its reason inline. `FORBIDDEN` is checked by `assert_no_forbidden`, which every
  tensor-building path calls; a refusal with no enforcing reader is decoration.
"""

from __future__ import annotations

from typing import Final

# --------------------------------------------------------------------------
# Graph identity
# --------------------------------------------------------------------------

GRAPH_NAME: Final = "TransactionFraud_GNN"

# --------------------------------------------------------------------------
# Vertex types
# --------------------------------------------------------------------------

TRANSACTION: Final = "Payment_Transaction"

#: Every persistent (non-event) vertex type, with its primary-id attribute.
#: Order matters: it fixes the dense-index block order in `data.ids`.
NODE_TYPES: Final[dict[str, str]] = {
    "Card": "card_id",
    "Merchant": "merchant_id",
    "Device": "device_id",
    "Account": "account_id",
    "IP_Address": "ip_id",
    "Party": "party_id",
    "Merchant_Location": "location_id",
    "Email": "email_id",
    "Phone": "phone_id",
    "Address": "address_id",
    "Identity_Document": "document_id",
}

#: Node types that carry a TGN memory row.
#:
#: MEASURED justification, not analogy (`docs/CORPUS_PROFILE.md` section 3):
#:   Card     -- 93.2% of compromised cards complete their fraud run inside 7
#:               days; 93.7% carry >=2 frauds. Per-entity state that evolves in
#:               event time is exactly what memory represents.
#:   Merchant -- 27 merchants are the common point of purchase for >100 distinct
#:               compromised cards (max 1,809); one carries 10.5% of all fraud.
#:   Device   -- 2,361 devices run at >10x base rate; 829 bridge >=2 compromised
#:               cards.
#:
#: IP_Address is deliberately EXCLUDED despite carrying an event relation.
#: 850,306 IPs would be 75% of the memory table, and `TGNMemory._get_updated_memory`
#: allocates an O(num_nodes) scatter buffer *per step* regardless of batch size
#: (torch_geometric/nn/models/tgn.py:151-152). Including IP triples the per-step
#: floor to buy the weakest measured channel (1.03x lift, section 3.4).
MEMORY_NODE_TYPES: Final[tuple[str, ...]] = ("Card", "Merchant", "Device")

# --------------------------------------------------------------------------
# Relations
# --------------------------------------------------------------------------

#: The six per-transaction participation relations, as `tfgnn_export_event_relations_page`
#: emits them: (forward edge type, FROM, TO, reverse edge type).
EVENT_RELATIONS: Final[tuple[tuple[str, str, str, str], ...]] = (
    ("Transaction_From_Account", TRANSACTION, "Account", "Account_Initiated_Transaction"),
    ("Transaction_Used_Card", TRANSACTION, "Card", "Card_Used_By_Transaction"),
    ("Transaction_At_Merchant", TRANSACTION, "Merchant", "Merchant_Received_Transaction"),
    ("Transaction_At_Location", TRANSACTION, "Merchant_Location", "Location_Observed_In_Transaction"),
    ("Transaction_Used_Device", TRANSACTION, "Device", "Device_Used_By_Transaction"),
    ("Transaction_From_IP", TRANSACTION, "IP_Address", "IP_Observed_In_Transaction"),
)

#: The ten slowly-changing master-data relations, same tuple shape.
STATIC_RELATIONS: Final[tuple[tuple[str, str, str, str], ...]] = (
    ("Party_Owns_Account", "Party", "Account", "Account_Owned_By_Party"),
    ("Account_Has_Card", "Account", "Card", "Card_Belongs_To_Account"),
    ("Party_Has_Email", "Party", "Email", "Email_Belongs_To_Party"),
    ("Party_Has_Phone", "Party", "Phone", "Phone_Belongs_To_Party"),
    ("Party_Has_Address", "Party", "Address", "Address_Belongs_To_Party"),
    ("Party_Has_Identity_Document", "Party", "Identity_Document", "Identity_Document_Belongs_To_Party"),
    ("Party_Has_Device", "Party", "Device", "Device_Associated_With_Party"),
    ("Party_Has_IP", "Party", "IP_Address", "IP_Associated_With_Party"),
    ("Party_Operates_Merchant", "Party", "Merchant", "Merchant_Operated_By_Party"),
    ("Merchant_Has_Location", "Merchant", "Merchant_Location", "Location_Belongs_To_Merchant"),
)

#: Message-passing relation keys for the relational encoder, as PyG triples.
#:
#: These are NOT the database edge types. The database routes everything through
#: the `Payment_Transaction` vertex; a transaction vertex has no memory row and no
#: persistent identity, so message passing through it would deliver a reset vector.
#: `data.build` projects each event down to a direct entity-to-entity edge stamped
#: with the event's own `event_seq`/`event_ts_ms`.
#:
#: MEASURED ordering (section 3): the merchant channel is the strongest relational
#: signal, the device channel second, and the party-PII channel is ~1.0x and lives
#: in `OPTIONAL_RELATION_KEYS` rather than here.
RELATION_KEYS: Final[tuple[tuple[str, str, str], ...]] = (
    ("Card", "transacted_at", "Merchant"),
    ("Merchant", "rev_transacted_at", "Card"),
    ("Card", "used_device", "Device"),
    ("Device", "rev_used_device", "Card"),
)

#: Ablation-only relation keys, OFF by default.
#:
#: MEASURED (section 3.4): transactions whose owning Party shares an identity
#: attribute with another Party run at 0.99x-1.14x the base fraud rate. Three of
#: the four channels are indistinguishable from base. The r4 design put these at
#: the centre of the model; the data says they are decoration. They stay
#: buildable so the claim is testable, and off so they cost nothing.
OPTIONAL_RELATION_KEYS: Final[tuple[tuple[str, str, str], ...]] = (
    ("Card", "same_account", "Card"),
    ("Card", "same_party", "Card"),
    ("Card", "shares_device_owner", "Card"),
    ("Card", "shares_document", "Card"),
)

# --------------------------------------------------------------------------
# Transaction export columns -- `tfgnn_export_transactions_page`, in emit order
# --------------------------------------------------------------------------

TRANSACTION_COLUMNS: Final[tuple[str, ...]] = (
    "transaction_id",
    "event_time",
    "event_ts_ms",
    "event_seq",
    "amount",
    "amount_present",
    "currency",
    "transaction_type",
    "channel",
    "entry_mode",
    "card_present",
    "is_cross_border",
    "is_recurring",
    "merchant_category_code",
    "has_event_location",
    "event_latitude",
    "event_longitude",
    "device_risk_score",
    "ip_risk_score",
)

#: Identifiers and clocks. Never a raw feature; deltas of `event_ts_ms` are.
CONTROL_COLUMNS: Final[frozenset[str]] = frozenset(
    {"transaction_id", "event_time", "event_ts_ms", "event_seq"}
)

#: Columns measured CONSTANT across all 43,798,919 rows (section 4).
#: Carrying them is not merely wasteful: the r4 era measured that dead input
#: slots actively cost accuracy (44 of 96 memory slots carrying nothing scored
#: 0.1888 against memory-only's 0.3964). Asserted, then dropped.
CONSTANT_COLUMNS: Final[dict[str, object]] = {
    "transaction_type": "purchase",
    "is_recurring": False,
    "is_cross_border": False,
    "amount_present": True,
}

#: Columns that are exact restatements of another column (section 4).
#: `channel == "pos"` <=> `card_present` <=> `entry_mode != "ecommerce"` <=>
#: a `Transaction_At_Location` edge exists. Keep ONE, drop the rest, and keep
#: `entry_mode` rather than `channel` because it additionally splits POS into
#: chip/magstripe -- a split measured to carry no fraud signal (0.0681% vs
#: 0.0677%) but which costs nothing to retain and would be the first thing to
#: change on a real corpus.
REDUNDANT_COLUMNS: Final[dict[str, str]] = {
    "channel": "entry_mode",
    "card_present": "entry_mode",
}

#: value -> the mask column that says whether the value is real.
#: `-1` on the risk scores means UNAVAILABLE, not low risk (schema.gsql:230-231);
#: `0,0` is a real coordinate, so `has_event_location` is load-bearing.
#: Imputing any of these to zero teaches the model that "unknown" is "safe".
SENTINEL_MASKS: Final[dict[str, str]] = {
    "event_latitude": "has_event_location",
    "event_longitude": "has_event_location",
    "device_risk_score": "device_risk_score_present",
    "ip_risk_score": "ip_risk_score_present",
}

RISK_SENTINEL: Final = -1.0

# --------------------------------------------------------------------------
# Supervision -- `tfgnn_export_labels_page`
# --------------------------------------------------------------------------

LABEL: Final = "fraud_label"
LABEL_KNOWN: Final = "label_known"
LABEL_COLUMNS: Final[tuple[str, ...]] = (
    "transaction_id",
    "event_seq",
    LABEL,
    LABEL_KNOWN,
    "label_available_seq",
    "label_available_ts_ms",
    "label_source",
)

#: Columns that must never reach a feature tensor, a TGN message, an R-GCN edge
#: feature, or the head. Each entry states why, because a refusal without a
#: reason gets deleted by the next person who needs the column.
FORBIDDEN: Final[dict[str, str]] = {
    LABEL: "the target",
    LABEL_KNOWN: "derived from the target's availability",
    "label_source": "derived from adjudication, which happens after the event",
    "label_available_seq": (
        "MEASURED PERFECT LEAK: every legitimate row is adjudicated at exactly "
        "120.0 days and every fraudulent row strictly before 90 "
        "(docs/CORPUS_PROFILE.md section 2.2). The delay alone separates the "
        "classes with certainty."
    ),
    "label_available_ts_ms": "same perfect leak as label_available_seq",
    "valid_to_seq": (
        "a currently-known relationship END is future information for an "
        "earlier seed (gsql/README.md, 'Relations'). Sampler control only."
    ),
    "confidence": "provenance captured at valid_from_seq, not an event-time fact",
    "source_system": "provenance only",
}


def model_feature_columns() -> tuple[str, ...]:
    """Transaction columns that survive every refusal, in a stable order."""
    dropped = (
        CONTROL_COLUMNS
        | set(CONSTANT_COLUMNS)
        | set(REDUNDANT_COLUMNS)
        | set(FORBIDDEN)
    )
    return tuple(c for c in TRANSACTION_COLUMNS if c not in dropped)


#: The blanket rule, which catches columns nobody thought to refuse by name.
#:
#: No raw clock may enter any tensor. Only *seed-relative deltas*, through the
#: shared time encoder, may. This closes a whole family of leaks at once:
#:
#:   * `first_seen_seq` / `first_seen_ts_ms` on a node attribute vector is a
#:     direct calendar proxy -- "this entity is new" is perfectly correlated
#:     with "this row is late in the stream", and the splits are calendar cuts,
#:     so the model can learn the split instead of the fraud.
#:   * `valid_from_seq` on a static edge is the same thing one module over.
#:   * absolute `event_ts_ms` lets the model read the calendar directly.
#:
#: A deny-list of specific names cannot catch the column nobody anticipated; a
#: suffix rule can, and every one of these columns is named by convention.
CLOCK_SUFFIXES: Final[tuple[str, ...]] = ("_seq", "_ts_ms", "_time")

#: Names permitted to carry a clock suffix because they are control, not features.
CLOCK_EXEMPT: Final[frozenset[str]] = frozenset(
    {"event_seq", "event_ts_ms", "label_available_seq", "label_available_ts_ms"}
)


def assert_no_raw_clocks(columns: object, where: str) -> None:
    """Raise if any raw clock column is about to become a tensor.

    Control columns are exempt because they are consumed as ordering and
    masking, never as model input -- `assert_no_forbidden` is what stops the
    label clocks, and `CONTROL_COLUMNS` is what stops the event clocks.
    """
    offenders = sorted(
        c
        for c in {str(x) for x in columns}  # type: ignore[union-attr]
        if c not in CLOCK_EXEMPT and c.endswith(CLOCK_SUFFIXES)
    )
    if offenders:
        raise ValueError(
            f"raw clock column(s) reached {where}: {offenders}. Absolute "
            "timestamps and sequence numbers are calendar proxies and the "
            "splits are calendar cuts. Pass a seed-relative delta through "
            "tfgnn.model.time_encoder instead."
        )


def assert_no_forbidden(columns: object, where: str) -> None:
    """Raise if any refused column reached `columns`.

    Called by every path that builds a tensor. This is the reader that makes
    `FORBIDDEN` real -- the r4 era shipped a `FORBIDDEN_AS_FEATURES` frozenset
    whose only consumer intersected it with a list that could not contain the
    label by construction, so the whole mechanism was inert.
    """
    present = sorted(set(FORBIDDEN) & {str(c) for c in columns})  # type: ignore[operator]
    if present:
        reasons = "\n".join(f"  {c}: {FORBIDDEN[c]}" for c in present)
        raise ValueError(f"forbidden column(s) reached {where}:\n{reasons}")


# --------------------------------------------------------------------------
# Measured invariants -- re-checked at build time
# --------------------------------------------------------------------------

#: Read from the live instance 2026-08-06. `data.build` asserts each one and
#: refuses to proceed on a mismatch, because every design decision above was
#: taken from these numbers. A reload that changes them invalidates the design,
#: and that must surface as a failed build rather than a worse metric.
MEASURED: Final[dict[str, int | float | str]] = {
    "transactions": 43_798_919,
    "event_seq_min": 1,
    "event_seq_max": 43_798_919,
    "event_ts_ms_min": 1_640_995_200_000,  # 2022-01-01T00:00:00Z
    "event_ts_ms_max": 1_735_689_593_000,  # 2024-12-31T23:59:53Z
    "fraud": 52_466,
    "label_known": 38_784_517,
    "label_immature": 5_014_402,
    "cards": 129_540,
    "merchants": 3_692,
    "devices": 142_542,
    "max_label_delay_ms": 10_368_000_000,  # exactly 120.0 days
}

#: Immature rows carry a concrete `fraud_label = 0`, NOT the schema's `-1`
#: default (section 2.1). `label_known` is therefore the only correct filter,
#: and it is not equivalent to any prefix cut on `event_seq`: mature and
#: immature rows interleave from seq 38,779,424 to the end.
IMMATURE_INTERLEAVE_FROM: Final = 38_779_424


class CorpusMismatch(RuntimeError):
    """The loaded corpus no longer matches what the design was measured against."""


def assert_measured_invariants(observed: dict[str, int | float]) -> None:
    """Compare a fresh profile against `MEASURED`; raise on any disagreement."""
    drift = {
        key: (MEASURED[key], observed[key])
        for key in observed
        if key in MEASURED and observed[key] != MEASURED[key]
    }
    if drift:
        lines = "\n".join(
            f"  {k}: designed against {want!r}, instance now reports {got!r}"
            for k, (want, got) in sorted(drift.items())
        )
        raise CorpusMismatch(
            "the loaded corpus differs from the profile this pipeline was "
            f"designed against (docs/CORPUS_PROFILE.md):\n{lines}\n"
            "Re-run `python -m tfgnn.tigergraph.probe` and revisit the design "
            "decisions in tfgnn/contract.py before training."
        )
