"""The 33 installed queries: names, parameters, result envelopes, and roles.

Every query name in the pipeline resolves through this module. A typo becomes an
`UnknownQuery` at import-adjacent call time rather than a TigerGraph 404 in the
middle of a six-hour export.

Roles matter operationally as much as functionally. `gsql/README.md`'s production
access boundary requires three least-privilege credentials, and `SUPERVISION`
marks exactly the queries the topology-export role must not be able to run.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Final


class Role(Enum):
    TOPOLOGY = "topology"        # label-free: bulk export and profiling
    SUPERVISION = "supervision"  # reads labels
    ONLINE = "online"            # single-seed serving and debugging


class UnknownQuery(KeyError):
    pass


@dataclass(frozen=True, slots=True)
class Query:
    name: str
    params: tuple[str, ...]
    role: Role
    source: str
    #: For paged exports: the result key holding the row array.
    rows_key: str | None = None
    #: For paged exports: the cursor parameter names, in call order.
    cursor: tuple[str, ...] = ()
    #: For paged exports: the control field whose zero value means "done".
    end_field: str | None = None
    #: Per-query page-size ceiling. The GSQL side clamps SILENTLY, so a request
    #: above this would page at a different size than the caller believes and
    #: the shard counts would not reconcile. The node pages cap at 5,000; the
    #: transaction, label and relation pages cap at 10,000.
    max_page_size: int = 10_000
    #: The documented stable sort keys for this query's rows.
    #: `gsql/README.md`: "Accumulator merge order and parallel file output are
    #: NOT guaranteed. Callers must sort every transaction, label,
    #: event-relation, node, and static-relation page by its documented stable
    #: keys." A page arrives shuffled, so this is a correctness requirement for
    #: any consumer that depends on stream order -- which, for a TGN, is all of
    #: them.
    sort_keys: tuple[str, ...] = ()

    def bind(self, **values: object) -> dict[str, object]:
        """Build a parameter dict, refusing unknown or missing names.

        pyTigerGraph silently ignores a parameter the query does not declare, so
        a renamed parameter degrades into a query run with its default rather
        than an error. This is the tripwire for that.
        """
        supplied = set(values)
        declared = set(self.params)
        if unknown := supplied - declared:
            raise TypeError(
                f"{self.name}: unknown parameter(s) {sorted(unknown)}; "
                f"declared: {sorted(declared)}"
            )
        if missing := declared - supplied:
            raise TypeError(f"{self.name}: missing parameter(s) {sorted(missing)}")
        return dict(values)


_PAGE = ("after_event_seq", "after_transaction_id")
_SNAP = "export_through_event_seq"


def _node_page(name: str, id_param: str, rows_key: str, source: str) -> Query:
    return Query(
        name=name,
        params=(id_param, _SNAP, "page_size"),
        role=Role.TOPOLOGY,
        source=source,
        rows_key=rows_key,
        cursor=(id_param,),
        end_field="rows_returned",
        max_page_size=5_000,
        sort_keys=(id_param.removeprefix("after_"),),
    )


_REGISTRY: Final[tuple[Query, ...]] = (
    # -- operations ------------------------------------------------------
    Query("tfgnn_graph_stats", (), Role.TOPOLOGY, "operations.gsql:12"),
    Query("tfgnn_validate_graph", (), Role.SUPERVISION, "operations.gsql:83"),
    Query(
        "tfgnn_profile_shared_identifiers",
        ("cutoff_event_seq", "cutoff_ts_ms", "hub_degree"),
        Role.TOPOLOGY,
        "operations.gsql:590",
    ),
    # -- dataset management ----------------------------------------------
    Query(
        "tfgnn_validate_point_in_time_topology",
        (),
        Role.TOPOLOGY,
        "dataset_management.gsql:32",
    ),
    Query("tfgnn_snapshot_manifest", (_SNAP,), Role.TOPOLOGY, "dataset_management.gsql:164"),
    Query(
        "tfgnn_supervision_manifest",
        (_SNAP, "labels_as_of_event_seq", "labels_as_of_ts_ms"),
        Role.SUPERVISION,
        "dataset_management.gsql:477",
    ),
    Query(
        "tfgnn_profile_temporal_splits",
        (
            "warmup_end_ts_ms",
            "train_end_ts_ms",
            "validation_end_ts_ms",
            "test_end_ts_ms",
            "training_labels_as_of_event_seq",
            "training_labels_as_of_ts_ms",
            "evaluation_labels_as_of_event_seq",
            "evaluation_labels_as_of_ts_ms",
        ),
        Role.SUPERVISION,
        "dataset_management.gsql:556",
    ),
    Query(
        "tfgnn_profile_temporal_fanout",
        ("cutoff_event_seq", "cutoff_ts_ms", "lookback_ms", "hub_degree"),
        Role.TOPOLOGY,
        "dataset_management.gsql:1035",
    ),
    # Not a paged export: it returns AGGREGATES, so it declares no rows_key,
    # cursor or end_field. TOPOLOGY because it reads no label attribute --
    # `--fast-bootstrap` must not need the supervision credential to fit an
    # encoder that never sees a label.
    #
    # Every parameter is listed even though the GSQL gives four of them
    # defaults: `Query.bind` refuses a missing name on purpose, because
    # pyTigerGraph silently substitutes the query's default for a parameter the
    # caller thought it was setting.
    Query(
        "tfgnn_bootstrap_stats",
        (
            "after_event_seq",
            "through_event_seq",
            "train_end_ts_ms",
            "amount_sample_target",
            "amount_sample_max",
            "max_distinct_per_categorical",
        ),
        Role.TOPOLOGY,
        "bootstrap_stats.gsql:167",
    ),
    # -- range-bounded variants, for the parallel fill reader -------------
    #
    # Same rows as the `_page` queries above, different PREDICATE SHAPE. The
    # keyset form is a disjunction across two attributes --
    #   (event_seq > after OR (event_seq == after AND transaction_id > after_id))
    # -- which is not a shape an attribute index applies to. These take a
    # two-term conjunction on `event_seq` alone, so with
    # `gsql/schema/schema_v2_event_seq_index.gsql` installed the per-page full
    # scan of 43,798,919 vertices can be skipped.
    #
    # No `cursor` and no `page_size`: the RANGE is the page. The caller sizes
    # the range, the query returns all of it, and the parallel reader's density
    # check verifies the count. `sort_keys` still matter -- the server may
    # return a range in any order and the reader requires stream order.
    #
    # Optional at runtime. `ParallelRemoteSource` probes `installed_queries()`
    # and falls back to the keyset pair when these are absent, so pulling this
    # code without running `make install-queries` changes nothing.
    Query(
        "tfgnn_export_transactions_range",
        ("after_event_seq", "through_event_seq"),
        Role.TOPOLOGY,
        "exports_range.gsql:179",
        rows_key="transaction_rows",
        end_field="rows_returned",
        sort_keys=("event_seq", "transaction_id"),
    ),
    Query(
        "tfgnn_export_memory_relations_range",
        ("after_event_seq", "through_event_seq"),
        Role.TOPOLOGY,
        "exports_range.gsql:294",
        rows_key="event_relation_rows",
        end_field="relation_rows_returned",
        sort_keys=("event_seq",),
    ),
    # The FUSED fill page: transactions + memory endpoints + mature labels in
    # one range-bounded call, because the three per-page queries select the
    # same 10,000 vertices three times and the labels need no traversal at all
    # -- they are attributes on those same vertices. SUPERVISION, not TOPOLOGY:
    # it reads label attributes, so the topology-export credential must not be
    # able to run it (production access boundary, gsql/README.md).
    #
    # The endpoint and label lists join by event_seq and carry no
    # transaction_id; only `transaction_rows` needs the documented sort. Probed
    # at runtime like the range pair: preferred when installed, invisible when
    # not.
    Query(
        "tfgnn_export_fill_page_range",
        (
            "after_event_seq",
            "through_event_seq",
            "labels_as_of_event_seq",
            "labels_as_of_ts_ms",
        ),
        Role.SUPERVISION,
        "exports_fill_fused.gsql:112",
        rows_key="transaction_rows",
        end_field="rows_returned",
        sort_keys=("event_seq", "transaction_id"),
    ),
    # -- transactions and supervision ------------------------------------
    Query(
        "tfgnn_export_transactions_page",
        (*_PAGE, _SNAP, "page_size"),
        Role.TOPOLOGY,
        "exports_transactions.gsql:27",
        rows_key="transaction_rows",
        cursor=_PAGE,
        end_field="rows_returned",
        sort_keys=("event_seq", "transaction_id"),
    ),
    Query(
        "tfgnn_export_labels_page",
        (*_PAGE, _SNAP, "labels_as_of_event_seq", "labels_as_of_ts_ms", "page_size"),
        Role.SUPERVISION,
        "exports_transactions.gsql:129",
        rows_key="label_rows",
        cursor=_PAGE,
        end_field="rows_returned",
        sort_keys=("event_seq", "transaction_id"),
    ),
    # -- nodes -----------------------------------------------------------
    _node_page("tfgnn_export_parties_page", "after_party_id", "party_rows", "exports_nodes.gsql:20"),
    _node_page("tfgnn_export_accounts_page", "after_account_id", "account_rows", "exports_nodes.gsql:85"),
    _node_page("tfgnn_export_cards_page", "after_card_id", "card_rows", "exports_nodes.gsql:152"),
    _node_page("tfgnn_export_merchants_page", "after_merchant_id", "merchant_rows", "exports_nodes.gsql:221"),
    _node_page("tfgnn_export_merchant_locations_page", "after_location_id", "merchant_location_rows", "exports_nodes.gsql:290"),
    _node_page("tfgnn_export_devices_page", "after_device_id", "device_rows", "exports_nodes.gsql:361"),
    _node_page("tfgnn_export_ip_addresses_page", "after_ip_id", "ip_address_rows", "exports_nodes.gsql:426"),
    _node_page("tfgnn_export_emails_page", "after_email_id", "email_rows", "exports_nodes.gsql:491"),
    _node_page("tfgnn_export_phones_page", "after_phone_id", "phone_rows", "exports_nodes.gsql:552"),
    _node_page("tfgnn_export_addresses_page", "after_address_id", "address_rows", "exports_nodes.gsql:615"),
    _node_page("tfgnn_export_identity_documents_page", "after_document_id", "identity_document_rows", "exports_nodes.gsql:680"),
    # -- relations -------------------------------------------------------
    Query(
        "tfgnn_export_event_relations_page",
        (*_PAGE, _SNAP, "page_size"),
        Role.TOPOLOGY,
        "exports_relations.gsql:34",
        rows_key="event_relation_rows",
        cursor=_PAGE,
        # NOT relations_returned: a page of transactions can legitimately emit
        # zero edges, and stopping on that would truncate the export silently.
        end_field="transactions_returned",
        sort_keys=("event_seq", "source_id", "relation_type", "target_id"),
    ),
    Query(
        "tfgnn_export_party_relations_page",
        ("after_party_id", _SNAP, "page_size"),
        Role.TOPOLOGY,
        "exports_relations.gsql:178",
        rows_key="static_relation_rows",
        cursor=("after_party_id",),
        end_field="sources_returned",
        sort_keys=("source_id", "relation_type", "target_id"),
    ),
    Query(
        "tfgnn_export_account_relations_page",
        ("after_account_id", _SNAP, "page_size"),
        Role.TOPOLOGY,
        "exports_relations.gsql:395",
        rows_key="static_relation_rows",
        cursor=("after_account_id",),
        end_field="sources_returned",
        sort_keys=("source_id", "relation_type", "target_id"),
    ),
    Query(
        "tfgnn_export_merchant_relations_page",
        ("after_merchant_id", _SNAP, "page_size"),
        Role.TOPOLOGY,
        "exports_relations.gsql:492",
        rows_key="static_relation_rows",
        cursor=("after_merchant_id",),
        end_field="sources_returned",
        sort_keys=("source_id", "relation_type", "target_id"),
    ),
    # -- single-seed online operations -----------------------------------
    Query(
        "tfgnn_get_temporal_context",
        ("transaction_id", "cutoff_event_seq", "cutoff_ts_ms", "lookback_ms", "per_relation_limit"),
        Role.ONLINE,
        "temporal_context.gsql:23",
    ),
    Query(
        "tfgnn_get_cutoff_features",
        ("transaction_id", "cutoff_event_seq", "cutoff_ts_ms"),
        Role.ONLINE,
        "temporal_context.gsql:324",
    ),
    Query(
        "tfgnn_audit_temporal_context",
        ("transaction_id", "cutoff_event_seq", "cutoff_ts_ms", "lookback_ms"),
        Role.ONLINE,
        "temporal_context.gsql:555",
    ),
    Query(
        "tfgnn_party_link_explanation",
        ("party_id", "cutoff_event_seq", "cutoff_ts_ms", "max_paths"),
        Role.ONLINE,
        "temporal_context.gsql:894",
    ),
)

BY_NAME: Final[dict[str, Query]] = {q.name: q for q in _REGISTRY}

MAX_PAGE_SIZE: Final = 10_000


def get(name: str) -> Query:
    try:
        return BY_NAME[name]
    except KeyError as exc:
        raise UnknownQuery(
            f"{name!r} is not one of the {len(BY_NAME)} registered queries"
        ) from exc


def by_role(role: Role) -> tuple[Query, ...]:
    return tuple(q for q in _REGISTRY if q.role is role)


#: The node export pages, paired with the vertex type each one populates.
NODE_PAGES: Final[dict[str, str]] = {
    "Party": "tfgnn_export_parties_page",
    "Account": "tfgnn_export_accounts_page",
    "Card": "tfgnn_export_cards_page",
    "Merchant": "tfgnn_export_merchants_page",
    "Merchant_Location": "tfgnn_export_merchant_locations_page",
    "Device": "tfgnn_export_devices_page",
    "IP_Address": "tfgnn_export_ip_addresses_page",
    "Email": "tfgnn_export_emails_page",
    "Phone": "tfgnn_export_phones_page",
    "Address": "tfgnn_export_addresses_page",
    "Identity_Document": "tfgnn_export_identity_documents_page",
}

#: The three static-relation pages, by their source vertex type.
STATIC_RELATION_PAGES: Final[dict[str, str]] = {
    "Party": "tfgnn_export_party_relations_page",
    "Account": "tfgnn_export_account_relations_page",
    "Merchant": "tfgnn_export_merchant_relations_page",
}
