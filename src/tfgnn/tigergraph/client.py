"""One TigerGraph connection, with timeouts, detached polling, and GSQL.

Schema-agnostic on purpose: this module knows about HTTP, tokens and query
status vocabulary, and nothing about `TransactionFraud_GNN`. Everything that
names a query lives in `tfgnn.tigergraph.queries`.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial
import time
from typing import Any, cast

import requests
from pyTigerGraph import TigerGraphConnection

from tfgnn.settings import Settings


class ClientQueryTimeoutError(requests.exceptions.ReadTimeout):
    """A TigerGraph query exceeded its configured deadline."""


class DetachedQueryError(RuntimeError):
    """A detached TigerGraph query ended unsuccessfully."""


_TERMINAL_OK = frozenset({"success", "completed", "complete", "finished"})
_TERMINAL_FAIL = frozenset(
    {"timeout", "aborted", "failed", "error", "cancelled", "canceled"}
)


def _find_value(payload: object, keys: frozenset[str]) -> object | None:
    """Depth-first search for the first value under any of `keys`.

    TigerGraph moves these fields between response envelopes across versions,
    so matching on the key rather than on a fixed path is what keeps the client
    working across an upgrade.
    """
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            if str(key).lower() in keys:
                return value
        for value in payload.values():
            found = _find_value(value, keys)
            if found is not None:
                return found
    elif isinstance(payload, list):
        for value in payload:
            found = _find_value(value, keys)
            if found is not None:
                return found
    return None


class Client:
    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or Settings()
        self.conn = TigerGraphConnection(
            host=self._settings.host,
            graphname=self._settings.graphname,
            gsqlSecret=self._settings.secret.get_secret_value(),
            tgCloud=self._settings.tg_cloud,
        )
        _ = self.conn.getToken(self._settings.secret.get_secret_value())
        self._install_default_timeout()

    @property
    def settings(self) -> Settings:
        return self._settings

    @property
    def graphname(self) -> str:
        return self._settings.graphname

    def _install_default_timeout(self) -> None:
        """Give every request a default (connect, read) deadline.

        pyTigerGraph does not thread a timeout through all of its own helpers --
        `getVertexCount`, `gsql` and the status pollers all issue bare requests.
        Without this, a stalled connection hangs forever rather than raising.
        The attribute name has moved between pyTigerGraph versions, so both
        spellings are tried and a miss is not fatal.
        """
        for attr in ("_session", "session"):
            session = getattr(self.conn, attr, None)
            if not isinstance(session, requests.Session):
                continue
            if getattr(session.request, "_tfgnn_has_default_timeout", False):
                return
            wrapped = partial(
                session.request,
                timeout=(
                    self._settings.connect_timeout_s,
                    self._settings.read_timeout_s,
                ),
            )
            setattr(wrapped, "_tfgnn_has_default_timeout", True)
            setattr(session, "request", wrapped)
            return

    # -- queries -----------------------------------------------------------

    def run(
        self,
        query_name: str,
        params: dict[str, object] | None = None,
        timeout_s: float | None = None,
        size_limit: int | None = None,
    ) -> list[Any]:
        """Run an installed query synchronously.

        Settings are seconds; pyTigerGraph's `timeout` is milliseconds, and the
        conversion happens exactly once, here.
        """
        query_timeout_s = timeout_s or self._settings.query_timeout_s
        try:
            return cast(
                list[Any],
                self.conn.runInstalledQuery(
                    query_name,
                    params or {},
                    timeout=int(query_timeout_s * 1000),
                    sizeLimit=size_limit or self._settings.response_size_limit_bytes,
                    usePost=True,
                ),
            )
        except requests.exceptions.ReadTimeout as exc:
            raise ClientQueryTimeoutError(
                f"installed query {query_name!r} exceeded the HTTP read deadline "
                f"({self._settings.read_timeout_s:.0f}s)"
            ) from exc

    def run_detached(
        self,
        query_name: str,
        params: dict[str, object] | None = None,
        timeout_s: float | None = None,
        size_limit: int | None = None,
    ) -> list[Any]:
        """Run a long query in detached mode and poll until it terminates."""
        query_timeout_s = timeout_s or self._settings.query_timeout_s
        poll_ceiling = self._settings.poll_interval_s

        submitted = self.conn.runInstalledQuery(
            query_name,
            params or {},
            timeout=int(query_timeout_s * 1000),
            sizeLimit=size_limit or self._settings.response_size_limit_bytes,
            usePost=True,
            runAsync=True,
        )
        if isinstance(submitted, str):
            request_id = submitted
        else:
            raw = _find_value(submitted, frozenset({"request_id", "requestid", "request-id"}))
            if raw is None:
                raise DetachedQueryError(
                    f"{query_name!r} did not return a detached request ID: {submitted!r}"
                )
            request_id = str(raw)

        deadline = time.monotonic() + query_timeout_s + 600.0
        # BACKOFF rather than a flat poll interval. A flat 15s poll put a 15s
        # floor under every detached query regardless of how fast it really
        # finished; measured on the previous pipeline, roughly eight such calls
        # per build cost ~10 minutes of pure client sleep. Starting at 0.25s and
        # doubling to the ceiling leaves a genuinely long query's status churn
        # exactly where it was while letting a sub-second query return in
        # sub-second time.
        wait = min(0.25, poll_ceiling)
        last_status = ""

        while True:
            payload = self.conn.checkQueryStatus(request_id)
            status = str(_find_value(payload, frozenset({"status"})) or "").strip().lower()

            if status and status != last_status:
                print(f"  [{query_name}] {status}")
                last_status = status

            if status in _TERMINAL_OK:
                return cast(list[Any], self.conn.getQueryResult(request_id))
            if status in _TERMINAL_FAIL:
                raise DetachedQueryError(
                    f"{query_name!r} ended with status {status!r}: {payload!r}"
                )
            if time.monotonic() >= deadline:
                raise ClientQueryTimeoutError(
                    f"{query_name!r} did not reach a terminal state within "
                    f"{query_timeout_s + 600:.0f}s"
                )

            time.sleep(wait)
            wait = min(wait * 2.0, poll_ceiling)

    def interpret(self, body: str, timeout_s: float | None = None) -> list[Any]:
        """Run an interpreted (uninstalled) query. Used by the profiler."""
        try:
            return cast(list[Any], self.conn.runInterpretedQuery(body))
        except requests.exceptions.ReadTimeout as exc:
            raise ClientQueryTimeoutError(
                "interpreted query exceeded the HTTP read deadline"
            ) from exc

    def gsql(self, statement: str) -> str:
        """Execute GSQL statements and return the transcript as text."""
        result = self.conn.gsql(statement)
        return result if isinstance(result, str) else str(result)

    # -- catalogue ---------------------------------------------------------

    def installed_queries(self) -> frozenset[str]:
        """Names of the queries currently installed on this graph."""
        endpoints = self.conn.getEndpoints(builtin=False, dynamic=True, static=False)
        return frozenset(str(k).rstrip("/").split("/")[-1] for k in endpoints)

    def vertex_counts(self) -> dict[str, int]:
        return {str(k): int(v) for k, v in self.conn.getVertexCount("*").items()}

    def edge_counts(self) -> dict[str, int]:
        return {str(k): int(v) for k, v in self.conn.getEdgeCount("*").items()}
