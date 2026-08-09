"""One TigerGraph connection, with timeouts, detached polling, and GSQL.

Schema-agnostic on purpose: this module knows about HTTP, tokens and query
status vocabulary, and nothing about `TransactionFraud_GNN`. Everything that
names a query lives in `tfgnn.tigergraph.queries`.
"""

from collections.abc import Mapping
from functools import partial
import time
from typing import Any, cast

import requests
from pyTigerGraph import TigerGraphConnection

from tfgnn.settings import Settings


#: Transport faults worth retrying. Deliberately excludes HTTPError: a 4xx is a
#: bad request and a 5xx from an installed query is usually a real server-side
#: failure (the OOM this instance has already produced once), neither of which a
#: backoff fixes.
RETRYABLE: tuple[type[BaseException], ...] = (
    requests.exceptions.ConnectionError,
    requests.exceptions.ChunkedEncodingError,
)
RETRY_ATTEMPTS = 4
RETRY_BASE_S = 2.0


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
        self._disable_auth_sniff_reparse()

    def _disable_auth_sniff_reparse(self) -> None:
        """Stop pyTigerGraph parsing every response body TWICE.

        Stock pyTigerGraph 2.0.x `_req` guards its 401-token-refresh path with
        `self._token_source != 'user'`. `getToken(secret)` sets the source to
        'generated', so on EVERY 2xx response with a body the client runs a
        full `json.loads(res.content)` over the entire payload -- a 22 MB page
        costs ~76-97 ms, measured -- solely to sniff for an auth-failure JSON,
        discards the tree, and then parses the identical bytes AGAIN in
        `_parse_req`. Half the client's parse CPU is pure waste, and it is
        GIL-held waste: with N parallel fill readers the sniff parses serialize
        against each other and against the useful parse (measured 3.98x wall at
        4 threads -- zero overlap).

        Declaring the token user-supplied skips the sniff branch entirely. The
        trade: a token that expires MID-RUN is no longer auto-re-minted on 401.
        Accepted deliberately -- tokens default to a 30-day lifetime against
        runs measured in days, and an expired token now fails loudly through
        the normal HTTP error path (RETRYABLE excludes HTTPError on purpose)
        instead of stalling in a refresh loop. The `hasattr` guard keeps this a
        no-op on any pyTigerGraph version that renames the attribute.
        """
        if hasattr(self.conn, "_token_source"):
            self.conn._token_source = "user"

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

        # RETRY, BECAUSE ONE BLIP USED TO COST A WHOLE EPOCH.
        #
        # A training epoch is hundreds to thousands of sequential page reads. At
        # 201 pages x 3 queries for a 2M window, a per-call failure probability
        # of even 0.1% makes a completed epoch a coin flip -- and there was no
        # retry anywhere, so a single transient error discarded the pass.
        #
        # These pages are READ-ONLY keyset queries: the same cursor returns the
        # same rows, so a retry cannot double-apply anything and needs no
        # idempotency key. Only transport faults are retried; a malformed
        # parameter or an uninstalled query fails on the first attempt, because
        # backing off five times over a permanent error just delays the report.
        last: Exception | None = None
        for attempt in range(RETRY_ATTEMPTS):
            try:
                return cast(
                    list[Any],
                    self.conn.runInstalledQuery(
                        query_name,
                        params or {},
                        timeout=int(query_timeout_s * 1000),
                        sizeLimit=size_limit
                        or self._settings.response_size_limit_bytes,
                        usePost=True,
                    ),
                )
            except requests.exceptions.ReadTimeout as exc:
                last = ClientQueryTimeoutError(
                    f"installed query {query_name!r} exceeded the HTTP read "
                    f"deadline ({self._settings.read_timeout_s:.0f}s)"
                )
                last.__cause__ = exc
            except RETRYABLE as exc:
                last = exc

            if attempt < RETRY_ATTEMPTS - 1:
                delay = RETRY_BASE_S * (2**attempt)
                print(
                    f"    {query_name}: {type(last).__name__} on attempt "
                    f"{attempt + 1}/{RETRY_ATTEMPTS}; retrying in {delay:.1f}s",
                    flush=True,
                )
                time.sleep(delay)

        assert last is not None
        raise last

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

    # -- catalog ---------------------------------------------------------

    def installed_queries(self) -> frozenset[str]:
        """Names of the queries currently installed on this graph."""
        endpoints = self.conn.getEndpoints(builtin=False, dynamic=True, static=False)
        return frozenset(str(k).rstrip("/").split("/")[-1] for k in endpoints)

    def vertex_counts(self) -> dict[str, int]:
        return {str(k): int(v) for k, v in self.conn.getVertexCount("*").items()}

    def edge_counts(self) -> dict[str, int]:
        return {str(k): int(v) for k, v in self.conn.getEdgeCount("*").items()}
