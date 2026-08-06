"""TigerGraph connection settings, read from a `.env` at the repository root.

`HOST` and `SECRET` are required. `GRAPHNAME` defaults to the one graph this
pipeline targets, so a `.env` left over from an earlier schema cannot silently
point the exporter at a graph that no longer exists.
"""

from __future__ import annotations

from typing import ClassVar

from pydantic import (
    AliasChoices,
    Field,
    SecretStr,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

from tfgnn.config import project_root
from tfgnn.contract import GRAPH_NAME


class Settings(BaseSettings):
    # env_file ANCHORED TO THE PROJECT, not to the shell's cwd. Pydantic
    # resolves a bare ".env" against the current working directory, so running
    # any entry point from anywhere but the repo root loaded NO credentials at
    # all -- and the failure surfaced later as an authentication error against
    # an empty host, which reads like a bad secret rather than a file that was
    # never opened.
    #
    # Real environment variables still win over the file, which is what a CI
    # runner or a container without a .env relies on.
    model_config: ClassVar[SettingsConfigDict] = SettingsConfigDict(
        env_file=project_root() / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    host: str = Field(
        default="",
        validation_alias=AliasChoices("TG_HOST", "HOST", "host"),
    )
    # DEFAULTED, not required. The instance holds exactly one graph and this
    # pipeline is written against its schema; a stale `GRAPHNAME=TF_GNN` in an
    # old .env would otherwise authenticate fine and then fail on every query
    # with "graph not found", which reads like a permissions problem.
    graphname: str = Field(
        default=GRAPH_NAME,
        validation_alias=AliasChoices("TG_GRAPHNAME", "GRAPHNAME", "graphname"),
    )
    secret: SecretStr = Field(
        default=SecretStr(""),
        validation_alias=AliasChoices("TG_SECRET", "SECRET", "secret"),
    )

    connect_timeout_s: float = Field(
        default=30.0,
        validation_alias=AliasChoices("TG_CONNECT_TIMEOUT_S", "CONNECT_TIMEOUT_S"),
    )
    # Seconds here; the client converts to milliseconds exactly once.
    query_timeout_s: float = Field(
        default=3_600.0,
        validation_alias=AliasChoices("TG_QUERY_TIMEOUT_S", "QUERY_TIMEOUT_S"),
    )
    read_timeout_s: float = Field(
        default=3_720.0,
        validation_alias=AliasChoices("TG_READ_TIMEOUT_S", "READ_TIMEOUT_S"),
    )
    poll_interval_s: float = Field(
        default=15.0,
        validation_alias=AliasChoices("TG_POLL_INTERVAL_S", "POLL_INTERVAL_S"),
    )
    response_size_limit_bytes: int = Field(
        default=500_000_000,
        validation_alias=AliasChoices(
            "TG_RESPONSE_SIZE_LIMIT_BYTES", "RESPONSE_SIZE_LIMIT_BYTES"
        ),
    )
    tg_cloud: bool = Field(
        default=True,
        validation_alias=AliasChoices("TG_CLOUD", "TGCLOUD", "tg_cloud"),
    )
    allow_any_graph: bool = Field(
        default=False,
        validation_alias=AliasChoices("TFGNN_ALLOW_ANY_GRAPH"),
    )

    @field_validator("host", "graphname")
    @classmethod
    def _str_required(cls, value: str, info: ValidationInfo) -> str:
        if not value:
            raise ValueError(f"{info.field_name or 'field'} must be set in .env")
        return value

    @field_validator("secret")
    @classmethod
    def _secret_required(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value():
            raise ValueError("SECRET must be set in .env")
        return value

    @field_validator(
        "connect_timeout_s", "query_timeout_s", "read_timeout_s", "poll_interval_s"
    )
    @classmethod
    def _positive_timeout(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("timeout values must be positive")
        return value

    @model_validator(mode="after")
    def _graph_is_the_one_we_target(self) -> "Settings":
        # This pipeline is written against exactly one schema. A .env left over
        # from an earlier era names a graph that no longer exists on the
        # instance, and the resulting REST-1004 ("graph name ... is not found")
        # reads like a permissions or URL problem rather than a stale config
        # line. Convert it into the one-line fix it actually is.
        if self.graphname != GRAPH_NAME and not self.allow_any_graph:
            raise ValueError(
                f"GRAPHNAME is {self.graphname!r}, but this pipeline targets "
                f"{GRAPH_NAME!r} (see src/tfgnn/contract.py). Update the "
                f"GRAPHNAME line in .env to {GRAPH_NAME}, or unset it to take "
                "the default. Set TFGNN_ALLOW_ANY_GRAPH=1 to override."
            )
        return self

    @model_validator(mode="after")
    def _timeouts_are_consistent(self) -> "Settings":
        # The HTTP read deadline must outlast the query deadline, or a query
        # that is still running gets its socket closed and the failure reports
        # as a connection error rather than as the timeout it actually is.
        if self.read_timeout_s <= self.query_timeout_s:
            raise ValueError(
                f"TG_READ_TIMEOUT_S ({self.read_timeout_s:.0f}) must exceed "
                f"TG_QUERY_TIMEOUT_S ({self.query_timeout_s:.0f}); leave both "
                "unset to use the defaults."
            )
        return self
