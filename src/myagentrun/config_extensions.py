"""Configuration validation for optional runtime extensions."""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from myagentrun.domain import JsonValue
from myagentrun.domain.memory import (
    MAX_FORBIDDEN_MEMORY_SOURCES,
    MAX_PROJECT_ENTRIES,
    MIN_INDEX_TOKENS,
    MIN_READ_TOKENS,
    MemoryConfig,
    MemoryEvidenceFile,
    MemoryEvidenceGrant,
)
from myagentrun.domain.verification import MAX_VERIFICATION_SECONDS, VerificationConfig


class _PluginConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1)
    config: dict[str, JsonValue] = Field(default_factory=dict)


class _NetworkRuleConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    host: str = Field(min_length=1)
    protocol: str = Field(default="tcp", pattern=r"^(tcp|udp)$")
    ports: list[int] = Field(default_factory=list)


class _VerificationSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    argv: list[str] = Field(min_length=1)
    criterion_version: str
    cwd: str = "."
    timeout_seconds: float = Field(
        default=30.0, gt=0, le=MAX_VERIFICATION_SECONDS, allow_inf_nan=False
    )

    def as_domain(self) -> VerificationConfig:
        return VerificationConfig(
            tuple(self.argv), self.criterion_version, self.cwd, self.timeout_seconds
        )

    @model_validator(mode="after")
    def _validate_domain(self) -> Self:
        self.as_domain()
        return self


class _MemoryFileSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)
    path: str = Field(min_length=1, max_length=512)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")

    def as_domain(self) -> MemoryEvidenceFile:
        return MemoryEvidenceFile(self.path, self.sha256)


class _MemoryGrantSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)
    evidence_id: str = Field(pattern=r"^[a-z][a-z0-9_]{0,127}$")
    document: _MemoryFileSettings

    def as_domain(self) -> MemoryEvidenceGrant:
        return MemoryEvidenceGrant(self.evidence_id, self.document.as_domain())


class _MemorySettings(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)
    project_id: str
    applicable_version: str
    database: str
    storage_root: str
    retrieval_mode: Literal["deterministic_v1", "progressive_v2"] = "deterministic_v1"
    retrieval_selector: Literal["memory_lexical_v1", "memory_lexical_v2"] = "memory_lexical_v1"
    index_token_limit: int = Field(default=512, ge=MIN_INDEX_TOKENS, le=512)
    search_token_limit: int = Field(default=512, ge=MIN_INDEX_TOKENS, le=512)
    read_token_limit: int = Field(default=2048, ge=MIN_READ_TOKENS, le=2048)
    evidence_root: str | None = None
    evidence_grants: list[_MemoryGrantSettings] = Field(
        default_factory=list, max_length=MAX_PROJECT_ENTRIES
    )
    forbidden_content_sha256: list[Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]] = Field(
        default_factory=list, max_length=MAX_FORBIDDEN_MEMORY_SOURCES
    )

    def as_domain(self) -> MemoryConfig:
        return MemoryConfig(
            self.project_id,
            self.applicable_version,
            self.database,
            self.storage_root,
            self.evidence_root,
            tuple(grant.as_domain() for grant in self.evidence_grants),
            tuple(self.forbidden_content_sha256),
            self.retrieval_mode,
            self.index_token_limit,
            self.search_token_limit,
            self.read_token_limit,
            self.retrieval_selector,
        )

    @model_validator(mode="after")
    def _validate_domain(self) -> Self:
        self.as_domain()
        return self
