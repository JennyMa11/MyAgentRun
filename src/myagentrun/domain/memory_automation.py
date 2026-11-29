"""Typed project memory candidates detached from raw tool output."""

import hashlib
import json
import re
from dataclasses import dataclass
from typing import Literal

from myagentrun.domain.memory import MemoryEntry, MemoryEvidence, MemoryValidationError
from myagentrun.domain.memory_consolidation import MAX_CONSOLIDATION_ITEMS

MAX_MEMORY_CANDIDATES = 100
MIN_CONSOLIDATION_RUNS = 2
AUTOMATION_APPROVER_PREFIX = "memory_policy:"
CandidateTool = Literal["test", "read_file", "write_file", "patch_file"]
CandidateOutcome = Literal["check_passed", "check_failed", "tool_failed", "tool_timeout"]
_TOOLS = frozenset({"test", "read_file", "write_file", "patch_file"})
_OUTCOMES = frozenset({"check_passed", "check_failed", "tool_failed", "tool_timeout"})


@dataclass(frozen=True, slots=True)
class MemoryCandidate:
    source_run_id: str
    call_sha256: str
    tool: CandidateTool
    outcome: CandidateOutcome

    def __post_init__(self) -> None:
        if (
            re.fullmatch(r"[A-Za-z0-9_-]{1,128}", self.source_run_id) is None
            or re.fullmatch(r"[a-f0-9]{64}", self.call_sha256) is None
            or self.tool not in _TOOLS
            or self.outcome not in _OUTCOMES
            or (self.outcome in {"check_passed", "check_failed"} and self.tool != "test")
        ):
            raise MemoryValidationError("memory_candidate_invalid")

    @property
    def topic(self) -> str:
        return f"{self.tool}_{self.outcome}"

    @property
    def candidate_id(self) -> str:
        return hashlib.sha256(f"{self.source_run_id}:{self.topic}".encode()).hexdigest()


def consolidation_batch_ready(candidates: tuple[MemoryCandidate, ...]) -> bool:
    if len(candidates) == MAX_CONSOLIDATION_ITEMS:
        return True
    return (
        len({candidate.topic for candidate in candidates}) == 1
        and len({candidate.source_run_id for candidate in candidates}) >= MIN_CONSOLIDATION_RUNS
    )


@dataclass(frozen=True, slots=True)
class MemoryPublicationRule:
    rule_id: str
    version: int
    evidence_ids: tuple[str, ...]
    criterion_sha256: str | None = None
    configuration_field: str | None = None

    def __post_init__(self) -> None:
        if (
            re.fullmatch(r"[a-z][a-z0-9_]{0,63}", self.rule_id) is None
            or type(self.version) is not int
            or self.version < 1
            or not 1 <= len(self.evidence_ids) <= MAX_MEMORY_CANDIDATES
            or len(set(self.evidence_ids)) != len(self.evidence_ids)
            or any(
                re.fullmatch(r"[a-z][a-z0-9_]{0,127}", item) is None for item in self.evidence_ids
            )
            or (self.criterion_sha256 is None) == (self.configuration_field is None)
            or (
                self.criterion_sha256 is not None
                and re.fullmatch(r"[a-f0-9]{64}", self.criterion_sha256) is None
            )
            or (
                self.configuration_field is not None
                and re.fullmatch(r"[a-z][a-z0-9_]{0,63}", self.configuration_field) is None
            )
        ):
            raise MemoryValidationError("memory_publication_rule_invalid")

    @property
    def sha256(self) -> str:
        return digest_data(
            {
                "rule_id": self.rule_id,
                "version": self.version,
                "evidence_ids": sorted(self.evidence_ids),
                "criterion_sha256": self.criterion_sha256,
                "configuration_field": self.configuration_field,
            }
        )


@dataclass(frozen=True, slots=True)
class MemoryAutomationPolicy:
    project_id: str
    applicable_version: str
    operator_id: str
    enabled: bool
    rules: tuple[MemoryPublicationRule, ...]
    evidence_root: str | None = None

    def binding(self, rule: MemoryPublicationRule) -> str:
        return digest_data(
            [
                self.project_id,
                self.applicable_version,
                self.operator_id,
                self.evidence_root,
                rule.sha256,
            ]
        )


@dataclass(frozen=True, slots=True)
class MemoryPublicationFact:
    """An exact projection of one granted evidence record."""

    evidence: MemoryEvidence
    criterion_sha256: str | None = None
    configuration_field: str | None = None
    configuration_value: bool | int | None = None


@dataclass(frozen=True, slots=True)
class MemoryPublicationAudit:
    rule_id: str
    rule_version: int
    rule_sha256: str
    evidence_sha256: str


@dataclass(frozen=True, slots=True)
class MemoryConsolidationJob:
    input_sha256: str
    run_id: str
    owner_pid: int

    def __post_init__(self) -> None:
        if (
            re.fullmatch(r"[a-f0-9]{64}", self.input_sha256) is None
            or re.fullmatch(r"consolidation_[a-f0-9]{32}", self.run_id) is None
            or type(self.owner_pid) is not int
            or self.owner_pid < 1
        ):
            raise MemoryValidationError("memory_consolidation_job_invalid")


def digest_data(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def is_automatically_published(entry: MemoryEntry) -> bool:
    return bool(entry.approved_by and entry.approved_by.startswith(AUTOMATION_APPROVER_PREFIX))
