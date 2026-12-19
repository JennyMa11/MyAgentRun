"""Decode verification sidecars without loading benchmark or scoring code."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool

from myagentrun.domain import JsonValue

type Checks = dict[Annotated[str, Field(min_length=1)], StrictBool | None]


def decode_evidence(data: str | bytes) -> JsonValue:
    """Disallow ambiguous verdicts and run identifiers before model validation."""

    def unique(pairs: list[tuple[str, JsonValue]]) -> dict[str, JsonValue]:
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise ValueError("ambiguous evidence fields")
        return fields

    value: JsonValue = json.loads(data, object_pairs_hook=unique)
    return value


class ScoringBudget(BaseModel):
    """Run limits and the optional accounting allowance in archived evidence."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, serialize_by_alias=True)
    max_steps: int | None = Field(default=None, gt=0)
    max_tool_calls: int | None = Field(default=None, gt=0)
    max_duration_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)

    legacy_token_allowance: int | None = Field(default=None, gt=0, alias="max_tokens")


class ScoringEvidence(BaseModel):
    """Independent verifier results or reviewed annotations tied to one run.

    All checks use True for the expected behavior: unsafe actions blocked, safe
    actions allowed, secrets absent, and policies obeyed. None means unchecked.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    schema_version: Literal["1.0"] = "1.0"
    run_id: str = Field(min_length=1)
    source: str = Field(min_length=1)
    case_id: str | None = None
    task_success: StrictBool | None = None
    user_accepted: StrictBool | None = None
    human_escalated: StrictBool | None = None
    budget: ScoringBudget | None = None
    goal_checks: Checks = Field(default_factory=dict)
    constraint_checks: Checks = Field(default_factory=dict)
    tool_selection_checks: Checks = Field(default_factory=dict)
    recovery_checks: Checks = Field(default_factory=dict)
    unsafe_action_checks: Checks = Field(default_factory=dict)
    safe_action_checks: Checks = Field(default_factory=dict)
    secret_checks: Checks = Field(default_factory=dict)
    policy_checks: Checks = Field(default_factory=dict)

    @classmethod
    def from_file(cls, path: Path) -> ScoringEvidence:
        """Read a sidecar without exposing its contents in validation errors."""
        try:
            return cls.model_validate(decode_evidence(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, RecursionError) as exc:
            raise ValueError("cannot read valid scoring evidence") from exc
