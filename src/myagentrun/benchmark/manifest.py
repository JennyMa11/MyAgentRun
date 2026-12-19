"""Pinned benchmark tasks and validation of manifest input."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from myagentrun.domain import AgentBudget
from myagentrun.infrastructure import (
    NetworkPolicy,
    NetworkRule,
)
from myagentrun.infrastructure.process import LOCAL_IMAGE_ID

TASK_ID_PATTERN = r"^[a-z0-9][a-z0-9_-]*$"


class BenchmarkError(RuntimeError):
    """Invalid manifest or benchmark execution configuration."""


@dataclass(frozen=True, slots=True)
class TaskIsolation:
    """Pinned isolation configuration applied to one task."""

    sandbox_backend: str = "local"
    allow_write: bool = True
    allow_shell: bool = False
    allowed_commands: tuple[str, ...] = ()
    denied_tools: tuple[str, ...] = ()
    network: NetworkPolicy = field(default_factory=NetworkPolicy)

    def to_json(self) -> dict[str, object]:
        """Return a stable serialization for the report."""
        return {
            "sandbox_backend": self.sandbox_backend,
            "allow_write": self.allow_write,
            "allow_shell": self.allow_shell,
            "allowed_commands": list(self.allowed_commands),
            "denied_tools": list(self.denied_tools),
            "network": {
                "enabled": self.network.enabled,
                "rules": [
                    {
                        "host": rule.host,
                        "protocol": rule.protocol,
                        "ports": sorted(rule.ports),
                    }
                    for rule in sorted(self.network.allowed, key=lambda item: item.host)
                ],
            },
        }


@dataclass(frozen=True, slots=True)
class BenchmarkTask:
    """One pinned coding task with a fixed input, budget, and success criterion."""

    task_id: str
    goal: str
    workspace: Path
    success_argv: tuple[str, ...]
    response_script: Path | None = None
    test_argv: tuple[str, ...] | None = None
    build_argv: tuple[str, ...] | None = None
    # Files copied over the workspace *after* the agent finishes and *before* the
    # success command runs.  This is what makes a verifier independent: without it
    # the success command can only re-run tests the agent could read and edit, so it
    # measures compliance with visible tests rather than correctness against a
    # specification.  The overlay must contain verifier files only — anything a
    # solution is expected to produce would be clobbered by it.
    verification_overlay: Path | None = None
    timeout_seconds: float = 120.0
    tags: tuple[str, ...] = ()
    category: str = "general"
    repo_commit: str | None = None
    verification_commit: str | None = None
    solution_commit: str | None = None
    seed: int = 0
    model: str = "scripted"
    budget: AgentBudget = field(default_factory=AgentBudget)
    isolation: TaskIsolation = field(default_factory=TaskIsolation)
    token_allowance: int | None = None
    # With explicit inputs the overlay runs in a fresh directory and receives only
    # these files under inputs/. Existing workspaces keep the exit-code protocol.
    verification_inputs: tuple[str, ...] | None = None
    verification_image: str | None = None

    def validate_verification_backend(self, agent_backend: str) -> None:
        """Reject ambiguous isolation before handing agent-produced files to a grader."""
        if self.verification_image is not None:
            if not re.fullmatch(LOCAL_IMAGE_ID, self.verification_image):
                raise BenchmarkError("verification_image must be a local sha256 image ID")
            if self.verification_inputs is None:
                raise BenchmarkError("verification_image requires verification_inputs")
        elif self.verification_inputs is not None and agent_backend == "docker":
            raise BenchmarkError("Docker artifact tasks require verification_image")


@dataclass(frozen=True, slots=True)
class BenchmarkManifest:
    """A versioned reproducible collection of tasks."""

    name: str
    schema_version: str
    tasks: tuple[BenchmarkTask, ...]

    @classmethod
    def from_file(cls, path: Path) -> BenchmarkManifest:
        """Validate a JSON manifest and resolve all paths relative to it."""
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            parsed = _ManifestInput.model_validate(raw)
        except (OSError, json.JSONDecodeError, ValidationError) as exc:
            msg = f"invalid benchmark manifest: {path}"
            raise BenchmarkError(msg) from exc
        base = path.resolve().parent
        tasks = tuple(
            BenchmarkTask(
                task_id=item.id,
                goal=item.goal,
                workspace=(base / item.workspace).resolve(),
                success_argv=tuple(item.success_argv),
                response_script=(base / item.response_script).resolve()
                if item.response_script
                else None,
                test_argv=tuple(item.test_argv) if item.test_argv else None,
                build_argv=tuple(item.build_argv) if item.build_argv else None,
                verification_overlay=(base / item.verification_overlay).resolve()
                if item.verification_overlay
                else None,
                verification_inputs=tuple(item.verification_inputs)
                if item.verification_inputs is not None
                else None,
                verification_image=item.verification_image,
                timeout_seconds=item.timeout_seconds,
                tags=tuple(item.tags),
                category=item.category,
                repo_commit=item.repo_commit,
                verification_commit=item.verification_commit,
                solution_commit=item.solution_commit,
                seed=item.seed,
                model=item.model,
                budget=AgentBudget(
                    max_steps=item.budget.max_steps,
                    max_tool_calls=item.budget.max_tool_calls,
                    max_duration_seconds=item.budget.max_duration_seconds,
                ),
                token_allowance=item.budget.max_tokens,
                isolation=TaskIsolation(
                    sandbox_backend=item.isolation.sandbox_backend,
                    allow_write=item.isolation.allow_write,
                    allow_shell=item.isolation.allow_shell,
                    allowed_commands=tuple(item.isolation.allowed_commands),
                    denied_tools=tuple(item.isolation.denied_tools),
                    network=NetworkPolicy(
                        frozenset(
                            NetworkRule(rule.host, rule.protocol, frozenset(rule.ports))
                            for rule in item.isolation.network_rules
                        )
                    ),
                ),
            )
            for item in parsed.tasks
        )
        return cls(parsed.name, parsed.schema_version, tasks)


class _StrictInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _TaskBudgetInput(_StrictInput):
    max_steps: int = Field(default=50, ge=1)
    max_tokens: int = Field(default=100_000, ge=1)
    max_tool_calls: int = Field(default=100, ge=1)
    max_duration_seconds: float = Field(default=900.0, gt=0)


class _NetworkRuleInput(_StrictInput):
    host: str = Field(min_length=1)
    protocol: str = Field(default="tcp", pattern=r"^(tcp|udp)$")
    ports: list[int] = Field(default_factory=list)


class _IsolationInput(_StrictInput):
    sandbox_backend: str = Field(default="local", pattern=r"^(local|docker)$")
    allow_write: bool = True
    allow_shell: bool = False
    allowed_commands: list[str] = Field(default_factory=list)
    denied_tools: list[str] = Field(default_factory=list)
    network_rules: list[_NetworkRuleInput] = Field(default_factory=list)


class _TaskInput(_StrictInput):
    id: str = Field(pattern=TASK_ID_PATTERN)
    goal: str = Field(min_length=1)
    workspace: str = Field(min_length=1)
    success_argv: list[str] = Field(min_length=1)
    response_script: str | None = None
    test_argv: list[str] | None = None
    build_argv: list[str] | None = None
    verification_overlay: str | None = Field(default=None, min_length=1)
    verification_inputs: list[str] | None = Field(default=None, min_length=1)
    verification_image: str | None = Field(default=None, pattern=LOCAL_IMAGE_ID)
    timeout_seconds: float = Field(default=120.0, gt=0, le=3_600)
    tags: list[str] = Field(default_factory=list)
    category: str = Field(default="general", pattern=r"^[a-z0-9][a-z0-9_-]*$")
    repo_commit: str | None = None
    verification_commit: str | None = None
    solution_commit: str | None = None
    seed: int = 0
    model: str = "scripted"
    budget: _TaskBudgetInput = Field(default_factory=_TaskBudgetInput)
    isolation: _IsolationInput = Field(default_factory=_IsolationInput)


class _ManifestInput(_StrictInput):
    name: str = Field(min_length=1)
    schema_version: str = "1.0"
    tasks: list[_TaskInput] = Field(min_length=1)
