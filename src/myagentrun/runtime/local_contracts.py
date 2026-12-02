"""Local composition options and injectable interfaces."""

from __future__ import annotations

import math
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from myagentrun.application.conversations import ConversationService
from myagentrun.domain import (
    ModelPricing,
    PhoenixConfig,
    ToolDefinition,
)
from myagentrun.domain.memory import MemoryConfig
from myagentrun.domain.verification import VerificationConfig
from myagentrun.infrastructure import (
    NetworkPolicy,
    ProcessRunner,
)
from myagentrun.ports import (
    AgentFactory,
    AgentRunner,
    ApprovalProvider,
    ContextManager,
    EventStream,
    SessionJournal,
    SessionStore,
    ToolExecutor,
)
from myagentrun.ports.files import FileBackend
from myagentrun.ports.memory import (
    ConsolidationDispatcher,
    MemoryEvidenceSource,
    MemoryStore,
)
from myagentrun.runtime.catalog import PluginSpec
from myagentrun.runtime.hooks import HookRegistry
from myagentrun.tools import (
    PermissionAuthorizer,
    PermissionDecision,
    PermissionPolicy,
    Tool,
)

MAX_SUBAGENTS = 32
MAX_SUBAGENT_PARALLEL = 8


@dataclass(frozen=True, slots=True)
class RuntimeOptions:
    """Safe local runtime options selected per run."""

    context_strategy: str = "full"
    streaming_enabled: bool = False
    approval_mode: str = "configured"
    plugin_specs: tuple[PluginSpec, ...] = ()
    service_selection: dict[str, str] = field(default_factory=dict)
    context_input_budget: int = 8_192
    local_first_enabled: bool = False
    workspace_instructions_enabled: bool = False
    error_recovery_enabled: bool = True
    progressive_tools_enabled: bool = False
    normalize_tool_results: bool = False
    allow_write: bool = False
    allow_shell: bool = False
    allowed_commands: frozenset[str] = frozenset({"git"})
    denied_tools: frozenset[str] = frozenset()
    test_command: tuple[str, ...] | None = None
    build_command: tuple[str, ...] | None = None
    sliding_window: int = 20
    recent_messages: int = 12
    reflection_enabled: bool = False
    detailed_tool_feedback: bool = True
    sandbox_backend: str = "local"
    docker_image: str = "python:3.12-slim"
    network: NetworkPolicy = field(default_factory=NetworkPolicy)
    pricing: ModelPricing = field(default_factory=ModelPricing.free)
    tool_output_limit: int = 20_000
    artifact_offload: bool = True
    tool_max_retries: int = 1
    enabled_tools: frozenset[str] | None = None
    builtin_tools_enabled: bool = True
    extra_permissions: frozenset[str] = frozenset()
    system_prompt: str = "You are a coding agent. Use tools to complete the task."
    multi_agent_enabled: bool = False
    subagent_max_agents: int = 4
    subagent_max_parallel: int = 2
    subagent_max_steps: int = 8
    subagent_max_tokens: int = 10_000
    subagent_max_tool_calls: int = 16
    subagent_max_seconds: float = 60.0
    skill_roots: tuple[str, ...] = ()
    verification: VerificationConfig | None = None
    memory: MemoryConfig | None = None
    phoenix: PhoenixConfig | None = None

    def __post_init__(self) -> None:
        limits = (
            self.subagent_max_agents,
            self.subagent_max_parallel,
            self.subagent_max_steps,
            self.subagent_max_tokens,
            self.subagent_max_tool_calls,
            self.subagent_max_seconds,
        )
        if any(not math.isfinite(limit) or limit <= 0 for limit in limits):
            raise ValueError("all subagent limits must be positive")
        if (
            self.subagent_max_agents > MAX_SUBAGENTS
            or self.subagent_max_parallel > MAX_SUBAGENT_PARALLEL
        ):
            raise ValueError("subagent limits exceed supported bounds (32 agents, 8 parallel)")
        reserved = self.extra_permissions & {"fs.read", "fs.write", "git.read", "process.exec"}
        if reserved:
            msg = (
                f"use the dedicated capability options for reserved permissions: {sorted(reserved)}"
            )
            raise ValueError(msg)


@dataclass(frozen=True, slots=True)
class RuntimeEnvironment:
    """Pair file and process capabilities from one execution world."""

    runner: ProcessRunner
    files: FileBackend
    host_storage_isolated: bool = False


@dataclass(frozen=True, slots=True)
class RuntimeComponents:
    """Trusted, explicit adapters; omitted components use safe local defaults."""

    context: ContextManager | None = None
    approvals: ApprovalProvider | None = None
    hooks: HookRegistry | None = None
    files: FileBackend | None = None
    environment: RuntimeEnvironment | None = None
    sessions: SessionStore | None = None
    journal: SessionJournal | None = None
    agent_factory: AgentFactory | None = None
    permissions: PermissionAuthorizer | None = None
    runner: ProcessRunner | None = None
    tools: tuple[Tool, ...] = ()
    tool_wrapper: Callable[[ToolExecutor], ToolExecutor] | None = None
    memory_store: MemoryStore | None = None
    evidence: MemoryEvidenceSource | None = None
    memory_evidence: MemoryEvidenceSource | None = None
    consolidation_dispatcher: ConsolidationDispatcher | None = None


@dataclass(frozen=True, slots=True)
class RuntimeServices:
    """Selected plugin service keys; no names are resolved implicitly."""

    model: str | None = None
    context: str | None = None
    sessions: str | None = None
    journal: str | None = None
    agent_factory: str | None = None
    permissions: str | None = None
    runner: str | None = None
    events: str | None = None
    tools: str | None = None
    environment: str | None = None
    hooks: str | None = None
    memory_store: str | None = None
    memory_evidence: str | None = None


@dataclass(frozen=True, slots=True)
class RestrictedPermissions:
    baseline: PermissionPolicy
    custom: PermissionAuthorizer

    def authorize(self, definition: ToolDefinition) -> PermissionDecision:
        decision = self.baseline.authorize(definition)
        return self.custom.authorize(definition) if decision.allowed else decision


@dataclass(frozen=True, slots=True)
class LocalRuntime:
    """Objects exposed to a CLI, benchmark runner, or embedding application."""

    agent: AgentRunner
    tools: ToolExecutor
    events: EventStream
    sessions: SessionStore
    journal: SessionJournal
    conversations: ConversationService | None = None
    close: Callable[[], Awaitable[None]] | None = None
    context: ContextManager | None = None
    files: FileBackend | None = None
    initialize: Callable[[], Awaitable[None]] | None = None
    streaming_capable: bool = False
    memory_maintenance: Callable[[str], ToolExecutor] | None = None
