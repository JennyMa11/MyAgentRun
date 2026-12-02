"""Mount the optional Project Memory adapter on the local runtime interfaces."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from myagentrun.adapters.file_backend import LocalFileBackend
from myagentrun.adapters.memory import SQLiteMemoryStore
from myagentrun.adapters.memory_automation_policy import PrivateMemoryPolicy
from myagentrun.adapters.memory_evidence import JsonMemoryEvidenceSource
from myagentrun.adapters.trace import JsonlTraceWriter
from myagentrun.domain import Event, ToolDefinition
from myagentrun.domain.memory import MemoryConfig
from myagentrun.ports import (
    AgentRunner,
    EventStream,
    Model,
    ToolExecutor,
)
from myagentrun.ports.files import FileBackend
from myagentrun.ports.memory import (
    MemoryAutomationStore,
    MemoryPublicationEvidenceSource,
    MemoryStore,
    MemoryView,
    ProgressiveMemoryView,
)
from myagentrun.runtime import EventBus
from myagentrun.runtime.hooks import HookRegistry
from myagentrun.runtime.local_contracts import (
    RestrictedPermissions,
    RuntimeComponents,
    RuntimeOptions,
)
from myagentrun.runtime.memory import MemoryService, ProposeMemoryTool, RetrieveMemoryTool
from myagentrun.runtime.memory_automation import MemoryAutomation
from myagentrun.runtime.memory_maintenance import (
    memory_maintenance_definitions,
    memory_maintenance_tools,
)
from myagentrun.runtime.memory_model import MemoryGuardedModel
from myagentrun.runtime.memory_note_tools import (
    ProposeMemoryNoteTool,
    memory_note_maintenance_definitions,
    memory_note_maintenance_tools,
    memory_note_proposal_definition,
)
from myagentrun.runtime.memory_publication import MemoryPublisher
from myagentrun.runtime.memory_reading import memory_reading_definitions, memory_reading_tools
from myagentrun.runtime.memory_runner import MemoryAgentRunner
from myagentrun.runtime.memory_scheduler import ConsolidationExecutor, MemoryConsolidationScheduler
from myagentrun.tools import (
    PermissionAuthorizer,
    PermissionPolicy,
    Tool,
    ToolRegistry,
    ToolRuntime,
)


def proposal_definitions(config: MemoryConfig) -> tuple[ToolDefinition, ...]:
    """Preview the selected memory tools before plugin startup."""
    if config.retrieval_mode == "progressive_v2":
        return (
            ProposeMemoryTool.definition,
            *memory_reading_definitions()[1:],
            memory_note_proposal_definition(),
        )
    return (ProposeMemoryTool.definition,)


def maintenance_definitions(config: MemoryConfig | None) -> tuple[ToolDefinition, ...]:
    base = memory_maintenance_definitions()
    if config is not None and config.retrieval_mode == "progressive_v2":
        return (*base, *memory_note_maintenance_definitions())
    return base


class MemoryMount:
    """Compose private Memory with the existing tools, Context and runner ports."""

    permissions = frozenset({"memory.read", "memory.evidence.read", "memory.propose"})

    def __init__(
        self,
        options: RuntimeOptions,
        adapters: RuntimeComponents,
        workspace: Path,
        events: EventStream,
        model: Model,
    ) -> None:
        assert options.memory is not None
        configured_memory = options.memory
        if (
            configured_memory.retrieval_mode == "progressive_v2"
            and configured_memory.forbidden_content_sha256
        ):
            model = MemoryGuardedModel(model, configured_memory.forbidden_content_sha256)
        memory_store = adapters.memory_store
        if memory_store is None:
            memory_store = SQLiteMemoryStore(
                Path(configured_memory.database),
                allowed_root=Path(configured_memory.storage_root),
                workspace=workspace,
            )
        evidence = adapters.memory_evidence
        if evidence is None and configured_memory.evidence_root is not None:
            evidence = JsonMemoryEvidenceSource(
                Path(configured_memory.evidence_root),
                workspace=workspace,
                grants=configured_memory.evidence_grants,
            )
        memory = MemoryService(
            memory_store,
            project_id=configured_memory.project_id,
            applicable_version=configured_memory.applicable_version,
            evidence=evidence,
            forbidden_content_sha256=configured_memory.forbidden_content_sha256,
            detailed_tool_feedback=options.detailed_tool_feedback,
            config=configured_memory,
            events=events,
        )
        tools: tuple[Tool, ...] = (ProposeMemoryTool(memory),)
        if memory.reader is not None:
            tools = (
                *tools,
                *memory_reading_tools(memory.reader)[1:],
                ProposeMemoryNoteTool(memory),
            )

        self.model = model
        self.tools = tools
        self._memory = memory
        self._store = memory_store
        self._evidence = evidence
        self._workspace = workspace
        self._events = events
        self._options = options
        self._adapters = adapters
        self._automation: MemoryAutomation | None = None
        self._release_trace: Callable[[], None] | None = None
        self._release_hooks: Callable[[], None] | None = None

    @property
    def view(self) -> MemoryView | None:
        return self._memory if self._memory.reader is None else None

    @property
    def progressive_view(self) -> ProgressiveMemoryView | None:
        return self._memory.reader

    def context_tool(self) -> Tool:
        reader = self._memory.reader
        if reader is not None:
            return memory_reading_tools(reader)[0]
        return RetrieveMemoryTool(self._memory)

    def validate_environment(self, files: FileBackend, registry: ToolRegistry) -> None:
        _check_memory_isolation(self._options, self._adapters, files, registry)

    def configure_tokenizer(self) -> None:
        reader = self._memory.reader
        if reader is None:
            return
        counter = getattr(self.model, "count_tokens", None)
        if callable(counter):
            reader.count_tokens = lambda messages: counter(messages, ())
        # A tokenizer can exceed the estimate-sized envelope, so fail before running.
        reader.validate_output_limits()

    def register_hooks(self, hooks: HookRegistry) -> None:
        memory = self._memory
        self._release_hooks = hooks.register_v2(
            "project_memory",
            "2.0" if memory.reader is not None else "1.0",
            before_model=memory.before_model,
            after_tool=memory.after_tool,
            before_tool=memory.before_tool if memory.reader is not None else None,
        )

    def configure_automation(self) -> None:
        options = self._options
        adapters = self._adapters
        events = self._events
        automation = _build_memory_automation(
            options, self._store, self._workspace, events, adapters.permissions
        )
        self._automation = automation
        if automation is None:
            return
        assert options.memory is not None
        memory = self._memory
        evidence = self._evidence
        self._release_trace = _trace_candidate_writes(
            events, Path(options.memory.storage_root) / "memory-candidates.jsonl"
        )
        publisher = MemoryPublisher(
            automation.store,
            evidence if isinstance(evidence, MemoryPublicationEvidenceSource) else None,
            automation.current_policy,
            memory.check_content,
        )
        automation.publisher = publisher
        memory.verify_automated_publication = publisher.verify
        executor = adapters.consolidation_dispatcher or _automatic_consolidation(
            options, self.model, memory, adapters.permissions
        )
        automation.consolidate = MemoryConsolidationScheduler(automation, memory, executor).process

    def wrap_agent(self, agent: AgentRunner) -> AgentRunner:
        return MemoryAgentRunner(agent, self._memory, self._automation)

    async def drain(self) -> None:
        automation = self._automation
        if automation is not None:
            async with automation.run_lock:
                await automation.drain_candidates()
        if self._release_trace is not None:
            self._release_trace()

    async def close(self) -> None:
        if self._release_hooks is not None:
            self._release_hooks()
        await self._store.close()

    def maintenance(self, operator_id: str) -> ToolExecutor:
        memory = self._memory
        options = self._options
        adapters = self._adapters
        maintenance_registry = ToolRegistry()
        for tool in memory_maintenance_tools(memory, operator_id=operator_id):
            maintenance_registry.register(tool)
        maintenance_permissions = {"memory.maintain", "memory.evidence.read"}
        if memory.reader is not None:
            for tool in memory_note_maintenance_tools(memory, operator_id=operator_id):
                maintenance_registry.register(tool)
            maintenance_permissions.add("memory.migrate")
        policy = PermissionPolicy(frozenset(maintenance_permissions), options.denied_tools)
        maintenance_authorizer: PermissionAuthorizer = policy
        if adapters.permissions is not None:
            maintenance_authorizer = RestrictedPermissions(policy, adapters.permissions)
        return ToolRuntime(
            maintenance_registry,
            maintenance_authorizer,
            self._events,
            max_output_chars=options.tool_output_limit,
        )


def _trace_candidate_writes(events: EventStream, path: Path) -> Callable[[], None]:
    writer = JsonlTraceWriter(path)

    async def trace(event: Event) -> None:
        if event.run_id.startswith("memory_automation_") and (
            event.data.get("tool") == "seal_memory_candidates"
            or event.data.get("phase") == "seal_memory_candidates"
        ):
            await writer(event)

    return events.subscribe("*", trace)


def _build_memory_automation(
    options: RuntimeOptions,
    store: MemoryStore | None,
    workspace: Path,
    events: EventStream,
    custom: PermissionAuthorizer | None,
) -> MemoryAutomation | None:
    config = options.memory
    if config is None or config.automation_policy is None:
        return None
    if not isinstance(store, MemoryAutomationStore):
        raise ValueError("memory_automation_store_required")
    baseline = PermissionPolicy(frozenset({"memory.automation"}), options.denied_tools)
    return MemoryAutomation(
        store,
        PrivateMemoryPolicy(Path(config.automation_policy), workspace=workspace),
        events,
        RestrictedPermissions(baseline, custom) if custom is not None else baseline,
        project_id=config.project_id,
        version=config.applicable_version,
    )


def _automatic_consolidation(
    options: RuntimeOptions,
    model: Model,
    memory: MemoryService,
    custom: PermissionAuthorizer | None,
) -> ConsolidationExecutor:
    assert options.memory is not None
    storage_root = Path(options.memory.storage_root)
    granted = frozenset(
        {"memory.consolidate", "memory.read", "memory.propose", "memory.evidence.read"}
    )
    baseline = PermissionPolicy(granted, options.denied_tools)

    def private_events(run_id: str) -> EventStream:
        stream = EventBus()
        stream.subscribe("*", JsonlTraceWriter(storage_root / f"{run_id}.jsonl"))
        return stream

    return ConsolidationExecutor(
        model,
        memory,
        RestrictedPermissions(baseline, custom) if custom is not None else baseline,
        private_events,
        options.denied_tools,
    )


def _check_memory_isolation(
    options: RuntimeOptions, adapters: RuntimeComponents, files: FileBackend, registry: ToolRegistry
) -> None:
    isolated = (
        adapters.environment is not None and adapters.environment.host_storage_isolated is True
    ) or (
        adapters.environment is None
        and adapters.runner is None
        and adapters.files is None
        and options.sandbox_backend == "docker"
    )
    if not isolated and (
        type(files) is not LocalFileBackend
        or any(
            set(tool.permissions) & {"process.exec", "git.read"} for tool in registry.definitions()
        )
    ):
        raise ValueError("memory_requires_isolated_execution")
