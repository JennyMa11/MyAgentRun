"""Compose the single-agent loop with local or injected adapters."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

from myagentrun.adapters import JsonSessionStore
from myagentrun.adapters.conversations import JsonConversationRepository
from myagentrun.adapters.file_backend import BackendFileTool, DockerFileBackend, LocalFileBackend
from myagentrun.adapters.session_journal import JsonlSessionJournal
from myagentrun.application.agent_loop import AgentLoopFactory
from myagentrun.application.context_assembly import ContextAssembly
from myagentrun.application.conversations import ConversationService
from myagentrun.context import (
    RetrievalContext,
)
from myagentrun.context.snapshots import SnapshotRetriever
from myagentrun.domain import (
    AgentBudget,
    PhoenixConfig,
    estimate_tokens,
)
from myagentrun.domain.observability import AttributeValue
from myagentrun.infrastructure import (
    CommandPolicy,
    DockerCommandRunner,
    LocalCommandRunner,
    WorkspaceSandbox,
)
from myagentrun.ports import (
    AgentDependencies,
    AgentRunner,
    EventStream,
    Model,
    SessionJournal,
    SessionStore,
    StreamingModel,
    ToolExecutor,
)
from myagentrun.runtime import EventBus
from myagentrun.runtime.approvals import DenyApproval
from myagentrun.runtime.hooks import HookRegistry
from myagentrun.runtime.local_adapters import (
    _build_context,
    _build_runner,
    _build_tools,
)
from myagentrun.runtime.local_contracts import (
    LocalRuntime,
    RestrictedPermissions,
    RuntimeComponents,
    RuntimeOptions,
)
from myagentrun.tools import (
    FindSymbolTool,
    GrepTool,
    ListFilesTool,
    LocalArtifactStore,
    PatchFileTool,
    PermissionAuthorizer,
    PermissionPolicy,
    ReadFileTool,
    RunCommandTool,
    SearchCodeTool,
    SearchTool,
    Tool,
    ToolRegistry,
    ToolRuntime,
    WriteFileTool,
)

_DISCOVERY_TOOLS = frozenset({"list_files", "search", "search_code", "find_symbol"})
_RETRIEVAL_STRATEGIES = frozenset({"retrieval", "retrieval_summary", "symbol"})

if TYPE_CHECKING:
    from myagentrun.adapters.phoenix import PhoenixTraceSubscriber


def build_local_runtime(  # noqa: PLR0912, PLR0913, PLR0915 - explicit composition dependencies
    *,
    workspace: Path,
    model: Model,
    options: RuntimeOptions,
    budget: AgentBudget | None = None,
    events: EventStream | None = None,
    components: RuntimeComponents | None = None,
) -> LocalRuntime:
    """Compose local adapters without hidden globals or import-time registration."""
    if options.multi_agent_enabled:
        raise ValueError("use build_multi_agent_runtime to compose Multi-Agent mode")
    sandbox = WorkspaceSandbox(workspace)
    bus = events if events is not None else EventBus()
    adapters = components or RuntimeComponents()
    runner = adapters.environment.runner if adapters.environment else adapters.runner
    if runner is None:
        runner = _build_runner(sandbox, options)
    file_tools: tuple[Tool, ...] = (
        ReadFileTool(sandbox),
        SearchTool(sandbox),
        GrepTool(sandbox),
        ListFilesTool(sandbox),
        SearchCodeTool(sandbox),
        FindSymbolTool(sandbox),
        WriteFileTool(sandbox),
        PatchFileTool(sandbox),
    )
    file_backend = adapters.environment.files if adapters.environment else adapters.files
    if file_backend is None:
        if options.sandbox_backend == "docker":
            file_runner = DockerCommandRunner(
                sandbox,
                CommandPolicy(allowed_commands=frozenset({"python3"})),
                LocalCommandRunner(sandbox, CommandPolicy(allowed_commands=frozenset({"docker"}))),
                image=options.docker_image,
            )
            file_backend = DockerFileBackend(file_runner)
        else:
            file_backend = LocalFileBackend(file_tools, workspace=sandbox.root)
    skills = None
    extra_tools = adapters.tools
    if options.skill_roots:
        from myagentrun.runtime.skills.mount import SkillMount  # noqa: PLC0415

        skills = SkillMount(file_backend, options.skill_roots)
        extra_tools = (*extra_tools, skills.load_tool)
    memory = None
    if options.memory is not None:
        from myagentrun.runtime.memory_mount import MemoryMount  # noqa: PLC0415

        memory = MemoryMount(options, adapters, sandbox.root, bus, model)
        model = memory.model
        extra_tools = (*extra_tools, *memory.tools)
    if options.verification is not None:
        configured = options.verification
        if options.test_command is not None and options.test_command != configured.argv:
            raise ValueError("test_command conflicts with the fixed verification argv")
        if options.enabled_tools is not None and "test" not in options.enabled_tools:
            raise ValueError("enabled Verification requires test in enabled_tools")
        extra_tools = (
            *extra_tools,
            RunCommandTool(
                "test",
                runner,
                configured.argv,
                cwd=configured.cwd,
                timeout_seconds=configured.timeout_seconds,
            ),
        )
    if skills and options.enabled_tools is not None and "load_skill" not in options.enabled_tools:
        raise ValueError("enabled Skills require load_skill in enabled_tools")
    registry = _build_tools(sandbox, runner, options, extra_tools, file_backend)
    if memory is not None:
        memory.validate_environment(file_backend, registry)
    hooks = adapters.hooks or (HookRegistry() if skills or options.verification or memory else None)
    verification = None
    if options.verification is not None and hooks is not None:
        from myagentrun.runtime.verification import VerificationExtension  # noqa: PLC0415

        verification = VerificationExtension(
            options.verification, bus, hooks.is_final_finish_checker
        )
    release_verification: Callable[[], None] | None = None
    if hooks is not None:
        hooks.bind_events(bus)

    permissions = {"fs.read", "git.read"}
    permissions.update(options.extra_permissions)
    if options.allow_write:
        permissions.add("fs.write")
    if options.allow_shell:
        permissions.add("process.exec")
    if memory is not None:
        permissions.update(memory.permissions)
    baseline = PermissionPolicy(frozenset(permissions), options.denied_tools)
    authorizer: PermissionAuthorizer = baseline
    if adapters.permissions is not None:
        authorizer = RestrictedPermissions(baseline, adapters.permissions)
    tool_runtime: ToolExecutor = ToolRuntime(
        registry,
        authorizer,
        bus,
        artifacts=LocalArtifactStore(sandbox.root) if options.artifact_offload else None,
        max_output_chars=options.tool_output_limit,
        max_retries=options.tool_max_retries,
        normalize_results=options.normalize_tool_results,
        approvals=adapters.approvals
        or (DenyApproval() if options.approval_mode == "ask" else None),
        hooks=hooks,
        discovery_tools=_DISCOVERY_TOOLS
        if options.context_strategy in _RETRIEVAL_STRATEGIES
        else frozenset(),
    )
    if adapters.tool_wrapper is not None:
        tool_runtime = adapters.tool_wrapper(tool_runtime)
    context = adapters.context
    if isinstance(context, ContextAssembly):
        context = context.base
    context_registry = ToolRegistry()
    context_registry.register(BackendFileTool(ListFilesTool(sandbox), file_backend))
    context_registry.register(BackendFileTool(ReadFileTool(sandbox), file_backend))
    if skills is not None:
        context_registry.register(skills.discover_tool)
    if memory is not None:
        context_registry.register(memory.context_tool())
    context_tools = ToolRuntime(
        context_registry,
        authorizer,
        bus,
        max_output_chars=options.tool_output_limit,
        max_retries=options.tool_max_retries,
        hooks=hooks,
    )
    if context is None:
        context = _build_context(
            options.context_strategy,
            sandbox.root,
            options,
            model=model,
            tools=tool_runtime.definitions(),
        )
    elif isinstance(context, RetrievalContext) and isinstance(context.retriever, SnapshotRetriever):
        context = replace(
            context,
            retriever=SnapshotRetriever(
                context_tools,
                symbols=context.name == "symbol_retrieval",
                exclude_skills=bool(skills),
            ),
        )
    elif (skills or memory) and isinstance(context, RetrievalContext):
        raise ValueError("Skills/Memory require controlled snapshot retrieval")
    counter = getattr(model, "count_tokens", None)
    if memory is not None:
        memory.configure_tokenizer()
    context = ContextAssembly(
        context,
        skills=skills.view if skills is not None else None,
        tools=context_tools,
        count_tokens=(lambda messages: counter(messages, tool_runtime.definitions()))
        if callable(counter)
        else estimate_tokens,
        memory=memory.view if memory is not None else None,
        progressive_memory=memory.progressive_view if memory is not None else None,
    )
    sessions = (
        adapters.sessions if adapters.sessions is not None else JsonSessionStore(sandbox.root)
    )
    journal = adapters.journal if adapters.journal is not None else JsonlSessionJournal(workspace)
    factory = adapters.agent_factory if adapters.agent_factory is not None else AgentLoopFactory()
    if memory is not None and hooks is not None:
        memory.register_hooks(hooks)
    if skills is not None and hooks is not None:
        skills.register_hooks(hooks)
    if verification is not None and hooks is not None:
        release_verification = hooks.register_v2(
            "runtime_verification",
            "1.0",
            before_finish=verification.before_finish,
            on_run_end=verification.on_run_end,
        )

    dependencies = AgentDependencies(
        model=model,
        context_manager=context,
        tools=tool_runtime,
        events=bus,
        budget=budget if budget is not None else AgentBudget(),
        pricing=options.pricing,
        system_prompt=options.system_prompt,
        reflection_enabled=options.reflection_enabled,
        detailed_tool_feedback=options.detailed_tool_feedback,
        sessions=sessions,
        journal=journal,
        local_first_enabled=options.local_first_enabled,
        error_recovery_enabled=options.error_recovery_enabled,
        workspace_instructions_enabled=options.workspace_instructions_enabled,
        streaming_enabled=options.streaming_enabled,
        hooks=hooks,
        request_input_budget=options.context_input_budget,
    )
    if memory is not None:
        memory.configure_automation()
    agent = factory.create(dependencies)
    if memory is not None:
        agent = memory.wrap_agent(agent)

    def conversation_factory(
        bound_journal: SessionJournal, bound_store: SessionStore
    ) -> AgentRunner:
        bound_agent = factory.create(
            replace(dependencies, journal=bound_journal, sessions=bound_store)
        )
        return memory.wrap_agent(bound_agent) if memory is not None else bound_agent

    conversations = ConversationService(
        JsonConversationRepository(workspace), sessions, conversation_factory
    )

    phoenix_subscriber: PhoenixTraceSubscriber | None = None
    release_phoenix: Callable[[], None] | None = None
    if options.phoenix is not None:
        phoenix_subscriber = _phoenix_subscriber(options.phoenix, _harness_attributes(options))
        release_phoenix = bus.subscribe("*", phoenix_subscriber)

    async def close() -> None:
        try:
            if memory is not None:
                await memory.drain()
            if skills is not None:
                skills.close()
            if verification is not None:
                verification.clear()
            if release_verification is not None:
                release_verification()
            if memory is not None:
                await memory.close()
        finally:
            if release_phoenix is not None:
                release_phoenix()
            if phoenix_subscriber is not None:
                await asyncio.to_thread(phoenix_subscriber.shutdown)

    return LocalRuntime(
        agent,
        tool_runtime,
        bus,
        sessions,
        journal,
        conversations,
        close=close,
        context=context,
        files=file_backend,
        streaming_capable=bool(
            getattr(model, "native_streaming", isinstance(model, StreamingModel))
        ),
        memory_maintenance=memory.maintenance if memory is not None else None,
    )


def _phoenix_subscriber(
    config: PhoenixConfig, run_attributes: Mapping[str, AttributeValue]
) -> PhoenixTraceSubscriber:
    try:
        # Imported lazily because OTel/Phoenix is an optional extra.
        from myagentrun.adapters.phoenix import PhoenixTraceSubscriber  # noqa: PLC0415
    except ImportError as exc:
        raise ValueError(
            "Phoenix tracing requires optional dependencies; "
            "install them with `uv sync --extra phoenix`"
        ) from exc
    return PhoenixTraceSubscriber(config, run_attributes=run_attributes)


def _harness_attributes(options: RuntimeOptions) -> dict[str, AttributeValue]:
    """Record the knobs being compared so Phoenix can group like-for-like runs."""
    enabled_tools = (
        ",".join(sorted(options.enabled_tools)) if options.enabled_tools is not None else "all"
    )
    return {
        "context_strategy": options.context_strategy,
        "context_input_budget": options.context_input_budget,
        "tool_output_limit": options.tool_output_limit,
        "artifact_offload": options.artifact_offload,
        "tool_max_retries": options.tool_max_retries,
        "normalize_tool_results": options.normalize_tool_results,
        "reflection_enabled": options.reflection_enabled,
        "local_first_enabled": options.local_first_enabled,
        "sandbox_backend": options.sandbox_backend,
        "allow_write": options.allow_write,
        "allow_shell": options.allow_shell,
        "multi_agent_enabled": options.multi_agent_enabled,
        "streaming_enabled": options.streaming_enabled,
        "enabled_tools": enabled_tools,
    }
