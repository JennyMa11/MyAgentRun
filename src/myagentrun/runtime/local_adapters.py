"""Core command, filesystem, and Context adapters for local composition."""

from __future__ import annotations

from pathlib import Path

from myagentrun.adapters.file_backend import BackendFileTool
from myagentrun.context import (
    BudgetContext,
    FullHistoryContext,
    SlidingWindowContext,
    SummaryCompactionContext,
)
from myagentrun.domain import (
    ToolDefinition,
    estimate_tokens,
)
from myagentrun.infrastructure import (
    CommandPolicy,
    DockerCommandRunner,
    LocalCommandRunner,
    ProcessRunner,
    WorkspaceSandbox,
    default_opener,
)
from myagentrun.ports import (
    ContextManager,
    Model,
)
from myagentrun.ports.files import FileBackend
from myagentrun.runtime.local_contracts import (
    RuntimeOptions,
)
from myagentrun.tools import (
    FindSymbolTool,
    GitTool,
    GrepTool,
    ListFilesTool,
    OpenFileTool,
    PatchFileTool,
    ReadFileTool,
    RunCommandTool,
    SearchCodeTool,
    SearchTool,
    ShellTool,
    Tool,
    ToolRegistry,
    WriteFileTool,
)

_RETRIEVAL_STRATEGIES = frozenset({"retrieval", "retrieval_summary", "symbol"})


def _build_runner(sandbox: WorkspaceSandbox, options: RuntimeOptions) -> ProcessRunner:
    command_policy = CommandPolicy(
        allowed_commands=options.allowed_commands,
        network=options.network,
    )
    runner: ProcessRunner
    if options.sandbox_backend == "local":
        runner = LocalCommandRunner(sandbox, command_policy)
    elif options.sandbox_backend == "docker":
        host_runner = LocalCommandRunner(
            sandbox,
            CommandPolicy(allowed_commands=frozenset({"docker"})),
        )
        runner = DockerCommandRunner(
            sandbox,
            command_policy,
            host_runner,
            image=options.docker_image,
            network=options.network,
        )
    else:
        msg = f"unknown sandbox backend: {options.sandbox_backend}"
        raise ValueError(msg)
    return runner


def _build_tools(
    sandbox: WorkspaceSandbox,
    runner: ProcessRunner,
    options: RuntimeOptions,
    extra_tools: tuple[Tool, ...],
    file_backend: FileBackend,
) -> ToolRegistry:
    builtin_tools: list[Tool] = [
        ReadFileTool(sandbox),
        SearchTool(sandbox),
        GrepTool(sandbox),
        GitTool(runner),
    ]
    discovery_modes = (
        (ListFilesTool, _RETRIEVAL_STRATEGIES),
        (SearchCodeTool, frozenset({"retrieval", "retrieval_summary"})),
        (FindSymbolTool, frozenset({"symbol"})),
    )
    builtin_tools.extend(
        tool(sandbox)
        for tool, strategies in discovery_modes
        if options.progressive_tools_enabled or options.context_strategy in strategies
    )
    if options.allow_write:
        builtin_tools.extend((PatchFileTool(sandbox), WriteFileTool(sandbox)))
    if options.allow_shell:
        builtin_tools.append(ShellTool(runner))
        opener = default_opener()
        if options.sandbox_backend == "local" and opener is not None:
            opener_runner = LocalCommandRunner(
                sandbox, CommandPolicy(allowed_commands=frozenset({opener}))
            )
            builtin_tools.append(OpenFileTool(sandbox, opener_runner, opener))
        if options.test_command is not None and options.verification is None:
            builtin_tools.append(RunCommandTool("test", runner, options.test_command))
        if options.build_command is not None:
            builtin_tools.append(RunCommandTool("build", runner, options.build_command))

    registry = ToolRegistry()
    if not options.builtin_tools_enabled:
        builtin_tools = []
    available = {tool.definition.name for tool in (*builtin_tools, *extra_tools)}
    if options.enabled_tools is not None:
        unknown = options.enabled_tools - available
        if unknown:
            msg = f"unknown enabled tools (or missing capability grant): {sorted(unknown)}"
            raise ValueError(msg)
    for tool in (*builtin_tools, *extra_tools):
        if options.enabled_tools is None or tool.definition.name in options.enabled_tools:
            registered = tool
            if tool in builtin_tools and any(
                permission.startswith("fs.") for permission in tool.definition.permissions
            ):
                registered = BackendFileTool(tool, file_backend)
            registry.register(registered)

    return registry


def _build_context(
    strategy: str,
    _workspace: Path,
    options: RuntimeOptions,
    *,
    model: Model | None = None,
    tools: tuple[ToolDefinition, ...] = (),
) -> ContextManager:
    if strategy == "budget":
        counter = getattr(model, "count_tokens", None)
        count = (
            (lambda messages: counter(messages, tools)) if callable(counter) else estimate_tokens
        )
        return BudgetContext(options.context_input_budget, count)
    if strategy in {"full", "retrieval"}:
        return FullHistoryContext()
    if strategy == "sliding":
        return SlidingWindowContext(options.sliding_window)
    if strategy in {"summary_pruned", "summary_model"}:
        return SummaryCompactionContext(
            options.recent_messages,
            name=strategy,
            prune_tool_results=True,
            model_summary=strategy == "summary_model",
        )
    if strategy in {"summary", "retrieval_summary", "symbol"}:
        return SummaryCompactionContext(options.recent_messages)
    msg = f"unknown context strategy: {strategy}"
    raise ValueError(msg)
