"""Lifecycle and explicit service selection for plugin composition."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from pathlib import Path

from myagentrun.application.agent_loop import AgentLoopFactory
from myagentrun.domain import (
    AgentBudget,
)
from myagentrun.infrastructure import (
    ProcessRunner,
)
from myagentrun.ports import (
    AgentFactory,
    ContextManager,
    EventStream,
    Model,
    SessionJournal,
    SessionStore,
)
from myagentrun.ports.memory import (
    MemoryEvidenceSource,
    MemoryStore,
)
from myagentrun.runtime import Plugin, PluginManager, PluginManifest, ServiceRegistry
from myagentrun.runtime.hooks import HookRegistry
from myagentrun.runtime.local_contracts import (
    LocalRuntime,
    RuntimeComponents,
    RuntimeEnvironment,
    RuntimeOptions,
    RuntimeServices,
)
from myagentrun.runtime.local_runtime import build_local_runtime
from myagentrun.tools import (
    PermissionAuthorizer,
    ToolBundle,
)


@asynccontextmanager
async def plugin_runtime(  # noqa: PLR0913 - managed composition boundary
    *,
    workspace: Path,
    options: RuntimeOptions,
    plugins: Sequence[Plugin],
    selection: RuntimeServices | None = None,
    model: Model | None = None,
    budget: AgentBudget | None = None,
) -> AsyncIterator[LocalRuntime]:
    """Start explicitly supplied plugins, compose selected services, and always stop."""
    selection = selection or RuntimeServices()
    manager = PluginManager()
    if selection.agent_factory is None:
        manager.register(AgentLoopPlugin())
    for plugin in plugins:
        manager.register(plugin)
    try:
        await manager.start()
        services = manager.services
        # mypy assumes type[T] will be instantiated; these protocols are only
        # used for isinstance checks in ServiceRegistry.get.
        if selection.model is not None:
            model = services.get(selection.model, Model)  # type: ignore[type-abstract]
        if model is None:
            msg = "a model adapter or selected model service is required"
            raise ValueError(msg)
        components = RuntimeComponents(
            hooks=services.get(selection.hooks, HookRegistry)
            if selection.hooks is not None
            else None,
            environment=(
                services.get(selection.environment, RuntimeEnvironment)
                if selection.environment is not None
                else None
            ),
            agent_factory=services.get(
                selection.agent_factory or "agent_loop_factory",
                AgentFactory,  # type: ignore[type-abstract]
            ),
            journal=(
                services.get(selection.journal, SessionJournal)  # type: ignore[type-abstract]
                if selection.journal is not None
                else None
            ),
            context=(
                services.get(selection.context, ContextManager)  # type: ignore[type-abstract]
                if selection.context is not None
                else None
            ),
            sessions=(
                services.get(selection.sessions, SessionStore)  # type: ignore[type-abstract]
                if selection.sessions is not None
                else None
            ),
            permissions=(
                services.get(
                    selection.permissions,
                    PermissionAuthorizer,  # type: ignore[type-abstract]
                )
                if selection.permissions is not None
                else None
            ),
            runner=(
                services.get(selection.runner, ProcessRunner)  # type: ignore[type-abstract]
                if selection.runner is not None
                else None
            ),
            tools=(
                services.get(selection.tools, ToolBundle).tools
                if selection.tools is not None
                else ()
            ),
            memory_store=services.get(selection.memory_store, MemoryStore)  # type: ignore[type-abstract]
            if selection.memory_store is not None
            else None,
            memory_evidence=services.get(selection.memory_evidence, MemoryEvidenceSource)  # type: ignore[type-abstract]
            if selection.memory_evidence is not None
            else None,
        )
        events = (
            services.get(selection.events, EventStream)  # type: ignore[type-abstract]
            if selection.events is not None
            else None
        )
        runtime = build_local_runtime(
            workspace=workspace,
            model=model,
            options=options,
            budget=budget,
            events=events,
            components=components,
        )
        try:
            yield runtime
        finally:
            if runtime.close is not None:
                await runtime.close()
    finally:
        await manager.stop()


class AgentLoopPlugin:
    """Mount the default loop as a managed service, like other runtime providers."""

    manifest = PluginManifest("myagentrun_agent_loop", "1.0.0", provides=("agent_loop_factory",))

    async def start(self, services: ServiceRegistry) -> None:
        """Register the driver factory without constructing an implicit runtime."""
        services.register("agent_loop_factory", AgentLoopFactory())

    async def stop(self) -> None:
        """The factory owns no running tasks; callers own their run lifecycle."""
