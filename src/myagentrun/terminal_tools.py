"""User-invoked workspace tools executed through the configured local permissions."""

import asyncio
import json
import uuid
from dataclasses import replace
from pathlib import Path

from myagentrun.adapters import JsonlTraceWriter, ScriptedModel
from myagentrun.composition import LocalRuntime, RuntimeOptions, build_local_runtime
from myagentrun.domain import Message, Role, ToolCall
from myagentrun.turn_display import TurnDisplay, _write


def show_tools(
    workspace: Path, options: RuntimeOptions, runner: asyncio.Runner, runtime: LocalRuntime | None
) -> None:
    try:
        runner.run(_show_tools(workspace, options, runtime))
    except (OSError, ValueError, RuntimeError) as exc:
        _write(f"Tools unavailable: {exc}")


def _without_delegation(options: RuntimeOptions) -> RuntimeOptions:
    enabled = options.enabled_tools
    return replace(
        options,
        multi_agent_enabled=False,
        enabled_tools=enabled - {"delegate_sub_agents"} if enabled is not None else None,
    )


async def _show_tools(
    workspace: Path, options: RuntimeOptions, runtime: LocalRuntime | None
) -> None:
    active = runtime or build_local_runtime(
        workspace=workspace, model=ScriptedModel([]), options=_without_delegation(options)
    )
    try:
        names = sorted(definition.name for definition in active.tools.definitions())
        _write(f"Registered tools: {', '.join(names) or '(none)'}")
        _write(f"Execution backend: {options.sandbox_backend}")
        if runtime is None:
            _write("Local tool preview; provider extensions are listed after startup.")
        if options.allow_shell:
            _write(f"Allowed commands: {', '.join(sorted(options.allowed_commands))}")
        if "shell" not in names:
            _write("General commands need --allow-shell --allow-command EXECUTABLE at startup.")
        if options.denied_tools:
            _write(f"Denied tools: {', '.join(sorted(options.denied_tools))}")
    finally:
        if runtime is None and active.close is not None:
            await active.close()


async def show_diff(workspace: Path, options: RuntimeOptions, runtime: LocalRuntime | None) -> None:
    """Inspect a working-tree diff without loading a model or requiring credentials."""
    active = runtime or build_local_runtime(
        workspace=workspace, model=ScriptedModel([]), options=_without_delegation(options)
    )
    run_id = uuid.uuid4().hex
    trace = workspace / ".myagentrun" / "traces" / f"{run_id}.jsonl"
    unsubscribe = active.events.subscribe("*", JsonlTraceWriter(trace))
    try:
        observation = await active.tools.execute(
            ToolCall(uuid.uuid4().hex, "git", {"action": "diff", "paths": []}), run_id, 0
        )
        if observation.error:
            _write(f"Diff unavailable: {observation.error.message}")
        elif isinstance(observation.result, dict):
            result = observation.result
            if result.get("exit_code", 0) != 0:
                _write(f"Diff unavailable: {result.get('stderr', '')}")
            else:
                _write(str(result.get("stdout") or "No tracked changes."))
                if observation.truncated:
                    detail = " · artifact saved" if observation.artifacts else ""
                    _write(f"[Diff truncated{detail} · Trace: {trace}]")
    finally:
        unsubscribe()
        if runtime is None and active.close is not None:
            await active.close()


async def run_test(
    workspace: Path, options: RuntimeOptions, display: TurnDisplay
) -> Message | None:
    """Run the operator-selected test command and return its feedback for the next turn."""
    if not options.allow_shell or options.test_command is None:
        _write("Tests are unavailable. Start with --test-command and command execution enabled.")
        return None
    runtime = build_local_runtime(
        workspace=workspace,
        model=ScriptedModel([]),
        options=replace(_without_delegation(options), approval_mode="configured"),
    )
    unsubscribe_progress = runtime.events.subscribe("*", display.on_event)
    run_id = uuid.uuid4().hex
    trace = workspace / ".myagentrun" / "traces" / f"{run_id}.jsonl"
    unsubscribe_trace = runtime.events.subscribe("*", JsonlTraceWriter(trace))
    try:
        observation = await runtime.tools.execute(ToolCall(uuid.uuid4().hex, "test", {}), run_id, 0)
        feedback = json.dumps(
            {
                "status": observation.status.value,
                "result": observation.result,
                "error": observation.error.message if observation.error else None,
            },
            ensure_ascii=False,
        )
        return Message(
            Role.SYSTEM,
            "User-invoked test result (observed, not self-reported):\n" + feedback,
            name="verification_status",
        )
    finally:
        unsubscribe_trace()
        unsubscribe_progress()
        if runtime.close is not None:
            await runtime.close()
        _write(f"  Test trace: {trace}")
