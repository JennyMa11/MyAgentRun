"""Controlled tool actions and workspace preparation."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import Awaitable, Callable
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass, field
from functools import partial

from myagentrun.application.loop_model_calls import _LoopModelCalls
from myagentrun.application.loop_run_state import _Outcome, _Run
from myagentrun.domain import (
    JsonValue,
    Message,
    Role,
    RunStatus,
    ToolCall,
    ToolObservation,
)
from myagentrun.domain.extensions import (
    ExtensionBudgetExhaustedError,
    FinishDecision,
    FinishProposal,
    HookView,
)

_MAX_REJECTED_FINISHES = 3


@dataclass(slots=True)
class _RunCaller:
    """A phase-scoped capability; neither a raw executor nor shared run state."""

    _action: Callable[[str, dict[str, JsonValue]], Awaitable[ToolObservation]]
    _view: Callable[[], HookView]
    _owner: int = field(default_factory=lambda: id(asyncio.current_task()))
    _active: bool = True
    _inflight: bool = False

    def close(self) -> None:
        self._active = False

    def _check(self) -> None:
        if not self._active:
            raise RuntimeError("extension caller is inactive")
        if id(asyncio.current_task()) != self._owner:
            raise RuntimeError("extension caller requires its owning task")
        if self._inflight:
            raise RuntimeError("recursive extension tool invocation")

    def snapshot(self) -> HookView:
        self._check()
        return self._view()

    async def invoke(self, name: str, arguments: dict[str, JsonValue]) -> ToolObservation:
        self._check()
        self._inflight = True
        try:
            return await self._action(name, arguments)
        finally:
            self._inflight = False


class _LoopActions(_LoopModelCalls):
    """Apply tool and workspace policies through the loop's injected ports."""

    async def _reject_unresolved_edit(self, run: _Run) -> _Outcome | None:
        counters = run.counters
        run_id, step_id, log = run.run_id, counters.steps, run.log
        counters.rejected_finishes += 1
        await self._emit(
            "premature_finish_rejected",
            run_id,
            step_id,
            {"reason": "unresolved_edit"},
        )
        if counters.rejected_finishes < _MAX_REJECTED_FINISHES:
            await self._append(
                log,
                run_id,
                step_id,
                Message(
                    Role.SYSTEM,
                    "On one or more paths the last workspace edit failed. See unresolved_edits. "
                    "For a patch mismatch, read the current target and use its exact text as "
                    "patch_file.expected before verifying the repair. Respect denied permissions.",
                    name="model_feedback",
                ),
            )
            return None
        return _Outcome(
            RunStatus.FAILED, "unresolved_edit: a failed workspace edit remains unresolved"
        )

    async def _act(self, run: _Run, call: ToolCall) -> ToolObservation:
        """Pair an assistant action with its observation and apply shared local policy."""
        observation = await self._execute_tool(run, call)
        plan, guard, counters = run.plan, run.guard, run.counters
        run_id, step_id, log = run.run_id, counters.steps, run.log
        await self._append(log, run_id, step_id, self._observation_message(observation))
        if plan is not None and guard is not None:
            call = observation.effective_call or call
            plan.observe(call, observation)
            if not plan.unresolved_edit:
                counters.rejected_finishes = 0
            decision = guard.observe(call, observation)
            if decision != "continue":
                await self._emit(
                    "loop_guard_triggered" if decision == "recover" else "loop_guard_stopped",
                    run_id,
                    step_id,
                    {
                        "count": guard.occurrences,
                        "pattern": guard.pattern,
                        "tool": call.name,
                        "error": guard.error_signature if guard.pattern == "error" else "",
                    },
                )
                run.recovery_pending = decision == "recover"
            if decision == "stop":
                counters.policy_failure = (
                    f"loop_stuck: {guard.pattern} repeated {guard.occurrences} times"
                )
        return observation

    async def _flush_recovery(self, run: _Run) -> None:
        """Keep assistant declarations and all matching replies contiguous."""
        if not run.recovery_pending:
            return
        run.recovery_pending = False
        await self._append(
            run.log,
            run.run_id,
            run.counters.steps,
            Message(
                Role.SYSTEM,
                "An action, error or observation pattern has repeated three times. "
                "Change strategy, inspect the exact failing lines or explain the blocker.",
                name="recovery_hint",
            ),
        )

    async def _execute_tool(self, run: _Run, call: ToolCall) -> ToolObservation:
        counters = run.counters
        reason = self._budget_reason(counters, run.started, include_step=False)
        if reason is not None:
            raise ExtensionBudgetExhaustedError(reason)
        counters.tool_calls += 1
        action_started = time.monotonic()
        remaining = self._budget.max_duration_seconds - (action_started - run.started)
        try:
            async with asyncio.timeout(max(0.0, remaining)):
                with (
                    self._extensions.tool_scope(
                        self._hook_view(run.run_id, counters, run.started, run.log)
                    )
                    if self._extensions is not None
                    else nullcontext()
                ):
                    observation = await self._tools.execute(call, run.run_id, counters.steps)
        except (Exception, asyncio.CancelledError):
            # Interrupted calls have no observation to supply the elapsed time.
            counters.tool_ms += (time.monotonic() - action_started) * 1000
            raise
        counters.tool_ms += observation.duration_ms
        return observation

    async def _check_extensions(self, run: _Run, answer: str) -> FinishDecision:
        if self._extensions is None:
            return FinishDecision()
        caller = _RunCaller(
            partial(self._extension_call, run),
            lambda: self._hook_view(run.run_id, run.counters, run.started, run.log),
        )
        try:
            decision = await self._extensions.decide(
                FinishProposal(caller.snapshot(), answer, caller)
            )
        finally:
            caller.close()
        await self._emit(
            "finish_decided", run.run_id, run.counters.steps, {"action": decision.action.value}
        )
        return decision

    async def _extension_call(
        self, run: _Run, name: str, arguments: dict[str, JsonValue]
    ) -> ToolObservation:
        run_id, counters, started, log = run.run_id, run.counters, run.started, run.log
        if counters.policy_failure is not None:
            raise RuntimeError(counters.policy_failure)
        reason = self._budget_reason(counters, started, include_step=False)
        if reason is not None:
            raise ExtensionBudgetExhaustedError(reason)
        call = ToolCall("extension-" + uuid.uuid4().hex, name, deepcopy(arguments))
        await self._emit(
            "extension_tool_requested",
            run_id,
            counters.steps,
            {"call_id": call.call_id, "tool": name},
        )
        await self._append(
            log, run_id, counters.steps, Message(Role.ASSISTANT, "", tool_calls=(call,))
        )
        observation = await self._act(run, call)
        if counters.policy_failure is not None:
            raise RuntimeError(counters.policy_failure)
        if run.plan is not None:
            await self._append(
                log,
                run_id,
                counters.steps,
                Message(Role.SYSTEM, run.plan.render(), name="plan_state"),
            )
        await self._flush_recovery(run)
        return observation

    async def _prepare_workspace(self, run: _Run) -> None:
        """Observe project instructions through tools within the ordinary run budget."""
        available = {tool.name for tool in self._tools.definitions()}
        calls = (
            ToolCall("workspace-instructions", "read_file", {"path": "AGENTS.md"}),
            ToolCall("workspace-map", "list_files", {"max_results": 80}),
        )
        for call in calls:
            if (
                call.name not in available
                or self._budget_reason(run.counters, run.started) is not None
            ):
                continue
            observation = await self._execute_tool(run, call)
            result = observation.result
            if call.name == "read_file":
                if observation.truncated or (
                    isinstance(result, dict) and result.get("truncated") is True
                ):
                    raise ValueError(
                        "AGENTS.md exceeds the instruction limit; read it in bounded sections"
                    )
                content = result.get("content") if isinstance(result, dict) else None
                if isinstance(result, dict) and isinstance(content, str):
                    text = (
                        "Root AGENTS.md project instructions (cannot grant tool permissions):\n"
                        + content
                    )
                elif observation.error is not None and observation.error.code == "file_not_found":
                    text = (
                        "Root AGENTS.md is absent and optional. This is normal for a new project; "
                        "continue with the current user request without requiring its creation."
                    )
                else:
                    text = (
                        "Root AGENTS.md could not be read; "
                        "inspect applicable project instructions before edits."
                    )
                name = "workspace_instructions"
            else:
                text = "Workspace file map (bounded observation):\n" + json.dumps(result)
                name = "repository_map"
            await self._append(run.log, run.run_id, 0, Message(Role.SYSTEM, text, name=name))
