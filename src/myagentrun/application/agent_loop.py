"""The provider-agnostic Observe/Plan/Act/Execute agent loop."""

from __future__ import annotations

import asyncio
import json
import time
import uuid

from myagentrun.application.local_policy import LocalPlanState, RepetitionGuard
from myagentrun.application.loop_actions import _LoopActions
from myagentrun.application.loop_run_state import _failure_reason, _Outcome, _Run
from myagentrun.domain import (
    ErrorInfo,
    Message,
    Role,
    RunResult,
    RunStatus,
    ToolCall,
    redact_text,
)
from myagentrun.domain.extensions import (
    ExtensionBudgetExhaustedError,
    FinishAction,
    FinishDecision,
)
from myagentrun.ports import (
    AgentDependencies,
    AgentRunner,
)
from myagentrun.ports.handoff import HandoffProvider

_MAX_FORMAT_FAILURES = 3


class AgentLoop(_LoopActions):
    """Coordinate model, context, tools, and events through explicit ports."""

    async def run(
        self, task: str, *, run_id: str | None = None, prior_history: tuple[Message, ...] = ()
    ) -> RunResult:
        """Run a new budgeted turn, optionally continuing an earlier immutable history."""
        actual_run_id = run_id or uuid.uuid4().hex
        started = time.monotonic()
        seed, repaired = self._continue_history(prior_history)
        run = _Run(actual_run_id, started, await self._journal.create(actual_run_id))
        if self._local_first_enabled:
            run.plan = LocalPlanState(task, self._error_recovery_enabled)
            run.guard = RepetitionGuard(self._error_recovery_enabled)

        try:
            await self._start(run, task, seed, len(prior_history), repaired)
            outcome = await self._drive(run, task)
            result = await self._prepare_result(run, outcome)
        except asyncio.CancelledError:
            result = await self._prepare_result(run, _Outcome(RunStatus.CANCELLED, "run cancelled"))
            await self._commit_result(run, result)
            raise
        except Exception as exc:
            expired = time.monotonic() - started >= self._budget.max_duration_seconds
            exhausted = expired or isinstance(exc, ExtensionBudgetExhaustedError)
            outcome = _Outcome(
                RunStatus.BUDGET_EXHAUSTED if exhausted else RunStatus.FAILED,
                run.counters.policy_failure or _failure_reason(exc),
            )
            result = await self._prepare_result(run, outcome)
        return await self._commit_result(run, result)

    async def _start(
        self, run: _Run, task: str, seed: list[Message], prior_count: int, repaired: int
    ) -> None:
        run_id, log = run.run_id, run.log
        await self._emit("run_started", run_id, 0, {"task_length": len(task)})
        if prior_count:
            await self._emit(
                "conversation_restored",
                run_id,
                0,
                {"message_count": prior_count, "interrupted_calls": repaired},
            )
        committed = log.messages()
        if committed and committed[0] != seed[0]:
            await self._append(
                log,
                run_id,
                0,
                Message(Role.SYSTEM, self._system_prompt, name="system_prompt_updated"),
            )
        for message in (*seed[len(committed) :], Message(Role.USER, task)):
            await self._append(log, run_id, 0, message)
        if self._extensions is not None:
            await self._extensions.started(self._hook_view(run_id, run.counters, run.started, log))
        if self._workspace_instructions_enabled:
            await self._prepare_workspace(run)
        if run.plan is not None:
            await self._append(
                log, run_id, 0, Message(Role.SYSTEM, run.plan.render(), name="plan_state")
            )

    async def _drive(self, run: _Run, task: str) -> _Outcome:
        handoff = (
            self._context.new_handoff() if isinstance(self._context, HandoffProvider) else None
        )
        counters = run.counters
        while True:
            await self._end_step(run)
            exhausted = self._budget_reason(counters, run.started)
            if exhausted is not None:
                return _Outcome(RunStatus.BUDGET_EXHAUSTED, exhausted)

            counters.steps += 1
            response = await self._request_model(run, task, handoff)
            if (
                response is None
                or time.monotonic() - run.started >= self._budget.max_duration_seconds
            ):
                continue
            if response.recoverable_error is not None:
                outcome = await self._reject_output(run, response.recoverable_error)
            else:
                counters.format_failures = 0
                if response.tool_calls:
                    outcome = await self._execute_batch(run, response.tool_calls)
                else:
                    outcome = await self._propose_finish(run, response.content)
            if outcome is not None:
                return outcome

    async def _reject_output(self, run: _Run, error: ErrorInfo) -> _Outcome | None:
        counters = run.counters
        counters.format_failures += 1
        await self._emit(
            "model_output_rejected",
            run.run_id,
            counters.steps,
            {"code": error.code, "message": error.message},
        )
        if counters.format_failures >= _MAX_FORMAT_FAILURES:
            return _Outcome(RunStatus.FAILED, f"{error.code}: {error.message}")
        await self._append(
            run.log,
            run.run_id,
            counters.steps,
            Message(
                Role.SYSTEM,
                f"Your previous action was rejected ({error.code}). "
                "Choose one available tool and use its exact input schema, "
                "or finish with an answer. Return one JSON action.",
                name="model_feedback",
            ),
        )
        return None

    async def _propose_finish(self, run: _Run, answer: str) -> _Outcome | None:
        counters = run.counters
        # A finish hook can itself attempt an edit. Check the plan after it returns,
        # but never grant a new hook call while a previous edit remains unresolved.
        if run.plan is not None and run.plan.unresolved_edit:
            return await self._reject_unresolved_edit(run)
        decision = await self._check_extensions(run, answer)
        if self._budget_reason(counters, run.started, include_step=False) is not None:
            return None
        if counters.policy_failure is not None:
            return _Outcome(RunStatus.FAILED, counters.policy_failure)
        if run.plan is not None and run.plan.unresolved_edit:
            return await self._reject_unresolved_edit(run)
        return await self._apply_decision(run, answer, decision)

    async def _apply_decision(
        self, run: _Run, answer: str, decision: FinishDecision
    ) -> _Outcome | None:
        if decision.action is FinishAction.ALLOW:
            return _Outcome(RunStatus.FINISHED, answer=answer)
        feedback = redact_text(decision.feedback)
        if decision.action is FinishAction.FAIL:
            return _Outcome(RunStatus.FAILED, feedback)
        await self._append(
            run.log,
            run.run_id,
            run.counters.steps,
            Message(Role.USER, feedback, name="extension_feedback"),
        )
        return None

    async def _execute_batch(self, run: _Run, calls: tuple[ToolCall, ...]) -> _Outcome | None:
        counters = run.counters
        for call in calls:
            if self._budget_reason(counters, run.started, include_step=False) is not None:
                return None
            await self._act(run, call)
            if counters.policy_failure is not None:
                return _Outcome(RunStatus.FAILED, counters.policy_failure)
        if run.plan is not None:
            rendered = run.plan.render()
            await self._append(
                run.log,
                run.run_id,
                counters.steps,
                Message(Role.SYSTEM, rendered, name="plan_state"),
            )
            await self._emit(
                "plan_state_updated", run.run_id, counters.steps, {"state": json.loads(rendered)}
            )
        if self._reflection_enabled:
            await self._append(
                run.log,
                run.run_id,
                counters.steps,
                Message(
                    Role.SYSTEM,
                    "Reflection checkpoint: review the latest tool observations, "
                    "update the plan, and avoid repeating failed actions.",
                    name="reflection",
                ),
            )
            await self._emit("reflection_prompt_added", run.run_id, counters.steps)
        await self._flush_recovery(run)
        return None


class AgentLoopFactory:
    """Default driver factory, replaceable through the plugin service contract."""

    def create(self, dependencies: AgentDependencies) -> AgentRunner:
        """Build the loop from supplied ports without looking up global services."""
        return AgentLoop(
            model=dependencies.model,
            context_manager=dependencies.context_manager,
            tools=dependencies.tools,
            events=dependencies.events,
            budget=dependencies.budget,
            pricing=dependencies.pricing,
            system_prompt=dependencies.system_prompt,
            reflection_enabled=dependencies.reflection_enabled,
            detailed_tool_feedback=dependencies.detailed_tool_feedback,
            sessions=dependencies.sessions,
            journal=dependencies.journal,
            local_first_enabled=dependencies.local_first_enabled,
            error_recovery_enabled=dependencies.error_recovery_enabled,
            workspace_instructions_enabled=dependencies.workspace_instructions_enabled,
            streaming_enabled=dependencies.streaming_enabled,
            hooks=dependencies.hooks,
            request_input_budget=dependencies.request_input_budget,
        )
