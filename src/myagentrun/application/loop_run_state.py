"""Run accounting, lifecycle events, and session history."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field, replace

from myagentrun.application.local_policy import LocalPlanState, RepetitionGuard
from myagentrun.application.session_journal import MemorySessionJournal
from myagentrun.domain import (
    AgentBudget,
    Event,
    LatencyBreakdown,
    Message,
    ModelPricing,
    Role,
    RunResult,
    RunStatus,
    TokenUsage,
    ToolObservation,
    redact_text,
    redact_value,
)
from myagentrun.domain.extensions import (
    BudgetView,
    HookView,
)
from myagentrun.ports import (
    ContextManager,
    EventSink,
    ExecutionHooks,
    Model,
    SessionJournal,
    SessionLog,
    SessionStore,
    ToolExecutor,
)
from myagentrun.ports.protocols import ExtensionHooks


def _failure_reason(exc: BaseException) -> str:
    """Render an exception for the trace, preserving any error code it carries.

    The code is part of the record rather than decoration: it is what lets the
    failure taxonomy tell a provider outage apart from a model that produced an
    unusable response, without matching on message text.  `ModelAdapterError` covers
    both, so a reason carrying only the class name cannot be classified correctly.

    Read by attribute rather than by importing the adapter's exception class: the
    loop depends on the `Model` port, not on any adapter.
    """
    phase = getattr(exc, "_extension_phase", None)
    if isinstance(phase, str) and phase in {
        "before_request",
        "before_tool",
        "after_tool",
        "legacy_before_finish",
    }:
        return f"extension_hook_failed[{phase}]: {type(exc).__name__[:128]}"
    code = getattr(exc, "code", None)
    label = type(exc).__name__
    if isinstance(code, str) and code:
        label = f"{label}[{code}]"
    return redact_text(f"{label}: {exc}")


@dataclass(slots=True)
class _RunCounters:
    steps: int = 0
    closed_step: int = 0
    policy_failure: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    cost_usd: float = 0.0
    tool_calls: int = 0
    model_ms: float = 0.0
    tool_ms: float = 0.0
    model_calls: int = 0
    format_failures: int = 0
    rejected_finishes: int = 0
    unknown_usage_calls: int = 0

    @property
    def token_usage(self) -> TokenUsage:
        return TokenUsage(
            self.input_tokens,
            self.output_tokens,
            self.cost_usd,
            self.cached_input_tokens,
        )

    def latency(self, total_ms: float) -> LatencyBreakdown:
        """Attribute end-to-end latency to model, tools, and harness residual."""
        observed = self.model_ms + self.tool_ms
        return LatencyBreakdown(
            model_ms=self.model_ms,
            tool_ms=self.tool_ms,
            harness_ms=max(0.0, total_ms - observed),
            total_ms=total_ms,
            model_calls=self.model_calls,
            tool_calls=self.tool_calls,
        )


@dataclass(slots=True)
class _Run:
    """State owned by a single run, even when a caller reuses the same loop."""

    run_id: str
    started: float
    log: SessionLog
    plan: LocalPlanState | None = None
    guard: RepetitionGuard | None = None
    recovery_pending: bool = False
    counters: _RunCounters = field(default_factory=_RunCounters)
    cleanup_deadline: float | None = None

    def remaining_cleanup(self) -> float:
        """Both generations of end hooks draw from one cleanup allowance."""
        if self.cleanup_deadline is None:
            return 0.0
        return max(0.0, self.cleanup_deadline - time.monotonic())


@dataclass(frozen=True, slots=True)
class _Outcome:
    """Proposed terminal state before final hooks and resource release."""

    status: RunStatus
    failure_reason: str | None = None
    answer: str = ""


class _LoopRunState:
    """Shared dependencies, budget checks, and journal and event recording."""

    def __init__(  # noqa: PLR0913 - explicit presentation dependencies
        self,
        *,
        model: Model,
        context_manager: ContextManager,
        tools: ToolExecutor,
        events: EventSink,
        budget: AgentBudget | None = None,
        pricing: ModelPricing | None = None,
        system_prompt: str = "You are a coding agent. Use tools to complete the task.",
        reflection_enabled: bool = False,
        detailed_tool_feedback: bool = True,
        sessions: SessionStore | None = None,
        journal: SessionJournal | None = None,
        local_first_enabled: bool = False,
        error_recovery_enabled: bool = True,
        workspace_instructions_enabled: bool = False,
        streaming_enabled: bool = False,
        hooks: ExecutionHooks | None = None,
        request_input_budget: int | None = None,
    ) -> None:
        self._model = model
        self._context = context_manager
        self._tools = tools
        self._events = events
        self._budget = budget or AgentBudget()
        self._pricing = pricing or ModelPricing.free()
        self._system_prompt = system_prompt
        self._reflection_enabled = reflection_enabled
        self._detailed_tool_feedback = detailed_tool_feedback
        self._sessions = sessions
        self._journal = journal if journal is not None else MemorySessionJournal()
        self._local_first_enabled = local_first_enabled
        self._error_recovery_enabled = error_recovery_enabled
        self._workspace_instructions_enabled = workspace_instructions_enabled
        self._streaming_enabled = streaming_enabled
        self._hooks = hooks
        self._extensions = hooks if isinstance(hooks, ExtensionHooks) else None
        self._request_input_budget = request_input_budget

    def _hook_view(
        self, run_id: str, counters: _RunCounters, started: float, log: SessionLog
    ) -> HookView:
        return HookView(
            run_id,
            counters.steps,
            BudgetView(
                max(0, self._budget.max_steps - counters.steps),
                max(0, self._budget.max_tool_calls - counters.tool_calls),
                max(0.0, self._budget.max_duration_seconds - (time.monotonic() - started)),
            ),
            log.messages(),
        )

    async def _end_step(self, run: _Run) -> None:
        counters = run.counters
        if counters.steps > counters.closed_step:
            counters.closed_step = counters.steps
            if self._extensions is not None:
                await self._extensions.step_ended(
                    self._hook_view(run.run_id, counters, run.started, run.log)
                )

    def _continue_history(self, prior: tuple[Message, ...]) -> tuple[list[Message], int]:
        """Close interrupted tool rounds in the new view; never rewrite the old run."""
        history = [Message(Role.SYSTEM, self._system_prompt)]
        pending: dict[str, str] = {}
        deferred: list[Message] = []
        repaired = 0

        def close_pending() -> None:
            nonlocal repaired
            for call_id, name in pending.items():
                history.append(
                    Message(
                        Role.TOOL,
                        json.dumps(
                            {
                                "status": "failed",
                                "error": {
                                    "code": "interrupted",
                                    "message": "The prior run ended before an observation "
                                    "was recorded. "
                                    "Execution outcome is unknown; inspect state before retrying.",
                                },
                            }
                        ),
                        name=name,
                        tool_call_id=call_id,
                    )
                )
                repaired += 1
            pending.clear()
            history.extend(deferred)
            deferred.clear()

        for index, message in enumerate(prior):
            if index == 0 and message.role is Role.SYSTEM:
                continue
            # Older runs could inject a recovery hint between two replies in one batch.
            if pending and message.role is Role.SYSTEM and message.name == "recovery_hint":
                deferred.append(message)
                continue
            if message.role is Role.TOOL:
                if message.tool_call_id not in pending:
                    raise ValueError("prior history contains an orphan tool observation")
                pending.pop(message.tool_call_id)
            else:
                close_pending()
            history.append(message)
            if message.tool_calls:
                pending.update((call.call_id, call.name) for call in message.tool_calls)
        close_pending()
        return history, repaired

    def _budget_reason(
        self, counters: _RunCounters, started: float, *, include_step: bool = True
    ) -> str | None:
        if include_step and counters.steps >= self._budget.max_steps:
            return "step budget exhausted"
        if counters.tool_calls >= self._budget.max_tool_calls:
            return "tool-call budget exhausted"
        if time.monotonic() - started >= self._budget.max_duration_seconds:
            return "duration budget exhausted"
        return None

    def _observation_message(self, observation: ToolObservation) -> Message:
        payload: dict[str, object] = {
            "status": observation.status.value,
            "result": observation.result,
        }
        if observation.summary:
            payload["summary"] = observation.summary
        if self._detailed_tool_feedback:
            # ``duration_ms`` is deliberately excluded: it is wall-clock telemetry that
            # belongs to the event stream, and its variable-precision float would make
            # the rendered context (and therefore token counts) differ between runs.
            payload.update(
                {
                    "truncated": observation.truncated,
                    "retryable": observation.retryable,
                    "artifacts": list(observation.artifacts),
                }
            )
        if observation.error is not None:
            payload["error"] = {
                "code": observation.error.code,
                "message": observation.error.message,
                "details": observation.error.details,
            }
        return Message(
            Role.TOOL,
            json.dumps(payload, ensure_ascii=False, sort_keys=True),
            name=observation.tool_name,
            tool_call_id=observation.call_id,
        )

    @staticmethod
    def _message_json(message: Message) -> dict[str, object]:
        return {
            "role": message.role.value,
            "content": message.content,
            "name": message.name,
            "tool_call_id": message.tool_call_id,
            "reasoning_content": message.reasoning_content,
            "tool_calls": [
                {"call_id": call.call_id, "name": call.name, "arguments": call.arguments}
                for call in message.tool_calls
            ],
        }

    async def _prepare_result(self, run: _Run, outcome: _Outcome) -> RunResult:
        run_id, counters, started, log = run.run_id, run.counters, run.started, run.log
        status, failure_reason, answer = outcome.status, outcome.failure_reason, outcome.answer
        await self._end_step(run)
        exhausted = self._budget_reason(counters, started, include_step=False)
        if status is RunStatus.FINISHED and exhausted is not None:
            status, failure_reason, answer = RunStatus.BUDGET_EXHAUSTED, exhausted, ""
        duration_ms = (time.monotonic() - started) * 1_000
        latency = counters.latency(duration_ms)
        result = RunResult(
            run_id=run_id,
            status=status,
            answer=answer,
            steps=counters.steps,
            token_usage=counters.token_usage,
            tool_calls=counters.tool_calls,
            duration_ms=duration_ms,
            failure_reason=failure_reason,
            history=log.messages(),
            latency=latency,
            unknown_usage_calls=counters.unknown_usage_calls,
        )
        # Cancellation in a legacy hook rebuilds the result without replaying the hook.
        if run.cleanup_deadline is not None:
            return result
        run.cleanup_deadline = time.monotonic() + 1.0
        if self._hooks is not None:
            try:
                async with asyncio.timeout(run.remaining_cleanup()):
                    await self._hooks.finishing(result)
            except Exception:
                await self._emit("hook_failed", run_id, counters.steps, {"phase": "before_finish"})
                result = replace(
                    result, status=RunStatus.FAILED, failure_reason="finish_hook_failed"
                )
        return result

    async def _commit_result(self, run: _Run, result: RunResult) -> RunResult:
        """Release once before publishing the same terminal state to all consumers."""
        run_id = result.run_id
        release = getattr(self._tools, "release_run", None)
        if callable(release):
            try:
                release(run_id)
            except Exception:
                await self._emit("tool_release_failed", run_id, result.steps)
                if result.status is RunStatus.FINISHED:
                    result = replace(
                        result,
                        status=RunStatus.FAILED,
                        answer="",
                        failure_reason="tool_release_failed",
                    )
        await self._emit(
            "run_finished",
            run_id,
            result.steps,
            {
                "status": result.status.value,
                "steps": result.steps,
                "tokens": result.token_usage.total_tokens,
                "cached_input_tokens": result.token_usage.cached_input_tokens,
                "cost_usd": result.token_usage.cost_usd,
                "tool_calls": result.tool_calls,
                "unknown_usage_calls": result.unknown_usage_calls,
                "duration_ms": result.duration_ms,
                "latency": result.latency.to_json(),
                "failure_reason": result.failure_reason,
            },
        )
        if self._sessions is not None:
            try:
                await self._sessions.save(result)
            except Exception:
                await self._emit("session_save_failed", run_id, result.steps)
        if self._extensions is not None:
            await self._extensions.ended(result, timeout_seconds=run.remaining_cleanup())
        return result

    async def _append(self, log: SessionLog, run_id: str, step_id: int, message: Message) -> None:
        event = await log.append(step_id, message)
        await self._emit(
            "session_message_committed",
            run_id,
            step_id,
            {
                "sequence": event.sequence,
                "event_name": event.name,
                "message": self._message_json(event.message),
            },
        )

    async def _emit(
        self,
        name: str,
        run_id: str,
        step_id: int,
        data: dict[str, object] | None = None,
    ) -> None:
        safe_data = redact_value(data or {})
        await self._events.publish(
            Event(
                name=name,
                run_id=run_id,
                step_id=step_id,
                data=safe_data,
            )
        )
