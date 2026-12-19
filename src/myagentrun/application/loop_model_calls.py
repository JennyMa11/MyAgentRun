"""Context preparation, model calls, and usage metering."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import nullcontext
from dataclasses import replace

from myagentrun.application.loop_run_state import _failure_reason, _LoopRunState, _Run, _RunCounters
from myagentrun.domain import (
    ContextView,
    ErrorInfo,
    Message,
    ModelCallError,
    ModelRequest,
    ModelResponse,
    Role,
    TokenUsage,
    estimate_tokens,
)
from myagentrun.domain.extensions import (
    ExtensionBudgetExhaustedError,
)
from myagentrun.domain.harness import StreamEvent
from myagentrun.ports import (
    StreamingModel,
)
from myagentrun.ports.handoff import Handoff, HandoffRequest
from myagentrun.ports.protocols import PreparedContextManager


async def _close_stream(stream: AsyncIterator[StreamEvent]) -> None:
    close = getattr(stream, "aclose", None)
    if callable(close):
        await close()


def _reported_failure(exc: BaseException) -> ModelCallError | None:
    """Read model usage from a failure or from cancellation wrapped by asyncio.timeout."""
    if isinstance(exc, TimeoutError) and isinstance(exc.__cause__, asyncio.CancelledError):
        exc = exc.__cause__
    if isinstance(exc, asyncio.CancelledError) and exc.__cause__ is not None:
        exc = exc.__cause__
    return exc if isinstance(exc, ModelCallError) else None


def _validate_batch(response: ModelResponse) -> ModelResponse:
    """Reject ambiguous batches before journaling any executable declaration."""
    if response.recoverable_error is not None:
        return replace(response, tool_calls=())
    ids = {call.call_id for call in response.tool_calls}
    if len(ids) != len(response.tool_calls) or any(not key.strip() for key in ids):
        return replace(
            response,
            tool_calls=(),
            recoverable_error=ErrorInfo(
                "invalid_tool_call_ids",
                "Tool calls in one response must have distinct nonempty IDs.",
            ),
        )
    return response


class _LoopModelCalls(_LoopRunState):
    """Prepare and journal requests against the shared run state."""

    async def _request_model(
        self, run: _Run, task: str, handoff: Handoff | None
    ) -> ModelResponse | None:
        log, counters, actual_run_id, started = run.log, run.counters, run.run_id, run.started
        step_id = counters.steps
        if isinstance(self._context, PreparedContextManager):

            def account_context(calls: int, duration: float) -> None:
                counters.tool_calls += calls
                counters.tool_ms += duration

            with (
                self._extensions.tool_scope(self._hook_view(actual_run_id, counters, started, log))
                if self._extensions
                else nullcontext()
            ):
                async with asyncio.timeout(
                    max(
                        0.0,
                        self._budget.max_duration_seconds - (time.monotonic() - started),
                    )
                ):
                    prepared = await self._context.prepare(
                        log.messages(),
                        task,
                        actual_run_id,
                        step_id,
                        self._budget.max_tool_calls - counters.tool_calls,
                        account_context,
                    )
            context = prepared.view
            if (
                counters.tool_calls >= self._budget.max_tool_calls
                or time.monotonic() - started >= self._budget.max_duration_seconds
            ):
                return None
        else:
            context = self._context.build(log.messages(), task)
        if handoff is not None and "model_summary_source_indices" in context.metadata:
            context = await self._prepare_handoff(run, context, handoff)
            if self._budget_reason(counters, started, include_step=False) is not None:
                return None
        await self._emit(
            "context_built",
            actual_run_id,
            step_id,
            {
                "strategy": context.strategy,
                "version": context.version,
                "estimated_tokens": context.estimated_tokens,
                "history_estimated_tokens": estimate_tokens(log.messages()),
                "omitted_messages": context.omitted_messages,
                "metadata": context.metadata,
            },
        )
        request = ModelRequest(context.messages, self._tools.definitions())
        async with asyncio.timeout(
            max(0.0, self._budget.max_duration_seconds - (time.monotonic() - started))
        ):
            with (
                self._extensions.tool_scope(self._hook_view(actual_run_id, counters, started, log))
                if self._extensions
                else nullcontext()
            ):
                rewritten = await self._hooks.request(request) if self._hooks else request
                if self._extensions is not None:
                    rewritten = await self._extensions.model(
                        rewritten, self._hook_view(actual_run_id, counters, started, log)
                    )
        if time.monotonic() - started >= self._budget.max_duration_seconds:
            return None
        estimated = self._count_request(rewritten)
        if self._request_input_budget is not None and estimated > self._request_input_budget:
            raise ValueError("rewritten request exceeds context input budget")
        if rewritten != request:
            await self._emit(
                "model_request_rewritten",
                actual_run_id,
                step_id,
                {
                    "before_messages": [
                        self._message_json(message) for message in request.messages
                    ],
                    "after_messages": [
                        self._message_json(message) for message in rewritten.messages
                    ],
                },
            )
            request = rewritten
        await self._emit(
            "model_call_started",
            actual_run_id,
            step_id,
            {
                "messages": [self._message_json(message) for message in request.messages],
                "tools": [{"name": tool.name, "version": tool.version} for tool in request.tools],
            },
        )
        proposed, model_duration_ms = await self._call_model(run, request)
        response = _validate_batch(proposed)
        call_cost = self._record_model_usage(counters, response.usage, known=response.usage_known)
        await self._append(
            log,
            actual_run_id,
            step_id,
            Message(
                Role.ASSISTANT,
                response.content,
                tool_calls=response.tool_calls,
                # Kept so it can be echoed back on the next request: DeepSeek
                # rejects a tool-carrying request with a 400 if the reasoning
                # from earlier turns is missing.
                reasoning_content=response.reasoning_content or None,
            ),
        )
        await self._emit(
            "model_call_completed",
            actual_run_id,
            step_id,
            {
                "finish_reason": response.finish_reason,
                "content": response.content,
                "tool_calls": [
                    {
                        "call_id": call.call_id,
                        "name": call.name,
                        "arguments": call.arguments,
                    }
                    for call in proposed.tool_calls
                ],
                "tool_call_count": len(proposed.tool_calls),
                "input_tokens": response.usage.input_tokens,
                "usage_known": response.usage_known,
                "provider_model": response.provider_model,
                "system_fingerprint": response.system_fingerprint,
                "output_tokens": response.usage.output_tokens,
                "format_retries": response.format_retries,
                "cached_input_tokens": response.usage.cached_input_tokens,
                "cost_usd": call_cost,
                "duration_ms": model_duration_ms,
                "inference": (
                    {
                        "ttft_ms": response.inference.ttft_ms,
                        "prefill_tokens_per_second": (response.inference.prefill_tokens_per_second),
                        "decode_tokens_per_second": (response.inference.decode_tokens_per_second),
                        "peak_memory_gb": response.inference.peak_memory_gb,
                    }
                    if response.inference is not None
                    else None
                ),
            },
        )

        return response

    def _count_request(self, request: ModelRequest) -> int:
        counter = getattr(self._model, "count_tokens", None)
        return (
            counter(request.messages, request.tools)
            if callable(counter)
            else estimate_tokens(request.messages)
        )

    def _record_model_usage(
        self, counters: _RunCounters, usage: TokenUsage, *, known: bool
    ) -> float:
        if not known:
            counters.unknown_usage_calls += 1
        cost = self._pricing.cost_usd(usage)
        counters.input_tokens += usage.input_tokens
        counters.output_tokens += usage.output_tokens
        counters.cached_input_tokens += usage.cached_input_tokens
        counters.cost_usd += cost
        return cost

    async def _prepare_handoff(self, run: _Run, view: ContextView, state: Handoff) -> ContextView:
        limit = self._request_input_budget or 8_192
        if self._budget_reason(run.counters, run.started, include_step=False) is None:
            plan = state.plan(
                view, run.log.messages(), run.counters.steps, limit, self._count_request
            )
            if (
                plan is not None
                and self._budget_reason(run.counters, run.started, include_step=False) is None
            ):
                await self._generate_handoff(run, plan, state)
        return state.apply(
            view,
            lambda request: self._count_request(replace(request, tools=self._tools.definitions())),
            limit,
        )

    async def _generate_handoff(self, run: _Run, plan: HandoffRequest, state: Handoff) -> None:
        run_id, step_id, counters = run.run_id, run.counters.steps, run.counters
        await self._emit(
            "model_call_started",
            run_id,
            step_id,
            {
                "purpose": "context_summary",
                "summary_source_indices": list(plan.indices),
                "estimated_input_tokens": self._count_request(plan.request),
                "max_output_tokens": plan.request.max_output_tokens,
            },
        )
        accepted = False
        reason = "provider_error"
        try:
            response, duration = await self._call_model(
                run, plan.request, purpose="context_summary"
            )
        except ExtensionBudgetExhaustedError:
            raise
        except Exception:
            # _call_model already accounts known failed usage and unresolved consumption.
            pass
        else:
            cost = self._record_model_usage(counters, response.usage, known=response.usage_known)
            accepted = state.accept(response, plan)
            reason = "accepted" if accepted else "invalid_summary_or_unknown_usage"
            await self._emit(
                "model_call_completed",
                run_id,
                step_id,
                {
                    "purpose": "context_summary",
                    "finish_reason": response.finish_reason,
                    "usage_known": response.usage_known,
                    "input_tokens": response.usage.input_tokens,
                    "output_tokens": response.usage.output_tokens,
                    "cached_input_tokens": response.usage.cached_input_tokens,
                    "duration_ms": duration,
                    "cost_usd": cost,
                },
            )
        await self._emit(
            "context_summary_resolved",
            run_id,
            step_id,
            {
                "accepted": accepted,
                "reason": reason,
                "summary_source_indices": list(plan.indices),
                "source_cursor": state.source_cursor,
            },
        )

    async def _call_model(
        self,
        run: _Run,
        request: ModelRequest,
        *,
        purpose: str | None = None,
    ) -> tuple[ModelResponse, float]:
        """Call the provider, charging the elapsed time to the model either way.

        A call that fails or is cancelled still spent its time in the provider.
        Leaving it unrecorded would push that time into the harness residual,
        making the harness look slow exactly when the provider was at fault --
        the opposite of what the split is for.
        """
        counters, run_id, step_id = run.counters, run.run_id, run.counters.steps
        started = time.monotonic()
        partial: list[str] | None = [] if purpose is None else None
        try:
            remaining = self._budget.max_duration_seconds - (time.monotonic() - run.started)
            if purpose == "context_summary":
                remaining = min(remaining, 45.0)
            async with asyncio.timeout(remaining):
                if self._streaming_enabled and isinstance(self._model, StreamingModel):
                    response = await self._receive_stream(run, self._model.stream(request), partial)
                else:
                    response = await self._model.complete(request)
        except (Exception, asyncio.CancelledError) as exc:
            duration_ms = (time.monotonic() - started) * 1_000
            counters.model_ms += duration_ms
            counters.model_calls += 1
            failure = _reported_failure(exc)
            usage = failure.usage if failure is not None else None
            usage_known = failure is not None and failure.usage_known
            cost = self._record_model_usage(counters, usage or TokenUsage(), known=usage_known)
            if partial:
                await self._emit(
                    "model_attempt_interrupted",
                    run_id,
                    step_id,
                    {"content": "".join(partial), "usage_known": usage_known},
                )
            await self._emit(
                "model_call_failed",
                run_id,
                step_id,
                {
                    **({"purpose": purpose} if purpose is not None else {}),
                    "error": _failure_reason(exc),
                    "code": failure.code if failure is not None else None,
                    "retryable": failure.retryable if failure is not None else False,
                    "usage_known": usage_known,
                    "input_tokens": usage.input_tokens if usage is not None else None,
                    "output_tokens": usage.output_tokens if usage is not None else None,
                    "cached_input_tokens": usage.cached_input_tokens if usage is not None else None,
                    "cost_usd": cost if usage is not None else None,
                    "duration_ms": duration_ms,
                },
            )
            raise
        duration_ms = (time.monotonic() - started) * 1_000
        counters.model_ms += duration_ms
        counters.model_calls += 1
        return response, duration_ms

    async def _receive_stream(
        self, run: _Run, stream: AsyncIterator[StreamEvent], partial: list[str] | None
    ) -> ModelResponse:
        """Only a settled response can trigger tools. Auxiliary text stays private."""
        settled: ModelResponse | None = None
        try:
            async for item in stream:
                if item.text and partial is not None:
                    partial.append(item.text)
                    await self._emit(
                        "model_text_received", run.run_id, run.counters.steps, {"text": item.text}
                    )
                if item.response is not None:
                    if settled is not None:
                        raise ValueError("stream returned multiple settled responses")
                    settled = item.response
        finally:
            await _close_stream(stream)
        if settled is None:
            raise ValueError("stream did not settle")
        return settled
