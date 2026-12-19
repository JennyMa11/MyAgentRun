"""Shared accounting and deadlines for collaborative runs."""

from __future__ import annotations

import asyncio
import time
from contextvars import ContextVar
from dataclasses import dataclass, field, replace

from myagentrun.composition import (
    RuntimeOptions,
)
from myagentrun.domain import (
    AgentBudget,
    ModelCallError,
    ModelPricing,
    ModelRequest,
    ModelResponse,
    RunResult,
    RunStatus,
    TokenUsage,
)
from myagentrun.ports import Model
from myagentrun.tools import ToolError


class _TeamBudgetError(RuntimeError):
    """An attempted operation exceeded a shared team budget."""


@dataclass(slots=True)
class _TeamState:
    run_id: str
    budget: AgentBudget
    parallel: int
    started: float = field(default_factory=time.monotonic)
    usage: TokenUsage = field(default_factory=TokenUsage)
    model_calls: int = 0
    tool_calls: int = 0
    agents: int = 0
    exhausted: str | None = None
    semaphore: asyncio.Semaphore = field(init=False)

    def __post_init__(self) -> None:
        self.semaphore = asyncio.Semaphore(self.parallel)

    def remaining_seconds(self) -> float:
        return self.budget.max_duration_seconds - (time.monotonic() - self.started)

    def check(self) -> None:
        if self.remaining_seconds() <= 0:
            self.exhausted = "team duration budget exhausted"
        if self.exhausted is not None:
            raise _TeamBudgetError(self.exhausted)

    def reserve_model(self) -> None:
        self.check()
        if self.model_calls >= self.budget.max_steps:
            self.exhausted = "team step budget exhausted"
            raise _TeamBudgetError(self.exhausted)
        self.model_calls += 1

    def reserve_tool(self) -> None:
        self.check()
        if self.tool_calls >= self.budget.max_tool_calls:
            self.exhausted = "team tool-call budget exhausted"
            raise _TeamBudgetError(self.exhausted)
        self.tool_calls += 1

    def aggregate(self, result: RunResult) -> RunResult:
        if result.run_id != self.run_id:
            return result
        exhausted = self.exhausted
        return replace(
            result,
            token_usage=self.usage,
            tool_calls=self.tool_calls,
            status=(
                RunStatus.BUDGET_EXHAUSTED
                if exhausted and result.status is not RunStatus.CANCELLED
                else result.status
            ),
            failure_reason=(
                exhausted
                if exhausted and result.status is not RunStatus.CANCELLED
                else result.failure_reason
            ),
        )


@dataclass(frozen=True, slots=True)
class _CallScope:
    run_id: str
    step_id: int
    call_id: str


@dataclass(frozen=True, slots=True)
class _ChildScope:
    run_id: str
    deadline: float


class _Coordinator:
    def __init__(
        self, options: RuntimeOptions, budget: AgentBudget, child_pricing: ModelPricing
    ) -> None:
        self.options = options
        self.budget = budget
        self.child_pricing = child_pricing
        self.run_lock = asyncio.Lock()
        self.state: ContextVar[_TeamState | None] = ContextVar("myagentrun_team", default=None)
        self.call: ContextVar[_CallScope | None] = ContextVar("myagentrun_team_call", default=None)
        self.child: ContextVar[_ChildScope | None] = ContextVar("myagentrun_child", default=None)

    def current(self) -> _TeamState:
        state = self.state.get()
        if state is None:
            raise ToolError("no_active_team", "delegation requires an active parent run")
        return state

    def terminal_reason(self, run_id: str, status: RunStatus) -> str | None:
        child = self.child.get()
        if child is not None and child.run_id == run_id and time.monotonic() >= child.deadline:
            return "subagent duration budget exhausted"
        state = self.state.get()
        if state is not None and status is not RunStatus.CANCELLED:
            return state.exhausted
        return None

    def normalize(self, result: RunResult) -> RunResult:
        state = self.state.get()
        if state is not None:
            result = state.aggregate(result)
        reason = self.terminal_reason(result.run_id, result.status)
        return (
            replace(result, status=RunStatus.BUDGET_EXHAUSTED, failure_reason=reason)
            if reason
            else result
        )


class _BudgetModel:
    def __init__(self, model: Model, coordinator: _Coordinator, pricing: ModelPricing) -> None:
        self._model = model
        self._coordinator = coordinator
        self._pricing = pricing

    async def complete(self, request: ModelRequest) -> ModelResponse:
        state = self._coordinator.current()
        state.reserve_model()
        try:
            async with asyncio.timeout(state.remaining_seconds()):
                response = await self._model.complete(request)
        except TimeoutError as exc:
            state.exhausted = "team duration budget exhausted"
            raise _TeamBudgetError(state.exhausted) from exc
        except ModelCallError as exc:
            if exc.usage is not None:
                self._charge(state, exc.usage)
            raise
        self._charge(state, response.usage)
        return response

    def _charge(self, state: _TeamState, usage: TokenUsage) -> None:
        state.usage += replace(usage, cost_usd=self._pricing.cost_usd(usage))
