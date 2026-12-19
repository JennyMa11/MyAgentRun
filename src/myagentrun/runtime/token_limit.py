"""A model boundary for explicitly token-limited subsystems."""

from collections.abc import AsyncIterator

from myagentrun.domain import (
    Message,
    ModelCallError,
    ModelRequest,
    ModelResponse,
    TokenUsage,
    ToolDefinition,
    estimate_tokens,
)
from myagentrun.domain.extensions import ExtensionBudgetExhaustedError
from myagentrun.domain.harness import StreamEvent
from myagentrun.ports import Model, StreamingModel


class TokenLimitError(ModelCallError, ExtensionBudgetExhaustedError):
    """The subsystem discarded a response but retains its reported usage."""


class TokenLimitedModel:
    """Apply a cumulative allowance to a single subsystem run."""

    def __init__(self, model: Model, limit: int) -> None:
        self._model = model
        self._limit = limit
        self._used = 0
        self._reason: str | None = None

    def _check(self) -> None:
        if self._reason is not None:
            raise TokenLimitError(self._reason, code="subsystem_token_limit", usage=TokenUsage())

    def _charge(self, response: ModelResponse) -> None:
        self._used += response.usage.total_tokens
        if self._used >= self._limit or not response.usage_known:
            self._reason = (
                "token allowance exhausted" if response.usage_known else "token usage unknown"
            )
            raise TokenLimitError(
                self._reason,
                code="subsystem_token_limit",
                usage=response.usage,
                usage_known=response.usage_known,
            )

    async def complete(self, request: ModelRequest) -> ModelResponse:
        self._check()
        response = await self._model.complete(request)
        self._charge(response)
        return response

    async def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        if not isinstance(self._model, StreamingModel):
            yield StreamEvent(response=await self.complete(request))
            return
        self._check()
        stream = self._model.stream(request)
        try:
            async for item in stream:
                if item.response is not None:
                    self._charge(item.response)
                yield item
        finally:
            close = getattr(stream, "aclose", None)
            if callable(close):
                await close()

    def count_tokens(self, messages: tuple[Message, ...], tools: tuple[ToolDefinition, ...]) -> int:
        count = getattr(self._model, "count_tokens", None)
        return count(messages, tools) if callable(count) else estimate_tokens(messages)
