"""Scripted responses and provider-neutral credential redaction."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from myagentrun.adapters.openai_compatible import ModelAdapterError, OpenAICompatibleModel
from myagentrun.adapters.streaming import IncrementalRedactor, close_stream
from myagentrun.domain import (
    JsonValue,
    ModelCallError,
    ModelRequest,
    ModelResponse,
    TokenUsage,
    ToolCall,
    estimate_tokens,
)
from myagentrun.domain.harness import StreamEvent
from myagentrun.domain.redaction import REDACTED
from myagentrun.ports import Model, StreamingModel

__all__ = [
    "CredentialRedactingModel",
    "ModelAdapterError",
    "OpenAICompatibleModel",
    "ScriptedModel",
]


class CredentialRedactingModel:
    """Remove known credentials from untrusted provider output before the loop."""

    def __init__(self, model: Model, secret: str) -> None:
        if not secret:
            raise ValueError("credential must not be empty")
        self._model = model
        self._secret = secret

    def _text(self, value: str) -> str:
        return value.replace(self._secret, REDACTED)

    def redact_input(self, value: str) -> str:
        """Remove this adapter's credential from explicitly supplied text."""
        return self._text(value)

    @property
    def native_streaming(self) -> bool:
        return isinstance(self._model, StreamingModel)

    def _value(self, value: JsonValue) -> JsonValue:
        if isinstance(value, str):
            return self._text(value)
        if isinstance(value, list):
            return [self._value(item) for item in value]
        if isinstance(value, dict):
            return {self._text(key): self._value(item) for key, item in value.items()}
        return value

    async def complete(self, request: ModelRequest) -> ModelResponse:
        """Preserve response semantics and safe error classification."""
        try:
            response = await self._model.complete(request)
        except Exception as exc:
            code = self._text(exc.code) if isinstance(exc, ModelCallError) else "model_error"
            retryable = exc.retryable if isinstance(exc, ModelCallError) else False
            usage = exc.usage if isinstance(exc, ModelCallError) else None
            raise ModelAdapterError(
                self._text(str(exc)),
                code=code,
                retryable=retryable,
                usage=usage,
                usage_known=exc.usage_known if isinstance(exc, ModelCallError) else False,
            ) from None
        return self._clean(response)

    async def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        """Sanitize credentials even when a provider splits them across frames."""

        if not isinstance(self._model, StreamingModel):
            yield StreamEvent(response=await self.complete(request))
            return
        sanitizer = IncrementalRedactor(self._secret)
        stream = self._model.stream(request)
        try:
            async for item in stream:
                if item.text:
                    text = sanitizer.feed(item.text)
                    if text:
                        yield StreamEvent(text=text)
                if item.response is not None:
                    tail = sanitizer.feed("", final=True)
                    if tail:
                        yield StreamEvent(text=tail)
                    yield StreamEvent(response=self._clean(item.response))
        except ModelCallError as exc:
            raise ModelAdapterError(
                self._text(str(exc)),
                code=self._text(exc.code),
                usage=exc.usage,
                usage_known=exc.usage_known,
                retryable=exc.retryable,
            ) from None
        finally:
            await close_stream(stream)

    def _clean(self, response: ModelResponse) -> ModelResponse:
        return replace(
            response,
            content=self._text(response.content),
            reasoning_content=self._text(response.reasoning_content),
            finish_reason=self._text(response.finish_reason),
            provider_model=self._text(response.provider_model) if response.provider_model else None,
            system_fingerprint=self._text(response.system_fingerprint)
            if response.system_fingerprint
            else None,
            recoverable_error=(
                replace(
                    response.recoverable_error,
                    code=self._text(response.recoverable_error.code),
                    message=self._text(response.recoverable_error.message),
                    details={
                        self._text(key): self._value(value)
                        for key, value in response.recoverable_error.details.items()
                    },
                )
                if response.recoverable_error is not None
                else None
            ),
            tool_calls=tuple(
                replace(
                    call,
                    call_id=self._text(call.call_id),
                    name=self._text(call.name),
                    arguments={
                        self._text(key): self._value(value) for key, value in call.arguments.items()
                    },
                )
                for call in response.tool_calls
            ),
        )


@dataclass(slots=True)
class ScriptedModel:
    """Deterministic model used by tests, demos, and reproducible benchmarks.

    ``input_tokens`` is optional in a script file. When it is omitted the adapter
    measures the tokens of the context it actually received, which is what makes a
    context-strategy ablation observable instead of flat.
    """

    responses: list[ModelResponse]
    requests: list[ModelRequest]
    input_token_overrides: list[int | None]
    measure_input_tokens: bool

    def __init__(
        self,
        responses: list[ModelResponse],
        *,
        measure_input_tokens: bool = False,
        input_token_overrides: Sequence[int | None] | None = None,
    ) -> None:
        self.responses = list(responses)
        self.requests = []
        self.measure_input_tokens = measure_input_tokens
        declared = list(input_token_overrides) if input_token_overrides is not None else []
        self.input_token_overrides = declared + [None] * (len(self.responses) - len(declared))

    async def complete(self, request: ModelRequest) -> ModelResponse:
        """Return the next fixed response, measuring context tokens when asked."""
        self.requests.append(request)
        if not self.responses:
            msg = "scripted model has no responses remaining"
            raise ModelAdapterError(msg)
        index = len(self.requests) - 1
        response = self.responses.pop(0)
        if not self.measure_input_tokens:
            return response
        declared = (
            self.input_token_overrides[index] if index < len(self.input_token_overrides) else None
        )
        measured = declared if declared is not None else estimate_tokens(request.messages)
        return replace(response, usage=TokenUsage(measured, response.usage.output_tokens))

    @classmethod
    def from_file(cls, path: Path) -> ScriptedModel:
        """Load a JSON array of provider-neutral responses."""
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            parsed = _ScriptFile.model_validate({"responses": payload})
        except (OSError, json.JSONDecodeError, ValidationError) as exc:
            msg = f"invalid scripted model file: {path}"
            raise ModelAdapterError(msg) from exc
        responses = [
            ModelResponse(
                content=item.content,
                tool_calls=tuple(
                    ToolCall(call.call_id, call.name, call.arguments) for call in item.tool_calls
                ),
                finish_reason=item.finish_reason,
                usage=TokenUsage(item.input_tokens or 0, item.output_tokens),
            )
            for item in parsed.responses
        ]
        return cls(
            responses,
            measure_input_tokens=True,
            input_token_overrides=[item.input_tokens for item in parsed.responses],
        )


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _ScriptCall(_StrictModel):
    call_id: str
    name: str
    arguments: dict[str, JsonValue]


class _ScriptResponse(_StrictModel):
    content: str = ""
    tool_calls: list[_ScriptCall] = Field(default_factory=list)
    finish_reason: str = "stop"
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int = Field(default=0, ge=0)


class _ScriptFile(_StrictModel):
    responses: list[_ScriptResponse]
