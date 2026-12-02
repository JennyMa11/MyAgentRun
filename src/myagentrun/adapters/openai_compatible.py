"""OpenAI-compatible transport, wire contracts, and provider failures."""

from __future__ import annotations

import asyncio
import json
import urllib.error
import urllib.request
from collections.abc import AsyncIterator, Awaitable, Callable

import httpx
from pydantic import BaseModel, Field, ValidationError

from myagentrun.adapters.streaming import close_stream, stream_completion
from myagentrun.domain import (
    Message,
    ModelCallError,
    ModelRequest,
    ModelResponse,
    Role,
    TokenUsage,
    ToolCall,
    redact_text,
)
from myagentrun.domain.harness import StreamEvent

_AUTH_STATUS = frozenset({401, 403})
_RATE_LIMIT_STATUS = 429
_TRANSIENT_STATUS = frozenset({408, 409, 425, 500, 502, 503, 504})

# Enough of a provider error body to carry the diagnosis, little enough that a
# whole HTML error page never ends up in a failure reason.
_MAX_ERROR_DETAIL = 400


def _error_detail(exc: urllib.error.HTTPError) -> str:
    """Return the provider's own error text, collapsed, truncated, and redacted.

    The body is untrusted text on its way into a message that reaches logs, traces
    and reports, so it passes through the same redaction as everything else.  A
    body that cannot be read or decoded must not mask the status code, hence the
    broad catch: the status is the fact, the detail is only the diagnosis.
    """
    try:
        detail = exc.read().decode("utf-8", errors="replace")
    except Exception:  # an unreadable body must not hide the status code
        return ""
    return redact_text(" ".join(detail.split())[:_MAX_ERROR_DETAIL])


class ModelAdapterError(ModelCallError):
    """Safe provider or scripted-model failure.

    ``code`` and ``retryable`` exist so the loop and the failure taxonomy can tell a
    transient provider hiccup (``rate_limited``, ``server_error``, ``timeout``) apart
    from a configuration or capability problem (``missing_credentials``,
    ``bad_response``, ``invalid_tool_arguments``) without parsing message text.
    """


class _ProviderFunction(BaseModel):
    name: str
    arguments: str


class _ProviderCall(BaseModel):
    id: str
    function: _ProviderFunction


class _ProviderMessage(BaseModel):
    content: str | None = None
    tool_calls: list[_ProviderCall] = Field(default_factory=list)
    reasoning_content: str | None = None


class _ProviderChoice(BaseModel):
    message: _ProviderMessage
    finish_reason: str = "stop"


class _ProviderPromptDetails(BaseModel):
    cached_tokens: int = Field(default=0, ge=0, strict=True)


class _ProviderUsage(BaseModel):
    prompt_tokens: int = Field(default=0, ge=0, strict=True)
    completion_tokens: int = Field(default=0, ge=0, strict=True)
    prompt_tokens_details: _ProviderPromptDetails | None = None

    @property
    def cached_tokens(self) -> int:
        """Return the prompt-cache hit count, which providers nest one level down."""
        details = self.prompt_tokens_details
        return details.cached_tokens if details is not None else 0


class _ProviderResponse(BaseModel):
    model: str | None = None
    system_fingerprint: str | None = None
    choices: list[_ProviderChoice]
    usage: _ProviderUsage = Field(default_factory=_ProviderUsage)


def _reported_usage(raw: bytes) -> TokenUsage | None:
    """Validate usage independently of choices; malformed responses may still be billed."""
    try:
        envelope = json.loads(raw)
        usage = envelope.get("usage") if isinstance(envelope, dict) else None
        if (
            not isinstance(usage, dict)
            or not {"prompt_tokens", "completion_tokens"} <= usage.keys()
        ):
            return None
        parsed = _ProviderUsage.model_validate(usage)
        if parsed.cached_tokens > parsed.prompt_tokens:
            return None
        return TokenUsage(parsed.prompt_tokens, parsed.completion_tokens, 0.0, parsed.cached_tokens)
    except (ValueError, UnicodeDecodeError):
        return None


class OpenAICompatibleModel:
    """Chat Completions adapter with explicit endpoint, credentials, and retry policy.

    Retrying a model call is safe because a completion has no side effect on the
    workspace: a duplicate request costs tokens but cannot corrupt state. That is why
    this adapter retries while the tool runtime deliberately does not retry tools that
    declare side effects.
    """

    def __init__(  # noqa: PLR0913 - explicit transport policy is the point of this adapter
        self,
        *,
        endpoint: str,
        model: str,
        api_key: str = "",
        timeout_seconds: float = 120.0,
        temperature: float = 0.0,
        max_attempts: int = 4,
        backoff_seconds: float = 0.5,
        max_backoff_seconds: float = 8.0,
        sleep: Callable[[float], Awaitable[None]] | None = None,
        thinking: bool | None = None,
        max_output_tokens: int | None = None,
        require_usage: bool = False,
        transport: httpx.AsyncBaseTransport | None = None,
        max_stream_bytes: int = 1_048_576,
    ) -> None:
        if not endpoint.startswith(("https://", "http://")):
            msg = "model endpoint must be an HTTP(S) URL"
            raise ValueError(msg)
        if not model:
            msg = "model is required"
            raise ValueError(msg)
        if max_attempts < 1:
            msg = "max_attempts must be at least 1"
            raise ValueError(msg)
        if max_output_tokens is not None and max_output_tokens < 1:
            raise ValueError("max_output_tokens must be positive")
        if not 1 <= max_stream_bytes <= 64 * 1024 * 1024:
            raise ValueError("max_stream_bytes must be between 1 byte and 64 MiB")
        self._endpoint = endpoint
        self._model = model
        self._api_key = api_key
        self._timeout = timeout_seconds
        self._temperature = temperature
        self._max_attempts = max_attempts
        self._backoff_seconds = backoff_seconds
        self._max_backoff_seconds = max_backoff_seconds
        self._sleep = sleep or asyncio.sleep
        self._thinking = thinking
        self._max_output_tokens = max_output_tokens
        self._require_usage = require_usage
        self._transport = transport
        self._max_stream_bytes = max_stream_bytes

    async def stream(self, request: ModelRequest) -> AsyncIterator[StreamEvent]:
        """Stream a cancellable request without replaying an already displayed attempt."""

        stream = stream_completion(
            endpoint=self._endpoint,
            payload=self._build_payload(request),
            secret=self._api_key,
            timeout_seconds=self._timeout,
            transport=self._transport,
            max_bytes=self._max_stream_bytes,
        )
        try:
            async for event in stream:
                if (
                    event.response is not None
                    and self._require_usage
                    and not event.response.usage_known
                ):
                    raise ModelAdapterError("provider omitted usage", code="missing_usage")
                yield event
        finally:
            await close_stream(stream)

    @property
    def model(self) -> str:
        """Return the pinned model name recorded in reports."""
        return self._model

    async def complete(self, request: ModelRequest) -> ModelResponse:
        """Send one request, retrying only explicitly transient failures."""
        max_attempts = 1 if request.purpose == "context_summary" else self._max_attempts
        for attempt in range(1, max_attempts + 1):
            try:
                return await asyncio.to_thread(self._complete_sync, request)
            except ModelAdapterError as exc:
                if not exc.retryable or attempt == max_attempts:
                    raise
                await self._sleep(self._backoff(attempt))
        raise AssertionError("unreachable model retry state")

    def _backoff(self, attempt: int) -> float:
        """Return capped exponential backoff for the given 1-based attempt."""
        growth = self._backoff_seconds * float(2 ** (attempt - 1))
        return float(min(growth, self._max_backoff_seconds))

    def _build_payload(self, request: ModelRequest) -> dict[str, object]:
        """Return the OpenAI-compatible request body for one model call."""
        payload: dict[str, object] = {
            "model": self._model,
            "temperature": self._temperature,
            "messages": [self._message_payload(message) for message in request.messages],
        }
        output_limits = [
            value
            for value in (self._max_output_tokens, request.max_output_tokens)
            if value is not None
        ]
        if output_limits:
            payload["max_tokens"] = min(output_limits)
        if self._thinking is not None:
            # DeepSeek-specific.  Sent only for providers that declare it, because
            # an unknown top-level parameter is rejected by stricter gateways.
            payload["thinking"] = {"type": "enabled" if self._thinking else "disabled"}
        if request.tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.input_schema,
                    },
                }
                for tool in request.tools
            ]
        return payload

    def _complete_sync(self, request: ModelRequest) -> ModelResponse:
        body = json.dumps(self._build_payload(request)).encode()
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        provider_request = urllib.request.Request(
            self._endpoint,
            data=body,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(provider_request, timeout=self._timeout) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            raise self._http_error(exc) from exc
        except TimeoutError as exc:
            raise ModelAdapterError(
                "model request timed out", code="timeout", retryable=True
            ) from exc
        except urllib.error.URLError as exc:
            reason = exc.reason
            if isinstance(reason, TimeoutError):
                raise ModelAdapterError(
                    "model request timed out", code="timeout", retryable=True
                ) from exc
            raise ModelAdapterError(
                "model request failed: network error", code="network_error", retryable=True
            ) from exc
        except OSError as exc:
            raise ModelAdapterError(
                f"model request failed: {type(exc).__name__}", code="network_error", retryable=True
            ) from exc
        usage = _reported_usage(raw)
        if self._require_usage and usage is None:
            raise ModelAdapterError(
                "provider did not report valid token usage", code="missing_usage", usage=None
            )
        try:
            parsed = _ProviderResponse.model_validate_json(raw)
        except ValidationError as exc:
            raise ModelAdapterError(
                "model returned an unparseable response", code="bad_response", usage=usage
            ) from exc
        if not parsed.choices:
            raise ModelAdapterError(
                "model response contained no choices", code="bad_response", usage=usage
            )
        choice = parsed.choices[0]
        calls: list[ToolCall] = []
        for call in choice.message.tool_calls:
            try:
                arguments = json.loads(call.function.arguments)
            except json.JSONDecodeError as exc:
                raise ModelAdapterError(
                    f"model returned invalid tool arguments for {call.function.name}",
                    code="invalid_tool_arguments",
                    usage=usage,
                ) from exc
            if not isinstance(arguments, dict):
                raise ModelAdapterError(
                    f"tool arguments for {call.function.name} must be an object",
                    code="invalid_tool_arguments",
                    usage=usage,
                )
            calls.append(ToolCall(call.id, call.function.name, arguments))
        return ModelResponse(
            content=choice.message.content or "",
            tool_calls=tuple(calls),
            finish_reason=choice.finish_reason,
            usage=TokenUsage(
                parsed.usage.prompt_tokens,
                parsed.usage.completion_tokens,
                0.0,
                parsed.usage.cached_tokens,
            ),
            reasoning_content=choice.message.reasoning_content or "",
            usage_known=usage is not None,
            provider_model=parsed.model,
            system_fingerprint=parsed.system_fingerprint,
        )

    @staticmethod
    def _http_error(exc: urllib.error.HTTPError) -> ModelAdapterError:
        """Classify one HTTP failure into a safe, actionable adapter error."""
        status = exc.code
        # The status alone is not a diagnosis.  An HTTP 400 is the failure whose
        # cause exists *only* in the body — a request rejected for a malformed
        # message sequence says so there and nowhere else — so the provider's own
        # words are carried through, trimmed and redacted.
        detail = _error_detail(exc)
        suffix = f": {detail}" if detail else ""
        if status in _AUTH_STATUS:
            return ModelAdapterError(
                f"provider rejected the credential (HTTP {status}){suffix}", code="auth_error"
            )
        if status == _RATE_LIMIT_STATUS:
            return ModelAdapterError(
                f"provider rate limit reached (HTTP 429){suffix}",
                code="rate_limited",
                retryable=True,
            )
        if status in _TRANSIENT_STATUS:
            return ModelAdapterError(
                f"provider returned a transient error (HTTP {status}){suffix}",
                code="server_error",
                retryable=True,
            )
        return ModelAdapterError(f"provider returned HTTP {status}{suffix}", code="client_error")

    @staticmethod
    def _message_payload(message: Message) -> dict[str, object]:
        payload: dict[str, object] = {"role": message.role.value, "content": message.content}
        if message.reasoning_content is not None:
            payload["reasoning_content"] = message.reasoning_content
        if message.name is not None:
            payload["name"] = message.name
        if message.role is Role.TOOL and message.tool_call_id is not None:
            payload["tool_call_id"] = message.tool_call_id
        if message.tool_calls:
            payload["tool_calls"] = [
                {
                    "id": call.call_id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(call.arguments),
                    },
                }
                for call in message.tool_calls
            ]
        return payload
