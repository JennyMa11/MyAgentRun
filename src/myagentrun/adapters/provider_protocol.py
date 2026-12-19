"""Shared wire-level accounting for streaming and single-response completions."""

from dataclasses import dataclass, replace
from typing import Self

from pydantic import BaseModel, Field, ValidationError, model_validator

from myagentrun.domain import ModelCallError, ModelResponse, TokenUsage

_TRANSIENT_STATUS = frozenset({408, 409, 425, 500, 502, 503, 504})
_RATE_LIMIT_STATUS = 429


def http_failure(status: int) -> tuple[str, bool]:
    if status in {401, 403}:
        return "auth_error", False
    if status == _RATE_LIMIT_STATUS:
        return "rate_limited", True
    if status in _TRANSIENT_STATUS:
        return "server_error", True
    return "client_error", False


class _PromptDetails(BaseModel):
    cached_tokens: int | None = Field(default=None, ge=0, strict=True)


class UsageReceipt(BaseModel):
    """Accept both supported cache-count locations without coercing invalid numbers."""

    prompt_tokens: int = Field(ge=0, strict=True)
    completion_tokens: int = Field(ge=0, strict=True)
    prompt_cache_hit_tokens: int | None = Field(default=None, ge=0, strict=True)
    prompt_tokens_details: _PromptDetails | None = None

    @model_validator(mode="after")
    def check_cache(self) -> Self:
        nested = self.prompt_tokens_details
        counts = {
            n
            for n in (self.prompt_cache_hit_tokens, nested.cached_tokens if nested else None)
            if n is not None
        }
        if len(counts) > 1 or any(n > self.prompt_tokens for n in counts):
            raise ValueError("inconsistent cached input count")
        return self

    def tokens(self) -> TokenUsage:
        nested = self.prompt_tokens_details
        cached = nested.cached_tokens if nested else None
        return TokenUsage(
            self.prompt_tokens,
            self.completion_tokens,
            0.0,
            cached or self.prompt_cache_hit_tokens or 0,
        )


class _ReceiptEnvelope(BaseModel):
    usage: UsageReceipt


def reported_usage(raw: str | bytes) -> TokenUsage | None:
    """A bad choice can still carry an independently valid usage receipt."""
    try:
        return _ReceiptEnvelope.model_validate_json(raw).usage.tokens()
    except ValidationError:
        return None


@dataclass(slots=True)
class AttemptUsage:
    """Retain known subtotals across retries without erasing any accounting gap."""

    total: TokenUsage | None = None
    known: bool = True

    def record(self, error: ModelCallError) -> None:
        if error.usage is not None:
            self.total = (self.total or TokenUsage()) + error.usage
        self.known = self.known and error.usage_known

    def settle(self, response: ModelResponse, *, require_usage: bool) -> ModelResponse:
        known = self.known and response.usage_known
        if require_usage and not known:
            # The caller records this attempt exactly once with the preceding failures.
            raise ModelCallError(
                "provider omitted usage",
                code="missing_usage",
                usage=response.usage if response.usage_known else None,
                usage_known=False,
            )
        return replace(
            response, usage=(self.total or TokenUsage()) + response.usage, usage_known=known
        )
