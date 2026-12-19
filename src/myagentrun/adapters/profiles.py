"""Provider capabilities. The caller supplies the endpoint and credentials."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from myagentrun.adapters.models import ModelAdapterError, OpenAICompatibleModel, ScriptedModel
from myagentrun.defaults import ProfileName
from myagentrun.domain import ModelPricing
from myagentrun.ports import Model


@dataclass(frozen=True, slots=True)
class ModelProfile:
    """Endpoint, model name, credential source, and rate card for one provider."""

    name: str
    endpoint: str
    model: str
    api_key_env: str = "MYAGENTRUN_API_KEY"
    context_window: int = 128_000
    requires_api_key: bool = True
    supports_tool_calling: bool = True
    # Chain-of-thought as a request-level toggle.  Declared separately from
    # ``thinking`` so that a provider which does not understand the parameter
    # never receives it, while a provider that does can still default it off.
    supports_thinking: bool = False
    thinking: bool = False
    pricing: ModelPricing | None = None
    pricing_source: str = ""
    pricing_as_of: str = ""
    notes: str = ""

    def resolved_endpoint(self, environ: Mapping[str, str]) -> str:
        """Resolve an explicitly configured service before reading credentials."""
        endpoint = environ.get("MYAGENTRUN_MODEL_ENDPOINT", self.endpoint).strip()
        if not endpoint:
            raise ModelAdapterError(
                "Set --endpoint or MYAGENTRUN_MODEL_ENDPOINT to use a model service",
                code="missing_endpoint",
            )
        return endpoint

    def resolved_model(self, environ: Mapping[str, str]) -> str:
        """Return the model name, allowing an environment override."""
        return environ.get("MYAGENTRUN_MODEL", self.model)

    def api_key(self, environ: Mapping[str, str]) -> str:
        """Return the credential from its declared variable, or raise a safe error."""
        value = environ.get(self.api_key_env, "")
        if not value and self.requires_api_key:
            msg = (
                f"profile {self.name!r} requires an API key in {self.api_key_env}; "
                "export it before running a real-model experiment"
            )
            raise ModelAdapterError(msg, code="missing_credentials")
        return value

    def describe(self) -> dict[str, object]:
        """Return the provider facts recorded in a benchmark report."""
        return {
            "profile": self.name,
            "model": self.model,
            "endpoint": self.endpoint,
            "context_window": self.context_window,
            "pricing_declared": self.pricing is not None,
            "pricing_source": self.pricing_source,
            "pricing_as_of": self.pricing_as_of,
            "thinking": self.thinking if self.supports_thinking else None,
            "temperature_effective": not (self.supports_thinking and self.thinking),
        }


BUILTIN_PROFILES: dict[str, ModelProfile] = {
    profile.name: profile
    for profile in (
        ModelProfile(
            name=ProfileName.DEEPSEEK.value,
            endpoint="",
            model="deepseek-flash",
            api_key_env="DEEPSEEK_API_KEY",
            context_window=1_000_000,
            supports_thinking=True,
            thinking=False,
            pricing=None,
        ),
        ModelProfile(
            name=ProfileName.DEEPSEEK_V4_PRO.value,
            endpoint="",
            model="deepseek-v4-pro",
            api_key_env="DEEPSEEK_API_KEY",
            context_window=1_000_000,
            supports_thinking=True,
            thinking=False,
            pricing=None,
        ),
        ModelProfile(
            name=ProfileName.OPENAI.value,
            endpoint="",
            model="",
            api_key_env="OPENAI_API_KEY",
            context_window=128_000,
            pricing=None,
            pricing_source=(
                "Read the current rates from the OpenAI pricing page and pass them explicitly."
            ),
            notes="Set MYAGENTRUN_MODEL to the exact model snapshot you want to pin.",
        ),
        ModelProfile(
            name=ProfileName.OLLAMA.value,
            endpoint="",
            model="",
            api_key_env="MYAGENTRUN_API_KEY",
            context_window=32_768,
            requires_api_key=False,
            pricing=ModelPricing.free(),
            pricing_source=(
                "Local weights: no per-token provider charge. GPU time is not accounted here."
            ),
        ),
        ModelProfile(
            name=ProfileName.LLAMA_CPP.value,
            endpoint="",
            model="",
            api_key_env="MYAGENTRUN_API_KEY",
            context_window=8_192,
            requires_api_key=False,
            pricing=ModelPricing.free(),
            pricing_source="Local weights: no per-token provider charge; machine time is separate.",
            notes="Start llama.cpp's OpenAI-compatible server and set MYAGENTRUN_MODEL.",
        ),
    )
}


def resolve_profile(name: str, *, environ: Mapping[str, str] | None = None) -> ModelProfile:
    """Return a built-in profile, optionally overridden by environment variables."""
    try:
        profile = BUILTIN_PROFILES[name]
    except KeyError as exc:
        msg = f"unknown model profile: {name}; choose from {sorted(BUILTIN_PROFILES)}"
        raise ModelAdapterError(msg, code="unknown_profile") from exc
    if not environ:
        return profile
    return ModelProfile(
        name=profile.name,
        endpoint=environ.get("MYAGENTRUN_MODEL_ENDPOINT", profile.endpoint),
        model=profile.resolved_model(environ),
        api_key_env=environ.get("MYAGENTRUN_API_KEY_ENV", profile.api_key_env),
        context_window=profile.context_window,
        requires_api_key=profile.requires_api_key,
        supports_tool_calling=profile.supports_tool_calling,
        supports_thinking=profile.supports_thinking,
        thinking=profile.thinking,
        pricing=profile.pricing,
        pricing_source=profile.pricing_source,
        pricing_as_of=profile.pricing_as_of,
        notes=profile.notes,
    )


def build_provider_model(
    profile: ModelProfile,
    *,
    environ: Mapping[str, str],
    temperature: float = 0.0,
    timeout_seconds: float = 120.0,
    max_attempts: int = 4,
) -> Model:
    """Build the OpenAI-compatible adapter described by one profile."""
    model_name = profile.resolved_model(environ)
    if not model_name:
        msg = (
            f"profile {profile.name!r} has no pinned model; pass --model or set MYAGENTRUN_MODEL "
            "to the exact snapshot under test"
        )
        raise ModelAdapterError(msg, code="missing_model")
    return OpenAICompatibleModel(
        endpoint=profile.resolved_endpoint(environ),
        model=model_name,
        api_key=profile.api_key(environ),
        timeout_seconds=timeout_seconds,
        temperature=temperature,
        max_attempts=max_attempts,
        # None means "this provider has no such parameter", which keeps the field
        # out of the request body entirely rather than sending it as false.
        thinking=profile.thinking if profile.supports_thinking else None,
    )


__all__ = [
    "BUILTIN_PROFILES",
    "ModelProfile",
    "ScriptedModel",
    "build_provider_model",
    "resolve_profile",
]
