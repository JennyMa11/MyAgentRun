"""Layered runtime configuration: CLI > environment > myagentrun.toml > defaults."""

from __future__ import annotations

import json
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal, Self, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from myagentrun.composition import MAX_SUBAGENT_PARALLEL, MAX_SUBAGENTS, RuntimeOptions
from myagentrun.domain import AgentBudget, JsonValue, ModelPricing
from myagentrun.domain.memory import (
    MAX_FORBIDDEN_MEMORY_SOURCES,
    MAX_PROJECT_ENTRIES,
    MIN_INDEX_TOKENS,
    MIN_READ_TOKENS,
    MemoryConfig,
    MemoryEvidenceFile,
    MemoryEvidenceGrant,
)
from myagentrun.domain.observability import (
    DEFAULT_PHOENIX_ENDPOINT,
    DEFAULT_PHOENIX_PROJECT,
    MAX_PHOENIX_PROJECT_LENGTH,
    PhoenixConfig,
)
from myagentrun.domain.verification import MAX_VERIFICATION_SECONDS, VerificationConfig
from myagentrun.infrastructure import NetworkPolicy, NetworkRule
from myagentrun.runtime.catalog import PluginSpec

DEFAULT_CONFIG_NAME = "myagentrun.toml"
ENV_PREFIX = "MYAGENTRUN_"

_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"0", "false", "no", "off"})

# TOML keys that are accepted as spellings of a differently named field.
_FILE_ALIASES: dict[str, str] = {"max_seconds": "max_duration_seconds"}

_ENV_FIELDS: dict[str, str] = {
    "MODEL_PROFILE": "model_profile",
    "MODEL": "model",
    "MODEL_ENDPOINT": "endpoint",
    "API_KEY_ENV": "api_key_env",
    "PLUGINS": "plugins",
    "STREAMING_ENABLED": "streaming_enabled",
    "APPROVAL_MODE": "approval_mode",
    "CONTEXT_STRATEGY": "context_strategy",
    "CONTEXT_INPUT_BUDGET": "context_input_budget",
    "LOCAL_FIRST_ENABLED": "local_first_enabled",
    "PROGRESSIVE_TOOLS_ENABLED": "progressive_tools_enabled",
    "NORMALIZE_TOOL_RESULTS": "normalize_tool_results",
    "ERROR_RECOVERY_ENABLED": "error_recovery_enabled",
    "ALLOW_WRITE": "allow_write",
    "ALLOW_SHELL": "allow_shell",
    "DENIED_TOOLS": "denied_tools",
    "SANDBOX_BACKEND": "sandbox_backend",
    "DOCKER_IMAGE": "docker_image",
    "TOOL_OUTPUT_LIMIT": "tool_output_limit",
    "ARTIFACT_OFFLOAD": "artifact_offload",
    "TOOL_MAX_RETRIES": "tool_max_retries",
    "MAX_STEPS": "max_steps",
    "MAX_TOKENS": "max_tokens",
    "MAX_TOOL_CALLS": "max_tool_calls",
    "MAX_SECONDS": "max_duration_seconds",
    "INPUT_USD_PER_MILLION": "input_usd_per_million",
    "OUTPUT_USD_PER_MILLION": "output_usd_per_million",
    "CACHED_INPUT_USD_PER_MILLION": "cached_input_usd_per_million",
    "ALLOWED_COMMANDS": "allowed_commands",
    "ENABLED_TOOLS": "enabled_tools",
    "BUILTIN_TOOLS_ENABLED": "builtin_tools_enabled",
    "EXTRA_PERMISSIONS": "extra_permissions",
    "SLIDING_WINDOW": "sliding_window",
    "RECENT_MESSAGES": "recent_messages",
    "REFLECTION_ENABLED": "reflection_enabled",
    "DETAILED_TOOL_FEEDBACK": "detailed_tool_feedback",
    "SYSTEM_PROMPT": "system_prompt",
    "TEST_COMMAND": "test_command",
    "BUILD_COMMAND": "build_command",
    "NETWORK_RULES": "network_rules",
    "MULTI_AGENT_ENABLED": "multi_agent_enabled",
    "SUBAGENT_MAX_AGENTS": "subagent_max_agents",
    "SUBAGENT_MAX_PARALLEL": "subagent_max_parallel",
    "SUBAGENT_MAX_STEPS": "subagent_max_steps",
    "SUBAGENT_MAX_TOKENS": "subagent_max_tokens",
    "SUBAGENT_MAX_TOOL_CALLS": "subagent_max_tool_calls",
    "SUBAGENT_MAX_SECONDS": "subagent_max_seconds",
    "MEMORY": "memory",
    "PHOENIX_ENABLED": "phoenix_enabled",
    "PHOENIX_ENDPOINT": "phoenix_endpoint",
    "PHOENIX_PROJECT": "phoenix_project",
    "PHOENIX_CAPTURE_CONTENT": "phoenix_capture_content",
}

_LIST_FIELDS = frozenset(
    {
        "plugins",
        "allowed_commands",
        "denied_tools",
        "enabled_tools",
        "extra_permissions",
        "test_command",
        "build_command",
        "network_rules",
    }
)
_BOOL_FIELDS = frozenset(
    {
        "streaming_enabled",
        "allow_write",
        "allow_shell",
        "artifact_offload",
        "reflection_enabled",
        "detailed_tool_feedback",
        "builtin_tools_enabled",
        "multi_agent_enabled",
        "local_first_enabled",
        "progressive_tools_enabled",
        "normalize_tool_results",
        "error_recovery_enabled",
        "phoenix_enabled",
        "phoenix_capture_content",
    }
)
_INT_FIELDS = frozenset(
    {
        "tool_output_limit",
        "tool_max_retries",
        "max_steps",
        "max_tokens",
        "context_input_budget",
        "max_tool_calls",
        "sliding_window",
        "recent_messages",
        "subagent_max_agents",
        "subagent_max_parallel",
        "subagent_max_steps",
        "subagent_max_tokens",
        "subagent_max_tool_calls",
    }
)
_FLOAT_FIELDS = frozenset(
    {
        "max_duration_seconds",
        "input_usd_per_million",
        "output_usd_per_million",
        "cached_input_usd_per_million",
        "subagent_max_seconds",
    }
)


class ConfigError(RuntimeError):
    """Invalid configuration file or override value."""


class _PluginConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(min_length=1)
    config: dict[str, JsonValue] = Field(default_factory=dict)


class _NetworkRuleConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    host: str = Field(min_length=1)
    protocol: str = Field(default="tcp", pattern=r"^(tcp|udp)$")
    ports: list[int] = Field(default_factory=list)


class _VerificationSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    argv: list[str] = Field(min_length=1)
    criterion_version: str
    cwd: str = "."
    timeout_seconds: float = Field(
        default=30.0, gt=0, le=MAX_VERIFICATION_SECONDS, allow_inf_nan=False
    )

    def as_domain(self) -> VerificationConfig:
        return VerificationConfig(
            tuple(self.argv), self.criterion_version, self.cwd, self.timeout_seconds
        )

    @model_validator(mode="after")
    def _validate_domain(self) -> Self:
        self.as_domain()
        return self


class _MemoryFileSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)
    path: str = Field(min_length=1, max_length=512)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")

    def as_domain(self) -> MemoryEvidenceFile:
        return MemoryEvidenceFile(self.path, self.sha256)


class _MemoryGrantSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)
    evidence_id: str = Field(pattern=r"^[a-z][a-z0-9_]{0,127}$")
    document: _MemoryFileSettings

    def as_domain(self) -> MemoryEvidenceGrant:
        return MemoryEvidenceGrant(self.evidence_id, self.document.as_domain())


class _MemorySettings(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)
    project_id: str
    applicable_version: str
    database: str
    storage_root: str
    retrieval_mode: Literal["deterministic_v1", "progressive_v2"] = "deterministic_v1"
    retrieval_selector: Literal["memory_lexical_v1", "memory_lexical_v2"] = "memory_lexical_v1"
    index_token_limit: int = Field(default=512, ge=MIN_INDEX_TOKENS, le=512)
    search_token_limit: int = Field(default=512, ge=MIN_INDEX_TOKENS, le=512)
    read_token_limit: int = Field(default=2048, ge=MIN_READ_TOKENS, le=2048)
    evidence_root: str | None = None
    evidence_grants: list[_MemoryGrantSettings] = Field(
        default_factory=list, max_length=MAX_PROJECT_ENTRIES
    )
    forbidden_content_sha256: list[Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]] = Field(
        default_factory=list, max_length=MAX_FORBIDDEN_MEMORY_SOURCES
    )

    def as_domain(self) -> MemoryConfig:
        return MemoryConfig(
            self.project_id,
            self.applicable_version,
            self.database,
            self.storage_root,
            self.evidence_root,
            tuple(grant.as_domain() for grant in self.evidence_grants),
            tuple(self.forbidden_content_sha256),
            self.retrieval_mode,
            self.index_token_limit,
            self.search_token_limit,
            self.read_token_limit,
            self.retrieval_selector,
        )

    @model_validator(mode="after")
    def _validate_domain(self) -> Self:
        self.as_domain()
        return self


class _ConfigModel(BaseModel):
    """Validated configuration values from any single layer."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    model_profile: str | None = Field(default=None, min_length=1)
    model: str | None = Field(default=None, min_length=1)
    endpoint: str | None = Field(default=None, min_length=1)
    api_key_env: str | None = Field(default=None, pattern=r"^[A-Z][A-Z0-9_]*$")

    context_strategy: str = "full"
    plugins: list[_PluginConfig] = Field(default_factory=list)
    services: dict[str, str] = Field(default_factory=dict)
    streaming_enabled: bool = False
    approval_mode: str = Field(default="configured", pattern=r"^(configured|ask)$")
    context_input_budget: int = Field(default=8_192, ge=1)
    skill_roots: list[str] = Field(default_factory=list)
    verification: _VerificationSettings | None = None
    memory: _MemorySettings | None = None
    phoenix_enabled: bool = False
    phoenix_endpoint: str = Field(default=DEFAULT_PHOENIX_ENDPOINT, min_length=1)
    phoenix_project: str = Field(
        default=DEFAULT_PHOENIX_PROJECT, min_length=1, max_length=MAX_PHOENIX_PROJECT_LENGTH
    )
    phoenix_capture_content: bool = True
    local_first_enabled: bool = False
    progressive_tools_enabled: bool = False
    normalize_tool_results: bool = False
    error_recovery_enabled: bool = True
    system_prompt: str = Field(
        default="You are a coding agent. Use tools to complete the task.", min_length=1
    )
    enabled_tools: list[str] | None = None
    builtin_tools_enabled: bool = True
    extra_permissions: list[str] = Field(default_factory=list)
    allow_write: bool = False
    allow_shell: bool = False
    allowed_commands: list[str] = Field(default_factory=lambda: ["git"])
    denied_tools: list[str] = Field(default_factory=list)
    sliding_window: int = Field(default=20, ge=1)
    recent_messages: int = Field(default=12, ge=1)
    reflection_enabled: bool = False
    detailed_tool_feedback: bool = True
    sandbox_backend: str = Field(default="local", pattern=r"^(local|docker)$")
    docker_image: str = "python:3.12-slim"
    test_command: list[str] | None = None
    build_command: list[str] | None = None
    tool_output_limit: int = Field(default=20_000, ge=1)
    artifact_offload: bool = True
    tool_max_retries: int = Field(default=1, ge=0, le=5)
    max_steps: int = Field(default=50, ge=1)
    max_tokens: int = Field(default=100_000, ge=1)
    max_tool_calls: int = Field(default=100, ge=1)
    max_duration_seconds: float = Field(default=900.0, gt=0)
    input_usd_per_million: float = Field(default=0.0, ge=0)
    output_usd_per_million: float = Field(default=0.0, ge=0)
    cached_input_usd_per_million: float | None = Field(default=None, ge=0)
    network_rules: list[_NetworkRuleConfig] = Field(default_factory=list)
    multi_agent_enabled: bool = False
    subagent_max_agents: int = Field(default=4, ge=1, le=MAX_SUBAGENTS)
    subagent_max_parallel: int = Field(default=2, ge=1, le=MAX_SUBAGENT_PARALLEL)
    subagent_max_steps: int = Field(default=8, ge=1)
    subagent_max_tokens: int = Field(default=10_000, ge=1)
    subagent_max_tool_calls: int = Field(default=16, ge=1)
    subagent_max_seconds: float = Field(default=60.0, gt=0, allow_inf_nan=False)

    @field_validator("memory", mode="before")
    @classmethod
    def _disable_memory(cls, value: object) -> object:
        return None if value is False else value

    @field_validator("extra_permissions")
    @classmethod
    def _validate_extra_permissions(cls, values: list[str]) -> list[str]:
        # Reuse the same capability validation for file, environment, and API callers.
        RuntimeOptions(extra_permissions=frozenset(values))
        return values

    @field_validator("phoenix_endpoint")
    @classmethod
    def _validate_phoenix_endpoint(cls, value: str) -> str:
        PhoenixConfig(endpoint=value)
        return value


@dataclass(frozen=True, slots=True)
class ResolvedConfig:
    """Effective runtime options, budget, and per-field provenance."""

    options: RuntimeOptions
    budget: AgentBudget
    sources: dict[str, str] = field(default_factory=dict)
    profile: str | None = None
    available_profiles: tuple[str, ...] = ()
    model_options: dict[str, str] = field(default_factory=dict)


def load_config_file(path: Path | None) -> dict[str, Any]:
    """Read one TOML configuration file, or return an empty mapping when absent."""
    raw = _read_document(path)
    return _file_values(raw)


def _file_values(raw: dict[str, Any]) -> dict[str, Any]:
    section = raw.get("myagentrun", {key: value for key, value in raw.items() if key != "profiles"})
    if not isinstance(section, dict):
        msg = "myagentrun configuration section must be a table"
        raise ConfigError(msg)
    table = cast("dict[str, Any]", section)
    return {_FILE_ALIASES.get(key, key): value for key, value in table.items()}


def _read_document(path: Path | None) -> dict[str, Any]:
    if path is None or not path.is_file():
        return {}
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        msg = f"invalid configuration file: {path}"
        raise ConfigError(msg) from exc
    return raw


def _profiles(raw: dict[str, Any]) -> dict[str, dict[str, Any]]:
    profiles = raw.get("profiles", {})
    if not isinstance(profiles, dict):
        raise ConfigError("profiles must be a table")
    validated: dict[str, dict[str, Any]] = {}
    for name, values in profiles.items():
        if not isinstance(values, dict):
            raise ConfigError(f"invalid configuration profile: {name}")
        table = cast("dict[str, Any]", values)
        normalized = {_FILE_ALIASES.get(key, key): value for key, value in table.items()}
        try:
            _ConfigModel.model_validate(normalized)
        except ValidationError as exc:
            raise ConfigError(f"invalid configuration profile: {name}") from exc
        validated[name] = normalized
    return validated


def environment_overrides(environ: Mapping[str, str]) -> dict[str, Any]:
    """Translate recognized ``MYAGENTRUN_*`` variables into typed overrides."""
    overrides: dict[str, Any] = {}
    for env_key, field_name in _ENV_FIELDS.items():
        raw = environ.get(f"{ENV_PREFIX}{env_key}")
        if raw is None:
            continue
        overrides[field_name] = (
            _memory_environment(raw) if field_name == "memory" else _coerce(field_name, raw)
        )
    return overrides


def _memory_environment(raw: str) -> object:
    try:
        memory: object = json.loads(raw)
    except json.JSONDecodeError:
        raise ConfigError("MYAGENTRUN_MEMORY must be a JSON object or false") from None
    if memory is not None and memory is not False and not isinstance(memory, dict):
        raise ConfigError("MYAGENTRUN_MEMORY must be a JSON object or false")
    return memory


def _coerce(field_name: str, raw: str) -> Any:
    value = raw.strip()
    if field_name in _LIST_FIELDS:
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"{ENV_PREFIX}{field_name.upper()} must be a JSON array") from exc
        if not isinstance(parsed, list):
            raise ConfigError(f"{ENV_PREFIX}{field_name.upper()} must be a JSON array")
        return parsed
    if field_name in _BOOL_FIELDS:
        lowered = value.lower()
        if lowered in _TRUE:
            return True
        if lowered in _FALSE:
            return False
        msg = f"{ENV_PREFIX}{field_name.upper()} must be a boolean"
        raise ConfigError(msg)
    if field_name in _INT_FIELDS:
        try:
            return int(value)
        except ValueError as exc:
            msg = f"{ENV_PREFIX}{field_name.upper()} must be an integer"
            raise ConfigError(msg) from exc
    if field_name in _FLOAT_FIELDS:
        try:
            return float(value)
        except ValueError as exc:
            msg = f"{ENV_PREFIX}{field_name.upper()} must be a number"
            raise ConfigError(msg) from exc
    return value


def resolve_config(
    *,
    cli: Mapping[str, Any] | None = None,
    environ: Mapping[str, str] | None = None,
    config_path: Path | None = None,
    profile: str | None = None,
) -> ResolvedConfig:
    """Merge defaults, config file, environment, and CLI overrides in priority order."""
    raw = _read_document(config_path)
    file_values = _file_values(raw)
    profiles = _profiles(raw)
    selected = (
        profile
        if profile is not None
        else (environ or {}).get("MYAGENTRUN_PROFILE", file_values.get("profile"))
    )
    file_values.pop("profile", None)
    if selected is not None and (not isinstance(selected, str) or selected not in profiles):
        raise ConfigError(f"unknown configuration profile: {selected}")
    layers: list[tuple[str, dict[str, Any]]] = [
        ("default", {}),
        ("config", file_values),
        (f"profile:{selected}", profiles[selected] if selected is not None else {}),
        ("env", environment_overrides(environ or {})),
        ("cli", {key: value for key, value in (cli or {}).items() if value is not None}),
    ]
    merged: dict[str, Any] = {}
    sources: dict[str, str] = {}
    for source, values in layers:
        for key, value in values.items():
            merged[key] = value
            sources[key] = source
    try:
        config = _ConfigModel.model_validate(merged)
    except ValidationError as exc:
        msg = f"invalid effective configuration: {exc}"
        raise ConfigError(msg) from exc

    network = NetworkPolicy(
        frozenset(
            NetworkRule(rule.host, rule.protocol, frozenset(rule.ports))
            for rule in config.network_rules
        )
    )
    phoenix: PhoenixConfig | None = None
    if config.phoenix_enabled:
        try:
            phoenix = PhoenixConfig(
                endpoint=config.phoenix_endpoint,
                project_name=config.phoenix_project,
                capture_content=config.phoenix_capture_content,
            )
        except ValueError as exc:
            raise ConfigError(f"invalid Phoenix configuration: {exc}") from exc
    options = RuntimeOptions(
        plugin_specs=tuple(PluginSpec(spec.id, spec.config) for spec in config.plugins),
        service_selection=config.services,
        streaming_enabled=config.streaming_enabled,
        approval_mode=config.approval_mode,
        context_strategy=config.context_strategy,
        context_input_budget=config.context_input_budget,
        skill_roots=tuple(config.skill_roots),
        verification=config.verification.as_domain() if config.verification else None,
        memory=config.memory.as_domain() if config.memory else None,
        phoenix=phoenix,
        local_first_enabled=config.local_first_enabled,
        progressive_tools_enabled=config.progressive_tools_enabled,
        normalize_tool_results=config.normalize_tool_results,
        error_recovery_enabled=config.error_recovery_enabled,
        multi_agent_enabled=config.multi_agent_enabled,
        subagent_max_agents=config.subagent_max_agents,
        subagent_max_parallel=config.subagent_max_parallel,
        subagent_max_steps=config.subagent_max_steps,
        subagent_max_tokens=config.subagent_max_tokens,
        subagent_max_tool_calls=config.subagent_max_tool_calls,
        subagent_max_seconds=config.subagent_max_seconds,
        system_prompt=config.system_prompt,
        enabled_tools=frozenset(config.enabled_tools) if config.enabled_tools is not None else None,
        builtin_tools_enabled=config.builtin_tools_enabled,
        extra_permissions=frozenset(config.extra_permissions),
        allow_write=config.allow_write,
        allow_shell=config.allow_shell,
        allowed_commands=frozenset(config.allowed_commands),
        denied_tools=frozenset(config.denied_tools),
        sliding_window=config.sliding_window,
        recent_messages=config.recent_messages,
        reflection_enabled=config.reflection_enabled,
        detailed_tool_feedback=config.detailed_tool_feedback,
        sandbox_backend=config.sandbox_backend,
        docker_image=config.docker_image,
        test_command=tuple(config.test_command) if config.test_command else None,
        build_command=tuple(config.build_command) if config.build_command else None,
        network=network,
        pricing=ModelPricing(
            config.input_usd_per_million,
            config.output_usd_per_million,
            config.cached_input_usd_per_million,
        ),
        tool_output_limit=config.tool_output_limit,
        artifact_offload=config.artifact_offload,
        tool_max_retries=config.tool_max_retries,
    )
    budget = AgentBudget(
        max_steps=config.max_steps,
        max_tokens=config.max_tokens,
        max_tool_calls=config.max_tool_calls,
        max_duration_seconds=config.max_duration_seconds,
    )
    model_options = {
        name: value
        for name in ("model_profile", "model", "endpoint", "api_key_env")
        if isinstance(value := getattr(config, name), str)
    }
    return ResolvedConfig(
        options, budget, sources, selected, tuple(sorted(profiles)), model_options
    )


__all__ = [
    "DEFAULT_CONFIG_NAME",
    "ENV_PREFIX",
    "ConfigError",
    "ResolvedConfig",
    "environment_overrides",
    "load_config_file",
    "resolve_config",
]
