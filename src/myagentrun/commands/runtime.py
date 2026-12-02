"""Runtime composition for command-line tasks and sessions."""

from __future__ import annotations

import argparse
import os
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

from myagentrun.adapters import (
    ScriptedModel,
)
from myagentrun.adapters.plugin_trust import trusted_plugin_ids
from myagentrun.commands.models import _select_model
from myagentrun.composition import LocalRuntime, RuntimeOptions
from myagentrun.config import ResolvedConfig
from myagentrun.configured_runtime import build_configured_runtime
from myagentrun.domain import ModelPricing
from myagentrun.ports import Model


def _trusted_plugins(
    args: argparse.Namespace, options: RuntimeOptions, environ: Mapping[str, str] | None = None
) -> frozenset[str]:
    return trusted_plugin_ids(
        os.environ if environ is None else environ,
        tuple(getattr(args, "trust_plugin", [])),
        read_global=bool(options.plugin_specs),
    )


def _compose_runtime(
    args: argparse.Namespace,
    workspace: Path,
    model: Model,
    resolved: ResolvedConfig,
    *,
    environ: Mapping[str, str] | None = None,
) -> LocalRuntime:
    if not resolved.options.multi_agent_enabled:
        options = resolved.options
        if options.enabled_tools is not None:
            options = replace(
                options, enabled_tools=options.enabled_tools - {"delegate_sub_agents"}
            )
        return build_configured_runtime(
            workspace=workspace,
            model=model,
            options=options,
            budget=resolved.budget,
            include_extension_tools=(
                args.command == "work" and "enabled_tools" not in resolved.sources
            ),
            trusted_plugins=_trusted_plugins(args, options, environ),
        )
    if resolved.options.plugin_specs or resolved.options.service_selection:
        raise ValueError("configured plugin composition currently requires single-agent mode")
    script = getattr(args, "subagent_script", None)
    if isinstance(model, ScriptedModel) and script is None:
        raise ValueError("scripted Multi-Agent requires --subagent-script")

    def factory() -> Model:
        if script is not None:
            return ScriptedModel.from_file(Path(script))
        selected = _select_model(args, resolved, environ=environ)
        if selected.model is None:
            raise ValueError("Sub Agent model adapter is unavailable")
        return selected.model

    from myagentrun.collaboration import build_multi_agent_runtime  # noqa: PLC0415

    return build_multi_agent_runtime(
        workspace=workspace,
        model=model,
        subagent_model_factory=factory,
        options=resolved.options,
        budget=resolved.budget,
        subagent_pricing=ModelPricing.free() if script is not None else resolved.options.pricing,
    )
