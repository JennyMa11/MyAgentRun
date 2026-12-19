"""Run benchmark and ablation suites."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from myagentrun.adapters import (
    MLXAdapter,
    ScriptedModel,
)
from myagentrun.benchmark import (
    AblationReport,
    AblationRunner,
    BenchmarkManifest,
    BenchmarkReport,
    BenchmarkRunner,
    BenchmarkTask,
    HarnessVariant,
    VariantRegistry,
)
from myagentrun.commands.configuration import _resolve
from myagentrun.commands.models import _ModelSelection, _select_model
from myagentrun.commands.runtime import _trusted_plugins
from myagentrun.composition import LocalRuntime, RuntimeOptions
from myagentrun.configured_runtime import build_configured_runtime
from myagentrun.ports import Model
from myagentrun.runtime.token_limit import TokenLimitedModel


def task_options(base: RuntimeOptions, task: BenchmarkTask) -> RuntimeOptions:
    """Overlay per-task isolation on top of the resolved CLI configuration."""
    isolation = task.isolation
    commands = set(base.allowed_commands) | set(isolation.allowed_commands)
    denied = set(base.denied_tools) | set(isolation.denied_tools)
    for command in (task.test_argv, task.build_argv):
        if command:
            commands.add(Path(command[0]).name)
    backend = base.sandbox_backend if base.sandbox_backend != "local" else isolation.sandbox_backend
    task.validate_verification_backend(backend)
    return replace(
        base,
        allow_write=base.allow_write or isolation.allow_write,
        allow_shell=base.allow_shell or isolation.allow_shell,
        allowed_commands=frozenset(commands),
        denied_tools=frozenset(denied),
        sandbox_backend=backend,
        network=base.network if base.network.enabled else isolation.network,
        test_command=task.test_argv,
        build_command=task.build_argv,
    )


def _write_outputs(report: BenchmarkReport, output: Path, markdown: Path | None) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report.to_json() + "\n", encoding="utf-8")
    jsonl = output.parent / f"{output.stem}.jsonl"
    jsonl.write_text(report.to_jsonl(), encoding="utf-8")
    if markdown is not None:
        markdown.parent.mkdir(parents=True, exist_ok=True)
        markdown.write_text(report.to_markdown(), encoding="utf-8")


def _benchmark_factory(
    base: RuntimeOptions,
    selection: _ModelSelection,
    *,
    trusted_plugins: frozenset[str] = frozenset(),
) -> Callable[[Path, BenchmarkTask], LocalRuntime]:
    options = replace(base, pricing=selection.pricing)

    def factory(workspace: Path, task: BenchmarkTask) -> LocalRuntime:
        model: Model
        if selection.model is not None:
            model = selection.model
        else:
            script = task.response_script or selection.script
            if script is None:
                msg = (
                    f"benchmark task {task.task_id} has no response_script and no --script "
                    "was given; either supply a script or select a real provider"
                )
                raise ValueError(msg)
            model = ScriptedModel.from_file(script)
        return build_configured_runtime(
            workspace=workspace,
            model=TokenLimitedModel(model, task.token_allowance)
            if task.token_allowance is not None
            else model,
            options=task_options(options, task),
            budget=task.budget,
            trusted_plugins=trusted_plugins,
        )

    return factory


def _require_verification(args: argparse.Namespace) -> frozenset[str]:
    allowlist = frozenset(str(item) for item in args.verify_command)
    if not allowlist:
        msg = "at least one explicit --verify-command is required"
        raise ValueError(msg)
    return allowlist


async def _benchmark(args: argparse.Namespace) -> int:
    manifest = await asyncio.to_thread(BenchmarkManifest.from_file, Path(args.manifest))
    resolved = await asyncio.to_thread(_resolve, args, Path.cwd())
    selection = await asyncio.to_thread(_select_model, args, resolved)
    if isinstance(selection.model, MLXAdapter):
        await selection.model.prepare()
    verification_allowlist = _require_verification(args)
    output = await asyncio.to_thread(Path(args.output).resolve)
    trusted = _trusted_plugins(args, resolved.options)
    runner = BenchmarkRunner(
        _benchmark_factory(resolved.options, selection, trusted_plugins=trusted),
        output.parent / f"{output.stem}-artifacts",
        verification_allowlist=verification_allowlist,
        repeats=int(args.repeat),
        model=selection.describe(),
    )
    report = await runner.run(manifest, verify_incomplete=args.verify_incomplete)
    markdown = Path(args.markdown) if args.markdown is not None else output.with_suffix(".md")
    await asyncio.to_thread(_write_outputs, report, output, markdown)
    sys.stdout.write(f"{report.to_markdown()}\n")
    return 0 if report.aggregate()["success_rate"] == 1.0 else 1


def _variant_options(base: RuntimeOptions, variant: HarnessVariant) -> RuntimeOptions:
    return replace(
        base,
        context_strategy=variant.context_strategy,
        reflection_enabled=variant.reflection_enabled,
        detailed_tool_feedback=variant.detailed_tool_feedback,
        tool_output_limit=variant.tool_output_limit,
        artifact_offload=variant.artifact_offload,
        tool_max_retries=variant.max_retries,
        local_first_enabled=variant.local_first_enabled,
        progressive_tools_enabled=variant.progressive_tools_enabled,
        normalize_tool_results=variant.normalize_tool_results,
        error_recovery_enabled=variant.error_recovery_enabled,
    )


async def _ablation(args: argparse.Namespace) -> int:
    manifest = await asyncio.to_thread(BenchmarkManifest.from_file, Path(args.manifest))
    resolved = await asyncio.to_thread(_resolve, args, Path.cwd())
    selection = await asyncio.to_thread(_select_model, args, resolved)
    if isinstance(selection.model, MLXAdapter):
        await selection.model.prepare()
    verification_allowlist = _require_verification(args)
    variants = VariantRegistry().get(str(args.suite))
    output = await asyncio.to_thread(Path(args.output).resolve)
    trusted = _trusted_plugins(args, resolved.options)

    def factory(variant: HarnessVariant) -> BenchmarkRunner:
        base = _variant_options(resolved.options, variant)
        return BenchmarkRunner(
            _benchmark_factory(base, selection, trusted_plugins=trusted),
            output.parent / f"{output.stem}-{variant.name}",
            verification_allowlist=verification_allowlist,
            repeats=int(args.repeat),
            model=selection.describe(),
        )

    report: AblationReport = await AblationRunner(factory).run(manifest, variants)
    await asyncio.to_thread(output.parent.mkdir, parents=True, exist_ok=True)
    payload = {
        "manifest": report.manifest_name,
        "model": selection.describe(),
        "variants": json.loads(report.to_json())["variants"],
        "pareto": [item.to_json() for item in report.pareto()],
    }
    await asyncio.to_thread(
        output.write_text, json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    jsonl = output.parent / f"{output.stem}.jsonl"
    await asyncio.to_thread(jsonl.write_text, report.to_jsonl(), encoding="utf-8")
    markdown = output.with_suffix(".md")
    await asyncio.to_thread(markdown.write_text, report.to_markdown(), encoding="utf-8")
    sys.stdout.write(f"{report.to_markdown()}\n")
    return (
        0 if all(item.report.aggregate()["success_rate"] == 1.0 for item in report.variants) else 1
    )
