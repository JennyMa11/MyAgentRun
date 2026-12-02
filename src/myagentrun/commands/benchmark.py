"""Run benchmark and ablation suites."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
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
from myagentrun.domain import ModelPricing
from myagentrun.ports import Model


def task_options(base: RuntimeOptions, task: BenchmarkTask) -> RuntimeOptions:
    """Overlay per-task isolation on top of the resolved CLI configuration."""
    isolation = task.isolation
    commands = set(base.allowed_commands) | set(isolation.allowed_commands)
    denied = set(base.denied_tools) | set(isolation.denied_tools)
    for command in (task.test_argv, task.build_argv):
        if command:
            commands.add(Path(command[0]).name)
    backend = base.sandbox_backend if base.sandbox_backend != "local" else isolation.sandbox_backend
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
            model=model,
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
    report = await runner.run(manifest)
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


async def _matrix(args: argparse.Namespace) -> int:
    """Run four local model and harness cells sequentially on fixed fixtures."""
    manifest = await asyncio.to_thread(BenchmarkManifest.from_file, Path(args.manifest))
    resolved = await asyncio.to_thread(_resolve, args, Path.cwd())
    allowlist = _require_verification(args)
    output = await asyncio.to_thread(Path(args.output).resolve)
    trusted = _trusted_plugins(args, resolved.options)
    cells: list[dict[str, object]] = []
    for size, raw_path in (("4b", args.model_4b), ("8b", args.model_8b)):
        path = await asyncio.to_thread(
            lambda value: Path(value).expanduser().resolve(strict=True), raw_path
        )
        if (
            not await asyncio.to_thread(path.is_dir)
            or re.fullmatch(r"[0-9a-f]{40}", path.name) is None
        ):
            raise ValueError(
                "matrix models must be local pinned snapshot directories (40-char revision)"
            )
        model = MLXAdapter(str(path), input_budget=resolved.options.context_input_budget)
        load_ms = await model.prepare()
        selection = _ModelSelection(model, f"qwen3-{size}-4bit", None, ModelPricing.free(), None)
        for variant in ("baseline", "optimized"):
            options = replace(
                resolved.options,
                context_strategy="full" if variant == "baseline" else "budget",
                local_first_enabled=variant == "optimized",
                progressive_tools_enabled=variant == "optimized",
                normalize_tool_results=variant == "optimized",
            )
            runner = BenchmarkRunner(
                _benchmark_factory(options, selection, trusted_plugins=trusted),
                output.parent / f"{output.stem}-{size}-{variant}",
                verification_allowlist=allowlist,
                repeats=int(args.repeat),
                model={**selection.describe(), "load_ms": load_ms},
            )
            report = await runner.run(manifest)
            cells.append(
                {"model": size, "harness": variant, "report": json.loads(report.to_json())}
            )
        await model.release()
    await asyncio.to_thread(output.parent.mkdir, parents=True, exist_ok=True)
    await asyncio.to_thread(
        output.write_text,
        json.dumps(
            {"schema_version": "1.0", "manifest": manifest.name, "cells": cells},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    lines = [
        "| Model | Harness | Success | Tokens | Steps | Time (ms) |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for cell in cells:
        report_data = cell["report"]
        assert isinstance(report_data, dict)
        aggregate = report_data["aggregate"]
        assert isinstance(aggregate, dict)
        lines.append(
            f"| {cell['model']} | {cell['harness']} | {aggregate['success_rate']:.0%} | "
            f"{aggregate['average_tokens']:.0f} | {aggregate['average_steps']:.1f} | "
            f"{aggregate['average_latency_ms']:.0f} |"
        )
    sys.stdout.write("\n".join(lines) + "\n")
    return 0
