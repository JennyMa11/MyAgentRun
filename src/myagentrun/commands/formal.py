"""Run and report the frozen formal study."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import platform
import re
import statistics
import sys
from dataclasses import asdict
from itertools import pairwise
from pathlib import Path
from typing import Any, Final

from myagentrun.adapters import (
    MLXAdapter,
)
from myagentrun.benchmark import (
    BenchmarkManifest,
    BenchmarkReport,
    BenchmarkRunner,
    HarnessVariant,
    TaskMetrics,
)
from myagentrun.benchmark.formal import (
    FORMAL_VARIANTS,
    Checkpoint,
    StudyKey,
    frozen_tree_digest,
    paired_summary,
    schedule,
)
from myagentrun.commands.benchmark import _benchmark_factory
from myagentrun.commands.models import _ModelSelection
from myagentrun.composition import RuntimeOptions
from myagentrun.domain import ModelPricing

_FORMAL_TASKS: Final = 26


_FORMAL_REPEATS: Final = 3


def _formal_options(variant: HarnessVariant) -> RuntimeOptions:
    """Apply the frozen policy without ambient config or environment overrides."""
    tools = {"read_file", "search", "patch_file", "write_file", "test"}
    if variant.progressive_tools_enabled:
        tools.update({"list_files", "search_code", "find_symbol"})
    return RuntimeOptions(
        context_strategy=variant.context_strategy,
        context_input_budget=8_192,
        local_first_enabled=variant.local_first_enabled,
        error_recovery_enabled=variant.error_recovery_enabled,
        progressive_tools_enabled=variant.progressive_tools_enabled,
        normalize_tool_results=True,
        allow_write=True,
        allow_shell=True,
        allowed_commands=frozenset({"python"}),
        enabled_tools=frozenset(tools),
        tool_output_limit=variant.tool_output_limit,
        artifact_offload=True,
        tool_max_retries=1,
    )


def _formal_protocol_hash(
    manifest_path: Path,
    model_paths: dict[str, Path],
    repeats: int,
) -> str:
    source = Path(__file__).resolve().parents[1]
    payload = {
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "code": frozen_tree_digest(source),
        "uv_lock_sha256": _formal_lock_hash(),
        "generator_sha256": hashlib.sha256(
            (source.parent.parent / "benchmarks" / "build_formal.py").read_bytes()
        ).hexdigest(),
        "models": {name: str(path) for name, path in model_paths.items()},
        "repeats": repeats,
        "variants": [asdict(item) for item in FORMAL_VARIANTS],
        "python": platform.python_version(),
        "platform": platform.platform(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _formal_lock_hash() -> str:
    root = Path(__file__).resolve().parents[3]
    return hashlib.sha256((root / "uv.lock").read_bytes()).hexdigest()


async def _formal_study(args: argparse.Namespace) -> int:  # noqa: PLR0912, PLR0915
    """Run and checkpoint each measured local task, then write complete reports."""
    manifest_path = await asyncio.to_thread(Path(args.manifest).resolve, strict=True)
    manifest = await asyncio.to_thread(BenchmarkManifest.from_file, manifest_path)
    if manifest.name != "mini-dsh-local-formal-v1" or len(manifest.tasks) != _FORMAL_TASKS:
        raise ValueError("formal-study requires the frozen 26-task local formal manifest")
    repeats = int(args.repeat)
    if repeats != _FORMAL_REPEATS:
        raise ValueError("formal-study v1 requires exactly three repeats")
    model_paths: dict[str, Path] = {}
    for name, raw in (("4b", args.model_4b), ("8b", args.model_8b)):
        model_paths[name] = await asyncio.to_thread(
            lambda value: Path(value).expanduser().resolve(strict=True), raw
        )
    for path in model_paths.values():
        if not path.is_dir() or re.fullmatch(r"[0-9a-f]{40}", path.name) is None:
            raise ValueError("formal-study models must be pinned 40-character MLX snapshots")
    BenchmarkRunner._validate_manifest(manifest)
    output = await asyncio.to_thread(Path(args.output_dir).resolve)
    protocol_hash = _formal_protocol_hash(manifest_path, model_paths, repeats)
    checkpoint = Checkpoint(output / "results.jsonl", protocol_hash)
    protocol_path = output / "protocol.json"
    protocol = {
        "schema_version": "formal-study-1.0",
        "protocol_hash": protocol_hash,
        "manifest": str(manifest_path),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "uv_lock_sha256": await asyncio.to_thread(_formal_lock_hash),
        "code_digest": await asyncio.to_thread(
            lambda: frozen_tree_digest(Path(__file__).resolve().parents[1])
        ),
        "model_snapshots": {name: str(path) for name, path in model_paths.items()},
        "variants": [asdict(item) for item in FORMAL_VARIANTS],
        "repeats": repeats,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "sampling": "greedy; thinking disabled; output cap 1024",
    }
    if protocol_path.is_file():
        if json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
            raise ValueError("existing formal protocol metadata differs")
    else:
        output.mkdir(parents=True, exist_ok=True)
        protocol_path.write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")
    variants = {item.name: item for item in FORMAL_VARIANTS}
    tasks = {task.task_id: task for task in manifest.tasks}
    all_runs: list[StudyKey] = []
    if args.phase in {"matrix", "all"}:
        all_runs.extend(
            schedule(
                tuple(tasks),
                repeats=3,
                models=("4b", "8b"),
                variants=("bounded_20k", "loop_guard_recovery"),
                study="matrix",
            )
        )
    if args.phase in {"ablation", "all"}:
        all_runs.extend(
            schedule(
                tuple(tasks),
                repeats=3,
                models=("8b",),
                variants=tuple(variants),
                study="ablation",
            )
        )
    active_model: MLXAdapter | None = None
    active_label: str | None = None
    active_repeat: int | None = None
    active_study: str | None = None
    completed = 0
    try:
        for key in all_runs:
            if checkpoint.get(key) is not None:
                completed += 1
                continue
            if (
                active_label != key.model
                or active_repeat != key.repeat
                or active_study != key.study
            ):
                if active_model is not None:
                    await active_model.release()
                active_model = MLXAdapter(str(model_paths[key.model]), input_budget=8_192)
                load_ms = await active_model.prepare()
                active_label = key.model
                active_repeat = key.repeat
                active_study = key.study
                sys.stdout.write(f"loaded {key.model} in {load_ms:.0f} ms\n")
                sys.stdout.flush()
            assert active_model is not None
            variant = variants[key.variant]
            selection = _ModelSelection(
                active_model, f"qwen3-{key.model}-4bit", None, ModelPricing.free(), None
            )
            runner = BenchmarkRunner(
                _benchmark_factory(_formal_options(variant), selection),
                output / "runs" / key.study / key.model / key.variant,
                verification_allowlist=frozenset({"python"}),
                model=selection.describe(),
            )
            result = await runner.run_one(tasks[key.task_id], key.repeat)
            checkpoint.append(key, result)
            completed += 1
            sys.stdout.write(
                f"[{completed}/{len(all_runs)}] {key.slug()} "
                f"success={result.success} tokens={result.tokens} "
                f"wall_ms={result.latency_ms:.0f}\n"
            )
            sys.stdout.flush()
    finally:
        if active_model is not None:
            await active_model.release()
    _write_formal_report(output, checkpoint, all_runs, manifest, protocol_hash, model_paths)
    return 0


def _write_formal_report(  # noqa: PLR0913, PLR0917 - fixed study report inputs
    output: Path,
    checkpoint: Checkpoint,
    runs: list[StudyKey],
    manifest: BenchmarkManifest,
    protocol_hash: str,
    model_paths: dict[str, Path],
) -> None:
    """Publish aggregates only for complete cells; retain every raw attempt."""
    grouped: dict[tuple[str, str, str], list[TaskMetrics]] = {}
    for key in runs:
        if checkpoint.get(key) is None:
            raise ValueError("formal report requested before all runs completed")
    for key, result in checkpoint.items():
        grouped.setdefault((key.study, key.model, key.variant), []).append(result)
    cells = []
    for (study, model, variant), results in sorted(grouped.items()):
        if len(results) != len(manifest.tasks) * _FORMAL_REPEATS:
            continue
        report = BenchmarkReport(manifest.name, manifest.schema_version, tuple(results))
        by_category: dict[str, dict[str, float | int]] = {}
        for category in sorted({item.category for item in results}):
            subset = [item for item in results if item.category == category]
            by_category[category] = {
                "runs": len(subset),
                "success_rate": sum(item.success for item in subset) / len(subset),
                "mean_tokens": statistics.fmean(item.tokens for item in subset),
            }
        successful = [item for item in results if item.success]
        cells.append(
            {
                "study": study,
                "model": model,
                "variant": variant,
                "aggregate": report.aggregate(),
                "median_tokens": statistics.median(item.tokens for item in results),
                "median_wall_ms": statistics.median(item.latency_ms for item in results),
                "median_steps": statistics.median(item.steps for item in results),
                "median_tool_calls": statistics.median(item.tool_calls for item in results),
                "mean_prompt_tokens": statistics.fmean(item.input_tokens for item in results),
                "mean_output_tokens": statistics.fmean(item.output_tokens for item in results),
                "mean_ttft_ms": statistics.fmean(
                    item.ttft_ms for item in results if item.ttft_ms is not None
                )
                if any(item.ttft_ms is not None for item in results)
                else None,
                "mean_prefill_tokens_per_second": statistics.fmean(
                    item.prefill_tokens_per_second
                    for item in results
                    if item.prefill_tokens_per_second is not None
                )
                if any(item.prefill_tokens_per_second is not None for item in results)
                else None,
                "mean_decode_tokens_per_second": statistics.fmean(
                    item.decode_tokens_per_second
                    for item in results
                    if item.decode_tokens_per_second is not None
                )
                if any(item.decode_tokens_per_second is not None for item in results)
                else None,
                "loop_guard_triggers": sum(item.loop_guard_triggers for item in results),
                "tool_retry_count": sum(item.retries for item in results),
                "model_format_retry_count": sum(item.model_format_retries for item in results),
                "peak_process_gb": max(
                    (item.process_peak_gb for item in results if item.process_peak_gb is not None),
                    default=None,
                ),
                "failure_types": report.failure_type_counts(),
                "by_category": by_category,
                "success_only": {
                    "runs": len(successful),
                    "mean_tokens": statistics.fmean(item.tokens for item in successful)
                    if successful
                    else None,
                    "mean_wall_ms": statistics.fmean(item.latency_ms for item in successful)
                    if successful
                    else None,
                },
            }
        )

    def compare(
        left_cell: tuple[str, str, str], right_cell: tuple[str, str, str]
    ) -> dict[str, Any] | None:
        pairs: dict[str, list[tuple[TaskMetrics, TaskMetrics]]] = {}
        for task in manifest.tasks:
            pairs[task.task_id] = []
            for repeat in range(_FORMAL_REPEATS):
                left = checkpoint.get(StudyKey(*left_cell, task.task_id, repeat))
                right = checkpoint.get(StudyKey(*right_cell, task.task_id, repeat))
                if left is not None and right is not None:
                    pairs[task.task_id].append((left, right))
        return (
            paired_summary(pairs)
            if all(len(items) == _FORMAL_REPEATS for items in pairs.values())
            else None
        )

    comparisons = {
        "8b_optimized_vs_baseline": compare(
            ("matrix", "8b", "bounded_20k"),
            ("matrix", "8b", "loop_guard_recovery"),
        ),
        "4b_optimized_vs_baseline": compare(
            ("matrix", "4b", "bounded_20k"),
            ("matrix", "4b", "loop_guard_recovery"),
        ),
        "4b_optimized_vs_8b_baseline": compare(
            ("matrix", "8b", "bounded_20k"),
            ("matrix", "4b", "loop_guard_recovery"),
        ),
    }
    comparisons.update(
        {
            f"ablation_{before.name}_to_{after.name}": compare(
                ("ablation", "8b", before.name), ("ablation", "8b", after.name)
            )
            for before, after in pairwise(FORMAL_VARIANTS)
        }
    )
    payload = {
        "schema_version": "formal-study-1.0",
        "protocol_hash": protocol_hash,
        "manifest": manifest.name,
        "model_snapshots": {name: str(path) for name, path in model_paths.items()},
        "tasks": len(manifest.tasks),
        "repeats": 3,
        "cells": cells,
        "paired_comparisons": comparisons,
        "limitations": [
            "Three greedy repeats measure stability; task is the bootstrap unit.",
            "The local workspace sandbox is not an OS isolation boundary.",
        ],
    }
    output.mkdir(parents=True, exist_ok=True)
    temporary = output / "report.json.tmp"
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(output / "report.json")
