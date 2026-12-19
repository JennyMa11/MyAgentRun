"""Render archived benchmark and ablation results."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from myagentrun.evaluation import (
    MetricPoint,
    pareto,
)
from myagentrun.evaluation.outcomes import archived_verification


def _report(args: argparse.Namespace) -> int:
    path = Path(args.path)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        msg = f"cannot read report: {path}"
        raise ValueError(msg) from exc
    if not isinstance(payload, dict):
        msg = f"report must be a JSON object: {path}"
        raise ValueError(msg)
    rendered = (
        _render_ablation_report(payload)
        if "variants" in payload
        else _render_benchmark_report(payload)
    )
    if args.markdown is not None:
        destination = Path(args.markdown)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(rendered, encoding="utf-8")
        sys.stdout.write(f"wrote {destination}\n")
    else:
        sys.stdout.write(rendered)
    return 0


def _render_ablation_report(payload: dict[str, Any]) -> str:
    variants = payload.get("variants")
    if not isinstance(variants, list):
        msg = "ablation report has no variants"
        raise ValueError(msg)
    lines = [f"# Ablation report: {payload.get('manifest', 'unknown')}", ""]
    model = payload.get("model")
    if isinstance(model, dict):
        lines += [f"- Model: `{model.get('label')}`", ""]
    lines += [
        "| Variant | Success | Pass@k | Steps | Tokens | Cost (USD) | Cost/success |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    points: list[MetricPoint] = []
    verification: list[str] = []
    for item in variants:
        if not isinstance(item, dict):
            continue
        configuration = item.get("configuration", {})
        aggregate = item.get("aggregate", {})
        name = str(configuration.get("name", "unknown"))
        points.append(MetricPoint.from_aggregate(name, aggregate))
        verification += archived_verification(item, variant=name)
        lines.append(
            f"| {name} | {float(aggregate.get('success_rate', 0.0)):.0%} | "
            f"{float(aggregate.get('pass_at_k', 0.0)):.0%} | "
            f"{float(aggregate.get('average_steps', 0.0)):.2f} | "
            f"{float(aggregate.get('average_tokens', 0.0)):.1f} | "
            f"{float(aggregate.get('total_cost_usd', 0.0)):.6f} | "
            f"{float(aggregate.get('cost_per_success_usd', 0.0)):.6f} |"
        )
    lines += ["", pareto.to_markdown(points, pareto.analyze(points)).rstrip(), ""]
    lines += verification
    return "\n".join(lines) + "\n"


def _render_benchmark_report(payload: dict[str, Any]) -> str:
    aggregate = payload.get("aggregate")
    if not isinstance(aggregate, dict):
        msg = "benchmark report has no aggregate"
        raise ValueError(msg)
    lines = [f"# Benchmark report: {payload.get('name', 'unknown')}", ""]
    model = payload.get("model")
    if isinstance(model, dict):
        lines += [f"- Model: `{model.get('label')}`", ""]
    lines += archived_verification(payload)
    for key in sorted(aggregate):
        lines.append(f"- `{key}`: {aggregate[key]}")
    layers = payload.get("failure_layers")
    if isinstance(layers, dict):
        lines += ["", "## Outcome by layer", ""]
        lines += [f"- `{name}`: {value}" for name, value in sorted(layers.items())]
    categories = payload.get("failure_categories")
    if isinstance(categories, dict):
        lines += ["", "## Failure categories", ""]
        lines += [f"- `{name}`: {value}" for name, value in sorted(categories.items())]
    return "\n".join(lines) + "\n"
